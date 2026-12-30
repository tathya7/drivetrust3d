"""Train the error head on cached VGGT tokens and score it, as TrustModule would use it, against the calibrator.

    python scripts/train_head.py --config configs/experiments/vggt_nuscenes_trainval01.yaml configs/experiments/vggt_nuscenes_trainval10.yaml --out outputs/head/vggt_nuscenes
    python scripts/train_head.py --config configs/experiments/vggt_waymo_val.yaml --out outputs/head/vggt_waymo
    python scripts/train_head.py --config configs/experiments/vggt_waymo_val.yaml --heads-from outputs/head/vggt_nuscenes --out outputs/head/vggt_nuscenes_to_waymo
    python scripts/train_head.py --config configs/experiments/vggt_waymo_val.yaml --heads-from outputs/head/vggt_nuscenes --budget 1 2 5 10 25 --no-predictions --out outputs/head/lidar_budget_waymo
    python scripts/train_head.py --config ... --variants tokens "pixels only" --train-share 0.5 --train-subset 1 --out ...
    python scripts/train_head.py --config configs/experiments/vggt_nuscenes_trainval01.yaml configs/experiments/vggt_nuscenes_trainval10.yaml --ship --module outputs/models/vggt_nuscenes_head.json --out outputs/head/vggt_nuscenes_ship
    python scripts/train_head.py --config configs/experiments/vggt_waymo_val.yaml --heads-from outputs/head/vggt_nuscenes_ship --module outputs/models/vggt_waymo_head.json --out outputs/head/vggt_nuscenes_ship_to_waymo

Uses the benchmark's LiDAR pixels of every clip whose tokens scripts/cache_tokens.py has cached
(or of --scenes only), with the focal-corrected depth and one LiDAR scale per clip
(clip_scale_focal), as the calibrator is scored. Scenes are split into the evaluation's two halves
(sorted by night and name, dealt alternately), and each half is scored by a module fitted on the
other half alone, the way TrustModule is fitted on one rig's LiDAR-scored data and then applied
to new clips one at a time. The other half's scenes, in the same order, are dealt in turn to
ROLES: the head trains on 3 of every 5, stops when its loss on the 4th stops falling, and a
calibrator (calibrator.py) fitted on the 5th turns the head's 90% quantile, the depth band and the
camera into intervals. No scored scene reaches the head, its early stopping or its calibrator.
The calibrator alone (the module so far) is fitted on the whole other half.

Three heads by default (VARIANTS): tokens and the per-pixel inputs without the camera (the head a
module ships: nothing in it belongs to one rig), the same with the camera, and the per-pixel inputs
alone (the control: how much of the gain needs the tokens). --variants "evidential (Trust3R)" adds
the Trust3R baseline: the shipped head's network and inputs with Trust3R's evidential output,
loss and score (head.py). Every fitted head and its calibrator are saved under --out/heads/.

For a learning curve, --train-share 1/k trains each head on one of k disjoint subsets of its
training scenes (--train-subset picks which); the scenes that stop training, calibrate and are
scored do not change.

With --heads-from nothing trains: the camera-free heads an earlier run saved (on another rig) are
applied to these clips raw, through their own rig's calibrator (nothing refitted), and through a
calibrator refitted here on the other half (the head transfers, the calibrator is per rig).
With --module too (and one head), the module for this rig is saved: that head, and a calibrator
fitted on every pixel here (the head never saw this rig).

With --budget K ... too: how much of this rig's LiDAR the transferred head needs. Each half is
scored, as above, but with the calibrator fitted on only K of the other half's scenes: every
K-subset when there are at most --draws of them, else --draws random ones (--seed). Two ways to
use them, for the shipped variant's heads: refit the calibrator on the head's score, or keep the
head's own calibrator (from its rig) and rescale each level's bounds to cover these scenes (one
factor per level: intervals.Rescaled). The calibrator on VGGT's confidence alone, refitted on K
scenes, is the reference. K at or above the half's scene count is the whole half, which must give
the cross-fitted numbers above exactly (checked).

With --ship, one head (tokens, no camera) is trained for a module to ship: every scene, sorted
by night and name, is dealt in turn to SHIP_ROLES (6 of 10 train, 1 stops, 3 calibrate), and the
module (TrustModule: the head, the calibrator fitted on the calibration scenes, the view
confidence and feature similarity of every image, from scripts/robustvggt.py's output) is saved
to --module. The report scores the validation scenes, which
no calibrator saw; the head chose its epoch on them, so its ranking there is slightly optimistic.
The halves' evaluation above is the unbiased one.

Tokens are read from disk a few clips at a time, so the token cache need not fit in memory (all of
nuScenes: ~26 GB). Two heads on all 170 nuScenes scenes (30.5M pixels) took 33 min on an M-series
Mac at a peak resident memory of 8.4 GB. Writes report.md, results.json, the heads, and
predictions.npz (each pixel's half and the 90% bound of the calibrator and the shipped head) to --out.
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from drivetrust3d.backbones.images import pick_device  # noqa: E402
from drivetrust3d.cache.clip_cache import git_state  # noqa: E402
from drivetrust3d.cache.token_cache import load_tokens, tokens_root  # noqa: E402
from drivetrust3d.eval.benchmark_pixels import (  # noqa: E402
    FOCAL_CORRECTED,
    BenchmarkPixels,
    backbone_key,
    backbone_label,
    benchmark_runs,
    edge_pixels,
    load_benchmark_pixels,
    slice_panels,
    typical_scale,
    view_scores,
    view_similarity,
)
from drivetrust3d.eval.uncertainty import DELTA_THRESHOLD, LEVELS, auroc, auroc_of_cells, interval_ece  # noqa: E402
from drivetrust3d.uncertainty.calibrator import PixelCalibrator  # noqa: E402
from drivetrust3d.uncertainty.head import ErrorHead, bilinear_corners, load_head, save_head  # noqa: E402
from drivetrust3d.uncertainty.intervals import (  # noqa: E402
    I90,
    Calibrator,
    Features,
    Rescaled,
    cross_fitted,
    first_covering,
    fit_method,
    fitted_on_scenes,
    frame_folds,
)
from drivetrust3d.uncertainty.module import TrustModule  # noqa: E402

VARIANTS = {"tokens": (True, False), "tokens + camera": (True, True), "pixels only": (False, False),
            "evidential (Trust3R)": (True, False)}  # (tokens, camera)
DEFAULT_VARIANTS = ("tokens", "tokens + camera", "pixels only")
OUTPUT = {"evidential (Trust3R)": "evidential"}  # head.py's output; the others predict quantiles
SHIPPED, CONTROL = "tokens", "pixels only"
ROLES = ("validation", "train", "calibration", "train", "train")  # dealt in turn to the fitting half's scenes
SHIP_ROLES = ("validation", "train", "calibration", "train", "train",
              "calibration", "train", "train", "calibration", "train")  # --ship: dealt in turn to every scene
EDGE_HALF = 4  # a LiDAR return >= 20% nearer within 4 px (a 9 x 9 window) marks a pixel near an edge
DROPS = (0.2, 0.5)  # shares of the least trusted pixels dropped in the filtering check
SIMILARITY_DIR = REPO_ROOT / "outputs" / "baselines" / "robustvggt"  # scripts/robustvggt.py's output


def resolve(path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else REPO_ROOT / path


def keep_frames(px: BenchmarkPixels, keep: np.ndarray):
    """px restricted to the frames where keep is True, frame ids renumbered; and the pixel mask."""
    new_id = np.cumsum(keep) - 1
    m = keep[px.frame_id]
    sub = BenchmarkPixels([f for f, k in zip(px.frames, keep) if k], new_id[px.frame_id[m]].astype(px.frame_id.dtype),
                          px.gt[m], px.aligned[m], px.conf[m], px.motion[m], px.accumulated[m],
                          None if px.clip_scale is None else px.clip_scale[keep])
    return sub, m


class TokenStore:
    """Each frame's patch tokens, read from the token cache a few clips at a time: all 170 nuScenes
    scenes are about 26 GB, more than fits in memory. A clip's frames are consecutive in frames.csv.
    boxes: each frame's content box (x0, y0, width, height) in the input; tokens cached without
    one are of unpadded images."""

    def __init__(self, frames: list, token_files: dict):
        rows_by_clip = {}
        for i, f in enumerate(frames):
            rows_by_clip.setdefault(f["clip_id"], []).append(i)
        self.files, self.first, self.count = [], [], []
        self.clip_of = np.empty(len(frames), dtype=np.int64)
        self.boxes = np.empty((len(frames), 4), dtype=np.float64)
        grids = set()
        for c, (clip_id, rows) in enumerate(rows_by_clip.items()):
            with np.load(token_files[clip_id]) as data:  # reads only the meta record
                meta = json.loads(str(data["meta"]))
            if [frames[i]["channel"] for i in rows] != list(meta["channels"]) \
                    or rows != list(range(rows[0], rows[0] + len(rows))):
                sys.exit(f"{clip_id}: tokens and frames.csv disagree")
            W, H = meta["image_size"]
            grids.add((H // meta["patch_size"], W // meta["patch_size"], meta["patch_size"]))
            self.boxes[rows] = meta.get("content_boxes", [[0, 0, W, H]] * len(rows))
            self.files.append(token_files[clip_id])
            self.first.append(rows[0])
            self.count.append(len(rows))
            self.clip_of[rows] = c
        if len(grids) != 1:
            sys.exit(f"clips of several input sizes {sorted(grids)}; pad them to one grid first")
        h, w, self.patch = grids.pop()
        self.grid = (h, w)

    def clips(self, frames: np.ndarray) -> np.ndarray:
        return np.unique(self.clip_of[frames])

    def frames(self, clips) -> np.ndarray:
        return np.concatenate([np.arange(self.first[c], self.first[c] + self.count[c]) for c in clips])

    def load(self, clips) -> np.ndarray:
        """(frames, h, w, C) float16, in the order of self.frames(clips)."""
        parts = []
        for c in clips:
            tk, _ = load_tokens(self.files[c])
            if tk.shape[0] != self.count[c] or tk.shape[2:4] != self.grid:
                sys.exit(f"{self.files[c]}: tokens of shape {tk.shape}")
            parts.append(tk[:, 0])
        return np.concatenate(parts)


class Data:
    """Per-pixel inputs as CPU tensors, pixels grouped by frame."""

    def __init__(self, px: BenchmarkPixels, x: Features, u, v, store: TokenStore):
        self.starts = np.searchsorted(px.frame_id, np.arange(len(px.frames) + 1))
        corners, weights = bilinear_corners(u, v, store.grid, store.patch)
        self.corners, self.weights = torch.from_numpy(corners.astype(np.int32)), torch.from_numpy(weights)
        del corners, weights
        x0, y0, w, h = (store.boxes[:, k].astype(np.float32)[px.frame_id] for k in range(4))
        self.uv = torch.from_numpy(np.stack([(u + 0.5 - x0) / w, (v + 0.5 - y0) / h], 1).astype(np.float32))
        self.log_conf = torch.from_numpy(np.log(x.conf).astype(np.float32))
        self.log_depth = torch.from_numpy(np.log(x.depth).astype(np.float32))
        self.camera = torch.from_numpy(x.camera.astype(np.uint8))
        self.err = torch.from_numpy(x.err.astype(np.float32))

    def pixels(self, frames: np.ndarray) -> np.ndarray:
        return np.concatenate([np.arange(self.starts[f], self.starts[f + 1]) for f in frames])

    def batch(self, frames: np.ndarray, tokens, device: str):
        """Inputs for the given frames; tokens (len(frames), h, w, C) in the same order, or None."""
        idx = torch.from_numpy(self.pixels(frames))
        counts = self.starts[frames + 1] - self.starts[frames]
        image = torch.from_numpy(np.repeat(np.arange(len(frames)), counts))
        tokens = torch.from_numpy(tokens).to(device).float() if tokens is not None else None
        inputs = [tokens] + [t.to(device) for t in (image, self.corners[idx].long(), self.weights[idx],
                                                    self.log_conf[idx], self.log_depth[idx], self.uv[idx],
                                                    self.camera[idx].long())]
        return idx, inputs, self.err[idx].to(device)


def chunks(a: np.ndarray, n: int):
    return [a[i:i + n] for i in range(0, len(a), n)]


def blocks(store: TokenStore, clips, use_tokens: bool, clips_per_block: int):
    """(frames, tokens or None) for consecutive blocks of the given clips."""
    for block in chunks(np.asarray(clips), clips_per_block):
        yield store.frames(block), (store.load(block) if use_tokens else None)


def mean_loss(model, data, store, frames, use_tokens, device, clips_per_block=5) -> float:
    total, count = 0.0, 0
    model.eval()
    with torch.no_grad():
        for fr, tok in blocks(store, store.clips(frames), use_tokens, clips_per_block):
            _, inputs, err = data.batch(fr, tok, device)
            total += model.loss(model(*inputs), err).item() * len(err)
            count += len(err)
    return total / count


def predict(model, data, store, frames, device, clips_per_block=5):
    """(pixel indices in ascending order, their quantiles (n, L) float32, their score (n,): higher =
    less trusted) for every pixel of the frames' clips."""
    model.eval()
    idx, q = [], []
    with torch.no_grad():
        for fr, tok in blocks(store, store.clips(frames), model.use_tokens, clips_per_block):
            i, inputs, _ = data.batch(fr, tok, device)
            idx.append(i.numpy())
            q.append(model(*inputs).cpu().numpy())
    idx, q = np.concatenate(idx), np.concatenate(q)
    order = np.argsort(idx, kind="stable")
    quantiles, score = model.predictions(q[order])
    return idx[order], quantiles, score


def train(data, store, n_cameras, train_frames, val_frames, use_tokens, args, device, output="quantiles"):
    """Each epoch reads the training clips once, in random blocks of --clips-per-block, and takes
    steps of --images-per-step images drawn at random within a block."""
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    model = ErrorHead(n_cameras, use_tokens=use_tokens, output=output).to(device)
    tp = data.pixels(train_frames)
    model.start_from(data.err[tp].numpy(), data.log_conf[tp].numpy(), data.log_depth[tp].numpy())
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    history, best, best_state, best_epoch = [], np.inf, None, -1
    for epoch in range(args.epochs):
        t = time.time()
        model.train()
        running = []
        for fr, tok in blocks(store, rng.permutation(store.clips(train_frames)), use_tokens, args.clips_per_block):
            for b in chunks(rng.permutation(len(fr)), args.images_per_step):
                _, inputs, err = data.batch(fr[b], tok[b] if tok is not None else None, device)
                loss = model.loss(model(*inputs), err)
                opt.zero_grad()
                loss.backward()
                opt.step()
                running.append(loss.item())
        val = mean_loss(model, data, store, val_frames, use_tokens, device)
        if device == "mps":
            torch.mps.empty_cache()  # MPS keeps freed buffers of every batch size seen; the Mac swapped without this
        history.append({"epoch": epoch, "train": float(np.mean(running)), "val": val})
        print(f"  epoch {epoch:2d}: train {np.mean(running):.5f}  val {val:.5f}  ({time.time() - t:.0f} s)", flush=True)
        if val < best:
            best, best_state, best_epoch = val, copy.deepcopy(model.state_dict()), epoch
        elif epoch - best_epoch >= args.patience:
            break
    model.load_state_dict(best_state)
    return model.eval(), history, best_epoch


def deal_roles(px: BenchmarkPixels, frame_fold: np.ndarray, half: int, train_share: float = 1.0,
               train_subset: int = 0, roles=ROLES):
    """{role: frame indices} for the half's scenes, sorted by (night, name) and dealt in turn to
    roles; and {role: scene names}. With train_share 1/k, the training scenes, in the same order,
    are dealt in turn to k subsets: subset train_subset trains, the others are "unused"."""
    scenes = sorted({(f["night"], f["scene"]) for f, h in zip(px.frames, frame_fold) if h == half})
    role_of = {scene: roles[i % len(roles)] for i, (_, scene) in enumerate(scenes)}
    k = int(round(1 / train_share))
    if not np.isclose(k * train_share, 1.0) or not 0 <= train_subset < k:
        raise ValueError(f"train share {train_share} must be 1/k with 0 <= train subset < k")
    for j, scene in enumerate([s for _, s in scenes if role_of[s] == "train"]):
        if j % k != train_subset:
            role_of[scene] = "unused"
    kinds = tuple(dict.fromkeys(roles)) + ("unused",)
    frames = {r: [] for r in kinds}
    for i, f in enumerate(px.frames):
        if frame_fold[i] == half:
            frames[role_of[f["scene"]]].append(i)
    names = {r: sorted(s for s, rr in role_of.items() if rr == r) for r in kinds}
    return {r: np.array(v, dtype=np.int64) for r, v in frames.items()}, names


def mask_of(idx: np.ndarray, n: int) -> np.ndarray:
    m = np.zeros(n, dtype=bool)
    m[idx] = True
    return m


def with_score(x: Features, mask: np.ndarray, q90: np.ndarray) -> Features:
    """x on the mask's pixels (ascending), the head's 90% quantile as the calibrator's confidence
    (negated: higher = more trusted, as the backbone's)."""
    out = x.subset(mask)
    out.conf = -q90.astype(np.float64)
    return out


def slice_metrics(first, bound, score, failed, mask) -> dict:
    cov = np.array([(first[mask] <= j).mean() for j in range(len(LEVELS))])
    b = bound[mask].astype(np.float64)
    return {"pixels": int(mask.sum()), "coverage90": float(cov[I90]), "ece": interval_ece(cov, LEVELS),
            "width90": float(np.exp(b).mean()), "log_width90": float(b.mean()),
            "auroc": auroc(score[mask], failed[mask])}


def checks(scores: dict, reference: str, err, failed, folds, scene) -> dict:
    """Does the ranking hold in each half and in each scene, and what does it buy when the least
    trusted pixels are dropped? scores: lower = more trusted."""
    out = {"reference": reference, "failed": float(failed.mean()), "methods": {}, "drop": {}}
    order = np.argsort(scene, kind="stable")
    cuts = np.flatnonzero(np.r_[True, scene[order][1:] != scene[order][:-1], True])
    per_scene = {name: [] for name in scores}
    for a, b in zip(cuts[:-1], cuts[1:]):
        i = order[a:b]
        if failed[i].all() or not failed[i].any():
            continue
        for name, s in scores.items():
            per_scene[name].append(auroc(s[i], failed[i]))
    ref = np.array(per_scene[reference])
    out["scenes"] = len(ref)
    for name, s in scores.items():
        a = np.array(per_scene[name])
        out["methods"][name] = {"halves": [auroc(s[folds == f], failed[folds == f]) for f in (0, 1)],
                                "scene_median_auroc": float(np.median(a)),
                                "scenes_better_than_reference": int((a > ref).sum())}
    for name, s in {**scores, "oracle (LiDAR)": err}.items():
        ranked = np.argsort(s, kind="stable")
        for d in DROPS:
            kept = ranked[:int(round(len(s) * (1 - d)))]
            out["drop"].setdefault(f"{d:.0%}", {})[name] = float(failed[kept].mean())
    return out


def head_meta(variant, half, roles, best_epoch, camera_names, data_label, store, device) -> dict:
    """half: the half of the scenes the head was fitted on, or None for every scene (--ship)."""
    return {"variant": variant, "trained_on_half": half, "data": data_label, "scenes": roles,
            "best_epoch": best_epoch, "camera_names": camera_names, "token_layers": [23], "patch": store.patch,
            "token_grid": list(store.grid), "device": device, "git": git_state(REPO_ROOT)}


def module_meta(configs, data_label, scenes: int, calibration: str, head: str) -> dict:
    return {"backbone": backbone_label(REPO_ROOT, configs), "data": data_label,
            "benchmarks": [Path(c).stem for c in configs], "alignment": FOCAL_CORRECTED, "scenes": scenes,
            "calibration": calibration, "head": head, "git": git_state(REPO_ROOT)}


def run_budget(name, fit, x: Features, scene, scene_names, folds, night, failed, clips_of, args, reference) -> list:
    """--budget: name's method fitted on k of the other half's scenes (fit: Features -> method),
    scored on each half. reference: the method's cross-fitted 90% bound, which fitting on every
    scene of the other half must reproduce (None: nothing to check against)."""
    records, start = [], time.time()
    for f, k, subset, used, model, rows, first, bound in fitted_on_scenes(fit, x, scene, folds, args.budget,
                                                                          args.draws, args.seed):
        held = folds == f
        day, fh = ~night[held], failed[held]
        cov = np.array([(first <= j).mean() for j in range(len(LEVELS))])
        records.append({
            "half": f, "k": k, "scenes": [str(scene_names[s]) for s in subset], "pixels": int(used.sum()),
            "clips": int(sum(clips_of[s] for s in subset)), "coverage90": float(cov[I90]),
            "coverage90_day": float((first[day] <= I90).mean()) if day.any() else None,
            "coverage90_night": float((first[~day] <= I90).mean()) if (~day).any() else None,
            "ece": interval_ece(cov, LEVELS), "auroc": auroc_of_cells(model.table()[:, I90].astype(np.float32), rows, fh),
            "log_width90": float(bound.mean()), "width90": float(np.exp(bound.astype(np.float64)).mean())})
        if reference is not None and k == len(np.unique(scene[~held])) and not np.array_equal(bound, reference[held]):
            sys.exit(f"{name}: fitted on every scene of the other half, it should match the cross-fitted bounds")
    print(f"Budget, {name}: {len(records)} fits in {time.time() - start:.0f} s", flush=True)
    return records


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, nargs="+", required=True, help="VGGT experiment YAML(s) of one rig")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--heads-from", type=Path, help="apply the camera-free heads of this earlier run instead of training")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--patience", type=int, default=6, help="epochs without a better validation loss before stopping")
    p.add_argument("--scenes", nargs="+", help="only these scenes (default: every scene with cached tokens)")
    p.add_argument("--images-per-step", type=int, default=16)
    p.add_argument("--clips-per-block", type=int, default=8, help="clips read from disk together while training")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--variants", nargs="+", choices=list(VARIANTS), default=list(DEFAULT_VARIANTS), help="heads to train")
    p.add_argument("--train-share", type=float, default=1.0, help="1/k: train on one of k subsets of the training scenes")
    p.add_argument("--train-subset", type=int, default=0, help="which of the k subsets")
    p.add_argument("--no-predictions", action="store_true", help="skip predictions.npz (~9 bytes per pixel)")
    p.add_argument("--ship", action="store_true", help="train one head on every scene for a module to ship (needs --module)")
    p.add_argument("--module", type=Path, help="with --ship or --heads-from: save the module (TrustModule JSON) here")
    p.add_argument("--budget", type=int, nargs="+", metavar="K",
                   help="with --heads-from: also fit the calibrator on only K of the other half's scenes")
    p.add_argument("--draws", type=int, default=25, help="with --budget: at most this many scene subsets per K")
    p.add_argument("--device", default="auto")
    args = p.parse_args()
    if args.budget and not args.heads_from:
        p.error("--budget goes with --heads-from")
    if args.ship and (args.heads_from or not args.module or args.train_share != 1.0):
        p.error("--ship needs --module, and goes without --heads-from and --train-share")
    if args.module and not (args.ship or args.heads_from):
        p.error("--module goes with --ship or --heads-from")
    device = pick_device(args.device)
    out_dir = resolve(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    bench_dirs, _, data_label = benchmark_runs(REPO_ROOT, args.config)
    token_files = {}
    for cfg in args.config:
        exp = yaml.safe_load(resolve(cfg).read_text())
        ds = yaml.safe_load(resolve(exp["dataset"]).read_text())
        for f in tokens_root(resolve(exp["cache_root"]), "vggt", ds["name"]).glob("*/*.npz"):
            token_files[f.stem] = f
    full = load_benchmark_pixels(bench_dirs, FOCAL_CORRECTED)
    u = np.concatenate([np.load(Path(d) / "pixels.npz")["u"] for d in bench_dirs])
    v = np.concatenate([np.load(Path(d) / "pixels.npz")["v"] for d in bench_dirs])
    keep = np.array([f["clip_id"] in token_files and (not args.scenes or f["scene"] in args.scenes)
                     for f in full.frames])
    px, m = keep_frames(full, keep)
    u, v = u[m].astype(np.int64), v[m].astype(np.int64)
    benchmark_pixel = np.flatnonzero(m) if args.ship else None  # each kept pixel's index in the benchmark
    del full, m
    x = Features(px)
    n = len(px)
    scenes = sorted({f["scene"] for f in px.frames})
    print(f"{len(scenes)} scenes with tokens, {len(px.frames)} images, {n:,} LiDAR pixels", flush=True)
    edge = edge_pixels(px.frame_id, u, v, px.gt, np.ones(n, dtype=bool), EDGE_HALF)

    store = TokenStore(px.frames, token_files)
    data = Data(px, x, u.astype(np.float64), v.astype(np.float64), store)
    del u, v
    print(f"Tokens: {len(store.files)} clips, patch grid {store.grid}, read from disk while training", flush=True)
    frame_fold = frame_folds(px)
    folds = frame_fold[px.frame_id]
    rows = np.arange(n)
    methods, training = {}, {}  # methods: name -> (first covering level, 90% bound, ranking score)
    for name in () if args.ship else ("constant", "backbone", "calibrator"):
        first, bound = cross_fitted(name, x, folds)
        methods[name] = (first, bound, -x.conf if name == "backbone" else bound)
    arrays = {}  # extra arrays for predictions.npz
    scene_names, scene_of_frame = np.unique([f["scene"] for f in px.frames], return_inverse=True)
    scene_code = scene_of_frame[px.frame_id]
    failed = x.err >= np.log(DELTA_THRESHOLD)
    budget = {}
    if args.budget:
        night = px.frame_column("night") == "True"
        clips = {}
        for c, f in zip(scene_of_frame, px.frames):
            clips.setdefault(c, set()).add(f["clip_id"])
        clips_of = np.array([len(clips.get(c, ())) for c in range(len(scene_names))])
        budget_args = (scene_code, scene_names, folds, night, failed, clips_of, args)
        budget["calibrator (VGGT confidence) refitted on k scenes"] = run_budget(
            "calibrator", Calibrator, x, *budget_args, reference=methods["calibrator"][1])

    if args.heads_from:
        src = resolve(args.heads_from)
        applied = []
        for path in sorted((src / "heads").glob("*.pt")):
            model, hmeta = load_head(path, device)
            if model.n_cameras:
                print(f"{path.name}: has a camera input, so it applies to its own rig only; skipped", flush=True)
                continue
            half = hmeta["trained_on_half"]
            label = f"{hmeta['variant']}, {hmeta['data'].split()[0]} " + ("all" if half is None else f"half {half}")
            print(f"Applying {path.name}: head ({label})", flush=True)
            idx, q, score = predict(model, data, store, np.arange(len(px.frames)), device)
            assert np.array_equal(idx, rows)
            first, bound = first_covering(q, rows, x.err)
            methods[f"head ({label}), raw"] = (first, bound, bound)
            xs = with_score(x, np.ones(n, dtype=bool), score)
            own = PixelCalibrator.from_json(path.with_name(path.stem + "_calibrator.json"))
            first, bound = first_covering(own.table(), own.index(xs.conf, xs.depth, xs.camera, xs.camera_names), xs.err)
            methods[f"head ({label}) + its own calibrator"] = (first, bound, bound)
            first, bound = cross_fitted("calibrator", xs, folds)
            methods[f"head ({label}) + calibrator refitted here"] = (first, bound, bound)
            if args.budget and hmeta["variant"] == SHIPPED:
                budget[f"head ({label}) + calibrator refitted on k scenes"] = run_budget(
                    label, Calibrator, xs, *budget_args, reference=bound)
                own_rig = Calibrator.of(own)
                budget[f"head ({label}) + its own calibrator rescaled on k scenes"] = run_budget(
                    f"{label}, rescaled", lambda xc: Rescaled(own_rig, xc), xs, *budget_args, reference=None)
            applied.append((model, hmeta, label, score if args.module else None))
            del q, score, xs
        meta_extra = {"heads_from": str(src)}
        if args.module:
            if len(applied) != 1:
                sys.exit(f"--module needs one camera-free head in {src / 'heads'}, not {len(applied)}")
            model, hmeta, label, q90 = applied[0]
            xs = with_score(x, np.ones(n, dtype=bool), q90)
            module = TrustModule.fit(backbone_key(REPO_ROOT, args.config), xs.conf, xs.depth, xs.err, xs.camera,
                                     xs.camera_names, view_scores(bench_dirs, px.frames)[1],
                                     module_meta(args.config, data_label, len(scenes), "every scene here",
                                                 f"{label} ({src})"), model, hmeta,
                                     view_similarity(SIMILARITY_DIR, bench_dirs, px.frames),
                                     [f["channel"] for f in px.frames], typical_scale(px))
            module.save(resolve(args.module))
            meta_extra["module"] = str(args.module)
            print(f"Wrote {args.module}: the head {label} and a calibrator fitted on all {n:,} pixels here", flush=True)
            del xs, q90
    elif args.ship:
        roles, role_scenes = deal_roles(px, np.zeros(len(px.frames), dtype=np.int64), 0, roles=SHIP_ROLES)
        counts = {r: len(role_scenes[r]) for r in ("train", "validation", "calibration")}
        print(f"{SHIPPED}: train on {counts['train']} scenes ({len(roles['train'])} images), stop on "
              f"{counts['validation']}, calibrate on {counts['calibration']}", flush=True)
        model, history, best_epoch = train(data, store, 0, roles["train"], roles["validation"], True, args, device)
        hmeta = head_meta(SHIPPED, None, role_scenes, best_epoch, [], data_label, store, device)
        ci, _, cs = predict(model, data, store, roles["calibration"], device)
        xc = with_score(x, mask_of(ci, n), cs)
        module = TrustModule.fit(backbone_key(REPO_ROOT, args.config), xc.conf, xc.depth, xc.err, xc.camera,
                                 xc.camera_names, view_scores(bench_dirs, px.frames)[1],
                                 module_meta(args.config, data_label, counts["calibration"],
                                             f"the {counts['calibration']} calibration scenes",
                                             f"{SHIPPED}, trained on {counts['train']} scenes"), model, hmeta,
                                 view_similarity(SIMILARITY_DIR, bench_dirs, px.frames), [f["channel"] for f in px.frames],
                                 typical_scale(px))
        module.save(resolve(args.module))
        save_head(out_dir / "heads" / "tokens_trained_on_all.pt", model, hmeta)
        module.calibrator.to_json(out_dir / "heads" / "tokens_trained_on_all_calibrator.json")
        print(f"Wrote {args.module}", flush=True)
        training[f"{SHIPPED}, all scenes"] = {"best_epoch": best_epoch, "history": history, "scenes": role_scenes}
        del cs, xc

        # Score the validation scenes: the module's calibrator never saw them; the baselines are fitted on the rest.
        vi, vq, vs = predict(model, data, store, roles["validation"], device)
        held = mask_of(vi, n)
        xv, rest = x.subset(held), x.subset(~held)
        for name in ("constant", "backbone", "calibrator"):
            fitted = fit_method(name, rest)
            first, bound = first_covering(fitted.table(), fitted.index(xv), xv.err)
            methods[name] = (first, bound, -xv.conf if name == "backbone" else bound)
        first, bound = first_covering(vq, np.arange(len(vi)), xv.err)
        methods[f"head ({SHIPPED})"] = (first, bound, bound)
        xs = with_score(x, held, vs)
        cal = module.calibrator
        first, bound = first_covering(cal.table(), cal.index(xs.conf, xs.depth, xs.camera, xs.camera_names), xs.err)
        methods[f"head ({SHIPPED}) + calibrator"] = (first, bound, bound)
        px, m = keep_frames(px, mask_of(roles["validation"], len(px.frames)))
        assert np.array_equal(m, held)
        x, edge, n = xv, edge[m], int(m.sum())
        frame_fold = frame_folds(px)
        folds = frame_fold[px.frame_id]
        arrays = {"pixel": benchmark_pixel[held]}  # scripts/check_module.py finds the scored pixels by these
        meta_extra = {"ship": {**counts, "total": len(scenes), "module": str(args.module)}}
        del model, vq, vs, xs, rest, m
    else:
        for name in args.variants:
            use_tokens, use_camera = VARIANTS[name]
            raw, cal = [np.empty(n, dtype=np.int8), np.empty(n, dtype=np.float32), np.empty(n, dtype=np.float32)], \
                [np.empty(n, dtype=np.int8), np.empty(n, dtype=np.float32)]
            for f in (0, 1):
                roles, role_scenes = deal_roles(px, frame_fold, 1 - f, args.train_share, args.train_subset)
                test = np.flatnonzero(frame_fold == f)
                print(f"{name}: fit on half {1 - f} ({len(roles['train'])} images train, {len(roles['validation'])} "
                      f"stop, {len(roles['calibration'])} calibrate), score half {f} ({len(test)} images)", flush=True)
                n_cameras = len(x.camera_names) if use_camera else 0
                model, history, best_epoch = train(data, store, n_cameras, roles["train"], roles["validation"],
                                                   use_tokens, args, device, OUTPUT.get(name, "quantiles"))
                ci, _, cs = predict(model, data, store, roles["calibration"], device)
                calibrator = Calibrator(with_score(x, mask_of(ci, n), cs))
                ti, tq, ts = predict(model, data, store, test, device)
                tm = mask_of(ti, n)
                raw[0][tm], raw[1][tm] = first_covering(tq, np.arange(len(ti)), x.err[tm])
                raw[2][tm] = ts  # the head's own ranking score (the evidential head's is not its 90% bound)
                xt = with_score(x, tm, ts)
                cal[0][tm], cal[1][tm] = first_covering(calibrator.table(), calibrator.index(xt), xt.err)
                stem = f"{re.sub(r'[^a-z0-9]+', '_', name.lower()).strip('_')}_trained_on_half{1 - f}"
                save_head(out_dir / "heads" / f"{stem}.pt", model,
                          head_meta(name, 1 - f, role_scenes, best_epoch, x.camera_names if use_camera else [],
                                    data_label, store, device))
                calibrator.model.to_json(out_dir / "heads" / f"{stem}_calibrator.json")
                training[f"{name}, scored half {f}"] = {"best_epoch": best_epoch, "history": history,
                                                        "scenes": role_scenes}
                del model, cs, tq, ts, xt
                gc.collect()
            methods[f"head ({name})"] = tuple(raw)
            methods[f"head ({name}) + calibrator"] = (cal[0], cal[1], cal[1])
        meta_extra = {}

    del data
    gc.collect()
    print("Scoring", flush=True)
    groups = [("all", np.ones(n, dtype=bool))] + [(g, mask) for _, gs in slice_panels(px) for g, mask in gs] \
        + [("away from LiDAR edges", ~edge), ("near a LiDAR edge", edge)]
    results = {g: {name: slice_metrics(*m, failed, mask) for name, m in methods.items()} for g, mask in groups}
    ranked = {"VGGT confidence": -x.conf} | {k: m[2] for k, m in methods.items()
                                             if k == "calibrator" or "+ calibrator" in k}
    check = checks(ranked, "calibrator", x.err, failed, folds, scene_code)

    meta = {"data": data_label, "scenes": len({f["scene"] for f in px.frames}), "images": len(px.frames), "pixels": n,
            "alignment": FOCAL_CORRECTED, "token_grid": list(store.grid), "edge_share": float(edge.mean()),
            "args": {k: str(v) for k, v in vars(args).items()}, "device": device, "git": git_state(REPO_ROOT),
            **meta_extra}
    (out_dir / "results.json").write_text(json.dumps({"meta": meta, "slices": results, "checks": check,
                                                      "training": training, "budget": budget}, indent=1))
    kept = [SHIPPED] + [v for v in VARIANTS if v not in DEFAULT_VARIANTS]  # the shipped head and the baselines
    saved = ["calibrator"] + [k for k in methods if any(k == f"head ({v}) + calibrator"
                                                        or (k.startswith(f"head ({v},") and k.endswith("refitted here"))
                                                        for v in kept)]
    if not args.no_predictions:
        np.savez(out_dir / "predictions.npz", fold=folds, **arrays, **{k.replace(" ", "_"): methods[k][1] for k in saved})
    md = render(results, check, meta, training, budget)
    (out_dir / "report.md").write_text(md)
    print("\n" + md)
    print(f"Wrote {out_dir / 'report.md'}")


def budget_table(budget: dict, results: dict) -> list:
    """--budget's report: per method and k, mean (and worst or range) over every fit and half."""
    lines = ["", "## LiDAR budget: the calibrator fitted on k of the other half's scenes", "",
             "Each fit scores the held-out half. Coverage: mean [lowest–highest] over the fits; night: mean [lowest].",
             "", "| method | k | fits | moments (LiDAR sweeps) | coverage90 | day | night | ECE | AUROC | width90 |",
             "|---|---:|---:|---:|---|---:|---|---:|---:|---:|"]
    for name, records in budget.items():
        for k in sorted({r["k"] for r in records}):
            rs = [r for r in records if r["k"] == k]
            cov = np.array([r["coverage90"] for r in rs])
            day = [r["coverage90_day"] for r in rs if r["coverage90_day"] is not None]
            night = [r["coverage90_night"] for r in rs if r["coverage90_night"] is not None]
            lines.append(f"| {name} | {k} | {len(rs)} | {np.mean([r['clips'] for r in rs]):.0f} | {cov.mean():.1%} "
                         f"[{cov.min():.1%}–{cov.max():.1%}] | {np.mean(day):.1%} | "
                         + (f"{np.mean(night):.1%} [{np.min(night):.1%}]" if night else "-")
                         + f" | {np.mean([r['ece'] for r in rs]):.3f} | {np.mean([r['auroc'] for r in rs]):.3f} | "
                         f"×{np.mean([r['width90'] for r in rs]):.2f} |")
    own = [k for k in results["all"] if k.startswith(f"head ({SHIPPED},") and k.endswith("its own calibrator")]
    for k in own:
        r = results["all"][k]
        lines.append(f"| {k}, nothing fitted here | 0 | 1 | 0 | {r['coverage90']:.1%} | | | {r['ece']:.3f} | "
                     f"{r['auroc']:.3f} | ×{r['width90']:.2f} |")
    return lines


def table(results: dict, names) -> list:
    lines = ["| method | AUROC | coverage90 | ECE | width90 | log width90 |", "|---|---:|---:|---:|---:|---:|"]
    for name in names:
        r = results["all"][name]
        lines.append(f"| {name} | {r['auroc']:.4f} | {r['coverage90']:.2%} | {r['ece']:.3f} | ×{r['width90']:.3f} | "
                     f"{r['log_width90']:.4f} |")
    return lines


def render(results, check, meta, training, budget=None) -> str:
    a = results["all"]
    cal = "calibrator"
    transfer = "heads_from" in meta
    ship = meta.get("ship")
    if ship:
        intro = (f"The head a module ships ({ship['module']}): trained on {ship['train']} of the {ship['total']} scenes, "
                 f"stopped on {ship['validation']}, its calibrator fitted on {ship['calibration']}. Scored here on the "
                 f"{ship['validation']} stopping scenes ({meta['images']} images, {meta['pixels']:,} LiDAR pixels), which "
                 "no calibrator saw; the head chose its epoch on them, so its ranking here is slightly optimistic (the "
                 "halves' evaluation is the unbiased one). The baselines, the calibrator alone included, are fitted on "
                 "every other scene. Halves in the checks: these scenes split in two.")
    elif transfer:
        intro = (f"Heads trained on another rig ({meta['heads_from']}) applied to {meta['scenes']} scenes, "
                 f"{meta['images']} images, {meta['pixels']:,} LiDAR pixels; focal-corrected depth with one LiDAR "
                 "scale per clip. Raw: the head's own quantiles. Its own calibrator: the one fitted with it on its "
                 "rig (cameras it never saw get its all-camera cells): nothing refitted. Refitted here: a "
                 "calibrator on the head's score fitted on one half of these scenes, scoring the other, both ways.")
    else:
        intro = (f"{meta['scenes']} scenes, {meta['images']} images, {meta['pixels']:,} LiDAR pixels, focal-corrected "
                 "depth with one LiDAR scale per clip. Each half of the scenes is scored by a module fitted on the "
                 "other half alone: the head trains on 3/5 of its scenes, stops on 1/5, and a calibrator fitted on "
                 "the last 1/5 turns the head's 90% quantile, depth band and camera into intervals. The calibrator "
                 "row is the module so far (confidence × depth band × camera), fitted on the whole other half.")
        share = float(meta["args"]["train_share"])
        if share < 1:
            intro += (f" Learning curve: each head trains on 1/{round(1 / share)} of those training scenes "
                      f"(subset {meta['args']['train_subset']}); stopping, calibration and scoring scenes are unchanged.")
    lines = [f"# Error head on VGGT tokens: {meta['data']}", "", intro,
             "Width: mean interval factor at 90% (×1.5 = depth within ×/÷1.5); log width: mean 90% bound in log space.",
             ""] + table(results, list(a))
    lines += ["", "## Against the bar", ""]
    if transfer:
        for name in a:
            if name.endswith("calibrator refitted here"):
                lines.append(f"- {name}: AUROC {a[name]['auroc']:.4f} vs this rig's calibrator {a[cal]['auroc']:.4f} "
                             f"({a[name]['auroc'] - a[cal]['auroc']:+.4f}); log width "
                             f"{a[name]['log_width90'] / a[cal]['log_width90'] - 1:+.1%} at coverage "
                             f"{a[name]['coverage90']:.2%}.")
            elif name.endswith(", raw") or name.endswith("its own calibrator"):
                lines.append(f"- {name}, nothing refitted: coverage {a[name]['coverage90']:.2%}, ECE "
                             f"{a[name]['ece']:.3f}.")
    else:
        ours, ctrl, cam = f"head ({SHIPPED}) + calibrator", f"head ({CONTROL}) + calibrator", "head (tokens + camera) + calibrator"
        if ours in a:
            d_auroc = a[ours]["auroc"] - a[cal]["auroc"]
            d_width = a[ours]["log_width90"] / a[cal]["log_width90"] - 1
            lines += [f"- AUROC: head {a[ours]['auroc']:.4f} vs calibrator {a[cal]['auroc']:.4f} ({d_auroc:+.4f}; bar +0.05)."
                      + (f" Without tokens: {a[ctrl]['auroc']:.4f} ({a[ctrl]['auroc'] - a[cal]['auroc']:+.4f})." if ctrl in a else "")
                      + (f" With the camera as an input too: {a[cam]['auroc']:.4f}." if cam in a else ""),
                      f"- 90% log width: {d_width:+.1%} vs the calibrator (bar −10%), at coverage {a[ours]['coverage90']:.2%} "
                      f"vs {a[cal]['coverage90']:.2%}."
                      + (f" Without tokens: {a[ctrl]['log_width90'] / a[cal]['log_width90'] - 1:+.1%}." if ctrl in a else ""),
                      f"- Verdict: {'PASS' if d_auroc >= 0.05 or d_width <= -0.10 else 'below the bar'}."]
    lines += ["", f"## Checks ({check['scenes']} scenes with failed and good pixels; {check['failed']:.1%} of pixels failed)", "",
              "| method | AUROC half 0 | half 1 | median scene AUROC | scenes better than the calibrator | "
              + " | ".join(f"failed after dropping {d}" for d in check["drop"]) + " |",
              "|---|---:|---:|---:|---:|" + "---:|" * len(check["drop"])]
    for name, r in check["methods"].items():
        lines.append(f"| {name} | {r['halves'][0]:.3f} | {r['halves'][1]:.3f} | {r['scene_median_auroc']:.3f} | "
                     f"{r['scenes_better_than_reference']} | "
                     + " | ".join(f"{check['drop'][d][name]:.1%}" for d in check["drop"]) + " |")
    lines.append("| oracle (LiDAR) | | | | | " + " | ".join(f"{check['drop'][d]['oracle (LiDAR)']:.1%}"
                                                       for d in check["drop"]) + " |")
    shown = [cal] + [k for k in a if k.startswith("head (") and "calibrator" in k and "its own" not in k]
    lines += ["", "## By slice (coverage90 / width90 / AUROC)", "",
              f"Near a LiDAR edge: a return at least 20% nearer within {EDGE_HALF} px ({meta['edge_share']:.1%} of "
              "pixels), where LiDAR sees past a near object's edge and the 'truth' may be the surface behind.", "",
              "| slice | pixels | " + " | ".join(shown) + " |", "|---|---:|" + "---|" * len(shown)]
    for g, r in results.items():
        cells = [f"{r[k]['coverage90']:.1%} / ×{r[k]['width90']:.2f} / {r[k]['auroc']:.3f}" for k in shown]
        lines.append(f"| {g} | {r[cal]['pixels']:,} | " + " | ".join(cells) + " |")
    if budget:
        lines += budget_table(budget, results)
    if training:
        lines += ["", "## Training", "", "| head | best epoch | validation loss |", "|---|---:|---:|"]
        for k, t in training.items():
            lines.append(f"| {k} | {t['best_epoch']} | {t['history'][t['best_epoch']]['val']:.5f} |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
