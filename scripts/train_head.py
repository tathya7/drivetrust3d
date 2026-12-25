"""Train the error head on cached VGGT tokens and score it against the calibrator on the same pixels.

    python scripts/train_head.py --config configs/experiments/vggt_nuscenes_trainval01.yaml configs/experiments/vggt_nuscenes_trainval10.yaml --out outputs/head/vggt_nuscenes_trial

Uses the benchmark's LiDAR pixels of every clip whose tokens scripts/cache_tokens.py has cached
(or of --scenes only; the 40-scene trial passed the 20 day + 20 night scenes of the known-K run),
with the focal-corrected depth and one LiDAR scale per clip (clip_scale_focal), as the calibrator
is scored. Scenes are split into the evaluation's two folds (sorted by night and name, dealt
alternately); a head trained on one fold scores the other, and the other way round. Within the
training fold, every fifth scene is held back to stop training when its loss stops falling.

Two heads are trained: on tokens and per-pixel inputs, and on the per-pixel inputs alone (the
control). Each is scored as it is, and recalibrated: the rank of its 90% quantile among the
pixels it scores used as the calibrator's confidence, cross-fitted on the same folds, so its
intervals keep the calibrator's coverage and only its ranking of pixels changes (ranks, because
each fold is scored by a different head; at deployment the rank is against stored quantiles of
the head's scores, as TrustModule ranks view confidence). Tokens are read from disk a few clips
at a time, so the token cache need not fit in memory (all of nuScenes: ~26 GB). All 170 nuScenes
scenes (30.5M pixels): 33 min on an M-series Mac, peak resident memory 8.4 GB. Writes report.md, results.json and predictions.npz to --out.
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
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
    benchmark_runs,
    load_benchmark_pixels,
    slice_panels,
)
from drivetrust3d.eval.uncertainty import DELTA_THRESHOLD, LEVELS, auroc, interval_ece  # noqa: E402
from drivetrust3d.uncertainty.head import ErrorHead, bilinear_corners, pinball_loss  # noqa: E402
from drivetrust3d.uncertainty.intervals import I90, Features, cross_fitted, first_covering, frame_folds  # noqa: E402

VARIANTS = {"tokens": True, "pixels only": False}


def resolve(path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else REPO_ROOT / path


def keep_frames(px: BenchmarkPixels, keep: np.ndarray):
    """px restricted to the frames where keep is True, frame ids renumbered; and the pixel mask."""
    new_id = np.cumsum(keep) - 1
    m = keep[px.frame_id]
    sub = BenchmarkPixels([f for f, k in zip(px.frames, keep) if k], new_id[px.frame_id[m]].astype(px.frame_id.dtype),
                          px.gt[m], px.aligned[m], px.conf[m], px.motion[m], px.accumulated[m])
    return sub, m


class TokenStore:
    """Each frame's patch tokens, read from the token cache a few clips at a time: all 170 nuScenes
    scenes are about 26 GB, more than fits in memory. A clip's frames are consecutive in frames.csv."""

    def __init__(self, frames: list, token_files: dict):
        rows_by_clip = {}
        for i, f in enumerate(frames):
            rows_by_clip.setdefault(f["clip_id"], []).append(i)
        self.files, self.first, self.count = [], [], []
        self.clip_of = np.empty(len(frames), dtype=np.int64)
        grids = set()
        for c, (clip_id, rows) in enumerate(rows_by_clip.items()):
            with np.load(token_files[clip_id]) as data:  # reads only the meta record
                meta = json.loads(str(data["meta"]))
            if [frames[i]["channel"] for i in rows] != list(meta["channels"]) \
                    or rows != list(range(rows[0], rows[0] + len(rows))):
                sys.exit(f"{clip_id}: tokens and frames.csv disagree")
            W, H = meta["image_size"]
            grids.add((H // meta["patch_size"], W // meta["patch_size"], meta["patch_size"]))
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
    """Per-pixel training inputs as CPU tensors, pixels grouped by frame."""

    def __init__(self, px: BenchmarkPixels, x: Features, u, v, grid, patch: int):
        self.starts = np.searchsorted(px.frame_id, np.arange(len(px.frames) + 1))
        W, H = grid[1] * patch, grid[0] * patch
        corners, weights = bilinear_corners(u, v, grid, patch)
        self.corners, self.weights = torch.from_numpy(corners.astype(np.int32)), torch.from_numpy(weights)
        self.log_conf = torch.from_numpy(np.log(x.conf).astype(np.float32))
        self.log_depth = torch.from_numpy(np.log(x.depth).astype(np.float32))
        self.uv = torch.from_numpy(np.stack([(u + 0.5) / W, (v + 0.5) / H], 1).astype(np.float32))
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
            total += pinball_loss(model(*inputs), err, model.levels).item() * len(err)
            count += len(err)
    return total / count


def predict(model, data, store, frames, use_tokens, device, out: np.ndarray, clips_per_block=5) -> None:
    model.eval()
    with torch.no_grad():
        for fr, tok in blocks(store, store.clips(frames), use_tokens, clips_per_block):
            idx, inputs, _ = data.batch(fr, tok, device)
            out[idx.numpy()] = model(*inputs).cpu().numpy()


def train(data, store, n_cameras, train_frames, val_frames, use_tokens, args, device):
    """Each epoch reads the training clips once, in random blocks of --clips-per-block, and takes
    steps of --images-per-step images drawn at random within a block."""
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    model = ErrorHead(n_cameras, use_tokens=use_tokens).to(device)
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
                loss = pinball_loss(model(*inputs), err, model.levels)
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
    return model, history, best_epoch


def within_fold_rank(score: np.ndarray, folds: np.ndarray) -> np.ndarray:
    """Each pixel's rank in [0, 1) among its fold's scores. The two folds are scored by different
    heads, whose scales differ; ranks put them on one scale (no labels are used), so a calibrator
    fitted on one fold's ranks applies to the other's."""
    out = np.empty(len(score))
    for f in np.unique(folds):
        m = folds == f
        out[m] = np.argsort(np.argsort(score[m], kind="stable"), kind="stable") / m.sum()
    return out


def slice_metrics(first, bound, score, failed, mask) -> dict:
    cov = np.array([(first[mask] <= j).mean() for j in range(len(LEVELS))])
    b = bound[mask].astype(np.float64)
    return {"pixels": int(mask.sum()), "coverage90": float(cov[I90]), "ece": interval_ece(cov, LEVELS),
            "width90": float(np.exp(b).mean()), "log_width90": float(b.mean()),
            "auroc": auroc(score[mask], failed[mask])}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, nargs="+", required=True, help="VGGT experiment YAML(s) of one rig")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--patience", type=int, default=6, help="epochs without a better validation loss before stopping")
    p.add_argument("--scenes", nargs="+", help="only these scenes (default: every scene with cached tokens)")
    p.add_argument("--images-per-step", type=int, default=16)
    p.add_argument("--clips-per-block", type=int, default=8, help="clips read from disk together while training")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto")
    args = p.parse_args()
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
    u, v = u[m].astype(np.float64), v[m].astype(np.float64)
    del full, m
    x = Features(px)
    n = len(px)
    scenes = sorted({f["scene"] for f in px.frames})
    print(f"{len(scenes)} scenes with tokens, {len(px.frames)} images, {n:,} LiDAR pixels", flush=True)

    store = TokenStore(px.frames, token_files)
    data = Data(px, x, u, v, store.grid, store.patch)
    del u, v
    print(f"Tokens: {len(store.files)} clips, patch grid {store.grid}, read from disk while training", flush=True)
    frame_fold = frame_folds(px)
    folds = frame_fold[px.frame_id]
    night = {f["scene"]: f["night"] for f in px.frames}
    predictions, training = {}, {}
    for name, use_tokens in VARIANTS.items():
        q = np.full((n, len(LEVELS)), np.nan, dtype=np.float32)
        for f in (0, 1):
            train_scenes = sorted({px.frames[i]["scene"] for i in np.flatnonzero(frame_fold == 1 - f)},
                                  key=lambda s: (night[s], s))
            val_scenes = set(train_scenes[::5])
            scene_of = np.array([fr["scene"] for fr in px.frames])
            fit = np.flatnonzero((frame_fold == 1 - f) & ~np.isin(scene_of, list(val_scenes)))
            val = np.flatnonzero(np.isin(scene_of, list(val_scenes)))
            test = np.flatnonzero(frame_fold == f)
            print(f"{name}: train on fold {1 - f} ({len(fit)} images, {len(val)} held back), score fold {f} "
                  f"({len(test)} images)", flush=True)
            model, history, best_epoch = train(data, store, len(x.camera_names), fit, val, use_tokens, args, device)
            predict(model, data, store, test, use_tokens, device, q)
            training[f"{name}, scored fold {f}"] = {"best_epoch": best_epoch, "history": history,
                                                    "validation_scenes": sorted(val_scenes)}
        assert not np.isnan(q).any()
        predictions[name] = q

    del data
    gc.collect()
    print("Scoring", flush=True)
    failed = x.err >= np.log(DELTA_THRESHOLD)
    rows = np.arange(n)
    methods = {}
    for name in ("constant", "backbone", "calibrator"):
        first, bound = cross_fitted(name, x, folds)
        methods[name] = (first, bound, -x.conf if name == "backbone" else bound)
    for name, q in predictions.items():
        first, bound = first_covering(q, rows, x.err)
        methods[f"head ({name})"] = (first, bound, bound)
        xr = x.subset(np.ones(n, dtype=bool))
        xr.conf = -within_fold_rank(q[:, I90], folds)
        first, bound = cross_fitted("calibrator", xr, folds)
        methods[f"head ({name}) + calibrator"] = (first, bound, bound)

    groups = [("all", np.ones(n, dtype=bool))] + [(g, mask) for _, gs in slice_panels(px) for g, mask in gs]
    results = {g: {name: slice_metrics(*m, failed, mask) for name, m in methods.items()} for g, mask in groups}

    meta = {"data": data_label, "scenes": len(scenes), "images": len(px.frames), "pixels": n,
            "alignment": FOCAL_CORRECTED, "token_grid": list(store.grid), "args": {k: str(v) for k, v in vars(args).items()},
            "device": device, "git": git_state(REPO_ROOT)}
    (out_dir / "results.json").write_text(json.dumps({"meta": meta, "slices": results, "training": training}, indent=1))
    np.savez(out_dir / "predictions.npz", fold=folds, **{k.replace(" ", "_"): q.astype(np.float16)
                                                         for k, q in predictions.items()})
    md = render(results, meta, training)
    (out_dir / "report.md").write_text(md)
    print("\n" + md)
    print(f"Wrote {out_dir / 'report.md'}")


def render(results, meta, training) -> str:
    cal, ours, ctrl = "calibrator", "head (tokens) + calibrator", "head (pixels only) + calibrator"
    a = results["all"]
    lines = [f"# Error head on VGGT tokens: {meta['data']}", "",
             f"{meta['scenes']} scenes, {meta['images']} images, {meta['pixels']:,} LiDAR pixels, focal-corrected "
             "depth with one LiDAR scale per clip. Every number is out of fold: heads and calibrators are fitted on "
             "half the scenes and scored on the other half, both ways. Width: mean interval factor at 90% "
             "(×1.5 = depth within ×/÷1.5); log width: mean 90% bound in log space.", "",
             "| method | AUROC | coverage90 | ECE | width90 | log width90 |", "|---|---:|---:|---:|---:|---:|"]
    for name, r in a.items():
        lines.append(f"| {name} | {r['auroc']:.4f} | {r['coverage90']:.2%} | {r['ece']:.3f} | ×{r['width90']:.3f} | "
                     f"{r['log_width90']:.4f} |")
    d_auroc = a[ours]["auroc"] - a[cal]["auroc"]
    d_width = a[ours]["log_width90"] / a[cal]["log_width90"] - 1
    d_ctrl = a[ctrl]["auroc"] - a[cal]["auroc"]
    lines += ["", "## Against the bar", "",
              f"- AUROC: head {a[ours]['auroc']:.4f} vs calibrator {a[cal]['auroc']:.4f} ({d_auroc:+.4f}; bar +0.05). "
              f"Without tokens: {a[ctrl]['auroc']:.4f} ({d_ctrl:+.4f}).",
              f"- 90% log width: {d_width:+.1%} vs the calibrator (bar −10%), at coverage {a[ours]['coverage90']:.2%} "
              f"vs {a[cal]['coverage90']:.2%}. Without tokens: "
              f"{a[ctrl]['log_width90'] / a[cal]['log_width90'] - 1:+.1%}.",
              f"- Verdict: {'PASS' if d_auroc >= 0.05 or d_width <= -0.10 else 'below the bar'}.", "",
              "## By slice (coverage90 / width90 / AUROC)", "",
              f"| slice | pixels | {cal} | {ours} | {ctrl} |", "|---|---:|---|---|---|"]
    for g, r in results.items():
        cells = [f"{r[k]['coverage90']:.1%} / ×{r[k]['width90']:.2f} / {r[k]['auroc']:.3f}" for k in (cal, ours, ctrl)]
        lines.append(f"| {g} | {r[cal]['pixels']:,} | " + " | ".join(cells) + " |")
    lines += ["", "## Training", "", "| head | best epoch | validation loss |", "|---|---:|---:|"]
    for k, t in training.items():
        lines.append(f"| {k} | {t['best_epoch']} | {t['history'][t['best_epoch']]['val']:.5f} |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
