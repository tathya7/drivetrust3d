"""ReVar3R baseline (drivetrust3d/baselines/revar3r.py): rerun VGGT on perturbed inputs and keep
each LiDAR pixel's spread of aligned log depth.

    python scripts/revar3r.py --config configs/experiments/vggt_nuscenes_trainval01.yaml --scenes scene-0001 scene-0005
    python scripts/revar3r.py --config configs/experiments/vggt_waymo_val.yaml --every 5

For every cached clip of the given scenes (default: all; --every k: every k-th scene of the
benchmark sorted by night and name, the subset the comparison uses), the cached output is the unperturbed
run 0; VGGT then runs 4 more times with the views in a random order (each with a different view
first: VGGT's output depends on the order only through its first view) and 4 more with photometric
jitter (the paper's two families, N = 5 runs each). Each run's depth is aligned to run 0 by one
scale per image. Per pixel: the two families' spreads (root mean square, log depth) and ReVar3R-EQ
(the mean within-clip rank of both spreads and of VGGT's reversed confidence), kept at the
benchmark's LiDAR pixels only, under outputs/baselines/revar3r/<benchmark>/<scene>/<clip_id>.npz with
each pixel's index into the benchmark's pixels.npz. Clips already done are skipped, so a run
resumes. About 8 VGGT passes per clip.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from drivetrust3d.backbones import load_backbone  # noqa: E402
from drivetrust3d.baselines.revar3r import (  # noqa: E402
    RUNS_PER_FAMILY,
    align_log_depth,
    content_mask,
    fuse_ranks,
    jitter_transform,
    spread,
)
from drivetrust3d.cache.clip_cache import git_state, load_clip  # noqa: E402
from drivetrust3d.data.sources import open_source  # noqa: E402
from drivetrust3d.eval.benchmark_pixels import benchmark_runs  # noqa: E402

OUT_ROOT = REPO_ROOT / "outputs" / "baselines" / "revar3r"


def resolve(path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else REPO_ROOT / path


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, required=True, help="a VGGT experiment YAML whose clips are cached and benchmarked")
    p.add_argument("--scenes", nargs="+", help="default: every scene in the clip cache")
    p.add_argument("--every", type=int, help="every k-th scene of the benchmark, sorted by night and name")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto")
    args = p.parse_args()

    exp = yaml.safe_load(resolve(args.config).read_text())
    if exp["backbone"]["name"] != "vggt":
        sys.exit("only VGGT is supported")
    ds = yaml.safe_load(resolve(exp["dataset"]).read_text())
    clips_dir = resolve(exp["cache_root"]) / "vggt" / ds["name"]
    (bench_dir,), _, _ = benchmark_runs(REPO_ROOT, [args.config])
    bench_dir = Path(bench_dir)
    out_dir = OUT_ROOT / bench_dir.name
    if args.every:
        with open(bench_dir / "frames.csv") as f:
            night = {r["scene"]: r["night"] == "True" for r in csv.DictReader(f)}
        scenes = sorted(night, key=lambda s: (night[s], s))[::args.every]
    else:
        scenes = args.scenes or sorted(d.name for d in clips_dir.iterdir() if d.is_dir())
    jobs = [c for s in scenes for c in sorted((clips_dir / s).glob("*.npz"))
            if not (out_dir / s / c.name).exists()]
    print(f"{len(jobs)} clips to do in {len(scenes)} scenes -> {out_dir}", flush=True)
    if not jobs:
        return

    pixels = np.load(bench_dir / "pixels.npz")
    frame_id, u, v = pixels["frame_id"], pixels["u"].astype(np.int64), pixels["v"].astype(np.int64)
    starts = np.searchsorted(frame_id, np.arange(frame_id.max() + 2))
    with open(bench_dir / "frames.csv") as f:
        rows = list(csv.DictReader(f))
    clip_frames = {}
    for i, r in enumerate(rows):
        clip_frames.setdefault(r["clip_id"], []).append(i)

    source = open_source(ds, resolve(ds["dataroot"]))
    backbone = load_backbone(exp["backbone"], args.device)
    git = git_state(REPO_ROOT)
    print(f"Loaded {backbone.describe()}", flush=True)
    for n, path in enumerate(jobs, 1):
        t = time.time()
        cached, meta = load_clip(path)
        g = clip_frames[meta["clip_id"]]
        if g != list(range(g[0], g[0] + len(cached))) or [rows[i]["channel"] for i in g] != list(meta["channels"]):
            sys.exit(f"{meta['clip_id']}: the cache and frames.csv disagree")
        clip = source.clip(meta["scene"], meta["start"], meta["experiment"]["clips"])
        if clip.clip_id != meta["clip_id"] or list(clip.channels) != list(meta["channels"]):
            sys.exit(f"{path}: the dataset no longer gives the cached clip's frames")
        S = len(cached)
        inside = content_mask(cached.content_boxes(), cached.depth.shape)
        reference = np.log(cached.depth.astype(np.float64))
        rng = np.random.default_rng([args.seed, zlib.crc32(meta["clip_id"].encode())])
        runs = {"order": [reference], "photometric": [reference]}
        scales = {"order": [], "photometric": []}
        orders = []
        # VGGT treats only its first view specially (the world frame); orders that share a first view
        # give the same depth, so each run puts a different view first, never run 0's.
        for first in rng.choice(np.arange(1, S), RUNS_PER_FAMILY - 1, replace=False):
            perm = np.r_[first, rng.permutation(np.delete(np.arange(S), first))]
            orders.append(perm.tolist())
            out = backbone.predict([clip.images[i] for i in perm])
            aligned, shift = align_log_depth(np.log(out.depth[np.argsort(perm)].astype(np.float64)), reference, inside)
            runs["order"].append(aligned)
            scales["order"].append(shift)
        for _ in range(RUNS_PER_FAMILY - 1):
            out = backbone.predict(clip.images, transform=jitter_transform(rng))
            aligned, shift = align_log_depth(np.log(out.depth.astype(np.float64)), reference, inside)
            runs["photometric"].append(aligned)
            scales["photometric"].append(shift)
        order_u, photo_u = spread(np.stack(runs["order"])), spread(np.stack(runs["photometric"]))
        eq = fuse_ranks([order_u, photo_u, -cached.depth_conf.astype(np.float64)], inside)

        a, b = starts[g[0]], starts[g[-1] + 1]
        image = frame_id[a:b] - g[0]
        at = (image, v[a:b], u[a:b])
        record = {"clip_id": meta["clip_id"], "scene": meta["scene"], "benchmark": bench_dir.name,
                  "runs_per_family": RUNS_PER_FAMILY, "orders": orders, "seed": args.seed,
                  "backbone": backbone.describe(), "git": git}
        dest = out_dir / meta["scene"] / path.name
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_name(dest.name + ".tmp")
        with open(tmp, "wb") as f:
            np.savez(f, pixel=np.arange(a, b, dtype=np.int64), order=order_u[at].astype(np.float32),
                     photometric=photo_u[at].astype(np.float32), eq=eq[at].astype(np.float32),
                     scales=np.array([scales["order"], scales["photometric"]], dtype=np.float32),
                     meta=json.dumps(record))
        tmp.rename(dest)
        print(f"[{n}/{len(jobs)}] {meta['clip_id']}: {time.time() - t:.1f} s, {b - a} LiDAR pixels, median spread "
              f"order {np.median(order_u[inside]):.3g} photometric {np.median(photo_u[inside]):.3g}", flush=True)
    print("Done.")


if __name__ == "__main__":
    main()
