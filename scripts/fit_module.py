"""Fit the uncertainty module for one backbone and rig, and save it as one JSON file.

    python scripts/fit_module.py --config configs/experiments/vggt_nuscenes_trainval01.yaml configs/experiments/vggt_nuscenes_trainval10.yaml --out outputs/models/vggt_nuscenes.json
    python scripts/fit_module.py --config configs/experiments/vggt_waymo_val.yaml --out outputs/models/vggt_waymo.json

Needs run_benchmark.py's output and score_poses.py's poses.csv in each benchmark folder. Fits on
every scored LiDAR pixel, with the focal-corrected depth and one LiDAR scale per clip
(clip_scale_focal), and on every image's view confidence; it keeps the median of those clip scales,
to assume for a clip without LiDAR. For VGGT, once scripts/robustvggt.py has written each image's
feature similarity (from cache_tokens.py's tokens), the module also gets the similarity check;
without them it is fitted without, and says so.

    python scripts/fit_module.py --config configs/experiments/vggt_waymo_val.yaml --update outputs/models/vggt_waymo_head.json

adds what a module saved earlier may lack, from every clip of these benchmarks: the similarity
check and the typical scale (its calibrator, view confidence and head stay as they are). Pool only benchmarks of one rig: the
calibrator does not carry over between rigs. scripts/check_module.py checks the fitted module
against the evaluation (on held-out scenes) before any result is quoted from it.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from drivetrust3d.cache.clip_cache import git_state  # noqa: E402
from drivetrust3d.eval.benchmark_pixels import (  # noqa: E402
    FOCAL_CORRECTED,
    backbone_key,
    backbone_label,
    benchmark_runs,
    load_benchmark_pixels,
    typical_scale,
    view_scores,
    view_similarity,
)
from drivetrust3d.uncertainty.intervals import Features  # noqa: E402
from drivetrust3d.uncertainty.module import TrustModule, similarity_quantiles  # noqa: E402

SIMILARITY_DIR = REPO_ROOT / "outputs" / "baselines" / "robustvggt"


def similarity(configs, bench_dirs, frames):
    """Each image's feature similarity (NaN for each clip's first image), or None for a backbone
    without tokens or before robustvggt.py has run."""
    if backbone_key(REPO_ROOT, configs) != "vggt":
        return None
    try:
        return view_similarity(SIMILARITY_DIR, bench_dirs, frames)
    except FileNotFoundError as e:
        print(f"No similarity check: {e}", flush=True)
        return None


def fit(configs) -> TrustModule:
    bench_dirs, _, data_label = benchmark_runs(REPO_ROOT, configs)
    px = load_benchmark_pixels(bench_dirs, FOCAL_CORRECTED)
    x = Features(px)
    _, view_conf = view_scores(bench_dirs, px.frames)
    sim = similarity(configs, bench_dirs, px.frames)
    meta = {"backbone": backbone_label(REPO_ROOT, configs), "data": data_label,
            "benchmarks": [Path(c).stem for c in configs], "alignment": FOCAL_CORRECTED,
            "scenes": len({f["scene"] for f in px.frames}), "git": git_state(REPO_ROOT)}
    return TrustModule.fit(backbone_key(REPO_ROOT, configs), x.conf, x.depth, x.err, x.camera, x.camera_names,
                           view_conf, meta, view_similarity=sim, view_channels=[f["channel"] for f in px.frames],
                           typical_scale=typical_scale(px))


def update(configs, path: Path) -> TrustModule:
    bench_dirs, _, data_label = benchmark_runs(REPO_ROOT, configs)
    module = TrustModule.load(path)
    if backbone_key(REPO_ROOT, configs) != module.backbone:
        sys.exit(f"{path} is a {module.backbone} module, these benchmarks are {backbone_key(REPO_ROOT, configs)}")
    px = load_benchmark_pixels(bench_dirs, FOCAL_CORRECTED)
    module.typical_scale = typical_scale(px)
    sim = similarity(configs, bench_dirs, px.frames)
    if sim is not None:
        module.similarity_quantiles = similarity_quantiles(sim, [f["channel"] for f in px.frames])
    module.meta["update"] = {"data": data_label, "clips": len({f["clip_id"] for f in px.frames}),
                             "similarity_images": None if sim is None else int(np.isfinite(sim).sum()),
                             "git": git_state(REPO_ROOT)}
    return module


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, nargs="+", required=True,
                   help="experiment YAML(s) of one backbone and rig; several are pooled")
    p.add_argument("--out", type=Path, help="the module's JSON file")
    p.add_argument("--update", type=Path, metavar="MODULE",
                   help="add the similarity check and typical scale to this saved module, in place, instead of fitting one")
    args = p.parse_args()
    if (args.out is None) == (args.update is None):
        p.error("give --out or --update")

    if args.update:
        module = update(args.config, args.update)
        module.save(args.update)
        u = module.meta["update"]
        print(f"Wrote {args.update}: typical scale {module.typical_scale:.2f} (median of {u['clips']} clips); "
              f"similarity check: {', '.join(module.similarity_quantiles) or 'none'}")
        return
    module = fit(args.config)
    module.save(args.out)
    m, cal = module.meta, module.calibrator
    print(f"{m['backbone']} on {m['data']}: {m['scenes']} scenes, {m['images']} images, "
          f"{cal.meta['pixels']:,} LiDAR pixels")
    print(f"cameras: {', '.join(cal.cameras)}")
    print(f"cells: {cal.fine.shape[0]} confidence bins x {cal.fine.shape[1]} depth bands x {cal.fine.shape[2]} cameras")
    print(f"similarity check: {', '.join(module.similarity_quantiles) or 'none'}")
    print(f"typical scale: {module.typical_scale:.2f}")
    print(f"Wrote {args.out} ({args.out.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
