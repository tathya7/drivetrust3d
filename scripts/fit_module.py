"""Fit the uncertainty module for one backbone and rig, and save it as one JSON file.

    python scripts/fit_module.py --config configs/experiments/vggt_nuscenes_trainval01.yaml configs/experiments/vggt_nuscenes_trainval10.yaml --out outputs/models/vggt_nuscenes.json
    python scripts/fit_module.py --config configs/experiments/vggt_waymo_val.yaml --out outputs/models/vggt_waymo.json

Needs run_benchmark.py's output and score_poses.py's poses.csv in each benchmark folder. Fits on
every scored LiDAR pixel, with the focal-corrected depth and one LiDAR scale per clip
(clip_scale_focal), and on every image's view confidence. Pool only benchmarks of one rig: the
calibrator does not carry over between rigs. scripts/check_module.py checks the fitted module
against the evaluation (on held-out scenes) before any result is quoted from it.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from drivetrust3d.cache.clip_cache import git_state  # noqa: E402
from drivetrust3d.eval.benchmark_pixels import (  # noqa: E402
    FOCAL_CORRECTED,
    backbone_key,
    backbone_label,
    benchmark_runs,
    load_benchmark_pixels,
    view_scores,
)
from drivetrust3d.uncertainty.intervals import Features  # noqa: E402
from drivetrust3d.uncertainty.module import TrustModule  # noqa: E402


def fit(configs) -> TrustModule:
    bench_dirs, _, data_label = benchmark_runs(REPO_ROOT, configs)
    px = load_benchmark_pixels(bench_dirs, FOCAL_CORRECTED)
    x = Features(px)
    _, view_conf = view_scores(bench_dirs, px.frames)
    meta = {"backbone": backbone_label(REPO_ROOT, configs), "data": data_label,
            "benchmarks": [Path(c).stem for c in configs], "alignment": FOCAL_CORRECTED,
            "scenes": len({f["scene"] for f in px.frames}), "git": git_state(REPO_ROOT)}
    return TrustModule.fit(backbone_key(REPO_ROOT, configs), x.conf, x.depth, x.err, x.camera, x.camera_names,
                           view_conf, meta)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, nargs="+", required=True,
                   help="experiment YAML(s) of one backbone and rig; several are pooled")
    p.add_argument("--out", type=Path, required=True, help="the module's JSON file")
    args = p.parse_args()

    module = fit(args.config)
    module.save(args.out)
    m, cal = module.meta, module.calibrator
    print(f"{m['backbone']} on {m['data']}: {m['scenes']} scenes, {m['images']} images, "
          f"{cal.meta['pixels']:,} LiDAR pixels")
    print(f"cameras: {', '.join(cal.cameras)}")
    print(f"cells: {cal.fine.shape[0]} confidence bins x {cal.fine.shape[1]} depth bands x {cal.fine.shape[2]} cameras")
    print(f"Wrote {args.out} ({args.out.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
