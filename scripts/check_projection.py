"""Day 3 check: draw LiDAR depth over all six cameras of one nuScenes keyframe.

    python scripts/check_projection.py                       # first keyframe of the first scene
    python scripts/check_projection.py --scene scene-1077    # a night scene in v1.0-mini
    python scripts/check_projection.py --sample-index 20 --size 518 294

Writes a 2x3 figure to outputs/projection_check/ and prints per-camera statistics.
What correct alignment looks like is described in the README under "Checking the projection".
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from drivetrust3d.data.nuscenes import CAMERA_CHANNELS, NuScenes  # noqa: E402
from drivetrust3d.gt.lidar_projection import project_lidar  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, default=REPO_ROOT / "configs/datasets/nuscenes_mini.yaml")
    p.add_argument("--dataroot", type=Path, help="overrides the config's dataroot")
    p.add_argument("--scene", help="scene name, e.g. scene-0061; default: the first scene")
    p.add_argument("--sample-index", type=int, default=0, help="keyframe index within the scene")
    p.add_argument("--size", type=int, nargs=2, metavar=("W", "H"), help="project at a resized resolution")
    p.add_argument("--max-depth", type=float, default=60.0, help="colour scale upper limit, metres")
    p.add_argument("--out", type=Path, help="output PNG path")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    dataroot = args.dataroot or Path(cfg["dataroot"])
    if not dataroot.is_absolute():
        dataroot = REPO_ROOT / dataroot

    nusc = NuScenes(dataroot, cfg["version"])
    scene = args.scene or nusc.scene_names[0]
    tokens = nusc.scene_sample_tokens(scene)
    if not 0 <= args.sample_index < len(tokens):
        sys.exit(f"{scene} has {len(tokens)} keyframes; --sample-index must be in [0, {len(tokens) - 1}]")
    sample = nusc.get_sample(tokens[args.sample_index])
    conditions = nusc.scene_conditions(scene)
    size = tuple(args.size) if args.size else None

    points = sample.lidar.load_points()
    print(f"{scene}  keyframe {args.sample_index}/{len(tokens) - 1}  {nusc.scene_location(scene)}  {conditions}")
    print(f"LiDAR sweep: {len(points):,} points")
    print(f"{'camera':<16}{'points':>8}{'coverage':>10}{'min':>7}{'median':>8}{'max':>7}  (depth, m)   dt cam-lidar")

    seen = np.zeros(len(points), dtype=bool)
    results = {}
    for channel in CAMERA_CHANNELS:
        cam = sample.cameras[channel]
        proj = project_lidar(sample.lidar, cam, points, min_depth=cfg.get("min_depth", 1.0), image_size=size)
        results[channel] = proj
        seen[proj.point_index] = True
        d = proj.depth
        dt_ms = (cam.timestamp - sample.lidar.timestamp) / 1000
        stats = f"{d.min():7.1f}{np.median(d):8.1f}{d.max():7.1f}" if len(d) else f"{'-':>7}{'-':>8}{'-':>7}"
        print(f"{channel:<16}{len(d):8,}{proj.coverage:10.2%}{stats}  {dt_ms:+8.1f} ms")
    print(f"Points landing in at least one camera: {seen.mean():.1%}")

    out = args.out or REPO_ROOT / f"outputs/projection_check/{scene}_{args.sample_index:03d}.png"
    draw(sample, results, size, args.max_depth, out, title=f"{scene} · keyframe {args.sample_index}")
    print(f"Saved {out}")


def draw(sample, results, size, max_depth, out: Path, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    fig, axes = plt.subplots(2, 3, figsize=(18, 7.2), layout="constrained")
    scatter = None
    for ax, channel in zip(axes.flat, CAMERA_CHANNELS):
        cam = sample.cameras[channel]
        img = cam.load_image()
        if size:
            img = np.asarray(Image.fromarray(img).resize(size, Image.BICUBIC))
        proj = results[channel]
        # Far points first, so near points (the ones that matter for alignment) are drawn on top.
        order = np.argsort(-proj.depth)
        ax.imshow(img)
        scatter = ax.scatter(
            proj.uv[order, 0], proj.uv[order, 1], c=proj.depth[order], s=2 if not size else 1,
            cmap="viridis", vmin=0, vmax=max_depth, linewidths=0,
        )
        ax.set_title(f"{channel}  ·  {len(proj.depth):,} points", fontsize=10)
        ax.set_axis_off()
    cbar = fig.colorbar(scatter, ax=axes, shrink=0.8, pad=0.01)
    cbar.set_label("LiDAR depth (m)")
    fig.suptitle(title)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    main()
