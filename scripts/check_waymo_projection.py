"""Check Waymo ground truth: LiDAR depth over the five cameras, and the rolling-shutter timing.

    python scripts/check_waymo_projection.py
    python scripts/check_waymo_projection.py --segment 10203656353524179475_7625_000_7645_000 --frame 100

Ground-truth pixels come from Waymo's own projection; depths come from our rolling-shutter
camera model (drivetrust3d/gt/waymo_projection.py). This script tests that model by using it to
re-derive Waymo's pixels from the 3D points, and prints the disagreement per camera, next to a
single-pose pinhole projection for contrast. At highway speed the single pose is tens of pixels
off on near points; the rolling-shutter model should agree to about a pixel or two, except in
the outermost columns where the lens model matters most. It also writes a 2x3 overlay of the
ground truth to outputs/projection_check/.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from drivetrust3d.data.waymo import CAMERA_ORDER, WaymoCamera, WaymoSegment, list_segments  # noqa: E402
from drivetrust3d.geometry import transform_points  # noqa: E402
from drivetrust3d.gt.waymo_projection import project_waymo_lidar, waymo_pixels  # noqa: E402


def distort(xy: np.ndarray, d: np.ndarray) -> np.ndarray:
    """Brown-Conrady distortion of normalised coordinates, as in Waymo's camera calibration."""
    k1, k2, p1, p2, k3 = d
    x, y = xy[:, 0], xy[:, 1]
    r2 = x * x + y * y
    radial = 1 + k1 * r2 + k2 * r2**2 + k3 * r2**3
    return np.stack([x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x * x),
                     y * radial + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y], 1)


def to_pixels(cam: WaymoCamera, p_cam: np.ndarray) -> np.ndarray:
    xy = distort(p_cam[:, :2] / p_cam[:, 2:3], cam.distortion)
    K = cam.intrinsics
    return np.stack([K[0, 0] * xy[:, 0] + K[0, 2], K[1, 1] * xy[:, 1] + K[1, 2]], 1)


def rolling_shutter_pixels(cam: WaymoCamera, points_global: np.ndarray, iters: int = 5) -> np.ndarray:
    """Project with the pose at each pixel's own exposure time (fixed-point iteration)."""
    uv = np.full((len(points_global), 2), [cam.width / 2, cam.height / 2])
    for _ in range(iters):
        uv = to_pixels(cam, cam.points_in_camera(points_global, uv))
    return uv


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", type=Path, default=REPO_ROOT / "data/waymo/v2.0.1/validation")
    p.add_argument("--segment", help="default: the first segment on disk")
    p.add_argument("--frame", type=int, default=100, help="frame index within the segment")
    p.add_argument("--size", type=int, nargs=2, metavar=("W", "H"), help="draw at a resized resolution")
    p.add_argument("--max-depth", type=float, default=60.0)
    p.add_argument("--out", type=Path)
    args = p.parse_args()

    seg = WaymoSegment(args.root, args.segment or list_segments(args.root)[0])
    ts = seg.timestamps[args.frame]
    frame = seg.frame(ts)
    projection = seg.waymo_projection(ts)
    pts_global = transform_points(frame.lidar.lidar_to_global, frame.lidar.points)
    speed = np.linalg.norm(next(iter(frame.cameras.values())).linear_velocity)
    print(f"{seg.name}  frame {args.frame}/{len(seg.timestamps) - 1}  {seg.conditions}  speed {speed:.1f} m/s")
    print(f"Top LiDAR: {len(pts_global):,} returns")
    print("Disagreement with Waymo's projection, full-resolution pixels (median / 95th percentile):")
    print(f"{'camera':<13}{'points':>8}{'one pose':>18}{'rolling shutter':>20}")

    results = {}
    for name in CAMERA_ORDER:
        cam = frame.cameras[name]
        uv_w = waymo_pixels(frame.lidar, projection, cam.camera_id)
        hit = ~np.isnan(uv_w[:, 0])
        hit &= cam.points_in_camera(pts_global, np.nan_to_num(uv_w))[:, 2] > 1.0
        P, uv_w = pts_global[hit], uv_w[hit]
        one_pose = transform_points(np.linalg.inv(cam.cam_to_global), P)
        e_one = np.hypot(*(to_pixels(cam, one_pose) - uv_w).T)
        e_rs = np.hypot(*(rolling_shutter_pixels(cam, P) - uv_w).T)
        print(f"{name:<13}{hit.sum():8,}{np.median(e_one):9.1f} /{np.percentile(e_one, 95):6.1f}"
              f"{np.median(e_rs):11.1f} /{np.percentile(e_rs, 95):6.1f}")
        size = tuple(args.size) if args.size else None
        results[name] = project_waymo_lidar(frame.lidar, cam, projection, image_size=size)

    out = args.out or REPO_ROOT / f"outputs/projection_check/waymo_{seg.name[:20]}_{args.frame:03d}.png"
    draw(frame, results, tuple(args.size) if args.size else None, args.max_depth, out,
         f"Waymo {seg.name} · frame {args.frame} · {seg.conditions['time_of_day']}, {speed:.0f} m/s")
    print(f"Saved {out}")


def draw(frame, results, size, max_depth, out: Path, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    fig, axes = plt.subplots(2, 3, figsize=(18, 8.4), layout="constrained")
    scatter = None
    for ax, name in zip(axes.flat, CAMERA_ORDER):
        img = frame.cameras[name].load_image()
        if size:
            img = np.asarray(Image.fromarray(img).resize(size, Image.BICUBIC))
        proj = results[name]
        order = np.argsort(-proj.depth)
        ax.imshow(img)
        scatter = ax.scatter(proj.uv[order, 0], proj.uv[order, 1], c=proj.depth[order], s=1.5,
                             cmap="viridis", vmin=0, vmax=max_depth, linewidths=0)
        ax.set_title(f"{name}  ·  {len(proj.depth):,} points", fontsize=10)
        ax.set_axis_off()
    axes.flat[-1].set_axis_off()
    cbar = fig.colorbar(scatter, ax=axes, shrink=0.8, pad=0.01)
    cbar.set_label("LiDAR depth (m)")
    fig.suptitle(title)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=100)
    plt.close(fig)


if __name__ == "__main__":
    main()
