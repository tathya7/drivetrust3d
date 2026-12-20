"""The two README figures that compare backbones.

    python scripts/plot_release.py

  docs/figures/cam_back_confidence.png  depth error per confidence decile on CAM_BACK and on the
      other five cameras, one panel per backbone (nuScenes day and night blobs, one scale per clip)
  docs/figures/lens_fov.png  the field of view each backbone assumes against the true one, for
      CAM_BACK and CAM_FRONT cropped inside the six-camera clip (scripts/lens_test.py) and run
      alone (scripts/lens_alone.py)

Run the benchmark (both trainval blobs), lens_test.py and lens_alone.py for each backbone first.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from drivetrust3d.eval.benchmark_pixels import BACKBONE_LABEL, load_benchmark_pixels  # noqa: E402
from drivetrust3d.eval.plot_style import BLUE, GRID, ORANGE, RC, TEXT, TEXT_2, style_axes  # noqa: E402
from drivetrust3d.eval.uncertainty import assign_bins, confidence_bin_edges  # noqa: E402

BACKBONES = ("vggt", "pi3x")
BLOBS = ("nuscenes_trainval01", "nuscenes_trainval10")
N_BINS = 10
MIN_PIXELS_PER_BIN = 200
MIN_FLOOR_SHARE = 0.01
FIGURES = REPO_ROOT / "docs/figures"


def assumed_fov(fov_true_deg, focal_ratio):
    """Field of view implied by a predicted focal length, given the true one and their ratio."""
    return np.degrees(2 * np.arctan(np.tan(np.radians(fov_true_deg) / 2) / focal_ratio))


def cam_back_curves(name: str):
    """Per confidence bin: percentile at the bin's middle, and mean AbsRel for CAM_BACK and the rest."""
    px = load_benchmark_pixels([REPO_ROOT / "outputs/benchmark" / f"{name}_{b}" for b in BLOBS], "clip_scale")
    err = np.abs(px.aligned - px.gt) / px.gt
    bin_of = assign_bins(px.conf, confidence_bin_edges(px.conf, N_BINS))
    n_bins = int(bin_of.max()) + 1
    share = np.bincount(bin_of, minlength=n_bins) / len(px)
    mid = 100 * (np.cumsum(share) - share / 2)
    back = px.frame_column("channel") == "CAM_BACK"
    curves = {}
    for label, mask in (("other 5 cameras", ~back), ("CAM_BACK", back)):
        n = np.bincount(bin_of[mask], minlength=n_bins)
        s = np.bincount(bin_of[mask], weights=err[mask], minlength=n_bins)
        curves[label] = np.where(n >= MIN_PIXELS_PER_BIN, s / np.maximum(n, 1), np.nan)
    floor_share = float((px.conf == px.conf.min()).mean())
    return mid, curves, floor_share, len(px.frames), len(px)


def draw_cam_back(out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(RC)
    fig, axes = plt.subplots(1, len(BACKBONES), figsize=(5.4 * len(BACKBONES), 4.4), sharey=True, layout="constrained")
    for ax, name in zip(axes, BACKBONES):
        mid, curves, floor_share, n_frames, n_px = cam_back_curves(name)
        for label, color in (("other 5 cameras", BLUE), ("CAM_BACK", ORANGE)):
            ax.plot(mid, curves[label], color=color, lw=2, marker="o", ms=6, mec="white", mew=1.5,
                    label=label, zorder=3)
        if floor_share >= MIN_FLOOR_SHARE:
            ax.axvspan(0, 100 * floor_share, color="#f3f3f3", zorder=0, lw=0)
            ax.text(100 * floor_share / 2, 0.01, "confidence\nat its floor", ha="center", va="bottom",
                    fontsize=8, color=TEXT_2, transform=ax.get_xaxis_transform())
        ax.set_xlim(0, 100)
        ax.set_xticks([0, 20, 40, 60, 80, 100])
        ax.set_xlabel(f"{BACKBONE_LABEL[name]} confidence percentile (least → most confident)")
        style_axes(ax, BACKBONE_LABEL[name])
        ax.legend(frameon=False, loc="center right", labelcolor=TEXT)
    axes[0].set_ylabel("mean depth error (AbsRel)")
    axes[0].set_ylim(bottom=0)
    fig.suptitle(
        "Confidently wrong on the wide-angle back camera\n"
        f"nuScenes, 170 scenes (85 day, 85 night), {n_frames:,} images, {n_px / 1e6:.1f}M LiDAR pixels; "
        "one depth scale per clip, shared by all six cameras",
        x=0.01, ha="left", fontsize=11, color=TEXT,
    )
    fig.savefig(out, dpi=150, facecolor="white")
    plt.close(fig)


def lens_points(name: str):
    """{camera: (true fov, assumed fov) arrays} inside the clip, sorted by true fov, and alone."""
    lens_dir = REPO_ROOT / "outputs/lens_test" / f"{name}_nuscenes_trainval01"
    with open(lens_dir / "frames.csv") as f:
        rows = list(csv.DictReader(f))
    in_clip = {}
    for cam in ("CAM_BACK", "CAM_FRONT"):
        settings = sorted({r["setting"] for r in rows if r["setting"] == "none" or r["setting"].startswith(cam)})
        pts = []
        for s in settings:
            rs = [r for r in rows if r["setting"] == s and r["channel"] == cam]
            fov = np.array([float(r["fov_deg"]) for r in rs])
            ratio = np.array([float(r["focal_ratio"]) for r in rs])
            pts.append((np.median(fov), np.median(assumed_fov(fov, ratio))))
        in_clip[cam] = np.array(sorted(pts))
    alone = {}
    path = lens_dir / "alone.csv"
    if path.exists():
        with open(path) as f:
            rows = list(csv.DictReader(f))
        for cam in ("CAM_BACK", "CAM_FRONT"):
            pts = []
            for zoom in sorted({r["zoom"] for r in rows if r["camera"] == cam}):
                rs = [r for r in rows if r["camera"] == cam and r["zoom"] == zoom]
                pts.append((np.median([float(r["fov_true"]) for r in rs]),
                            np.median([float(r["fov_assumed"]) for r in rs])))
            alone[cam] = np.array(sorted(pts))
    else:
        print(f"warning: no {path}; run scripts/lens_alone.py for the cameras-alone points")
    return in_clip, alone


def draw_lens(out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    plt.rcParams.update(RC)
    fig, axes = plt.subplots(1, len(BACKBONES), figsize=(5.4 * len(BACKBONES), 4.9), sharey=True, layout="constrained")
    lim = (30, 95)
    colour = {"CAM_BACK": ORANGE, "CAM_FRONT": BLUE}
    for ax, name in zip(axes, BACKBONES):
        in_clip, alone = lens_points(name)
        ax.plot(lim, lim, color=TEXT_2, lw=1, ls="--", zorder=1)
        ax.text(80, 81.5, "assumed = true", rotation=45, rotation_mode="anchor", fontsize=8, color=TEXT_2,
                transform_rotates_text=True)
        ax.axhline(65, color=GRID, lw=6, zorder=0)
        ax.text(lim[0] + 1, 66, "the other five\ncameras' lens (65°)", ha="left", va="bottom", fontsize=8, color=TEXT_2)
        for cam, pts in in_clip.items():
            ax.plot(pts[:, 0], pts[:, 1], color=colour[cam], lw=2, marker="o", ms=7, mec="white", mew=1.5, zorder=3)
        for cam, pts in alone.items():
            ax.plot(pts[:, 0], pts[:, 1], ls="none", marker="o", ms=8, mfc="white", mec=colour[cam], mew=2, zorder=4)
        ax.set_xlim(*lim)
        ax.set_ylim(*lim)
        ax.set_aspect("equal")
        ax.set_xlabel("true horizontal field of view (°)")
        style_axes(ax, BACKBONE_LABEL[name])
    axes[0].set_ylabel("field of view the model assumes (°)")
    handles = [
        Line2D([], [], color=ORANGE, lw=2, marker="o", ms=7, mec="white", mew=1.5, label="CAM_BACK, cropped, in the clip"),
        Line2D([], [], color=BLUE, lw=2, marker="o", ms=7, mec="white", mew=1.5, label="CAM_FRONT, cropped, in the clip"),
        Line2D([], [], ls="none", marker="o", ms=8, mfc="white", mec=ORANGE, mew=2, label="CAM_BACK, alone"),
        Line2D([], [], ls="none", marker="o", ms=8, mfc="white", mec=BLUE, mew=2, label="CAM_FRONT, alone"),
    ]
    axes[-1].legend(handles=handles, frameon=False, loc="lower right", labelcolor=TEXT, fontsize=8.5)
    fig.suptitle(
        "Which lens does the model think each camera has?\n"
        "nuScenes, 40 day scenes, medians. One camera is centre-cropped to narrow its field of view;\n"
        "filled: inside the six-camera clip, hollow: the camera run alone",
        x=0.01, ha="left", fontsize=11, color=TEXT,
    )
    fig.savefig(out, dpi=150, facecolor="white")
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--only", choices=("cam_back", "lens"), help="draw one figure")
    args = p.parse_args()
    FIGURES.mkdir(parents=True, exist_ok=True)
    if args.only in (None, "lens"):
        draw_lens(FIGURES / "lens_fov.png")
        print(f"Wrote {FIGURES / 'lens_fov.png'}")
    if args.only in (None, "cam_back"):
        draw_cam_back(FIGURES / "cam_back_confidence.png")
        print(f"Wrote {FIGURES / 'cam_back_confidence.png'}")


if __name__ == "__main__":
    main()
