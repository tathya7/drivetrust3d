"""One clip as the module sees it: each camera's image, and below it the module's 90% interval.

    from drivetrust3d.viz import trust_figure
    fig = trust_figure(images, trust, lidar=lidar_depth, title="scene-1077, night")
    fig.savefig("trust.png", dpi=150)

images: (S, H, W, 3) floats in [0, 1] at the backbone input (VGGT's preprocessing, any corruption
applied), so they line up with trust's maps. The interval map is one sequential hue: the darker,
the wider the interval, the less the depth is to be trusted. With LiDAR depth at the backbone
input, the returns where the module's depth is off by 1.25x or more are drawn on it. An image the
module flags gets a red frame and a line saying why. The cameras sit where they are on the car:
the front ones in the top row, the rear ones in the bottom row, left to right as a driver sees them.
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

from drivetrust3d.eval.plot_style import ORANGE, TEXT, TEXT_2
from drivetrust3d.eval.uncertainty import DELTA_THRESHOLD

# The reference palette's sequential blue, steps 100 to 700 (light = narrow interval).
BLUE_RAMP = ("#cce3fd", "#b6d5f8", "#9dc8f7", "#84b9f3", "#6aabf1", "#519ced", "#338ced", "#257de0",
             "#2370cd", "#1b64be", "#1757ac", "#0f4a96", "#0e3d7e")
CRITICAL = "#dc3c3d"  # status: critical, always with an icon and a label
FACTOR_RANGE = (1.1, 3.0)  # interval half-widths shown, as factors: depth within x f of the truth
FACTOR_TICKS = (1.1, 1.25, 1.5, 2.0, 3.0)
# Where each camera sits in the 2 x 3 grid: (row, column), seen from the driver's seat.
LAYOUT = {
    "CAM_FRONT_LEFT": (0, 0), "CAM_FRONT": (0, 1), "CAM_FRONT_RIGHT": (0, 2),
    "CAM_BACK_LEFT": (1, 0), "CAM_BACK": (1, 1), "CAM_BACK_RIGHT": (1, 2),
    "FRONT_LEFT": (0, 0), "FRONT": (0, 1), "FRONT_RIGHT": (0, 2), "SIDE_LEFT": (1, 0), "SIDE_RIGHT": (1, 2),
}


def camera_label(channel: str) -> str:
    return channel.removeprefix("CAM_").replace("_", " ").lower().capitalize()


def flag_reason(views, i: int, rig_deg: float, low_confidence: float, low_similarity: float = 0.1) -> str:
    reasons = []
    if np.isfinite(views.rig_error[i]) and views.rig_error[i] > rig_deg:
        reasons.append(f"{views.rig_error[i]:.0f}° off the rig")
    if views.confidence_rank[i] < low_confidence:
        reasons.append("low confidence")
    rank = getattr(views, "similarity_rank", None)
    if rank is not None and np.isfinite(rank[i]) and rank[i] < low_similarity:
        reasons.append("unlike the first image")
    return ", ".join(reasons)


def positions(channels: Sequence[str]):
    """(row, column) per image: the car's layout when every camera is known, else in order."""
    places = [LAYOUT.get(c) for c in channels]
    if None in places or len(set(places)) < len(places):
        return [(i // 3, i % 3) for i in range(len(channels))]
    return places


def trust_figure(images: np.ndarray, trust, lidar: Optional[np.ndarray] = None, title: str = "",
                 subtitle: str = "", notes: Optional[dict] = None, rig_deg: float = 30.0,
                 low_confidence: float = 0.1, low_similarity: float = 0.1):
    """notes: {image index: text} added after a camera's name, e.g. what was done to the image."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, LogNorm
    from matplotlib.lines import Line2D

    channels = trust.views.channels
    places = positions(channels)
    rows = max(r for r, _ in places) + 1
    cmap = LinearSegmentedColormap.from_list("trust", BLUE_RAMP).with_extremes(bad="#ffffff")
    norm = LogNorm(*FACTOR_RANGE)
    H, W = trust.bound.shape[1:]

    # Layout in inches: a header, then per row of cameras a name line, the image and its map, then a footer.
    fig_w, margin, gap = 12.0, 0.15, 0.15
    pw = (fig_w - 2 * margin - 2 * gap) / 3
    ph = pw * H / W
    # The name line holds two lines: the camera (and any note), then the flag and its reason.
    header, name, pair_gap, row_gap, footer = (0.95 if subtitle else 0.65), 0.5, 0.06, 0.25, 0.95
    fig_h = header + rows * (name + 2 * ph + pair_gap) + (rows - 1) * row_gap + footer
    fig = plt.figure(figsize=(fig_w, fig_h), facecolor="#ffffff")

    def box(x, y_top, w, h):  # inches from the top left -> figure fractions
        return [x / fig_w, 1 - (y_top + h) / fig_h, w / fig_w, h / fig_h]

    mappable = None
    for i, (r, c) in enumerate(places):
        x = margin + c * (pw + gap)
        y = header + r * (name + 2 * ph + pair_gap + row_gap) + name
        ax_img = fig.add_axes(box(x, y, pw, ph))
        ax_map = fig.add_axes(box(x, y + ph + pair_gap, pw, ph))
        ax_img.imshow(np.clip(images[i], 0, 1), aspect="auto")
        mappable = ax_map.imshow(np.exp(trust.bound[i]), cmap=cmap, norm=norm, interpolation="nearest", aspect="auto")
        if lidar is not None:
            vv, uu = np.nonzero(lidar[i] > 0)
            err = np.abs(np.log(trust.depth[i, vv, uu] / lidar[i, vv, uu]))
            bad = err >= np.log(DELTA_THRESHOLD)
            ax_map.scatter(uu[bad], vv[bad], s=3.0, c=ORANGE, linewidths=0)
            ax_map.set_xlim(-0.5, W - 0.5)
            ax_map.set_ylim(H - 0.5, -0.5)
        for ax in (ax_img, ax_map):
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_color("#e6e6e6")
        label = camera_label(channels[i])
        if notes and i in notes:
            label += f" ({notes[i]})"
        if trust.views.flagged[i]:
            label += "\n⚠ flagged: " + flag_reason(trust.views, i, rig_deg, low_confidence, low_similarity)
            for spine in ax_img.spines.values():
                spine.set_color(CRITICAL)
                spine.set_linewidth(2.5)
        ax_img.set_title(label, loc="left", fontsize=10, color=TEXT, pad=4)

    fig.text(margin / fig_w, 1 - 0.2 / fig_h, title, fontsize=13, fontweight="bold", color=TEXT, va="top")
    if subtitle:
        fig.text(margin / fig_w, 1 - 0.52 / fig_h, subtitle, fontsize=9.5, color=TEXT_2, va="top")
    cax = fig.add_axes(box(margin + 0.1, fig_h - 0.45, 3.6, 0.16))
    bar = fig.colorbar(mappable, cax=cax, orientation="horizontal", ticks=FACTOR_TICKS)
    bar.ax.set_xticklabels([f"×{t:g}" for t in FACTOR_TICKS], fontsize=8.5, color=TEXT_2)
    bar.ax.minorticks_off()
    bar.outline.set_visible(False)
    cax.set_title("90% interval: the depth is within this factor of the truth (darker = trust it less)",
                  loc="left", fontsize=8.5, color=TEXT_2, pad=4)
    if lidar is not None:
        handle = Line2D([], [], ls="", marker="o", ms=4, mfc=ORANGE, mew=0)
        fig.legend([handle], ["LiDAR return where the depth is off by 1.25× or more"], loc="center left",
                   bbox_to_anchor=((margin + 4.3) / fig_w, 0.4 / fig_h), frameon=False, fontsize=8.5,
                   labelcolor=TEXT_2)
    return fig


def input_images(images, transform=None) -> np.ndarray:
    """The clip's images as VGGT sees them: (S, H, W, 3) in [0, 1], after any input transform."""
    from drivetrust3d.backbones.vggt import preprocess

    batch, _ = preprocess(images)
    if transform is not None:
        batch = transform(batch)
    return batch.permute(0, 2, 3, 1).numpy()
