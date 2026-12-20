"""Colours and axis styling shared by the benchmark figures.

Colour follows the slice, never its position: CAM_BACK, moving objects and night are always
orange, their reference group blue. The categorical slots and the ordinal distance ramp come from
the reference palette and pass its colour-vision checks (three slots all-pairs; four-step ramp
with --ordinal).
"""

from __future__ import annotations

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
DISTANCE_RAMP = ("#84b9f3", "#338ced", "#1b64be", "#0e3d7e")  # near -> far
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"
GROUP_COLOR = {
    "background": BLUE, "static objects": AQUA, "moving objects": ORANGE,
    "other 5 cameras": BLUE, "CAM_BACK": ORANGE, "day": BLUE, "night": ORANGE, "dry": BLUE, "rain": ORANGE,
    "current sweep": BLUE, "added sweeps": ORANGE,
}
ALIGNMENT_LABEL = {
    "frame_scale_shift": "scale and shift fitted per image",
    "frame_scale": "one scale per image",
    "clip_scale": "one scale per clip, shared by all its cameras",
    "clip_scale_focal": "one scale per clip, after multiplying each image's depth by true / predicted focal length",
}
RC = {
    "font.size": 10, "text.color": TEXT, "axes.labelcolor": TEXT_2, "xtick.color": TEXT_2,
    "ytick.color": TEXT_2, "axes.edgecolor": GRID, "axes.titlecolor": TEXT,
}


def group_colors(groups) -> list:
    """One colour per (name, mask) group of a slice panel."""
    if all(name.endswith(" m") for name, _ in groups):
        return list(DISTANCE_RAMP[-len(groups):])
    return [GROUP_COLOR[name] for name, _ in groups]


def style_axes(ax, title: str) -> None:
    ax.set_title(title, loc="left", fontsize=11, fontweight="bold")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0, labelleft=True)
