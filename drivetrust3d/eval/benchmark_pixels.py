"""Read run_benchmark.py's output back as aligned per-pixel arrays, and slice it.

Both the confidence plot and the uncertainty metrics start from here, so they see the same
pixels, the same alignment and the same slices.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import numpy as np

from drivetrust3d.eval.depth import MIN_ALIGNED_DEPTH
from drivetrust3d.gt.motion import BACKGROUND, MOVING_OBJECT, STATIC_OBJECT

# LiDAR range bands, metres; about half of nuScenes' LiDAR pixels are within 10 m.
DISTANCE_BANDS = ((1.0, 10.0), (10.0, 20.0), (20.0, 40.0), (40.0, 80.0))

Panel = Tuple[str, List[Tuple[str, np.ndarray]]]  # (title, [(group name, pixel mask), ...])


@dataclass
class BenchmarkPixels:
    frames: List[dict]  # rows of frames.csv, values as strings
    frame_id: np.ndarray
    gt: np.ndarray  # LiDAR depth, metres
    aligned: np.ndarray  # prediction after the chosen alignment, metres
    conf: np.ndarray  # the backbone's own depth confidence
    motion: np.ndarray  # BACKGROUND / STATIC_OBJECT / MOVING_OBJECT

    def __len__(self) -> int:
        return len(self.gt)

    def frame_column(self, name: str) -> np.ndarray:
        """A frames.csv column broadcast to every pixel."""
        return np.array([f[name] for f in self.frames])[self.frame_id]


def load_benchmark_pixels(bench_dir: Path, alignment: str) -> BenchmarkPixels:
    px = np.load(Path(bench_dir) / "pixels.npz")
    with open(Path(bench_dir) / "frames.csv") as f:
        frames = list(csv.DictReader(f))
    scale = np.array([float(f[f"{alignment}/scale"]) for f in frames])
    shift = np.array([float(f[f"{alignment}/shift"]) for f in frames])
    fid = px["frame_id"]
    aligned = np.maximum(scale[fid] * px["pred"] + shift[fid], MIN_ALIGNED_DEPTH)
    return BenchmarkPixels(frames, fid, px["gt"].astype(np.float64), aligned, px["conf"], px["motion"])


def slice_panels(px: BenchmarkPixels) -> List[Panel]:
    """The benchmark's slices, grouped into the panels they are compared within.

    A group with no pixels (e.g. no night scenes in this data) is dropped, and so is a panel left
    with fewer than two groups.
    """
    is_back = px.frame_column("channel") == "CAM_BACK"
    is_night = px.frame_column("night") == "True"
    panels: List[Panel] = [
        ("Moving objects", [
            ("background", px.motion == BACKGROUND),
            ("static objects", px.motion == STATIC_OBJECT),
            ("moving objects", px.motion == MOVING_OBJECT),
        ]),
        ("Wide-angle back camera", [
            ("other 5 cameras", ~is_back),
            ("CAM_BACK", is_back),
        ]),
        ("Night", [
            ("day", ~is_night),
            ("night", is_night),
        ]),
        ("LiDAR distance", [
            (f"{lo:.0f}–{hi:.0f} m", (px.gt > lo) & (px.gt <= hi)) for lo, hi in DISTANCE_BANDS
        ]),
    ]
    panels = [(t, [g for g in gs if g[1].any()]) for t, gs in panels]
    return [(t, gs) for t, gs in panels if len(gs) >= 2]
