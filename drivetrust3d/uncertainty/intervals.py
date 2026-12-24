"""Interval methods behind one interface, and how they are fitted and scored without leakage.

Each method maps a pixel to error quantiles at LEVELS (|log(pred / gt)|):
  constant     one interval for every pixel: the no-information baseline
  backbone     the backbone's confidence, per confidence bin (the v0.1 mapping)
  calibrator   confidence bin x predicted depth band x camera (calibrator.py)

cross_fitted fits on half the scenes and scores the other half, then the other way round;
transferred fits on another benchmark (another rig) and scores this one.
"""

from __future__ import annotations

import numpy as np

from drivetrust3d.eval.benchmark_pixels import BenchmarkPixels
from drivetrust3d.eval.uncertainty import LEVELS, BinnedQuantiles, assign_bins, log_ratio_error
from drivetrust3d.uncertainty.calibrator import PixelCalibrator

N_CALIBRATION_BINS = 20
I90 = list(LEVELS).index(0.9)
METHODS = ("constant", "backbone", "calibrator")
RANKED = ("calibrator",)  # ranked by their 90% bound; the backbone is ranked by its raw confidence


class Features:
    """Per-pixel inputs and target of the interval methods; camera as integer codes."""

    def __init__(self, px: BenchmarkPixels):
        self.conf = px.conf
        self.depth = px.aligned
        self.err = log_ratio_error(px.aligned, px.gt)
        self.camera_names = sorted({f["channel"] for f in px.frames})
        codes = np.searchsorted(self.camera_names, [f["channel"] for f in px.frames])
        self.camera = codes[px.frame_id]

    def subset(self, mask: np.ndarray) -> "Features":
        out = object.__new__(Features)
        out.conf, out.depth, out.err, out.camera = self.conf[mask], self.depth[mask], self.err[mask], self.camera[mask]
        out.camera_names = self.camera_names
        return out


class ConfidenceBins:
    """BinnedQuantiles behind the same table/index interface as PixelCalibrator."""

    def __init__(self, x: Features, n_bins: int):
        self.model = BinnedQuantiles.fit(x.conf, x.err, LEVELS, n_bins)

    def table(self) -> np.ndarray:
        return self.model.quantiles

    def index(self, x: Features) -> np.ndarray:
        return assign_bins(x.conf, self.model.interior_edges)


class Calibrator:
    def __init__(self, x: Features):
        self.model = PixelCalibrator.fit(x.conf, x.depth, x.err, LEVELS, camera=x.camera,
                                         camera_names=x.camera_names, n_conf_bins=N_CALIBRATION_BINS)

    def table(self) -> np.ndarray:
        return self.model.table()

    def index(self, x: Features) -> np.ndarray:
        return self.model.index(x.conf, x.depth, x.camera, x.camera_names)


def fit_method(name: str, x: Features):
    if name == "constant":
        return ConfidenceBins(x, 1)
    if name == "backbone":
        return ConfidenceBins(x, N_CALIBRATION_BINS)
    return Calibrator(x)


def first_covering(table: np.ndarray, rows: np.ndarray, err: np.ndarray):
    """Index of the first level whose bound covers each pixel (len(LEVELS) if none), and the 90% bound."""
    first = np.full(len(err), len(LEVELS), dtype=np.int8)
    for j in reversed(range(len(LEVELS))):  # bounds grow with level: keep the lowest that covers
        first[err <= table[rows, j]] = j
    return first, table[rows, I90].astype(np.float32)


def frame_folds(px: BenchmarkPixels) -> np.ndarray:
    """Fold 0 or 1 per frame: scenes sorted by (night, name) and dealt alternately, so both
    folds get day and night scenes. Scenes without a scored pixel go to fold 0."""
    frames = [px.frames[i] for i in np.unique(px.frame_id)]
    names = sorted({(f["night"], f["scene"]) for f in frames})
    fold_of = {scene: i % 2 for i, (_, scene) in enumerate(names)}
    return np.array([fold_of.get(f["scene"], 0) for f in px.frames], dtype=np.int8)


def scene_folds(px: BenchmarkPixels) -> np.ndarray:
    """Fold 0 or 1 per pixel (frame_folds)."""
    return frame_folds(px)[px.frame_id]


def cross_fitted(name: str, x: Features, folds: np.ndarray):
    first = np.empty(len(x.err), dtype=np.int8)
    bound90 = np.empty(len(x.err), dtype=np.float32)
    for f in (0, 1):
        held_out = folds == f
        model = fit_method(name, x.subset(~held_out))
        test = x.subset(held_out)
        first[held_out], bound90[held_out] = first_covering(model.table(), model.index(test), test.err)
    return first, bound90


def transferred(name: str, x: Features, calibration: Features):
    model = fit_method(name, calibration)
    return first_covering(model.table(), model.index(x), x.err)
