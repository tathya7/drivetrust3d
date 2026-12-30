"""Pixel level: depth intervals from features every backbone gives at run time.

The backbone's confidence ranks errors but is not an interval. The calibrator turns it into one,
the way eval/uncertainty.py's BinnedQuantiles does for the benchmark, but with two more inputs:

- predicted depth band (metres, after the scale alignment): error grows with range, and the
  confidence alone misses much of that (VGGT, 20-40 m: 81% coverage for a 90% interval);
- camera: each camera of a rig has its own error level.

Each pixel gets the empirical quantiles of |log(prediction / LiDAR)| of its cell (confidence bin
x depth band x camera) from the calibration data. A cell with too few pixels takes the quantiles
of the next coarser cell: (confidence, depth), then the depth band alone, then all pixels; range
is kept longest because it is what the confidence misses most. A camera the calibrator never saw
(another rig) uses the (confidence, depth) cells.

It must be fitted per backbone and per rig, on LiDAR-scored data. Fitted on nuScenes and applied
to Waymo, VGGT's intervals cover 96% where they claim 90%: errors differ between rigs. rescaled()
adapts it to a new rig from a little of that rig's LiDAR, with one factor per level (level_factors).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Sequence, Union

import numpy as np

from drivetrust3d.eval.uncertainty import assign_bins, confidence_bin_edges

DEPTH_EDGES = (5.0, 10.0, 20.0, 40.0)  # metres: bands 0-5, 5-10, 10-20, 20-40, 40+
N_CONF_BINS = 20
MIN_PIXELS = 1000


MIN_BOUND = 1e-6  # a bound of 0 cannot be scaled up; level_factors divides by at least this


def level_factors(err: np.ndarray, bounds: np.ndarray, levels: Sequence[float]) -> np.ndarray:
    """One factor per level that makes its bounds cover the level's share of these pixels:
    the level's quantile of err / bound. err: |log(prediction / LiDAR)| per pixel; bounds:
    (n, n_levels), the calibrator's bounds for the same pixels (split-conformal recalibration,
    one level at a time)."""
    err, bounds = np.asarray(err, dtype=np.float64), np.asarray(bounds, dtype=np.float64)
    if len(err) == 0:
        raise ValueError("no LiDAR pixels to fit the factors on")
    return np.array([np.quantile(err / np.maximum(bounds[:, j], MIN_BOUND), level) for j, level in enumerate(levels)])


def _cell_quantiles(cell: np.ndarray, err: np.ndarray, n_cells: int, levels: np.ndarray):
    """(n_cells, n_levels) quantiles per cell (NaN where empty) and pixel counts per cell."""
    order = np.lexsort((err, cell))
    c, e = cell[order], err[order]
    bounds = np.searchsorted(c, np.arange(n_cells + 1))
    q = np.full((n_cells, len(levels)), np.nan)
    for k in range(n_cells):
        a, b = bounds[k], bounds[k + 1]
        if b > a:
            q[k] = np.quantile(e[a:b], levels)
    return q, np.diff(bounds)


@dataclass
class PixelCalibrator:
    conf_edges: np.ndarray  # interior edges of the confidence bins
    depth_edges: np.ndarray  # interior edges of the depth bands, metres
    cameras: List[str]  # cameras with their own cells; empty = no camera input
    levels: np.ndarray
    fine: np.ndarray  # (n_conf, n_depth, n_cameras, n_levels), coarser cells filled in
    coarse: np.ndarray  # (n_conf, n_depth, n_levels): (confidence, depth) cells, filled in
    meta: dict = field(default_factory=dict)

    @classmethod
    def fit(cls, conf: np.ndarray, depth: np.ndarray, err: np.ndarray, levels: Sequence[float],
            camera: Optional[np.ndarray] = None, camera_names: Sequence[str] = (),
            n_conf_bins: int = N_CONF_BINS, depth_edges: Sequence[float] = DEPTH_EDGES,
            min_pixels: int = MIN_PIXELS) -> "PixelCalibrator":
        """err: |log(aligned prediction / LiDAR depth)| per pixel.

        camera: per pixel, an index into camera_names (integer codes keep memory low on tens of
        millions of pixels); None to leave the camera out.
        """
        levels = np.asarray(levels, dtype=np.float64)
        err = np.asarray(err, dtype=np.float64)
        conf_edges = confidence_bin_edges(conf, n_conf_bins) if n_conf_bins > 1 else np.empty(0)
        depth_edges = np.asarray(depth_edges, dtype=np.float64)
        cameras = list(camera_names) if camera is not None else []
        nc, nd, nk = len(conf_edges) + 1, len(depth_edges) + 1, max(len(cameras), 1)
        cb = assign_bins(conf, conf_edges)
        db = np.searchsorted(depth_edges, depth, side="right")
        kb = np.asarray(camera, dtype=np.int64) if cameras else np.zeros(len(err), dtype=np.int64)

        everything = np.quantile(err, levels)
        q_d, n_d = _cell_quantiles(db, err, nd, levels)
        q_d[n_d < min_pixels] = everything
        q_cd, n_cd = _cell_quantiles(cb * nd + db, err, nc * nd, levels)
        coarse_fallback = np.tile(q_d, (nc, 1))  # row cb * nd + db -> depth band db
        q_cd[n_cd < min_pixels] = coarse_fallback[n_cd < min_pixels]
        q_cdk, n_cdk = _cell_quantiles((cb * nd + db) * nk + kb, err, nc * nd * nk, levels)
        fine_fallback = np.repeat(q_cd, nk, axis=0)
        q_cdk[n_cdk < min_pixels] = fine_fallback[n_cdk < min_pixels]
        return cls(conf_edges, depth_edges, cameras, levels, q_cdk.reshape(nc, nd, nk, -1),
                   q_cd.reshape(nc, nd, -1), {"pixels": int(len(err)), "min_pixels": min_pixels})

    def index(self, conf: np.ndarray, depth: np.ndarray, camera: Optional[np.ndarray] = None,
              camera_names: Sequence[str] = ()) -> np.ndarray:
        """Row of table() for each pixel; camera as in fit(), names may differ from the fitted ones."""
        nc, nd, nk = self.fine.shape[:3]
        cb = assign_bins(conf, self.conf_edges)
        db = np.searchsorted(self.depth_edges, depth, side="right")
        if not self.cameras:
            return (cb * nd + db) * nk
        coarse_row = nc * nd * nk + cb * nd + db
        if camera is None:
            return coarse_row
        column = np.array([self.cameras.index(n) if n in self.cameras else -1 for n in camera_names], dtype=np.int64)
        k = column[np.asarray(camera, dtype=np.int64)]
        return np.where(k >= 0, (cb * nd + db) * nk + k, coarse_row)

    def table(self) -> np.ndarray:
        """(rows, n_levels): the fine cells, then the (confidence, depth) cells."""
        return np.concatenate([self.fine.reshape(-1, len(self.levels)), self.coarse.reshape(-1, len(self.levels))])

    def bounds(self, conf: np.ndarray, depth: np.ndarray, camera: Optional[np.ndarray] = None,
               camera_names: Sequence[str] = ()) -> np.ndarray:
        """(n, n_levels) bound on |log(prediction / truth)| per pixel and level: the truth lies in
        [depth / exp(bound), depth * exp(bound)] with the level's probability."""
        return self.table()[self.index(conf, depth, camera, camera_names)]

    def rescaled(self, factors: Sequence[float]) -> "PixelCalibrator":
        """The same cells with each level's bounds times its factor (level_factors), kept
        non-decreasing across levels: the calibrator adapted to another rig from a little LiDAR."""
        factors = np.asarray(factors, dtype=np.float64)
        if factors.shape != self.levels.shape or not (factors > 0).all():
            raise ValueError(f"need {len(self.levels)} positive factors, one per level; got {factors}")
        previous = np.asarray(self.meta.get("rescale_factors", np.ones(len(self.levels))))
        return PixelCalibrator(self.conf_edges, self.depth_edges, list(self.cameras), self.levels,
                               np.maximum.accumulate(self.fine * factors, axis=-1),
                               np.maximum.accumulate(self.coarse * factors, axis=-1),
                               dict(self.meta, rescale_factors=(previous * factors).tolist()))

    def to_dict(self) -> dict:
        return {"conf_edges": self.conf_edges.tolist(), "depth_edges": self.depth_edges.tolist(),
                "cameras": self.cameras, "levels": self.levels.tolist(), "fine": self.fine.tolist(),
                "coarse": self.coarse.tolist(), "meta": self.meta}

    @classmethod
    def from_dict(cls, d: dict) -> "PixelCalibrator":
        return cls(np.array(d["conf_edges"]), np.array(d["depth_edges"]), d["cameras"], np.array(d["levels"]),
                   np.array(d["fine"]), np.array(d["coarse"]), d.get("meta", {}))

    def to_json(self, path: Union[str, Path]) -> None:
        Path(path).write_text(json.dumps(self.to_dict()))

    @classmethod
    def from_json(cls, path: Union[str, Path]) -> "PixelCalibrator":
        return cls.from_dict(json.loads(Path(path).read_text()))
