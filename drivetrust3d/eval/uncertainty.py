"""How well does an uncertainty score match per-pixel depth error?

Three questions, each with its standard metric:

- Ranking: does removing the most uncertain pixels first remove the worst errors?
  Sparsification curves and AUSE (area between the curve and the oracle that removes by true
  error). ``oracle_gain`` scales this to 0..1: the share of the oracle's improvement over random
  removal that the score achieves (1 = ranks errors perfectly, 0 = no better than random).
- Failure detection: does the score separate failed pixels (δ ≥ 1.25) from good ones? AUROC.
- Calibration: do intervals built from the score contain the truth as often as they claim?
  A raw confidence such as VGGT's (1 + exp(x)) is not an interval, so it is mapped to one first:
  pixels are binned by confidence and each bin's error quantiles become its intervals
  (``BinnedQuantiles``). This mapping is fitted on held-out scenes. Coverage is then the share of
  pixels whose error falls inside the interval, and interval ECE is the mean gap between
  coverage and the nominal level over levels 0.1..0.9. Fitted on all pixels, the mapping is
  calibrated on average by construction; the test is whether it stays calibrated on each slice
  (one camera, moving objects, far range), which is where a driving stack needs it.

Ties matter: about a quarter of VGGT's LiDAR pixels share the confidence floor of 1.0, and no
score can order pixels it gives the same value. Every metric here treats tied pixels as
interchangeable (the expectation under random tie-breaking), never by their storage order.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

FRACTIONS = np.arange(100) / 100  # share of pixels removed: 0, 0.01, ..., 0.99
LEVELS = np.round(np.arange(1, 10) / 10, 2)  # nominal interval levels for ECE: 0.1 .. 0.9
DELTA_THRESHOLD = 1.25  # a pixel fails when max(pred/gt, gt/pred) >= this (δ<1.25 metric)

_trapezoid = getattr(np, "trapezoid", None) or np.trapz  # renamed in NumPy 2.0


def log_ratio_error(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    """|log(pred / gt)|: symmetric multiplicative error; δ<1.25 holds iff it is < log 1.25."""
    return np.abs(np.log(pred.astype(np.float64) / gt.astype(np.float64)))


def sparsification_curve(err: np.ndarray, uncertainty: np.ndarray,
                         fractions: np.ndarray = FRACTIONS) -> np.ndarray:
    """Mean error of the pixels left after removing each fraction, most uncertain first.

    Within a group of tied uncertainty, removing j of its m pixels removes j/m of the group's
    total error in expectation, so the removed error is interpolated linearly between group
    boundaries.
    """
    err = np.asarray(err, dtype=np.float64)
    n = len(err)
    order = np.argsort(-np.asarray(uncertainty), kind="stable")
    u = np.asarray(uncertainty)[order]
    cum = np.concatenate([[0.0], np.cumsum(err[order])])
    group_ends = np.concatenate([np.flatnonzero(u[1:] != u[:-1]) + 1, [n]])
    xs = np.concatenate([[0], group_ends])
    k = np.asarray(fractions) * n
    removed = np.interp(k, xs, cum[xs])
    return (cum[-1] - removed) / np.maximum(n - k, 1e-12)


@dataclass
class Sparsification:
    fractions: np.ndarray
    model: np.ndarray
    oracle: np.ndarray
    mean_error: float

    @property
    def ause(self) -> float:
        """Area between the model and oracle curves (0 = perfect ranking)."""
        return float(_trapezoid(self.model - self.oracle, self.fractions))

    @property
    def oracle_gain(self) -> float:
        """Share of the oracle's area under the random line that the model achieves."""
        best = _trapezoid(self.mean_error - self.oracle, self.fractions)
        got = _trapezoid(self.mean_error - self.model, self.fractions)
        return float(got / best) if best > 0 else float("nan")


def sparsification(err: np.ndarray, uncertainty: np.ndarray,
                   fractions: np.ndarray = FRACTIONS) -> Sparsification:
    err = np.asarray(err, dtype=np.float64)
    return Sparsification(fractions, sparsification_curve(err, uncertainty, fractions),
                          sparsification_curve(err, err, fractions), float(err.mean()))


def auroc(score: np.ndarray, positive: np.ndarray) -> float:
    """Probability that a random positive scores above a random negative (ties count half)."""
    positive = np.asarray(positive, dtype=bool)
    n_pos = int(positive.sum())
    n_neg = len(positive) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    _, inverse, counts = np.unique(score, return_inverse=True, return_counts=True)
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    avg_rank = starts + (counts + 1) / 2.0  # 1-based average rank of each distinct value
    rank_sum = avg_rank[inverse][positive].sum()
    return float((rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def auroc_of_cells(cell_score: np.ndarray, cell: np.ndarray, positive: np.ndarray) -> float:
    """auroc(cell_score[cell], positive), for a score that takes one value per cell (a calibrator's
    bound), without sorting every pixel: positives and negatives are counted per distinct value."""
    positive = np.asarray(positive, dtype=bool)
    pixels = np.bincount(cell, minlength=len(cell_score))
    pos = np.bincount(cell[positive], minlength=len(cell_score))
    _, inverse = np.unique(cell_score, return_inverse=True)
    pos_v = np.bincount(inverse, weights=pos)
    neg_v = np.bincount(inverse, weights=pixels - pos)
    n_pos, n_neg = pos_v.sum(), neg_v.sum()
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    neg_below = np.cumsum(neg_v) - neg_v
    return float((pos_v * (neg_below + 0.5 * neg_v)).sum() / (n_pos * n_neg))


def confidence_bin_edges(conf: np.ndarray, n_bins: int) -> np.ndarray:
    """Interior edges of equal-count bins; a tied value stays in one bin, so there may be fewer."""
    edges = np.unique(np.quantile(conf, np.linspace(0, 1, n_bins + 1)))
    return edges[1:-1]


def assign_bins(conf: np.ndarray, interior_edges: np.ndarray) -> np.ndarray:
    return np.searchsorted(interior_edges, conf, side="right")


@dataclass
class BinnedQuantiles:
    """Maps a confidence to error quantiles: the empirical quantiles of its confidence bin.

    With n_bins=1 it ignores confidence: one interval for every pixel, the no-information
    baseline that any useful confidence should beat on sharpness at equal coverage.
    """

    interior_edges: np.ndarray
    levels: np.ndarray
    quantiles: np.ndarray  # (n_bins, n_levels)

    @classmethod
    def fit(cls, conf: np.ndarray, err: np.ndarray, levels: np.ndarray, n_bins: int) -> "BinnedQuantiles":
        edges = confidence_bin_edges(conf, n_bins) if n_bins > 1 else np.empty(0)
        b = assign_bins(conf, edges)
        q = np.stack([np.quantile(err[b == i], levels) for i in range(len(edges) + 1)])
        return cls(edges, np.asarray(levels), q)

    def bounds(self, conf: np.ndarray) -> np.ndarray:
        """(n, n_levels) error bound per pixel and level."""
        return self.quantiles[assign_bins(conf, self.interior_edges)]


def coverage(err: np.ndarray, bounds: np.ndarray) -> np.ndarray:
    """Share of pixels whose error is within the bound, per level."""
    return (np.asarray(err)[:, None] <= bounds).mean(axis=0)


def interval_ece(cov: np.ndarray, levels: np.ndarray) -> float:
    return float(np.mean(np.abs(cov - levels)))
