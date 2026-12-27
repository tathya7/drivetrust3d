"""ReVar3R (arXiv 2610.07883): training-free uncertainty from how a frozen model's prediction
moves when its input is perturbed, after removing the moves that are only a change of gauge.

The paper perturbs each view set in two families, the order of the views and photometric jitter,
with N = 5 runs per family (the unperturbed run 0 is shared). Before taking the spread it aligns
each run's prediction to run 0 with one similarity transform per view and run (Umeyama with
robust trimming): a feed-forward model's output frame drifts between runs, and the spread of
unaligned points grows with their distance from the origin. The score per point is the root
mean square distance of the aligned runs from their mean; ReVar3R-EQ averages the within-view-set
ranks of the two families' spreads and of the reversed built-in confidence.

Here the target is depth in each camera's own frame, which a similarity transform of the world
does not move except by its scale. So each run is aligned to run 0 by one scale per image (the
median log-depth ratio over the image, the robust scale-only fit) and the spread is taken in log
depth. That adaptation is ours: the paper scores 3D points.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

FAMILIES = ("order", "photometric")
RUNS_PER_FAMILY = 5  # N, including the shared unperturbed run 0
JITTER = 0.25  # brightness, contrast and saturation each scaled by a factor in [1 - JITTER, 1 + JITTER]
PIXEL_NOISE = 0.005  # standard deviation of the additive Gaussian noise, on images in [0, 1]


def jitter_transform(rng: np.random.Generator, strength: float = JITTER, noise: float = PIXEL_NOISE):
    """A function on a (S, 3, H, W) torch batch in [0, 1]: each image's brightness, contrast and
    saturation scaled by its own random factor, plus Gaussian pixel noise."""
    import torch

    def transform(batch):
        S = batch.shape[0]
        b, c, s = (torch.from_numpy(rng.uniform(1 - strength, 1 + strength, S)).float().view(S, 1, 1, 1)
                   for _ in range(3))
        x = batch * b
        mean = x.mean(dim=(1, 2, 3), keepdim=True)
        x = (x - mean) * c + mean
        gray = (0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3])
        x = gray + (x - gray) * s
        gen = torch.Generator().manual_seed(int(rng.integers(2**31)))
        x = x + noise * torch.randn(x.shape, generator=gen)
        return x.clamp(0.0, 1.0)

    return transform


def content_mask(boxes: np.ndarray, shape) -> np.ndarray:
    """(S, H, W) bool: inside each image's content box."""
    m = np.zeros(shape, dtype=bool)
    for i, (x0, y0, w, h) in enumerate(boxes):
        m[i, y0:y0 + h, x0:x0 + w] = True
    return m


def align_log_depth(log_depth: np.ndarray, reference: np.ndarray, inside: np.ndarray):
    """log_depth (S, H, W) moved by one scale per image onto reference: the median log ratio over
    the image's content. Returns the aligned log depth and the (S,) log scales applied."""
    shift = np.array([np.median(reference[i][inside[i]] - log_depth[i][inside[i]]) for i in range(len(log_depth))])
    return log_depth + shift[:, None, None], shift


def spread(runs: np.ndarray) -> np.ndarray:
    """(N, S, H, W) aligned log depths -> (S, H, W) root mean square distance from their mean (1/N)."""
    return np.sqrt(np.mean((runs - runs.mean(axis=0)) ** 2, axis=0))


def normalised_rank(values: np.ndarray) -> np.ndarray:
    """Rank in [0, 1] (0 = lowest), ties broken by order."""
    order = np.argsort(values, kind="stable")
    rank = np.empty(len(values), dtype=np.float64)
    rank[order] = np.arange(len(values)) / max(len(values) - 1, 1)
    return rank


def fuse_ranks(signals, inside: np.ndarray, weights: Optional[np.ndarray] = None) -> np.ndarray:
    """ReVar3R-EQ: the weighted mean of each signal's normalised rank within the view set (higher =
    less trusted); signals are (S, H, W), ranked over the content pixels. NaN outside."""
    weights = np.ones(len(signals)) if weights is None else np.asarray(weights, dtype=np.float64)
    out = np.full(inside.shape, np.nan)
    out[inside] = sum(w * normalised_rank(s[inside]) for w, s in zip(weights, signals)) / weights.sum()
    return out
