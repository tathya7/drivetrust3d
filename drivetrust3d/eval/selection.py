"""Drop the least-trusted pixels or views: the decision a driving stack makes with uncertainty.

Scores are "higher = less trusted" (an interval width, an error bound, minus a confidence).
Pixels tied at the cut-off are dropped at random, so a score with many ties (a quarter of VGGT's
pixels sit at its confidence floor of 1) is treated as no information within the tie, as the
sparsification curves do in expectation.
"""

from __future__ import annotations

import numpy as np


def drop_least_trusted(score: np.ndarray, share: float, rng: np.random.Generator) -> np.ndarray:
    """Keep mask that drops round(share * n) pixels with the highest scores."""
    score = np.asarray(score)
    n = len(score)
    n_drop = int(round(share * n))
    keep = np.ones(n, dtype=bool)
    if n_drop <= 0:
        return keep
    if n_drop >= n:
        return ~keep
    cut = np.partition(score, n - n_drop)[n - n_drop]  # smallest score that is dropped
    above = score > cut
    keep[above] = False
    tied = np.flatnonzero(score == cut)
    keep[rng.choice(tied, n_drop - int(above.sum()), replace=False)] = False
    return keep


def drop_least_trusted_views(view_score: np.ndarray, frame_id: np.ndarray, share: float,
                             rng: np.random.Generator) -> np.ndarray:
    """Keep mask over pixels: whole views dropped, least trusted first, until at least
    share of the pixels are gone. view_score: one per frame; frame_id: one per pixel."""
    view_score = np.asarray(view_score, dtype=np.float64)
    n_pixels = np.bincount(frame_id, minlength=len(view_score))
    order = np.lexsort((rng.random(len(view_score)), -view_score))
    gone = np.cumsum(n_pixels[order]) / max(n_pixels.sum(), 1)
    n_views = int(np.searchsorted(gone, share - 1e-12)) + 1 if share > 0 else 0
    dropped = np.zeros(len(view_score), dtype=bool)
    dropped[order[:n_views]] = True
    return ~dropped[frame_id]
