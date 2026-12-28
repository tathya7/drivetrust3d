"""RobustVGGT (arXiv 2512.04012, CVPR 2026): reject views that VGGT itself treats as unrelated to
the reference view, from its own last-layer features.

The feature score, as the authors' code (cvlab-kaist/RobustVGGT, robust_vggt.py) computes it:
the aggregator's block 23 output, global-attention half (channels 1024:), patch tokens only,
each token L2-normalised; a view's score is the mean cosine similarity over every pair of its
patches with the reference view's (view 0) patches, min-max normalised across the clip's views.
Views below a threshold are dropped (view 0 never is) and VGGT is rerun on the rest. The code's
default combines this with an attention score (weights 0.5 / 0.5, threshold 0.4); the attention
score needs VGGT's query and key projections, which the token cache does not keep, so only the
feature score is used here.
"""

from __future__ import annotations

import numpy as np

GLOBAL_CHANNELS = slice(1024, 2048)  # the global-attention half of VGGT's 2048-channel tokens
THRESHOLD = 0.4  # the code's default: views below it on the min-max score are dropped


def feature_scores(tokens: np.ndarray) -> np.ndarray:
    """(S, h, w, 2048) last-layer patch tokens of one clip -> (S,) mean cosine similarity of each
    view's patches with view 0's, over all patch pairs (the mean of normalised tokens, dotted)."""
    t = tokens[..., GLOBAL_CHANNELS].astype(np.float64).reshape(len(tokens), -1, tokens.shape[-1] // 2)
    t /= np.linalg.norm(t, axis=-1, keepdims=True)
    mean = t.mean(axis=1)
    return mean @ mean[0]


def min_max(scores: np.ndarray) -> np.ndarray:
    """As the code normalises them across a clip's views before the threshold."""
    return (scores - scores.min()) / (scores.max() - scores.min() + 1e-6)
