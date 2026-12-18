"""Depth alignment and error metrics against LiDAR.

VGGT and similar models predict depth up to an unknown scale, so predictions are aligned to
LiDAR before measuring error. How much freedom the alignment gets changes the answer, so three
alignments are reported, from most to least lenient:

- frame_scale_shift: scale and shift per image, fitted on relative error (the most freedom)
- frame_scale:       one median scale per image
- clip_scale:        one median scale shared by every image in the clip, i.e. the whole camera
                     rig. This is the closest to what a driving stack gets: VGGT's cameras live
                     in one world frame, and a stack cannot refit each camera against LiDAR.

The alignment is fitted on the same LiDAR pixels it is evaluated on, as is standard.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np

ALIGNMENTS = ("frame_scale_shift", "frame_scale", "clip_scale")
MIN_ALIGNED_DEPTH = 1e-3  # a fitted shift can push a few predictions below zero; clamp them


def fit_scale(pred: np.ndarray, gt: np.ndarray) -> float:
    """Median of gt / pred: robust to outliers, the usual choice for scale-only alignment."""
    return float(np.median(gt / pred))


def fit_scale_shift(pred: np.ndarray, gt: np.ndarray) -> Tuple[float, float]:
    """(s, t) minimising sum ((s * pred + t - gt) / gt)^2.

    Fitting on relative rather than absolute error matters on driving data: unweighted least
    squares in metres is dominated by the few far points (30-80 m) and gives worse AbsRel on the
    many near ones than a plain median scale.
    """
    w = 1.0 / gt.astype(np.float64)
    A = np.stack([pred * w, w], axis=1)
    (s, t), *_ = np.linalg.lstsq(A, np.ones_like(w), rcond=None)
    return float(s), float(t)


def depth_metrics(pred: np.ndarray, gt: np.ndarray) -> Dict[str, float]:
    """AbsRel, RMSE (m) and delta < 1.25 over matching pixels of aligned prediction and LiDAR."""
    pred = np.maximum(pred.astype(np.float64), MIN_ALIGNED_DEPTH)
    gt = gt.astype(np.float64)
    ratio = np.maximum(pred / gt, gt / pred)
    return {
        "abs_rel": float(np.mean(np.abs(pred - gt) / gt)),
        "rmse": float(np.sqrt(np.mean((pred - gt) ** 2))),
        "delta1": float(np.mean(ratio < 1.25)),
    }


def valid_mask(gt: np.ndarray, min_depth: float, max_depth: float) -> np.ndarray:
    return (gt > min_depth) & (gt <= max_depth)


def evaluate_clip(
    pred: np.ndarray, gt: np.ndarray, min_depth: float = 1.0, max_depth: float = 80.0
) -> List[Dict[str, float]]:
    """Per-frame metrics under every alignment.

    Args:
        pred: (S, H, W) predicted depth from the backbone, any scale.
        gt:   (S, H, W) LiDAR depth at the same resolution, 0 where there is no return.

    Returns one dict per frame with n_pixels and, for each alignment A, keys A/scale, A/shift,
    A/abs_rel, A/rmse, A/delta1. Frames without valid LiDAR get NaN metrics.
    """
    masks = [valid_mask(g, min_depth, max_depth) for g in gt]
    all_p = np.concatenate([p[m] for p, m in zip(pred, masks)])
    all_g = np.concatenate([g[m] for g, m in zip(gt, masks)])
    clip_s = fit_scale(all_p, all_g) if len(all_g) else np.nan

    rows = []
    for p_img, g_img, m in zip(pred, gt, masks):
        p, g = p_img[m], g_img[m]
        row: Dict[str, float] = {"n_pixels": int(m.sum())}
        if len(g) < 2:
            for a in ALIGNMENTS:
                row.update({f"{a}/{k}": np.nan for k in ("scale", "shift", "abs_rel", "rmse", "delta1")})
            rows.append(row)
            continue
        params = {
            "frame_scale_shift": fit_scale_shift(p, g),
            "frame_scale": (fit_scale(p, g), 0.0),
            "clip_scale": (clip_s, 0.0),
        }
        for a, (s, t) in params.items():
            row[f"{a}/scale"], row[f"{a}/shift"] = s, t
            row.update({f"{a}/{k}": v for k, v in depth_metrics(s * p + t, g).items()})
        rows.append(row)
    return rows
