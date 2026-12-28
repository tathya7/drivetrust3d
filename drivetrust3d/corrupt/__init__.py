"""Stress tests: corrupt one camera image of a clip, as a fault in one camera would.

Noise, blur and a black frame act on the backbone's preprocessed batch, (S, 3, H, W) in [0, 1],
through VGGTBackbone.predict(transform=...): the clip's other images are untouched and every
image keeps its size, so the clip's LiDAR pixels still score it. An outlier view (another
scene's image in the same camera's place) and a dropped camera change the clip's image list
instead (outlier_images, drop_view).

Noise and blur are ImageNet-C's level 3 of 5 (Hendrycks and Dietterich, ICLR 2019): Gaussian
noise of standard deviation 0.18, and a Gaussian blur of 3 px at ImageNet-C's 224 px width,
scaled here to the input's width.
"""

from __future__ import annotations

import math
from typing import Callable, List, Sequence

import numpy as np

NOISE_SIGMA = 0.18
BLUR_SIGMA_AT_224 = 3.0
BATCH_CORRUPTIONS = ("noise", "blur", "black")
CORRUPTIONS = ("noise", "blur", "black", "outlier", "dropped")


def gaussian_noise(view: int, sigma: float = NOISE_SIGMA, seed: int = 0) -> Callable:
    """Add N(0, sigma) to every channel of one image, then clip to [0, 1]."""
    import torch

    def transform(batch):
        g = torch.Generator().manual_seed(seed)
        out = batch.clone()
        noise = torch.randn(out[view].shape, generator=g, dtype=out.dtype) * sigma
        out[view] = (out[view] + noise).clamp(0.0, 1.0)
        return out

    return transform


def gaussian_blur(view: int, sigma: float = None) -> Callable:
    """Blur one image with a separable Gaussian (sigma in input pixels; default ImageNet-C level 3
    scaled to the batch width), edges replicated."""
    import torch
    import torch.nn.functional as F

    def transform(batch):
        s = sigma if sigma is not None else BLUR_SIGMA_AT_224 * batch.shape[-1] / 224
        r = int(math.ceil(3 * s))
        x = torch.arange(-r, r + 1, dtype=batch.dtype)
        k = torch.exp(-0.5 * (x / s) ** 2)
        k = k / k.sum()
        img = batch[view:view + 1]  # (1, 3, H, W)
        img = F.pad(img, (r, r, 0, 0), mode="replicate")
        img = F.conv2d(img, k.view(1, 1, 1, -1).repeat(3, 1, 1, 1), groups=3)
        img = F.pad(img, (0, 0, r, r), mode="replicate")
        img = F.conv2d(img, k.view(1, 1, -1, 1).repeat(3, 1, 1, 1), groups=3)
        out = batch.clone()
        out[view] = img[0]
        return out

    return transform


def black_frame(view: int) -> Callable:
    """A dead camera that still delivers frames: one image all zeros."""

    def transform(batch):
        out = batch.clone()
        out[view] = 0.0
        return out

    return transform


def batch_corruption(name: str, view: int, seed: int = 0) -> Callable:
    if name == "noise":
        return gaussian_noise(view, seed=seed)
    if name == "blur":
        return gaussian_blur(view)
    if name == "black":
        return black_frame(view)
    raise ValueError(f"{name!r} is not a batch corruption; choose one of {BATCH_CORRUPTIONS}")


def outlier_images(images: Sequence, view: int, replacement) -> List:
    """The clip's images with one replaced by an image from elsewhere (another scene, same camera)."""
    out = list(images)
    out[view] = replacement
    return out


def drop_view(items: Sequence, view: int) -> list:
    """Any per-image list or array of a clip without one image."""
    if isinstance(items, np.ndarray):
        return np.delete(items, view, axis=0)
    return [x for i, x in enumerate(items) if i != view]
