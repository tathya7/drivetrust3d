"""Frozen π3 wrapper: Pi3X (yyfz233/Pi3X, the authors' recommended version) or the original Pi3.

Install with `pip install -e ".[pi3]"`. The weights (about 4 GB) download from Hugging Face on
first use and are CC-BY-NC-4.0 (the code is BSD-3-Clause): fine for this research repo, not for
commercial use.

π3 has no reference view: every image is treated alike and poses come out in an arbitrary
frame and scale. This repo scores depth after alignment, so neither matters here.

Preprocessing follows π3's own `load_images_as_tensor`: the image is resized (Lanczos) to about
255,000 pixels with both sides multiples of 14 (nuScenes 1600x900 -> 672x378, Waymo
1920x1280 -> 616x406), scaled to [0, 1], and normalised inside the model. π3's loader resizes
every image of a clip to the first image's size, which would stretch Waymo's shorter side
cameras; instead they keep their aspect ratio at the same width and are padded as in
drivetrust3d/backbones/images.py, exactly as for VGGT. On three Waymo clips, side-camera AbsRel
with one scale per image was the same padded in the clip as run alone without padding (0.086
against 0.084 on average), but Pi3X's confidence drops in the rows next to the padding.

Outputs. Depth is z of π3's camera-frame points (`local_points`). Confidence is π3's raw logit,
kept as is: the sigmoid π3 applies for display saturates in float32 and would tie the most
confident pixels, while ranking and binning only need the order. π3 predicts no intrinsics, only
a ray per pixel (x/z, y/z of `local_points`); a pinhole model fitted to those rays by least
squares over each image's content box stands in for them (on nuScenes the fit is within
0.3 px median, 0.5 px on the wide CAM_BACK).

On a Mac this runs on MPS in float32; on one nuScenes clip it matches CPU to 1e-6 in depth.
"""

from __future__ import annotations

import math
from typing import Sequence, Tuple

import numpy as np

from drivetrust3d.backbones.base import BackboneOutput
from drivetrust3d.backbones.images import ImageLike, image_sizes, pick_device, pick_dtype, resize_and_pad

PIXEL_LIMIT = 255_000
PATCH_SIZE = 14
DEFAULT_CHECKPOINT = "yyfz233/Pi3X"


def reference_size(width: int, height: int, pixel_limit: int = PIXEL_LIMIT) -> Tuple[int, int]:
    """π3's input (width, height) for an image of the given size (pi3/utils/basic.py)."""
    scale = math.sqrt(pixel_limit / (width * height))
    w_target, h_target = width * scale, height * scale
    k, m = round(w_target / PATCH_SIZE), round(h_target / PATCH_SIZE)
    while (k * PATCH_SIZE) * (m * PATCH_SIZE) > pixel_limit:
        if k / m > w_target / h_target:
            k -= 1
        else:
            m -= 1
    return max(1, k) * PATCH_SIZE, max(1, m) * PATCH_SIZE


def input_sizes(sizes: Sequence[Tuple[int, int]]):
    """Per-image input sizes: the largest image sets the width, the others keep their aspect."""
    w0, h0 = max(sizes, key=lambda s: s[0] * s[1])
    W, H = reference_size(w0, h0)
    out = []
    for w, h in sizes:
        if (w, h) == (w0, h0):
            out.append((W, H))
            continue
        new_h = round(h * W / w / PATCH_SIZE) * PATCH_SIZE
        if new_h > H:
            raise ValueError(f"{w}x{h} is taller than the clip's largest image after resizing")
        out.append((W, new_h))
    return out


def preprocess(images: Sequence[ImageLike]):
    from PIL import Image

    return resize_and_pad(images, input_sizes(image_sizes(images)), Image.Resampling.LANCZOS)


def fit_intrinsics(rays_xy: np.ndarray, box: Sequence[int]) -> np.ndarray:
    """3x3 pinhole intrinsics from per-pixel normalised rays (H, W, 2) inside box (x0, y0, w, h).

    Least squares on u = fx * x + cx and v = fy * y + cy, pixel centres at integer coordinates.
    """
    x0, y0, w, h = (int(b) for b in box)
    v, u = np.mgrid[y0 : y0 + h, x0 : x0 + w]
    K = np.eye(3)
    for axis, pix in ((0, u), (1, v)):
        r = rays_xy[y0 : y0 + h, x0 : x0 + w, axis].reshape(-1).astype(np.float64)
        A = np.stack([r, np.ones_like(r)], axis=1)
        (f, c), *_ = np.linalg.lstsq(A, pix.reshape(-1).astype(np.float64), rcond=None)
        K[axis, axis], K[axis, 2] = f, c
    return K


class Pi3Backbone:
    def __init__(self, checkpoint: str = DEFAULT_CHECKPOINT, device: str = "auto"):
        self.checkpoint = checkpoint
        self.x = checkpoint.rstrip("/").lower().endswith("pi3x")
        self.name = "pi3x" if self.x else "pi3"
        self.device = pick_device(device)
        self.dtype = pick_dtype(self.device)
        if self.x:
            from pi3.models.pi3x import Pi3X

            model = Pi3X.from_pretrained(checkpoint)
            model.disable_multimodal()  # images only: no pose, ray or depth conditions
        else:
            from pi3.models.pi3 import Pi3

            model = Pi3.from_pretrained(checkpoint)
        self.model = model.to(self.device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    def describe(self) -> dict:
        return {"name": self.name, "checkpoint": self.checkpoint, "device": self.device, "dtype": str(self.dtype)}

    def predict(self, images: Sequence[ImageLike]) -> BackboneOutput:
        import torch

        batch, boxes = preprocess(images)
        batch = batch.to(self.device)[None]
        with torch.inference_mode(), torch.autocast(
            device_type=self.device.split(":")[0], dtype=self.dtype, enabled=self.dtype != torch.float32
        ):
            predictions = self.model(batch)
        out = to_output(predictions, boxes)
        if (boxes[:, 2:] != out.image_size).any():
            out.content_box = boxes
        return out


def to_output(predictions: dict, boxes: np.ndarray) -> BackboneOutput:
    """Convert π3's prediction dict (batch size 1) to a BackboneOutput."""

    def np32(key: str) -> np.ndarray:
        return predictions[key][0].detach().cpu().float().numpy()

    local = np32("local_points")  # (S, H, W, 3)
    conf = np32("conf")[..., 0]
    cam_to_world = predictions["camera_poses"][0].detach().cpu().double().numpy()
    depth = local[..., 2]
    rays = local[..., :2] / np.maximum(depth[..., None], 1e-9)
    out = BackboneOutput(
        depth=depth,
        depth_conf=conf,
        world_points=np32("points"),
        world_points_conf=conf.copy(),
        cam_from_world=np.linalg.inv(cam_to_world),
        intrinsics=np.stack([fit_intrinsics(r, b) for r, b in zip(rays, boxes)]),
    )
    out.validate()
    return out
