"""Frozen VGGT (facebook/VGGT-1B) wrapper.

Install with `pip install -e ".[vggt]"`. The weights (about 5 GB) download from Hugging Face on
first use and are CC-BY-NC-4.0: fine for this research repo, not for commercial use.

Preprocessing reproduces VGGT's own `load_and_preprocess_images(mode="crop")`: width becomes 518
and height keeps the aspect ratio rounded to a multiple of 14 (nuScenes 1600x900 -> 518x294),
resized with bicubic filtering and scaled to [0, 1]. Images whose resized height would exceed 518
are refused rather than cropped, so ground truth only ever needs a resize, never a crop.

A clip that mixes image sizes is padded as in drivetrust3d/backbones/images.py, which is how
VGGT's own loader pads it.
"""

from __future__ import annotations

from typing import Sequence, Tuple

import numpy as np

from drivetrust3d.backbones.base import BackboneOutput
from drivetrust3d.backbones.images import ImageLike, image_sizes, pick_device, pick_dtype, resize_and_pad

INPUT_WIDTH = 518
PATCH_SIZE = 14
DEFAULT_CHECKPOINT = "facebook/VGGT-1B"
LAST_LAYER = 23  # the aggregator's 24th and last block; the depth head reads blocks 4, 11, 17 and 23


def input_size(width: int, height: int) -> Tuple[int, int]:
    """VGGT input (width, height) for an image of the given size."""
    new_height = round(height * (INPUT_WIDTH / width) / PATCH_SIZE) * PATCH_SIZE
    if new_height > INPUT_WIDTH:
        raise ValueError(
            f"{width}x{height} is taller than wide after resizing ({new_height} > {INPUT_WIDTH}); "
            "VGGT would centre-crop it, which this wrapper does not support"
        )
    return INPUT_WIDTH, new_height


def preprocess(images: Sequence[ImageLike]):
    """(S, 3, H, W) float32 tensor in [0, 1], identical to VGGT's own loader for landscape images,
    and (S, 4) int content boxes: x0, y0, width, height of each image inside the padded input."""
    from PIL import Image

    sizes = [input_size(w, h) for w, h in image_sizes(images)]
    return resize_and_pad(images, sizes, Image.Resampling.BICUBIC)


class VGGTBackbone:
    name = "vggt"

    def __init__(self, checkpoint: str = DEFAULT_CHECKPOINT, device: str = "auto", dtype=None):
        """dtype: the autocast dtype; None picks it from the device, which queries a CUDA GPU (pass
        it where CUDA must not start before the first call, as on Hugging Face's ZeroGPU)."""
        from vggt.models.vggt import VGGT

        self.checkpoint = checkpoint
        self.device = pick_device(device)
        self.dtype = pick_dtype(self.device) if dtype is None else dtype
        # Only the depth, point and camera heads are used; dropping the track head saves memory.
        model = VGGT.from_pretrained(checkpoint, enable_track=False)
        self.model = model.to(self.device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    def describe(self) -> dict:
        return {"name": self.name, "checkpoint": self.checkpoint, "device": self.device, "dtype": str(self.dtype)}

    def predict_with_tokens(self, images: Sequence[ImageLike], layers: Sequence[int] = (LAST_LAYER,), transform=None):
        """predict, plus the aggregator's patch tokens at the given layers: (S, len(layers), h, w, C)
        float16, with h x w the patch grid (input size / 14) and C = 2048 (frame and global attention
        outputs, concatenated as VGGT's heads read them). The tokens are taken by a hook, so the
        depth is computed exactly as by predict. transform: as for predict."""
        captured = {}

        def hook(module, inputs, output):
            tokens, start = output
            captured["tokens"] = [tokens[i][0, :, start:].half().cpu() for i in layers]

        handle = self.model.aggregator.register_forward_hook(hook)
        try:
            out = self.predict(images, transform=transform)
        finally:
            handle.remove()
        W, H = out.image_size
        h, w = H // PATCH_SIZE, W // PATCH_SIZE
        tokens = np.stack([t.numpy() for t in captured["tokens"]], axis=1)
        return out, tokens.reshape(len(out), len(layers), h, w, tokens.shape[-1])

    def predict(self, images: Sequence[ImageLike], transform=None) -> BackboneOutput:
        """Run on one clip; frame 0 defines the world frame. transform: an optional function applied
        to the preprocessed (S, 3, H, W) batch in [0, 1] before the model (an input perturbation)."""
        import torch

        batch, boxes = preprocess(images)
        if transform is not None:
            batch = transform(batch)
        batch = batch.to(self.device)
        with torch.inference_mode(), torch.autocast(
            device_type=self.device.split(":")[0], dtype=self.dtype, enabled=self.dtype != torch.float32
        ):
            predictions = self.model(batch)
        out = to_output(predictions, image_hw=tuple(batch.shape[-2:]))
        if (boxes[:, 2:] != out.image_size).any():
            out.content_box = boxes
        return out


def to_output(predictions: dict, image_hw: Tuple[int, int]) -> BackboneOutput:
    """Convert VGGT's prediction dict (batch size 1) to a BackboneOutput."""
    import torch
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri

    extrinsics, intrinsics = pose_encoding_to_extri_intri(predictions["pose_enc"], image_hw)
    S = extrinsics.shape[1]
    cam_from_world = torch.eye(4, dtype=torch.float64).repeat(S, 1, 1)
    cam_from_world[:, :3, :] = extrinsics[0].cpu().double()

    def np32(t: "torch.Tensor") -> np.ndarray:
        return t[0].cpu().float().numpy()

    out = BackboneOutput(
        depth=np32(predictions["depth"])[..., 0],
        depth_conf=np32(predictions["depth_conf"]),
        world_points=np32(predictions["world_points"]),
        world_points_conf=np32(predictions["world_points_conf"]),
        cam_from_world=cam_from_world.numpy(),
        intrinsics=intrinsics[0].cpu().double().numpy(),
    )
    out.validate()
    return out
