"""Frozen VGGT (facebook/VGGT-1B) wrapper.

Install with `pip install -e ".[vggt]"`. The weights (about 5 GB) download from Hugging Face on
first use and are CC-BY-NC-4.0: fine for this research repo, not for commercial use.

Preprocessing reproduces VGGT's own `load_and_preprocess_images(mode="crop")`: width becomes 518
and height keeps the aspect ratio rounded to a multiple of 14 (nuScenes 1600x900 -> 518x294),
resized with bicubic filtering and scaled to [0, 1]. Images whose resized height would exceed 518
are refused rather than cropped, so ground truth only ever needs a resize, never a crop.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence, Tuple, Union

import numpy as np

from drivetrust3d.backbones.base import BackboneOutput

INPUT_WIDTH = 518
PATCH_SIZE = 14
DEFAULT_CHECKPOINT = "facebook/VGGT-1B"

ImageLike = Union[str, Path, np.ndarray]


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
    """(S, 3, H, W) float32 tensor in [0, 1], identical to VGGT's own loader for landscape images."""
    import torch
    from PIL import Image

    tensors, sizes = [], set()
    for image in images:
        img = Image.fromarray(image) if isinstance(image, np.ndarray) else Image.open(image)
        img = img.convert("RGB")
        size = input_size(*img.size)
        sizes.add(size)
        img = img.resize(size, Image.Resampling.BICUBIC)
        tensors.append(torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0).permute(2, 0, 1))
    if len(sizes) != 1:
        raise ValueError(f"All images in a clip must share one input size, got {sorted(sizes)}")
    return torch.stack(tensors)


def pick_device(device: str = "auto") -> str:
    import torch

    if device != "auto":
        return device
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def pick_dtype(device: str):
    """bf16 on Ampere or newer, fp16 on older GPUs (Kaggle's T4 and P100), fp32 on Mac and CPU."""
    import torch

    if device.startswith("cuda"):
        return torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    return torch.float32


class VGGTBackbone:
    name = "vggt"

    def __init__(self, checkpoint: str = DEFAULT_CHECKPOINT, device: str = "auto"):
        from vggt.models.vggt import VGGT

        self.checkpoint = checkpoint
        self.device = pick_device(device)
        self.dtype = pick_dtype(self.device)
        # Only the depth, point and camera heads are used; dropping the track head saves memory.
        model = VGGT.from_pretrained(checkpoint, enable_track=False)
        self.model = model.to(self.device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    def describe(self) -> dict:
        return {"name": self.name, "checkpoint": self.checkpoint, "device": self.device, "dtype": str(self.dtype)}

    def predict(self, images: Sequence[ImageLike]) -> BackboneOutput:
        """Run on one clip; frame 0 defines the world frame."""
        import torch

        batch = preprocess(images).to(self.device)
        with torch.inference_mode(), torch.autocast(
            device_type=self.device.split(":")[0], dtype=self.dtype, enabled=self.dtype != torch.float32
        ):
            predictions = self.model(batch)
        return to_output(predictions, image_hw=tuple(batch.shape[-2:]))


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
