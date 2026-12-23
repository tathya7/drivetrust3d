"""Image loading shared by the backbone wrappers: resize each image, then pad a mixed-size clip.

A clip that mixes image sizes (Waymo: 1920x1280 front cameras, 1920x886 side cameras) is padded
the way VGGT's own loader pads it: smaller images are centred on a white canvas of the largest
size. Each image's place inside the input is returned as a content box (x0, y0, width, height),
so ground truth is projected at the image's resized size and placed at that offset; padding is
never scored.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Sequence, Tuple, Union

import numpy as np

ImageLike = Union[str, Path, np.ndarray]
SizeFn = Callable[[int, int], Tuple[int, int]]


def _open(image: ImageLike):
    from PIL import Image

    img = Image.fromarray(image) if isinstance(image, np.ndarray) else Image.open(image)
    return img.convert("RGB")


def resize_and_pad(images: Sequence[ImageLike], sizes: Sequence[Tuple[int, int]], resample):
    """(S, 3, H, W) float32 tensor in [0, 1] and (S, 4) int content boxes.

    sizes: the (width, height) each image is resized to; the canvas is the largest of them.
    """
    import torch

    tensors = []
    for image, size in zip(images, sizes):
        img = _open(image).resize(size, resample)
        tensors.append(torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0).permute(2, 0, 1))
    H = max(t.shape[1] for t in tensors)
    W = max(t.shape[2] for t in tensors)
    boxes = np.zeros((len(tensors), 4), dtype=np.int64)
    for i, t in enumerate(tensors):
        h, w = t.shape[1:]
        top, left = (H - h) // 2, (W - w) // 2
        boxes[i] = left, top, w, h
        if (h, w) != (H, W):
            tensors[i] = torch.nn.functional.pad(t, (left, W - w - left, top, H - h - top), value=1.0)
    return torch.stack(tensors), boxes


def input_intrinsics(intrinsics: Sequence[np.ndarray], source_sizes: Sequence[Tuple[int, int]],
                     boxes: np.ndarray) -> np.ndarray:
    """(S, 3, 3): each image's true intrinsics at its source size, resized to its content box and
    shifted to the box's place in the input (pixel centres at integer coordinates)."""
    from drivetrust3d.geometry import resize_intrinsics

    out = []
    for K, src, (x0, y0, w, h) in zip(intrinsics, source_sizes, boxes):
        K2 = resize_intrinsics(K, src, (int(w), int(h)))
        K2[0, 2] += x0
        K2[1, 2] += y0
        out.append(K2)
    return np.stack(out)


def image_sizes(images: Sequence[ImageLike]):
    sizes = []
    for image in images:
        if isinstance(image, np.ndarray):
            sizes.append((int(image.shape[1]), int(image.shape[0])))
        else:
            from PIL import Image

            with Image.open(image) as img:
                sizes.append(img.size)
    return sizes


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
