"""What every frozen backbone returns, so the cache, ground truth and metrics never see model code."""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Dict, Optional, Tuple

import numpy as np


@dataclass
class BackboneOutput:
    """Predictions for one clip of S frames at the backbone's input resolution (W x H).

    Poses follow OpenCV axes (x right, y down, z forward). The world frame is the backbone's
    own: for VGGT it is the first frame's camera, at an arbitrary scale that is not metric.
    """

    depth: np.ndarray  # (S, H, W) float32, along the optical axis
    depth_conf: np.ndarray  # (S, H, W) float32, the backbone's native confidence
    world_points: np.ndarray  # (S, H, W, 3) float32, in the backbone's world frame
    world_points_conf: np.ndarray  # (S, H, W) float32
    cam_from_world: np.ndarray  # (S, 4, 4) float64
    intrinsics: np.ndarray  # (S, 3, 3) float64, for the input resolution
    # (S, 4) int: x0, y0, width, height of the image inside the input, when a clip mixes image
    # sizes and the smaller ones were padded. None means every image fills the whole input.
    content_box: Optional[np.ndarray] = None

    @property
    def image_size(self) -> Tuple[int, int]:
        """(width, height) of the backbone input."""
        return int(self.depth.shape[2]), int(self.depth.shape[1])

    def __len__(self) -> int:
        return int(self.depth.shape[0])

    def content_boxes(self) -> np.ndarray:
        """(S, 4) x0, y0, width, height of each image inside the input."""
        if self.content_box is not None:
            return self.content_box
        W, H = self.image_size
        return np.tile([0, 0, W, H], (len(self), 1))

    def arrays(self) -> Dict[str, np.ndarray]:
        return {f.name: getattr(self, f.name) for f in fields(self) if getattr(self, f.name) is not None}

    def validate(self) -> None:
        S, H, W = self.depth.shape
        expected = {
            "depth_conf": (S, H, W),
            "world_points": (S, H, W, 3),
            "world_points_conf": (S, H, W),
            "cam_from_world": (S, 4, 4),
            "intrinsics": (S, 3, 3),
        }
        if self.content_box is not None:
            expected["content_box"] = (S, 4)
        for name, shape in expected.items():
            actual = getattr(self, name).shape
            if actual != shape:
                raise ValueError(f"{name} has shape {actual}, expected {shape}")
