"""What every frozen backbone returns, so the cache, ground truth and metrics never see model code."""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Dict, Tuple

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

    @property
    def image_size(self) -> Tuple[int, int]:
        """(width, height) of the backbone input."""
        return int(self.depth.shape[2]), int(self.depth.shape[1])

    def __len__(self) -> int:
        return int(self.depth.shape[0])

    def arrays(self) -> Dict[str, np.ndarray]:
        return {f.name: getattr(self, f.name) for f in fields(self)}

    def validate(self) -> None:
        S, H, W = self.depth.shape
        expected = {
            "depth_conf": (S, H, W),
            "world_points": (S, H, W, 3),
            "world_points_conf": (S, H, W),
            "cam_from_world": (S, 4, 4),
            "intrinsics": (S, 3, 3),
        }
        for name, shape in expected.items():
            actual = getattr(self, name).shape
            if actual != shape:
                raise ValueError(f"{name} has shape {actual}, expected {shape}")
