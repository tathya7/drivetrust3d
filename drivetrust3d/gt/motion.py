"""Label LiDAR points as background, static object or moving object, from annotated 3D boxes.

Labels come from 3D point-in-box tests rather than box outlines projected into the image, so a
pixel is "moving" only if its own LiDAR return lies inside a moving box. Annotations exist at
keyframes, which share the LiDAR keyframe timestamp, so the boxes and points line up in time.

On nuScenes the motion state is box-derived: an object counts as moving when its annotated
centre moves faster than MOVING_SPEED between neighbouring keyframes. Objects annotated only
once have no velocity and count as static. Waymo's scene-flow labels can replace this later.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from drivetrust3d.data.nuscenes import Box3D
from drivetrust3d.geometry import quaternion_to_rotation

BACKGROUND, STATIC_OBJECT, MOVING_OBJECT = 0, 1, 2
LABEL_NAMES = {BACKGROUND: "background", STATIC_OBJECT: "static object", MOVING_OBJECT: "moving object"}
MOVING_SPEED = 0.5  # m/s; slower boxes are annotation jitter or creeping traffic


def points_in_box(points_global: np.ndarray, box: Box3D, margin: float = 0.0) -> np.ndarray:
    """(N,) bool: which global-frame points lie inside the box, optionally grown by margin metres."""
    R = quaternion_to_rotation(box.rotation)
    local = (points_global - box.center) @ R  # rows are R^T @ (p - c)
    w, l, h = box.size_wlh
    half = np.array([l, w, h]) / 2 + margin  # box x runs along its length
    return np.all(np.abs(local) <= half, axis=1)


def motion_labels(points_global: np.ndarray, boxes: Sequence[Box3D], moving_speed: float = MOVING_SPEED) -> np.ndarray:
    """(N,) uint8 label per point; a point inside both a static and a moving box counts as moving."""
    labels = np.full(len(points_global), BACKGROUND, dtype=np.uint8)
    for box in boxes:
        inside = points_in_box(points_global, box)
        moving = bool(box.speed > moving_speed)  # NaN speed compares False: static
        labels[inside] = np.maximum(labels[inside], MOVING_OBJECT if moving else STATIC_OBJECT)
    return labels
