"""Rigid transforms and pinhole-camera helpers shared by every dataset.

Conventions used throughout the package:
- Quaternions are [w, x, y, z] (the order nuScenes and Waymo store).
- A transform named ``a_to_b`` is a 4x4 matrix that maps points in frame a to frame b:
  ``p_b = a_to_b @ p_a``.
- Pixel centres sit at integer coordinates (OpenCV convention), so pixel (col, row)
  covers [col - 0.5, col + 0.5) x [row - 0.5, row + 0.5).
"""

from __future__ import annotations

from typing import Sequence, Tuple

import numpy as np

Size = Tuple[int, int]  # (width, height)


def quaternion_to_rotation(q_wxyz: Sequence[float]) -> np.ndarray:
    """3x3 rotation matrix from a quaternion [w, x, y, z]; the quaternion need not be unit length."""
    q = np.asarray(q_wxyz, dtype=np.float64)
    w, x, y, z = q / np.linalg.norm(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def rotation_to_quaternion(R: np.ndarray) -> np.ndarray:
    """Quaternion [w, x, y, z] with w >= 0 from a 3x3 rotation matrix."""
    R = np.asarray(R, dtype=np.float64)
    trace = np.trace(R)
    if trace > 0:
        s = 2.0 * np.sqrt(trace + 1.0)
        q = [0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s]
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        q = [(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s]
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        q = [(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s]
    else:
        s = 2.0 * np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        q = [(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s]
    q = np.array(q)
    return q if q[0] >= 0 else -q


def make_transform(rotation_wxyz: Sequence[float], translation: Sequence[float]) -> np.ndarray:
    """4x4 rigid transform from a [w, x, y, z] quaternion and a translation."""
    T = np.eye(4)
    T[:3, :3] = quaternion_to_rotation(rotation_wxyz)
    T[:3, 3] = np.asarray(translation, dtype=np.float64)
    return T


def invert_transform(T: np.ndarray) -> np.ndarray:
    """Inverse of a 4x4 rigid transform, using R^T instead of a general matrix inverse."""
    R, t = T[:3, :3], T[:3, 3]
    inv = np.eye(4)
    inv[:3, :3] = R.T
    inv[:3, 3] = -R.T @ t
    return inv


def transform_points(T: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Apply a 4x4 transform to (N, 3) points."""
    points = np.asarray(points, dtype=np.float64)
    return points @ T[:3, :3].T + T[:3, 3]


def resize_intrinsics(K: np.ndarray, src_size: Size, dst_size: Size) -> np.ndarray:
    """Intrinsics for an image resized from src_size to dst_size, both (width, height).

    Backbones such as VGGT resize their input (nuScenes 1600x900 becomes about 518 wide), so
    LiDAR must be projected with these intrinsics, not the originals, before comparing with
    predicted depth. Uses the pixel-centre convention: u' = (u + 0.5) * s - 0.5.
    """
    sx = dst_size[0] / src_size[0]
    sy = dst_size[1] / src_size[1]
    K2 = np.array(K, dtype=np.float64, copy=True)
    K2[0, 0] *= sx
    K2[0, 1] *= sx
    K2[1, 1] *= sy
    K2[0, 2] = (K[0, 2] + 0.5) * sx - 0.5
    K2[1, 2] = (K[1, 2] + 0.5) * sy - 0.5
    return K2


def centre_crop_box(size: Size, zoom: float, multiple: int = 16) -> Tuple[int, int, int, int]:
    """(x0, y0, width, height) of a centred crop that narrows the field of view by `zoom`.

    The crop keeps the image's aspect ratio exactly (width a multiple of `multiple`, height
    following from it when the aspect allows, e.g. 16:9), so a backbone resizes it to the same
    input size as the full image and its focal length in input pixels grows by about `zoom`.
    """
    W, H = size
    w = max(multiple, int(round(W / zoom / multiple)) * multiple)
    h = int(round(w * H / W))
    return (W - w) // 2, (H - h) // 2, w, h


def crop_intrinsics(K: np.ndarray, box: Sequence[int]) -> np.ndarray:
    """Intrinsics of the sub-image box = (x0, y0, width, height): the principal point moves."""
    x0, y0 = box[0], box[1]
    K2 = np.array(K, dtype=np.float64, copy=True)
    K2[0, 2] -= x0
    K2[1, 2] -= y0
    return K2
