"""Project LiDAR into camera images to get sparse ground-truth depth.

The depth stored is z in the camera frame (distance along the optical axis), which is what
depth networks such as VGGT predict, not the Euclidean range to the point.

Known limits, handled later in the gt/ package:
- Only the car's own motion is compensated. Other moving objects shift between the LiDAR and
  camera timestamps, so their projected depth can sit slightly off their edges.
- One sweep is sparse (32 beams on nuScenes). Multi-sweep densification on static regions
  comes next.
- A LiDAR mounted above the camera sees some surfaces the camera cannot, so a few far points
  can appear on foreground objects. Keeping the nearest return per pixel removes most of
  them; a dedicated occlusion filter can come later if the error targets look noisy.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

from drivetrust3d.data.nuscenes import CameraFrame, LidarSweep
from drivetrust3d.geometry import Size, invert_transform, resize_intrinsics, transform_points


@dataclass(frozen=True)
class ProjectedLidar:
    """LiDAR returns that land inside one camera image."""

    uv: np.ndarray  # (M, 2) float pixel coordinates (u = column, v = row)
    depth: np.ndarray  # (M,) camera-frame z in metres
    depth_map: np.ndarray  # (H, W) float32, nearest return per pixel, 0 where there is none
    point_index: np.ndarray  # (M,) index of each kept point in the input point array
    index_map: np.ndarray  # (H, W) int64, input index of the point behind depth_map, -1 where none

    @property
    def coverage(self) -> float:
        """Fraction of image pixels that have a LiDAR depth."""
        return float((self.depth_map > 0).mean())


def lidar_to_camera(points_lidar: np.ndarray, lidar: LidarSweep, camera: CameraFrame) -> np.ndarray:
    """(N, 3) LiDAR-frame points to the camera frame, through the global frame."""
    lidar_to_cam = invert_transform(camera.cam_to_global) @ lidar.lidar_to_global
    return transform_points(lidar_to_cam, points_lidar)


def project_points(
    points_cam: np.ndarray, K: np.ndarray, size: Size, min_depth: float = 1.0
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pinhole projection of camera-frame points.

    Returns (uv, depth, index) for points in front of the camera (z > min_depth) whose pixel
    lies inside an image of the given (width, height).
    """
    width, height = size
    z = points_cam[:, 2]
    front = np.flatnonzero(z > min_depth)
    p = points_cam[front]
    uvw = p @ np.asarray(K, dtype=np.float64).T
    uv = uvw[:, :2] / uvw[:, 2:3]
    col = np.floor(uv[:, 0] + 0.5)
    row = np.floor(uv[:, 1] + 0.5)
    inside = (col >= 0) & (col < width) & (row >= 0) & (row < height)
    return uv[inside], p[inside, 2], front[inside]


def nearest_per_pixel(uv: np.ndarray, depth: np.ndarray, size: Size) -> Tuple[np.ndarray, np.ndarray]:
    """For each occupied pixel, the nearest point: returns (flat pixel index, row into uv/depth)."""
    width, _ = size
    col = np.floor(uv[:, 0] + 0.5).astype(np.int64)
    row = np.floor(uv[:, 1] + 0.5).astype(np.int64)
    flat = row * width + col
    order = np.lexsort((depth, flat))  # by pixel, then nearest first
    _, first = np.unique(flat[order], return_index=True)
    chosen = order[first]
    return flat[chosen], chosen


def rasterize_depth(uv: np.ndarray, depth: np.ndarray, size: Size) -> np.ndarray:
    """(H, W) float32 depth map keeping the nearest return per pixel; 0 means no return."""
    width, height = size
    pix, chosen = nearest_per_pixel(uv, depth, size)
    depth_map = np.zeros(height * width, dtype=np.float32)
    depth_map[pix] = depth[chosen]
    return depth_map.reshape(height, width)


def project_lidar(
    lidar: LidarSweep,
    camera: CameraFrame,
    points_lidar: Optional[np.ndarray] = None,
    min_depth: float = 1.0,
    image_size: Optional[Size] = None,
) -> ProjectedLidar:
    """Sparse depth for one camera from one LiDAR sweep.

    Args:
        points_lidar: (N, 3) points in the LiDAR frame; loaded from disk if omitted. Pass them
            in when projecting one sweep into all six cameras.
        min_depth: drop points closer than this (metres); 1 m removes hits on the ego car.
        image_size: (width, height) to project at, for example a backbone's input
            resolution. Defaults to the camera's full resolution.
    """
    if points_lidar is None:
        points_lidar = lidar.load_points()
    full_size = (camera.width, camera.height)
    size = image_size or full_size
    K = camera.intrinsics if size == full_size else resize_intrinsics(camera.intrinsics, full_size, size)

    points_cam = lidar_to_camera(points_lidar, lidar, camera)
    uv, depth, index = project_points(points_cam, K, size, min_depth=min_depth)
    width, height = size
    pix, chosen = nearest_per_pixel(uv, depth, size)
    depth_map = np.zeros(height * width, dtype=np.float32)
    depth_map[pix] = depth[chosen]
    index_map = np.full(height * width, -1, dtype=np.int64)
    index_map[pix] = index[chosen]
    return ProjectedLidar(
        uv=uv, depth=depth, depth_map=depth_map.reshape(height, width), point_index=index,
        index_map=index_map.reshape(height, width),
    )
