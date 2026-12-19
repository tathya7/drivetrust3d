"""Sparse LiDAR depth for Waymo cameras: Waymo's pixel, our rolling-shutter depth.

Waymo's images have a rolling shutter (columns read right to left over about 44 ms) and lens
distortion. A single-pose pinhole projection lands up to 50 px off at full resolution on near
points when the car drives at 18 m/s, so the pixel of each return comes from Waymo's own
projection (lidar_camera_projection), which models both. The depth is the point's z in the
camera frame at the moment its column was exposed. Reproducing Waymo's pixels with that same
timing model agrees to a median of 1.4 px (scripts/check_waymo_projection.py), which is the
check that the timing, and so the depth, is right.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from drivetrust3d.data.waymo import WaymoCamera, WaymoLidar
from drivetrust3d.geometry import Size, transform_points
from drivetrust3d.gt.lidar_projection import ProjectedLidar, nearest_per_pixel


def waymo_pixels(lidar: WaymoLidar, projection: np.ndarray, camera_id: int) -> np.ndarray:
    """(N, 2) full-resolution pixel of each LiDAR point in one camera, NaN where it misses.

    projection: (H, W, 6) range image of Waymo's projection: camera, x, y for up to two cameras.
    """
    rows, cols = lidar.pixel.T
    pr = projection[rows, cols]
    uv = np.full((len(rows), 2), np.nan)
    for slot in (0, 3):
        hit = pr[:, slot] == camera_id
        uv[hit] = pr[hit, slot + 1:slot + 3]
    return uv


def project_waymo_lidar(
    lidar: WaymoLidar,
    camera: WaymoCamera,
    projection: np.ndarray,
    min_depth: float = 1.0,
    image_size: Optional[Size] = None,
) -> ProjectedLidar:
    """Like project_lidar for nuScenes: sparse depth at the camera's resolution or image_size."""
    uv_all = waymo_pixels(lidar, projection, camera.camera_id)
    index = np.flatnonzero(~np.isnan(uv_all[:, 0]))
    uv = uv_all[index]
    depth = camera.points_in_camera(transform_points(lidar.lidar_to_global, lidar.points[index]), uv)[:, 2]

    width, height = image_size or (camera.width, camera.height)
    sx, sy = width / camera.width, height / camera.height
    uv = np.stack([(uv[:, 0] + 0.5) * sx - 0.5, (uv[:, 1] + 0.5) * sy - 0.5], 1)
    col, row = np.floor(uv[:, 0] + 0.5), np.floor(uv[:, 1] + 0.5)
    keep = (depth > min_depth) & (col >= 0) & (col < width) & (row >= 0) & (row < height)
    uv, depth, index = uv[keep], depth[keep], index[keep]

    pix, chosen = nearest_per_pixel(uv, depth, (width, height))
    depth_map = np.zeros(height * width, dtype=np.float32)
    depth_map[pix] = depth[chosen]
    index_map = np.full(height * width, -1, dtype=np.int64)
    index_map[pix] = index[chosen]
    return ProjectedLidar(uv=uv, depth=depth, depth_map=depth_map.reshape(height, width),
                          point_index=index, index_map=index_map.reshape(height, width))
