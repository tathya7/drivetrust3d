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


def distort(xy: np.ndarray, d: np.ndarray) -> np.ndarray:
    """Brown-Conrady distortion of normalised coordinates, as in Waymo's camera calibration."""
    k1, k2, p1, p2, k3 = d
    x, y = xy[:, 0], xy[:, 1]
    r2 = x * x + y * y
    radial = 1 + k1 * r2 + k2 * r2**2 + k3 * r2**3
    return np.stack([x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x * x),
                     y * radial + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y], 1)


def to_pixels(cam: WaymoCamera, p_cam: np.ndarray) -> np.ndarray:
    """Full-resolution pixels of OpenCV camera-frame points, with lens distortion."""
    xy = distort(p_cam[:, :2] / p_cam[:, 2:3], cam.distortion)
    K = cam.intrinsics
    return np.stack([K[0, 0] * xy[:, 0] + K[0, 2], K[1, 1] * xy[:, 1] + K[1, 2]], 1)


def rolling_shutter_pixels(cam: WaymoCamera, points_global: np.ndarray, iters: int = 5) -> np.ndarray:
    """Project with the pose at each pixel's own exposure time (fixed-point iteration).

    Agrees with Waymo's own projection to a median of 1.4-1.8 px at full resolution
    (scripts/check_waymo_projection.py). Used for points Waymo did not project, such as
    returns from neighbouring sweeps.
    """
    uv = np.full((len(points_global), 2), [cam.width / 2, cam.height / 2])
    for _ in range(iters):
        uv = to_pixels(cam, cam.points_in_camera(points_global, uv))
    return uv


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


def project_global_points(
    camera: WaymoCamera,
    points_global: np.ndarray,
    min_depth: float = 1.0,
    image_size: Optional[Size] = None,
):
    """(uv, depth, index) of world points that land in the image, with our rolling-shutter
    projection: for points Waymo did not project, such as returns from other sweeps.

    uv is at image_size (default full resolution) with the same pixel-centre rescale as
    project_waymo_lidar.
    """
    full_w, full_h = camera.width, camera.height
    # Cheap pre-filter with the mid-readout pose and no distortion: in front, and near the
    # image (the distortion polynomial is only valid near the field of view, so far-off points
    # must not reach it).
    p = transform_points(np.linalg.inv(camera.cam_to_global), points_global)
    front = p[:, 2] > min_depth
    uv0 = np.full((len(p), 2), -1e9)
    K = camera.intrinsics
    uv0[front] = (p[front] @ K.T)[:, :2] / p[front, 2:3]
    margin = 0.1 * full_w
    near = front & (uv0[:, 0] > -margin) & (uv0[:, 0] < full_w + margin) & (uv0[:, 1] > -margin) & (uv0[:, 1] < full_h + margin)
    index = np.flatnonzero(near)
    uv = rolling_shutter_pixels(camera, points_global[index])
    depth = camera.points_in_camera(points_global[index], uv)[:, 2]

    width, height = image_size or (full_w, full_h)
    sx, sy = width / full_w, height / full_h
    uv = np.stack([(uv[:, 0] + 0.5) * sx - 0.5, (uv[:, 1] + 0.5) * sy - 0.5], 1)
    col, row = np.floor(uv[:, 0] + 0.5), np.floor(uv[:, 1] + 0.5)
    keep = (depth > min_depth) & (col >= 0) & (col < width) & (row >= 0) & (row < height)
    return uv[keep], depth[keep], index[keep]
