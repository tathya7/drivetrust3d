"""Denser ground truth: LiDAR returns from neighbouring sweeps, on static surfaces only.

One sweep leaves most pixels empty (32 beams on nuScenes). Sweeps from about a second before
and after, moved into the world frame with their own ego poses, fill in static surfaces that
the car saw from nearby positions. Three things would make those added depths wrong, and each
is removed:

- Moving objects were elsewhere at the other sweep's time: points inside any box that moves,
  or whose speed is unknown, are dropped (box grown by BOX_MARGIN), and so are points inside
  a box that moves at the current time.
- The ego car's own body, which the LiDAR may hit, is at a different world position in each
  sweep: returns within EGO_RADIUS of the sensor are dropped from the added sweeps.
- A surface seen from another position can be hidden from the current one, e.g. a wall
  behind a parked car. The current sweep is the reference: in its own range image (beam x
  azimuth), an added point is hidden when the beams just above and just below its direction
  both hit something clearly nearer (visible_from). A direction a beam saw nothing in (sky,
  glass) does not hide anything.

Added depths never replace the current sweep's: they only fill pixels it left empty, so the
pixels and depths of single-sweep ground truth are unchanged. scripts/check_accumulated_gt.py
measures the added depths against the current sweep where both exist.
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

from drivetrust3d.data.nuscenes import Box3D
from drivetrust3d.gt.motion import MOVING_SPEED, points_in_box

BOX_MARGIN = 0.3  # metres added around boxes before dropping points: boxes are drawn tight
EGO_RADIUS = 3.0  # metres, horizontal, around the LiDAR: the ego car's body and roof rack
OCCLUSION_REL = 0.05  # an added point is hidden if both bounding beams are nearer by this ratio
OCCLUSION_ABS = 0.5  # ... and by this many metres
AZIMUTH_HALF_WINDOW_DEG = 0.5  # azimuth neighbourhood searched in each bounding beam


def moving_or_unknown(box: Box3D, moving_speed: float = MOVING_SPEED) -> bool:
    speed = box.speed
    return not np.isfinite(speed) or speed > moving_speed


def static_mask(points_global: np.ndarray, boxes: Sequence[Box3D], margin: float = BOX_MARGIN) -> np.ndarray:
    """(N,) bool: points outside every box that moves (or whose speed is unknown)."""
    keep = np.ones(len(points_global), dtype=bool)
    for box in boxes:
        if moving_or_unknown(box):
            keep &= ~points_in_box(points_global, box, margin)
    return keep


def outside_ego(points_sensor: np.ndarray, radius: float = EGO_RADIUS) -> np.ndarray:
    return np.hypot(points_sensor[:, 0], points_sensor[:, 1]) > radius


def _spherical(points: np.ndarray):
    r = np.linalg.norm(points, axis=1)
    az = np.arctan2(points[:, 1], points[:, 0])
    el = np.arcsin(np.clip(points[:, 2] / np.maximum(r, 1e-9), -1, 1))
    return r, az, el


def visible_from(
    reference_sensor: np.ndarray,
    reference_beam: np.ndarray,
    query_sensor: np.ndarray,
    n_azimuth: int = 1800,
    rel: float = OCCLUSION_REL,
    abs_m: float = OCCLUSION_ABS,
    half_window_deg: float = AZIMUTH_HALF_WINDOW_DEG,
) -> np.ndarray:
    """(M,) bool: which query points the reference sweep does not show to be hidden.

    reference_sensor: (N, 3) the current sweep in its sensor frame; reference_beam: (N,) its
    beam (laser ring) index. query_sensor: (M, 3) added points in the same sensor frame.
    """
    r, az, el = _spherical(reference_sensor)
    beams = np.unique(reference_beam)
    beam_el = np.array([np.median(el[reference_beam == b]) for b in beams])
    order = np.argsort(beam_el)
    beam_el = beam_el[order]
    row_of_beam = np.empty(beams.max() + 1, dtype=np.int64)
    row_of_beam[beams[order]] = np.arange(len(beams))

    bin_of = lambda a: ((a + np.pi) / (2 * np.pi) * n_azimuth).astype(np.int64) % n_azimuth  # noqa: E731
    image = np.full((len(beams), n_azimuth), np.inf)
    np.minimum.at(image, (row_of_beam[reference_beam], bin_of(az)), r)
    # Nearest return within +-half_window of each azimuth bin, per beam.
    k = max(1, int(np.ceil(np.radians(half_window_deg) / (2 * np.pi / n_azimuth))))
    near = image.copy()
    for s in range(1, k + 1):
        near = np.minimum(near, np.minimum(np.roll(image, s, 1), np.roll(image, -s, 1)))

    qr, qaz, qel = _spherical(query_sensor)
    above = np.searchsorted(beam_el, qel)  # first beam at or above the query's elevation
    below = above - 1
    col = bin_of(qaz)
    r_above = np.where(above < len(beam_el), near[np.minimum(above, len(beam_el) - 1), col], np.inf)
    r_below = np.where(below >= 0, near[np.maximum(below, 0), col], np.inf)
    # Outside the beam fan only one neighbour exists; there, that one decides.
    bound = np.where(above >= len(beam_el), r_below, np.where(below < 0, r_above, np.maximum(r_above, r_below)))
    return ~(qr > bound * (1 + rel) + abs_m)


def fill_empty(depth_map: np.ndarray, uv: np.ndarray, depth: np.ndarray):
    """Nearest added point per pixel, only where depth_map is empty.

    Returns (flat pixel index, row into uv/depth) like nearest_per_pixel.
    """
    from drivetrust3d.gt.lidar_projection import nearest_per_pixel

    h, w = depth_map.shape
    if len(uv) == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    pix, chosen = nearest_per_pixel(uv, depth, (w, h))
    empty = depth_map.reshape(-1)[pix] == 0
    return pix[empty], chosen[empty]


def accumulate_static(
    current_sensor: np.ndarray,
    current_beam: np.ndarray,
    current_boxes: Sequence[Box3D],
    global_to_current_sensor: np.ndarray,
    neighbours: Sequence[tuple],
    n_azimuth: int = 1800,
    occlusion_filter: bool = True,
    register: bool = False,
    registrations: Optional[list] = None,
) -> np.ndarray:
    """(M, 3) world points from neighbouring sweeps that can fill in the current one.

    neighbours: (points_global, points_sensor, boxes) per neighbouring sweep, each in its own
    sweep's sensor frame and with its own boxes. Keeps static points outside the ego body,
    outside boxes moving now, and not hidden in the current sweep's range image.
    register: refine each neighbour's pose by ICP against the current sweep's static points
    (drivetrust3d/gt/registration.py); each result is appended to `registrations` if given.
    """
    from drivetrust3d.geometry import transform_points

    sensor_to_global = np.linalg.inv(global_to_current_sensor)
    if register:
        from drivetrust3d.gt.registration import icp_point_to_plane

        cur_global = transform_points(sensor_to_global, current_sensor)
        target = current_sensor[outside_ego(current_sensor) & static_mask(cur_global, current_boxes)]
    parts = []
    for g, s, b in neighbours:
        g = g[outside_ego(s) & static_mask(g, b)]
        if register and len(g):
            reg = icp_point_to_plane(transform_points(global_to_current_sensor, g), target)
            g = transform_points(sensor_to_global @ reg.transform @ global_to_current_sensor, g)
            if registrations is not None:
                registrations.append(reg)
        parts.append(g)
    pts = np.concatenate(parts) if parts else np.zeros((0, 3))
    pts = pts[static_mask(pts, current_boxes)]
    if len(pts) == 0 or not occlusion_filter:
        return pts
    vis = visible_from(current_sensor, current_beam, transform_points(global_to_current_sensor, pts), n_azimuth)
    return pts[vis]
