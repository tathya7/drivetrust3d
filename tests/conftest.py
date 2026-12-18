"""A tiny synthetic nuScenes release with known geometry, so tests run without the real data.

Layout of the fake rig (ego frame: x forward, y left, z up):
- LIDAR_TOP at (0, 0, 1.8), axes aligned with the ego frame.
- Six cameras at (1, 0, 1.8), each looking horizontally at a yaw angle (CAM_FRONT at 0 deg).
- Images are 200x100 with f = 100 px, principal point (100, 50).
- The car moves 1 m forward between the LiDAR and camera timestamps, so a point 20 m ahead
  of the LiDAR is 18 m in front of CAM_FRONT (19 m to the car, minus the 1 m camera offset).
- Annotations: a car box around the point ahead in both keyframes, moving 10 m in 1 s with
  the ego car; a pedestrian box around the point behind, annotated once (velocity unknown).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from drivetrust3d.data.nuscenes import CAMERA_CHANNELS, LIDAR_CHANNEL
from drivetrust3d.geometry import rotation_to_quaternion

VERSION = "v1.0-fake"
WIDTH, HEIGHT, FOCAL = 200, 100, 100.0
CAMERA_YAW_DEG = {
    "CAM_FRONT_LEFT": 55, "CAM_FRONT": 0, "CAM_FRONT_RIGHT": -55,
    "CAM_BACK_LEFT": 110, "CAM_BACK": 180, "CAM_BACK_RIGHT": -110,
}
# Camera axes (x right, y down, z forward) expressed in the ego frame for a forward-looking camera.
FORWARD_CAM_TO_EGO = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], dtype=float)
EGO_YAW_DEG = 30.0
EGO_START = np.array([100.0, 200.0, 0.0])
LIDAR_POINTS = np.array(
    [
        [20.0, 0.0, 0.0, 1.0, 0.0],  # straight ahead -> CAM_FRONT centre, depth 18
        [-20.0, 0.0, 0.0, 1.0, 0.0],  # straight behind -> CAM_BACK centre, depth 20
        [0.5, 0.0, 0.0, 1.0, 0.0],  # behind CAM_FRONT's own position -> nowhere
    ],
    dtype=np.float32,
)


def rot_z(deg: float) -> np.ndarray:
    a = np.deg2rad(deg)
    return np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])


def _write_dataset(root: Path) -> None:
    from PIL import Image

    tables = {name: [] for name in
              ("scene", "sample", "sample_data", "calibrated_sensor", "sensor", "ego_pose", "log",
                   "sample_annotation", "instance", "category")}
    tables["category"] += [{"token": "cat-car", "name": "vehicle.car"},
                           {"token": "cat-ped", "name": "human.pedestrian.adult"}]
    tables["instance"] += [{"token": "inst-car", "category_token": "cat-car"},
                           {"token": "inst-ped", "category_token": "cat-ped"}]
    tables["log"].append({"token": "log0", "location": "fake-city"})
    tables["scene"].append({
        "token": "scene0", "name": "scene-0001", "description": "Night, rain, parked cars",
        "log_token": "log0", "first_sample_token": "s0", "last_sample_token": "s1", "nbr_samples": 2,
    })
    heading = rot_z(EGO_YAW_DEG)

    cs_token = {}
    for channel in (*CAMERA_CHANNELS, LIDAR_CHANNEL):
        tables["sensor"].append({"token": f"sensor-{channel}", "channel": channel,
                                 "modality": "lidar" if channel == LIDAR_CHANNEL else "camera"})
        if channel == LIDAR_CHANNEL:
            rotation, translation, K = np.eye(3), [0.0, 0.0, 1.8], []
        else:
            rotation = rot_z(CAMERA_YAW_DEG[channel]) @ FORWARD_CAM_TO_EGO
            translation = (rot_z(CAMERA_YAW_DEG[channel]) @ [1.0, 0.0, 0.0] + [0, 0, 1.8]).tolist()
            K = [[FOCAL, 0, WIDTH / 2], [0, FOCAL, HEIGHT / 2], [0, 0, 1]]
        cs_token[channel] = f"cs-{channel}"
        tables["calibrated_sensor"].append({
            "token": cs_token[channel], "sensor_token": f"sensor-{channel}",
            "rotation": rotation_to_quaternion(rotation).tolist(), "translation": translation,
            "camera_intrinsic": K,
        })

    for i, sample_token in enumerate(("s0", "s1")):
        t0 = 1_000_000 * (i + 1)
        tables["sample"].append({
            "token": sample_token, "scene_token": "scene0", "timestamp": t0,
            "prev": "s0" if i == 1 else "", "next": "s1" if i == 0 else "",
        })
        lidar_pos = EGO_START + heading @ [10.0 * i, 0, 0]
        camera_pos = lidar_pos + heading @ [1.0, 0, 0]  # the car moved 1 m between the two sensors
        for channel in (*CAMERA_CHANNELS, LIDAR_CHANNEL):
            is_lidar = channel == LIDAR_CHANNEL
            sd_token = f"sd-{sample_token}-{channel}"
            ego_token = f"ego-{sd_token}"
            tables["ego_pose"].append({
                "token": ego_token, "timestamp": t0,
                "rotation": rotation_to_quaternion(heading).tolist(),
                "translation": (lidar_pos if is_lidar else camera_pos).tolist(),
            })
            filename = f"samples/{channel}/{sample_token}." + ("pcd.bin" if is_lidar else "jpg")
            tables["sample_data"].append({
                "token": sd_token, "sample_token": sample_token, "ego_pose_token": ego_token,
                "calibrated_sensor_token": cs_token[channel], "timestamp": t0 + (0 if is_lidar else 25_000),
                "fileformat": "pcd" if is_lidar else "jpg", "is_key_frame": True,
                "height": 0 if is_lidar else HEIGHT, "width": 0 if is_lidar else WIDTH,
                "filename": filename, "prev": "", "next": "",
            })
            path = root / filename
            path.parent.mkdir(parents=True, exist_ok=True)
            if is_lidar:
                LIDAR_POINTS.tofile(path)
            else:
                Image.new("RGB", (WIDTH, HEIGHT), (90, 90, 90)).save(path)
        heading_q = rotation_to_quaternion(heading).tolist()
        tables["sample_annotation"].append({
            "token": f"ann-car-{sample_token}", "sample_token": sample_token, "instance_token": "inst-car",
            "translation": (lidar_pos + heading @ [20.0, 0, 1.8]).tolist(), "size": [2.0, 4.0, 2.0],
            "rotation": heading_q, "prev": "ann-car-s0" if i == 1 else "", "next": "ann-car-s1" if i == 0 else "",
        })
        if i == 0:
            tables["sample_annotation"].append({
                "token": "ann-ped-s0", "sample_token": sample_token, "instance_token": "inst-ped",
                "translation": (lidar_pos + heading @ [-20.0, 0, 1.8]).tolist(), "size": [0.6, 0.6, 1.8],
                "rotation": heading_q, "prev": "", "next": "",
            })
        # A non-keyframe LiDAR sweep, which the keyframe index must ignore.
        tables["sample_data"].append({
            "token": f"sweep-{sample_token}", "sample_token": sample_token,
            "ego_pose_token": f"ego-sd-{sample_token}-{LIDAR_CHANNEL}",
            "calibrated_sensor_token": cs_token[LIDAR_CHANNEL], "timestamp": t0 + 50_000,
            "fileformat": "pcd", "is_key_frame": False, "height": 0, "width": 0,
            "filename": "sweeps/LIDAR_TOP/unused.pcd.bin", "prev": "", "next": "",
        })

    (root / VERSION).mkdir(parents=True)
    for name, records in tables.items():
        (root / VERSION / f"{name}.json").write_text(json.dumps(records))


@pytest.fixture(scope="session")
def fake_nuscenes_root(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("nuscenes")
    _write_dataset(root)
    return root


@pytest.fixture(scope="session")
def fake_nuscenes(fake_nuscenes_root):
    from drivetrust3d.data.nuscenes import NuScenes

    return NuScenes(fake_nuscenes_root, VERSION)
