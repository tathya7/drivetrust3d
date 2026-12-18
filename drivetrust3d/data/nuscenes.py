"""Minimal nuScenes loader: cameras, calibration, ego poses and LiDAR for one keyframe.

Reads the JSON tables directly, so it needs only numpy and Pillow (the official
nuscenes-devkit is not required). Frames:

- sensor frame: camera is x right, y down, z forward; LiDAR is x right, y forward, z up
- ego frame:    the car at that sensor's own timestamp (x forward, y left, z up)
- global frame: the map

Cameras and the LiDAR fire at slightly different times, and each sample_data record has its
own ego pose. Going sensor -> ego -> global -> ego' -> sensor' through those poses is what
compensates for the car's own motion between the two timestamps.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Union

import numpy as np

from drivetrust3d.geometry import make_transform

CAMERA_CHANNELS = (
    "CAM_FRONT_LEFT",
    "CAM_FRONT",
    "CAM_FRONT_RIGHT",
    "CAM_BACK_LEFT",
    "CAM_BACK",
    "CAM_BACK_RIGHT",
)
LIDAR_CHANNEL = "LIDAR_TOP"

_TABLES = (
    "scene", "sample", "sample_data", "calibrated_sensor", "sensor", "ego_pose", "log",
    "sample_annotation", "instance", "category",
)
MAX_VELOCITY_TIME_GAP_S = 1.5  # as in nuscenes-devkit: no velocity across longer annotation gaps


@dataclass(frozen=True)
class CameraFrame:
    """One camera image with everything needed to project into it."""

    channel: str
    image_path: Path
    intrinsics: np.ndarray  # 3x3, for the full-resolution image
    width: int
    height: int
    cam_to_ego: np.ndarray  # 4x4 extrinsics
    ego_to_global: np.ndarray  # 4x4 ego pose at this camera's timestamp
    timestamp: int  # microseconds

    @property
    def cam_to_global(self) -> np.ndarray:
        return self.ego_to_global @ self.cam_to_ego

    def load_image(self) -> np.ndarray:
        """(H, W, 3) uint8 RGB."""
        from PIL import Image

        with Image.open(self.image_path) as img:
            return np.asarray(img.convert("RGB"))


@dataclass(frozen=True)
class LidarSweep:
    """One LiDAR sweep with its extrinsics and ego pose."""

    path: Path
    lidar_to_ego: np.ndarray
    ego_to_global: np.ndarray
    timestamp: int  # microseconds

    @property
    def lidar_to_global(self) -> np.ndarray:
        return self.ego_to_global @ self.lidar_to_ego

    def load_raw(self) -> np.ndarray:
        """(N, 5) float32: x, y, z, intensity, ring index, in the LiDAR frame."""
        return np.fromfile(self.path, dtype=np.float32).reshape(-1, 5)

    def load_points(self) -> np.ndarray:
        """(N, 3) xyz in the LiDAR frame, metres."""
        return self.load_raw()[:, :3].astype(np.float64)


@dataclass(frozen=True)
class Box3D:
    """An annotated 3D box at a keyframe, in the global frame."""

    token: str
    instance_token: str
    category: str  # e.g. "vehicle.car", "human.pedestrian.adult"
    center: np.ndarray  # (3,) metres
    size_wlh: np.ndarray  # (3,) width, length, height in metres
    rotation: np.ndarray  # (4,) quaternion [w, x, y, z]; the box's x axis points along its length
    velocity: np.ndarray  # (3,) m/s from neighbouring annotations; NaN if the object is seen only once

    @property
    def speed(self) -> float:
        """Ground-plane speed in m/s (NaN if unknown)."""
        return float(np.hypot(self.velocity[0], self.velocity[1]))


@dataclass(frozen=True)
class Sample:
    """A keyframe: six synchronised-ish camera images and the LiDAR sweep they belong to."""

    token: str
    scene_name: str
    timestamp: int
    cameras: Dict[str, CameraFrame]
    lidar: LidarSweep


class NuScenes:
    """Index over a nuScenes release (v1.0-mini, v1.0-trainval, ...).

    Example:
        nusc = NuScenes("data/nuscenes")
        token = nusc.scene_sample_tokens("scene-0061")[0]
        sample = nusc.get_sample(token)
        sample.cameras["CAM_FRONT"].load_image()
    """

    def __init__(self, dataroot: Union[str, Path], version: str = "v1.0-mini"):
        self.dataroot = Path(dataroot)
        self.version = version
        table_dir = self.dataroot / version
        if not table_dir.is_dir():
            raise FileNotFoundError(
                f"No nuScenes tables at {table_dir}. Download nuScenes {version} from "
                "https://www.nuscenes.org/nuscenes#download and extract it so that "
                f"{table_dir} and {self.dataroot / 'samples'} exist."
            )
        self._t: Dict[str, Dict[str, dict]] = {}
        for name in _TABLES:
            with open(table_dir / f"{name}.json") as f:
                self._t[name] = {rec["token"]: rec for rec in json.load(f)}

        # calibrated_sensor -> channel, and keyframe sample -> {channel: sample_data token}.
        self._channel_of = {
            cs_token: self._t["sensor"][cs["sensor_token"]]["channel"]
            for cs_token, cs in self._t["calibrated_sensor"].items()
        }
        self._keyframe_data: Dict[str, Dict[str, str]] = {}
        for sd in self._t["sample_data"].values():
            if sd["is_key_frame"]:
                channel = self._channel_of[sd["calibrated_sensor_token"]]
                self._keyframe_data.setdefault(sd["sample_token"], {})[channel] = sd["token"]

        self._scene_by_name = {s["name"]: s for s in self._t["scene"].values()}
        self._annotations_by_sample: Dict[str, List[dict]] = {}
        for ann in self._t["sample_annotation"].values():
            self._annotations_by_sample.setdefault(ann["sample_token"], []).append(ann)

    # ---- scenes -------------------------------------------------------------------------

    @property
    def scene_names(self) -> List[str]:
        return sorted(self._scene_by_name)

    def scene(self, name: str) -> dict:
        try:
            return self._scene_by_name[name]
        except KeyError:
            raise KeyError(f"Unknown scene {name!r}; have {self.scene_names}") from None

    def scene_conditions(self, name: str) -> Dict[str, bool]:
        """Night and rain flags, read from the free-text scene description as is standard for nuScenes."""
        desc = self.scene(name)["description"].lower()
        return {"night": "night" in desc, "rain": "rain" in desc}

    def scene_location(self, name: str) -> str:
        return self._t["log"][self.scene(name)["log_token"]]["location"]

    def scene_sample_tokens(self, name: str) -> List[str]:
        """Keyframe tokens of a scene in time order (2 Hz)."""
        tokens = []
        token = self.scene(name)["first_sample_token"]
        while token:
            tokens.append(token)
            token = self._t["sample"][token]["next"]
        return tokens

    # ---- samples ------------------------------------------------------------------------

    def get_sample(self, token: str) -> Sample:
        rec = self._t["sample"][token]
        data = self._keyframe_data.get(token, {})
        missing = [c for c in (*CAMERA_CHANNELS, LIDAR_CHANNEL) if c not in data]
        if missing:
            raise ValueError(f"Sample {token} has no keyframe data for {missing}")
        scene_name = self._t["scene"][rec["scene_token"]]["name"]
        return Sample(
            token=token,
            scene_name=scene_name,
            timestamp=rec["timestamp"],
            cameras={c: self._camera_frame(data[c]) for c in CAMERA_CHANNELS},
            lidar=self._lidar_sweep(data[LIDAR_CHANNEL]),
        )

    def annotations(self, sample_token: str) -> List[Box3D]:
        """All annotated boxes of a keyframe (annotations exist only on keyframes)."""
        return [self._box(a) for a in self._annotations_by_sample.get(sample_token, [])]

    def _box(self, ann: dict) -> Box3D:
        instance = self._t["instance"][ann["instance_token"]]
        return Box3D(
            token=ann["token"],
            instance_token=ann["instance_token"],
            category=self._t["category"][instance["category_token"]]["name"],
            center=np.asarray(ann["translation"], dtype=np.float64),
            size_wlh=np.asarray(ann["size"], dtype=np.float64),
            rotation=np.asarray(ann["rotation"], dtype=np.float64),
            velocity=self._box_velocity(ann),
        )

    def _box_velocity(self, ann: dict) -> np.ndarray:
        """Velocity by finite difference over the previous and next annotation, as nuscenes-devkit does."""
        anns = self._t["sample_annotation"]
        has_prev, has_next = bool(ann["prev"]), bool(ann["next"])
        if not (has_prev or has_next):
            return np.full(3, np.nan)
        first = anns[ann["prev"]] if has_prev else ann
        last = anns[ann["next"]] if has_next else ann
        dt = 1e-6 * (self._t["sample"][last["sample_token"]]["timestamp"]
                     - self._t["sample"][first["sample_token"]]["timestamp"])
        max_dt = MAX_VELOCITY_TIME_GAP_S * (2 if has_prev and has_next else 1)
        if dt <= 0 or dt > max_dt:
            return np.full(3, np.nan)
        return (np.asarray(last["translation"]) - np.asarray(first["translation"])) / dt

    def _poses(self, sd: dict):
        cs = self._t["calibrated_sensor"][sd["calibrated_sensor_token"]]
        ego = self._t["ego_pose"][sd["ego_pose_token"]]
        sensor_to_ego = make_transform(cs["rotation"], cs["translation"])
        ego_to_global = make_transform(ego["rotation"], ego["translation"])
        return cs, sensor_to_ego, ego_to_global

    def _camera_frame(self, sd_token: str) -> CameraFrame:
        sd = self._t["sample_data"][sd_token]
        cs, cam_to_ego, ego_to_global = self._poses(sd)
        return CameraFrame(
            channel=self._channel_of[sd["calibrated_sensor_token"]],
            image_path=self.dataroot / sd["filename"],
            intrinsics=np.asarray(cs["camera_intrinsic"], dtype=np.float64),
            width=int(sd["width"]),
            height=int(sd["height"]),
            cam_to_ego=cam_to_ego,
            ego_to_global=ego_to_global,
            timestamp=sd["timestamp"],
        )

    def _lidar_sweep(self, sd_token: str) -> LidarSweep:
        sd = self._t["sample_data"][sd_token]
        _, lidar_to_ego, ego_to_global = self._poses(sd)
        return LidarSweep(
            path=self.dataroot / sd["filename"],
            lidar_to_ego=lidar_to_ego,
            ego_to_global=ego_to_global,
            timestamp=sd["timestamp"],
        )
