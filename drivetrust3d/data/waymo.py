"""Waymo Open Dataset v2 (modular parquet) loader: 5 cameras, top LiDAR, poses and 3D boxes.

Layout, as downloaded from gs://waymo_open_dataset_v_2_0_1/<split>/<component>/<segment>.parquet:

    data/waymo/v2.0.1/validation/
        camera_image/  camera_calibration/  lidar/  lidar_calibration/  lidar_pose/
        vehicle_pose/  lidar_box/  stats/  lidar_camera_projection/

A segment is 20 s at 10 Hz (about 198 frames). Every frame has one image per camera and one
sweep per LiDAR, keyed by the frame timestamp, like a nuScenes keyframe.

Conventions, converted on load so the rest of the code sees what it sees for nuScenes:
- Waymo's camera frame is x forward, y left, z up. ``WaymoCamera.cam_to_ego`` maps an OpenCV
  camera frame (x right, y down, z forward) to the vehicle frame, so camera-frame z is depth.
- LiDAR points come back in the vehicle frame at the frame timestamp. The top LiDAR spins for
  0.1 s while the car moves; each return is placed with the vehicle pose at the time it was
  measured (the lidar_pose component), then brought into the frame's vehicle frame, as Waymo's
  own range_image_utils does. ``WaymoLidar.lidar_to_global`` is that frame's vehicle pose.
- Images keep Waymo's lens distortion and a rolling shutter: each camera reads its columns out
  right to left over about 44 ms, in which the car can move close to a metre. Ground truth
  therefore takes each LiDAR return's pixel from Waymo's own projection (the
  lidar_camera_projection component, which models both), and its depth from the camera pose at
  the moment that pixel's column was exposed (``WaymoCamera.points_in_camera``). See
  drivetrust3d/gt/waymo_projection.py and scripts/check_waymo_projection.py.
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from drivetrust3d.data.nuscenes import Box3D
from drivetrust3d.geometry import rotation_to_quaternion

CAMERA_NAMES = {1: "FRONT", 2: "FRONT_LEFT", 3: "FRONT_RIGHT", 4: "SIDE_LEFT", 5: "SIDE_RIGHT"}
CAMERA_ORDER = ("FRONT_LEFT", "FRONT", "FRONT_RIGHT", "SIDE_LEFT", "SIDE_RIGHT")
TOP_LIDAR = 1
BOX_TYPES = {0: "unknown", 1: "vehicle", 2: "pedestrian", 3: "sign", 4: "cyclist"}

# OpenCV camera axes expressed in Waymo camera axes: x_w = z_cv, y_w = -x_cv, z_w = -y_cv.
WAYMO_FROM_OPENCV = np.array([
    [0.0, 0.0, 1.0, 0.0],
    [-1.0, 0.0, 0.0, 0.0],
    [0.0, -1.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
])


def _col(component: str, field: str) -> str:
    return f"[{component}].{field}"


def _mat(values) -> np.ndarray:
    return np.asarray(values, dtype=np.float64).reshape(4, 4)


def rotation_from_rpy(roll: np.ndarray, pitch: np.ndarray, yaw: np.ndarray) -> np.ndarray:
    """(..., 3, 3) rotation Rz(yaw) @ Ry(pitch) @ Rx(roll), Waymo's convention."""
    cr, sr, cp, sp, cy, sy = np.cos(roll), np.sin(roll), np.cos(pitch), np.sin(pitch), np.cos(yaw), np.sin(yaw)
    return np.stack([
        np.stack([cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr], -1),
        np.stack([sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr], -1),
        np.stack([-sp, cp * sr, cp * cr], -1),
    ], -2)


def range_image_to_points(
    range_image: np.ndarray,
    extrinsic: np.ndarray,
    inclinations: np.ndarray,
    pixel_pose: Optional[np.ndarray] = None,
    frame_pose: Optional[np.ndarray] = None,
) -> np.ndarray:
    """(H, W, 3) vehicle-frame points from an (H, W) range image; rows with range <= 0 are invalid.

    inclinations: (H,) beam inclinations, lowest first as stored in the calibration (row 0 of the
        range image is the highest beam, so they are reversed here).
    pixel_pose: optional (H, W, 6) roll, pitch, yaw, x, y, z: world_from_vehicle when each
        return was measured. With frame_pose (world_from_vehicle at the frame timestamp), each
        point is moved into the vehicle frame at the frame timestamp.
    """
    h, w = range_image.shape
    incl = np.asarray(inclinations, dtype=np.float64)[::-1][:, None]
    az_correction = np.arctan2(extrinsic[1, 0], extrinsic[0, 0])
    ratios = (w - np.arange(w) - 0.5) / w
    azimuth = ((ratios * 2.0 - 1.0) * np.pi - az_correction)[None, :]
    r = range_image.astype(np.float64)
    pts = np.stack([np.cos(azimuth) * np.cos(incl) * r,
                    np.sin(azimuth) * np.cos(incl) * r,
                    np.broadcast_to(np.sin(incl), (h, w)) * r], -1)
    pts = pts @ extrinsic[:3, :3].T + extrinsic[:3, 3]
    if pixel_pose is not None:
        rot = rotation_from_rpy(pixel_pose[..., 0], pixel_pose[..., 1], pixel_pose[..., 2])
        pts = np.einsum("hwij,hwj->hwi", rot, pts) + pixel_pose[..., 3:6]
        world_to_vehicle = np.linalg.inv(frame_pose)
        pts = pts @ world_to_vehicle[:3, :3].T + world_to_vehicle[:3, 3]
    return pts


@dataclass(frozen=True)
class WaymoCamera:
    """One camera image; the same fields project_lidar uses on a nuScenes CameraFrame."""

    channel: str
    camera_id: int  # Waymo's camera_name enum, as used by lidar_camera_projection
    intrinsics: np.ndarray  # 3x3 pinhole part of the calibration, full resolution
    distortion: np.ndarray  # k1, k2, p1, p2, k3
    width: int
    height: int
    cam_to_ego: np.ndarray  # OpenCV camera frame -> vehicle frame
    ego_to_global: np.ndarray  # vehicle pose at pose_time
    timestamp: int  # frame timestamp, microseconds
    jpeg: bytes
    # Rolling shutter: times in seconds; velocities of the vehicle in the world frame.
    readout: int  # 1 top-to-bottom, 2 left-to-right, 3 bottom-to-top, 4 right-to-left, 5 global
    pose_time: float
    trigger_time: float
    readout_done_time: float
    shutter: float
    linear_velocity: np.ndarray  # (3,) m/s
    angular_velocity: np.ndarray  # (3,) rad/s

    @property
    def cam_to_global(self) -> np.ndarray:
        """Camera pose at pose_time (about mid-readout); ignores the rolling shutter."""
        return self.ego_to_global @ self.cam_to_ego

    def pixel_times(self, uv: np.ndarray) -> np.ndarray:
        """(N,) exposure-centre time, seconds, of the line holding each full-resolution pixel."""
        u, v = uv[:, 0], uv[:, 1]
        line = {1: v / (self.height - 1), 2: u / (self.width - 1),
                3: 1 - v / (self.height - 1), 4: 1 - u / (self.width - 1)}.get(self.readout)
        start = self.trigger_time + self.shutter / 2
        if line is None:  # global shutter
            return np.full(len(uv), start)
        span = self.readout_done_time - self.trigger_time - self.shutter
        return start + np.clip(line, 0, 1) * span

    def points_in_camera(self, points_global: np.ndarray, uv: np.ndarray) -> np.ndarray:
        """(N, 3) OpenCV camera-frame coordinates of world points, each with the camera pose at
        the time its pixel was exposed (vehicle pose moved by its velocity; first order in the
        rotation, which is below a milliradian over one readout)."""
        dt = (self.pixel_times(uv) - self.pose_time)[:, None]
        rel = points_global - (self.ego_to_global[:3, 3] + dt * self.linear_velocity)
        rel = rel - np.cross(dt * self.angular_velocity, rel)  # undo the rotation since pose_time
        vehicle = rel @ self.ego_to_global[:3, :3]
        ego_to_cam = np.linalg.inv(self.cam_to_ego)
        return vehicle @ ego_to_cam[:3, :3].T + ego_to_cam[:3, 3]

    def load_image(self) -> np.ndarray:
        """(H, W, 3) uint8 RGB."""
        from PIL import Image

        with Image.open(io.BytesIO(self.jpeg)) as img:
            return np.asarray(img.convert("RGB"))


@dataclass(frozen=True)
class WaymoLidar:
    """Top-LiDAR returns of one frame, already in the vehicle frame at the frame timestamp."""

    points: np.ndarray  # (N, 3) metres
    pixel: np.ndarray  # (N, 2) row, column of each point in the range image
    lidar_to_global: np.ndarray  # vehicle pose at the frame timestamp
    timestamp: int

    def load_points(self) -> np.ndarray:
        return self.points


@dataclass(frozen=True)
class WaymoFrame:
    segment: str
    timestamp: int
    cameras: Dict[str, WaymoCamera]
    lidar: WaymoLidar


class WaymoSegment:
    """One segment of one split; components are read lazily and only for the rows asked for."""

    def __init__(self, root: Path, segment: str):
        self.root = Path(root)
        self.name = segment
        self._range_cache: Dict[tuple, np.ndarray] = {}

    def _read(self, component: str, columns: Optional[Sequence[str]] = None, filters=None):
        import pyarrow.parquet as pq

        path = self.root / component / f"{self.name}.parquet"
        if not path.exists():
            raise FileNotFoundError(f"{path} (download this component of the segment)")
        return pq.read_table(path, columns=list(columns) if columns else None, filters=filters).to_pydict()

    @cached_property
    def frame_poses(self) -> Dict[int, np.ndarray]:
        """Frame timestamp -> world_from_vehicle."""
        t = self._read("vehicle_pose")
        return {ts: _mat(m) for ts, m in zip(t["key.frame_timestamp_micros"],
                                             t[_col("VehiclePoseComponent", "world_from_vehicle.transform")])}

    @property
    def timestamps(self) -> List[int]:
        return sorted(self.frame_poses)

    @cached_property
    def conditions(self) -> dict:
        """time_of_day ('Day', 'Dawn/Dusk', 'Night'), weather, location; night and rain flags."""
        c = "StatsComponent"
        t = self._read("stats", [_col(c, "time_of_day"), _col(c, "weather"), _col(c, "location")])
        tod, weather, loc = (t[_col(c, k)][0] for k in ("time_of_day", "weather", "location"))
        return {"time_of_day": tod, "weather": weather, "location": loc,
                "night": tod == "Night", "rain": weather == "rain"}

    @cached_property
    def camera_calibration(self) -> Dict[str, dict]:
        c = "CameraCalibrationComponent"
        t = self._read("camera_calibration")
        out = {}
        for i, cam in enumerate(t["key.camera_name"]):
            g = lambda k: t[_col(c, k)][i]  # noqa: E731
            K = np.array([[g("intrinsic.f_u"), 0, g("intrinsic.c_u")],
                          [0, g("intrinsic.f_v"), g("intrinsic.c_v")],
                          [0, 0, 1.0]])
            out[CAMERA_NAMES[cam]] = {
                "K": K,
                "distortion": np.array([g(f"intrinsic.{k}") for k in ("k1", "k2", "p1", "p2", "k3")]),
                "cam_to_ego": _mat(g("extrinsic.transform")) @ WAYMO_FROM_OPENCV,
                "width": int(g("width")), "height": int(g("height")),
                "readout": int(g("rolling_shutter_direction")), "camera_id": int(cam),
            }
        return out

    @cached_property
    def top_lidar_calibration(self) -> dict:
        c = "LiDARCalibrationComponent"
        t = self._read("lidar_calibration")
        i = t["key.laser_name"].index(TOP_LIDAR)
        return {"extrinsic": _mat(t[_col(c, "extrinsic.transform")][i]),
                "inclinations": np.asarray(t[_col(c, "beam_inclination.values")][i])}

    def cameras(self, timestamp: int, with_images: bool = True) -> Dict[str, WaymoCamera]:
        """The five cameras at a frame; with_images=False skips the JPEGs (jpeg is then b"")."""
        c = "CameraImageComponent"
        rs = "rolling_shutter_params"
        fields = (["image"] if with_images else []) + ["pose.transform", "pose_timestamp", f"{rs}.camera_trigger_time",
                  f"{rs}.camera_readout_done_time", f"{rs}.shutter"]
        fields += [f"velocity.{kind}_velocity.{ax}" for kind in ("linear", "angular") for ax in "xyz"]
        t = self._read("camera_image", ["key.camera_name"] + [_col(c, f) for f in fields],
                       filters=[("key.frame_timestamp_micros", "=", timestamp)])
        out = {}
        for i, cam in enumerate(t["key.camera_name"]):
            g = lambda k: t[_col(c, k)][i]  # noqa: E731
            name = CAMERA_NAMES[cam]
            cal = self.camera_calibration[name]
            out[name] = WaymoCamera(
                name, cal["camera_id"], cal["K"], cal["distortion"], cal["width"], cal["height"],
                cal["cam_to_ego"], _mat(g("pose.transform")), timestamp, g("image") if with_images else b"",
                readout=cal["readout"], pose_time=g("pose_timestamp"),
                trigger_time=g(f"{rs}.camera_trigger_time"), readout_done_time=g(f"{rs}.camera_readout_done_time"),
                shutter=g(f"{rs}.shutter"),
                linear_velocity=np.array([g(f"velocity.linear_velocity.{a}") for a in "xyz"], dtype=np.float64),
                angular_velocity=np.array([g(f"velocity.angular_velocity.{a}") for a in "xyz"], dtype=np.float64),
            )
        return {name: out[name] for name in CAMERA_ORDER if name in out}

    RANGE_COMPONENTS = {"lidar": "LiDARComponent", "lidar_pose": "LiDARPoseComponent",
                        "lidar_camera_projection": "LiDARCameraProjectionComponent"}

    def prefetch(self, timestamps: Sequence[int]) -> None:
        """Read the top-LiDAR range images of many frames in one pass per component.

        Each parquet read scans the whole file, so reading frames one at a time is slow; this
        reads every frame a clip needs at once and keeps it until the next prefetch.
        """
        wanted = sorted(set(int(t) for t in timestamps))
        self._range_cache = {}
        for component in self.RANGE_COMPONENTS:
            self._load_range_images(component, "range_image_return1", wanted)

    def _load_range_images(self, component: str, field: str, timestamps: Sequence[int]) -> None:
        import pyarrow.parquet as pq

        prefix = self.RANGE_COMPONENTS[component]
        values, shape = _col(prefix, f"{field}.values"), _col(prefix, f"{field}.shape")
        path = self.root / component / f"{self.name}.parquet"
        if not path.exists():
            raise FileNotFoundError(f"{path} (download this component of the segment)")
        t = pq.read_table(path, columns=["key.frame_timestamp_micros", values, shape],
                          filters=[("key.frame_timestamp_micros", "in", list(timestamps)),
                                   ("key.laser_name", "=", TOP_LIDAR)])
        shapes = t.column(shape).to_pylist()
        for i, ts in enumerate(t.column("key.frame_timestamp_micros").to_pylist()):
            flat = t.column(values)[i].values.to_numpy(zero_copy_only=False)  # no Python floats
            self._range_cache[(component, field, ts)] = flat.astype(np.float32).reshape(shapes[i])

    def _range_image(self, component: str, field: str, timestamp: int) -> np.ndarray:
        key = (component, field, timestamp)
        if key not in self._range_cache:
            self._load_range_images(component, field, [timestamp])
        return self._range_cache[key]

    def lidar(self, timestamp: int) -> WaymoLidar:
        cal = self.top_lidar_calibration
        ri = self._range_image("lidar", "range_image_return1", timestamp)
        pose_ri = self._range_image("lidar_pose", "range_image_return1", timestamp)
        frame_pose = self.frame_poses[timestamp]
        pts = range_image_to_points(ri[..., 0], cal["extrinsic"], cal["inclinations"],
                                    pose_ri.astype(np.float64), frame_pose)
        valid = ri[..., 0] > 0
        rows, cols = np.nonzero(valid)
        return WaymoLidar(pts[valid], np.stack([rows, cols], 1), frame_pose, timestamp)

    def waymo_projection(self, timestamp: int) -> np.ndarray:
        """(H, W, 6) Waymo's own projection of each top-LiDAR return: camera, x, y for up to two
        cameras (camera 0 = none), in full-resolution pixels, rolling shutter and distortion
        included. Used to check our projection."""
        return self._range_image("lidar_camera_projection", "range_image_return1", timestamp)

    def frame(self, timestamp: int) -> WaymoFrame:
        return WaymoFrame(self.name, timestamp, self.cameras(timestamp), self.lidar(timestamp))

    def boxes(self, timestamp: int) -> List[Box3D]:
        """LiDAR boxes at a frame, in the global (world) frame, as nuScenes-style Box3D."""
        c = "LiDARBoxComponent"
        fields = ["key.laser_object_id"] + [_col(c, f) for f in (
            "box.center.x", "box.center.y", "box.center.z", "box.size.x", "box.size.y", "box.size.z",
            "box.heading", "type", "speed.x", "speed.y", "speed.z")]
        t = self._read("lidar_box", fields, filters=[("key.frame_timestamp_micros", "=", timestamp)])
        pose = self.frame_poses[timestamp]
        out = []
        for i, obj in enumerate(t["key.laser_object_id"]):
            g = lambda k: t[_col(c, k)][i]  # noqa: E731
            center = pose[:3, :3] @ np.array([g("box.center.x"), g("box.center.y"), g("box.center.z")]) + pose[:3, 3]
            yaw = g("box.heading")
            rot = pose[:3, :3] @ rotation_from_rpy(np.float64(0), np.float64(0), np.float64(yaw))
            speed = np.array([g("speed.x"), g("speed.y"), g("speed.z")], dtype=np.float64)
            out.append(Box3D(
                token=f"{timestamp}_{obj}", instance_token=obj, category=BOX_TYPES.get(g("type"), "unknown"),
                center=center, size_wlh=np.array([g("box.size.y"), g("box.size.x"), g("box.size.z")]),
                rotation=rotation_to_quaternion(rot), velocity=pose[:3, :3] @ speed,
            ))
        return out


def list_segments(root: Path) -> List[str]:
    """Segments with camera images on disk."""
    return sorted(p.stem for p in (Path(root) / "camera_image").glob("*.parquet"))
