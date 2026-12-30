"""Datasets as clip sources: one interface for extract_features.py and run_benchmark.py.

A source lists its scenes, cuts each into clips (the images a backbone sees, plus whatever is
needed to find the same frames again), and builds ground truth for a cached clip: LiDAR depth and
motion labels at the backbone's input resolution. When a clip mixes image sizes and the backbone
padded the smaller images, each image's ground truth is projected at its own resized size and
placed at its offset inside the input (BackboneOutput.content_box); the padding stays empty and
is never scored.

Select a source with the dataset config's `format` key: nuscenes (the default) or waymo.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from drivetrust3d.data.clips import CLIP_CAMERA_ORDER, make_clip, scene_clip_starts
from drivetrust3d.geometry import transform_points
from drivetrust3d.gt.accumulate import accumulate_static, fill_empty
from drivetrust3d.gt.motion import BACKGROUND, motion_labels

# Waymo has no rear camera: front first, then clockwise seen from above, as for nuScenes.
WAYMO_CLIP_ORDER = ("FRONT", "FRONT_RIGHT", "SIDE_RIGHT", "SIDE_LEFT", "FRONT_LEFT")


@dataclass
class ClipInputs:
    clip_id: str  # "<scene>_<first frame index>", unique within a dataset
    scene: str
    start: int
    images: List[Union[Path, np.ndarray]]  # step-major, front camera first in every step
    channels: List[str]
    steps: List[int]
    source_sizes: List[Tuple[int, int]]  # (width, height) of each image before resizing
    meta: dict  # source-specific keys saved with the clip, e.g. nuScenes sample tokens
    # 3x3 pinhole intrinsics of each image at its source size (pixel centres at integer
    # coordinates), for backbones that take the calibration as input; None if not provided.
    intrinsics: Optional[List[np.ndarray]] = None


@dataclass
class FrameTruth:
    depth: np.ndarray  # (H, W) float32 LiDAR depth in metres at the backbone input; 0 = none
    motion: np.ndarray  # (H, W) uint8 motion label of the LiDAR return at each pixel
    accumulated: Optional[np.ndarray] = None  # (H, W) bool: depth comes from a neighbouring sweep
    focal: Optional[float] = None  # true horizontal focal length (px) at the image's input size


def place(truth: FrameTruth, box: Sequence[int], canvas_size: Tuple[int, int]) -> FrameTruth:
    """Put one image's ground truth at its content box inside the backbone input."""
    x0, y0, w, h = (int(v) for v in box)
    W, H = canvas_size
    if (x0, y0, w, h) == (0, 0, W, H):
        return truth

    def pad(a: Optional[np.ndarray], fill):
        if a is None:
            return None
        out = np.full((H, W), fill, dtype=a.dtype)
        out[y0:y0 + h, x0:x0 + w] = a
        return out

    return FrameTruth(pad(truth.depth, 0), pad(truth.motion, BACKGROUND), pad(truth.accumulated, False), truth.focal)


def input_camera(cam, box: Sequence[int]) -> Tuple[np.ndarray, np.ndarray]:
    """(cam_to_global 4x4, intrinsics 3x3 in the backbone input) for a camera placed at box.

    cam: a nuScenes CameraFrame or WaymoCamera (both carry cam_to_global, intrinsics, width,
    height). box: x0, y0, width, height of the image inside the input.
    """
    from drivetrust3d.geometry import resize_intrinsics

    x0, y0, w, h = (int(v) for v in box)
    K = resize_intrinsics(cam.intrinsics, (cam.width, cam.height), (w, h))
    K[0, 2] += x0
    K[1, 2] += y0
    return np.asarray(cam.cam_to_global, dtype=np.float64), K


def _label_map(index_map: np.ndarray, point_labels: np.ndarray) -> np.ndarray:
    out = np.full(index_map.shape, BACKGROUND, dtype=np.uint8)
    hit = index_map >= 0
    out[hit] = point_labels[index_map[hit]]
    return out


def _truth(depth_map, index_map, labels, added=None, holdout: bool = False) -> FrameTruth:
    """Single-sweep maps, plus added (uv, depth, index, labels) filling the empty pixels.

    holdout: drop the current sweep and keep only the added depths, to check them against it.
    """
    motion = _label_map(index_map, labels)
    if added is None:
        return FrameTruth(depth_map, motion)
    if holdout:
        depth_map = np.zeros_like(depth_map)
    uv, depth, index, added_labels = added
    pix, chosen = fill_empty(depth_map, uv, depth)
    d, m = depth_map.copy().reshape(-1), motion.reshape(-1)
    acc = np.zeros(d.shape, dtype=bool)
    d[pix] = depth[chosen]
    m[pix] = added_labels[index[chosen]]
    acc[pix] = True
    shape = depth_map.shape
    return FrameTruth(d.reshape(shape), m.reshape(shape), acc.reshape(shape))


class NuScenesSource:
    camera_order = CLIP_CAMERA_ORDER

    def __init__(self, dataroot: Path, version: str):
        from drivetrust3d.data.nuscenes import NuScenes

        self.nusc = NuScenes(dataroot, version)

    def scenes(self) -> List[str]:
        return self.nusc.scene_names

    def clip_starts(self, scene: str, clips: dict) -> List[int]:
        return scene_clip_starts(self.nusc, scene, clips["num_steps"], clips["stride"], clips["clip_stride"])

    def clip(self, scene: str, start: int, clips: dict) -> ClipInputs:
        c = make_clip(self.nusc, scene, start, clips["num_steps"], clips["stride"])
        return ClipInputs(
            c.clip_id, scene, start, [f.image_path for f in c.frames], c.channels, c.steps,
            [(f.width, f.height) for f in c.frames], {"sample_tokens": [s.token for s in c.samples]},
            [f.intrinsics for f in c.frames],
        )

    def conditions(self, scene: str) -> Dict[str, bool]:
        return self.nusc.scene_conditions(scene)

    def _sweep(self, sample):
        raw = sample.lidar.load_raw()
        pts = raw[:, :3].astype(np.float64)
        return pts, raw[:, 4].astype(np.int64), self.nusc.annotations(sample.token)

    def camera_poses(self, meta: dict, boxes: np.ndarray) -> List[Tuple[np.ndarray, np.ndarray]]:
        """Per image of a cached clip: true cam_to_global and intrinsics in the backbone input."""
        samples = [self.nusc.get_sample(t) for t in meta["sample_tokens"]]
        return [input_camera(samples[step].cameras[ch], box)
                for step, ch, box in zip(meta["steps"], meta["channels"], boxes)]

    def ground_truth(self, meta: dict, canvas_size, boxes: np.ndarray, min_depth: float,
                     extra_sweeps: Sequence[int] = (), holdout: bool = False,
                     occlusion_filter: bool = True, register: bool = True) -> List[FrameTruth]:
        """extra_sweeps: offsets in keyframes (0.5 s apart) of the sweeps to add, e.g. -2 -1 1 2.

        register: align each added sweep to the current one by ICP first, because nuScenes ego
        poses have no height and only approximate roll and pitch.
        """
        from drivetrust3d.geometry import invert_transform, resize_intrinsics
        from drivetrust3d.gt.lidar_projection import project_lidar, project_points

        tokens = self.nusc.scene_sample_tokens(meta["scene"])
        samples = [self.nusc.get_sample(t) for t in meta["sample_tokens"]]
        per_step = []
        for s in samples:
            pts, beam, anns = self._sweep(s)
            to_global = s.lidar.lidar_to_global
            labels = motion_labels(transform_points(to_global, pts), anns)
            added = None
            if extra_sweeps:
                i = tokens.index(s.token)
                neighbours = []
                for o in extra_sweeps:
                    if 0 <= i + o < len(tokens) and o != 0:
                        n = self.nusc.get_sample(tokens[i + o])
                        n_pts, _, n_anns = self._sweep(n)
                        neighbours.append((transform_points(n.lidar.lidar_to_global, n_pts), n_pts, n_anns))
                g = accumulate_static(pts, beam, anns, invert_transform(to_global), neighbours, n_azimuth=1080,
                                      occlusion_filter=occlusion_filter, register=register)
                added = (g, motion_labels(g, anns))
            per_step.append((pts, labels, added))
        out = []
        for step, ch, box in zip(meta["steps"], meta["channels"], boxes):
            pts, labels, added = per_step[step]
            cam = samples[step].cameras[ch]
            size = (int(box[2]), int(box[3]))
            pr = project_lidar(samples[step].lidar, cam, pts, min_depth=min_depth, image_size=size)
            K = resize_intrinsics(cam.intrinsics, (cam.width, cam.height), size)
            proj = None
            if added is not None:
                uv, depth, index = project_points(transform_points(invert_transform(cam.cam_to_global), added[0]),
                                                  K, size, min_depth=min_depth)
                proj = (uv, depth, index, added[1])
            truth = _truth(pr.depth_map, pr.index_map, labels, proj, holdout)
            truth.focal = float(K[0, 0])
            out.append(place(truth, box, canvas_size))
        return out


class WaymoSource:
    """Waymo Open Dataset v2: a scene is a 20 s segment, a step is one 10 Hz frame."""

    camera_order = WAYMO_CLIP_ORDER

    def __init__(self, root: Path):
        self.root = Path(root)
        self._segments: Dict[str, object] = {}

    def segment(self, name: str):
        from drivetrust3d.data.waymo import WaymoSegment

        if name not in self._segments:
            self._segments = {name: WaymoSegment(self.root, name)}  # keep one: poses and calibration
        return self._segments[name]

    def scenes(self) -> List[str]:
        from drivetrust3d.data.waymo import list_segments

        return list_segments(self.root)

    def clip_starts(self, scene: str, clips: dict) -> List[int]:
        n = len(self.segment(scene).timestamps)
        return list(range(0, n - (clips["num_steps"] - 1) * clips["stride"], clips["clip_stride"]))

    def clip(self, scene: str, start: int, clips: dict) -> ClipInputs:
        seg = self.segment(scene)
        timestamps = [seg.timestamps[start + i * clips["stride"]] for i in range(clips["num_steps"])]
        images, channels, steps, sizes, intrinsics = [], [], [], [], []
        for step, ts in enumerate(timestamps):
            cams = seg.cameras(ts)
            for ch in self.camera_order:
                images.append(cams[ch].load_image())
                channels.append(ch)
                steps.append(step)
                sizes.append((cams[ch].width, cams[ch].height))
                intrinsics.append(np.asarray(cams[ch].intrinsics, dtype=np.float64))
        return ClipInputs(f"{scene}_{start:03d}", scene, start, images, channels, steps, sizes,
                          {"timestamps": timestamps}, intrinsics)

    def conditions(self, scene: str) -> Dict[str, bool]:
        """Waymo labels each segment Day, Dawn/Dusk or Night; Dawn/Dusk counts as day here."""
        c = self.segment(scene).conditions
        return {"night": c["night"], "rain": c["rain"]}

    def camera_poses(self, meta: dict, boxes: np.ndarray) -> List[Tuple[np.ndarray, np.ndarray]]:
        """Per image of a cached clip: true cam_to_global and intrinsics in the backbone input."""
        seg = self.segment(meta["scene"])
        cams = [seg.cameras(ts, with_images=False) for ts in meta["timestamps"]]
        return [input_camera(cams[step][ch], box) for step, ch, box in zip(meta["steps"], meta["channels"], boxes)]

    def ground_truth(self, meta: dict, canvas_size, boxes: np.ndarray, min_depth: float,
                     extra_sweeps: Sequence[int] = (), holdout: bool = False,
                     occlusion_filter: bool = True, register: bool = False) -> List[FrameTruth]:
        """extra_sweeps: offsets in frames (0.1 s apart) of the sweeps to add, e.g. -10 -5 5 10.

        register: off by default; Waymo's poses are full 6-DoF (check_accumulated_gt.py compares).
        """
        from drivetrust3d.gt.waymo_projection import project_global_points, project_waymo_lidar

        seg = self.segment(meta["scene"])
        all_ts = seg.timestamps
        wanted = []
        for ts in meta["timestamps"]:
            i = all_ts.index(ts)
            wanted += [all_ts[i + o] for o in (0, *extra_sweeps) if 0 <= i + o < len(all_ts)]
        seg.prefetch(wanted)
        sensor_from_vehicle = np.linalg.inv(seg.top_lidar_calibration["extrinsic"])
        per_step = []
        for ts in meta["timestamps"]:
            lidar = seg.lidar(ts)
            anns = seg.boxes(ts)
            labels = motion_labels(transform_points(lidar.lidar_to_global, lidar.points), anns)
            added = None
            if extra_sweeps:
                i = all_ts.index(ts)
                neighbours = []
                for o in extra_sweeps:
                    if 0 <= i + o < len(all_ts) and o != 0:
                        n = seg.lidar(all_ts[i + o])
                        neighbours.append((transform_points(n.lidar_to_global, n.points),
                                           transform_points(sensor_from_vehicle, n.points), seg.boxes(all_ts[i + o])))
                g = accumulate_static(transform_points(sensor_from_vehicle, lidar.points), lidar.pixel[:, 0], anns,
                                      sensor_from_vehicle @ np.linalg.inv(lidar.lidar_to_global), neighbours,
                                      n_azimuth=2650, occlusion_filter=occlusion_filter, register=register)
                added = (g, motion_labels(g, anns))
            per_step.append((seg.cameras(ts, with_images=False), lidar, seg.waymo_projection(ts), labels, added))
        out = []
        for step, ch, box in zip(meta["steps"], meta["channels"], boxes):
            cams, lidar, projection, labels, added = per_step[step]
            size = (int(box[2]), int(box[3]))
            pr = project_waymo_lidar(lidar, cams[ch], projection, min_depth=min_depth, image_size=size)
            proj = None
            if added is not None:
                uv, depth, index = project_global_points(cams[ch], added[0], min_depth=min_depth, image_size=size)
                proj = (uv, depth, index, added[1])
            truth = _truth(pr.depth_map, pr.index_map, labels, proj, holdout)
            truth.focal = float(cams[ch].intrinsics[0, 0] * size[0] / cams[ch].width)
            out.append(place(truth, box, canvas_size))
        return out


def open_source(ds: dict, dataroot: Path):
    fmt = ds.get("format", "nuscenes")
    if fmt == "nuscenes":
        return NuScenesSource(dataroot, ds["version"])
    if fmt == "waymo":
        return WaymoSource(dataroot)
    raise ValueError(f"Unknown dataset format {fmt!r}")
