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
from typing import Dict, List, Sequence, Tuple, Union

import numpy as np

from drivetrust3d.data.clips import CLIP_CAMERA_ORDER, make_clip, scene_clip_starts
from drivetrust3d.geometry import transform_points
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


@dataclass
class FrameTruth:
    depth: np.ndarray  # (H, W) float32 LiDAR depth in metres at the backbone input; 0 = none
    motion: np.ndarray  # (H, W) uint8 motion label of the LiDAR return at each pixel


def place(image_maps: Tuple[np.ndarray, np.ndarray], box: Sequence[int], canvas_size: Tuple[int, int]) -> FrameTruth:
    """Put (depth, motion) maps of one image at its content box inside the backbone input."""
    depth, motion = image_maps
    x0, y0, w, h = (int(v) for v in box)
    W, H = canvas_size
    if (x0, y0, w, h) == (0, 0, W, H):
        return FrameTruth(depth, motion)
    out_d = np.zeros((H, W), dtype=depth.dtype)
    out_m = np.full((H, W), BACKGROUND, dtype=motion.dtype)
    out_d[y0:y0 + h, x0:x0 + w] = depth
    out_m[y0:y0 + h, x0:x0 + w] = motion
    return FrameTruth(out_d, out_m)


def _label_map(index_map: np.ndarray, point_labels: np.ndarray) -> np.ndarray:
    out = np.full(index_map.shape, BACKGROUND, dtype=np.uint8)
    hit = index_map >= 0
    out[hit] = point_labels[index_map[hit]]
    return out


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
        )

    def conditions(self, scene: str) -> Dict[str, bool]:
        return self.nusc.scene_conditions(scene)

    def ground_truth(self, meta: dict, canvas_size, boxes: np.ndarray, min_depth: float) -> List[FrameTruth]:
        from drivetrust3d.gt.lidar_projection import project_lidar

        samples = [self.nusc.get_sample(t) for t in meta["sample_tokens"]]
        points = [s.lidar.load_points() for s in samples]
        labels = [motion_labels(transform_points(s.lidar.lidar_to_global, p), self.nusc.annotations(s.token))
                  for s, p in zip(samples, points)]
        out = []
        for step, ch, box in zip(meta["steps"], meta["channels"], boxes):
            pr = project_lidar(samples[step].lidar, samples[step].cameras[ch], points[step],
                               min_depth=min_depth, image_size=(int(box[2]), int(box[3])))
            out.append(place((pr.depth_map, _label_map(pr.index_map, labels[step])), box, canvas_size))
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
        images, channels, steps, sizes = [], [], [], []
        for step, ts in enumerate(timestamps):
            cams = seg.cameras(ts)
            for ch in self.camera_order:
                images.append(cams[ch].load_image())
                channels.append(ch)
                steps.append(step)
                sizes.append((cams[ch].width, cams[ch].height))
        return ClipInputs(f"{scene}_{start:03d}", scene, start, images, channels, steps, sizes,
                          {"timestamps": timestamps})

    def conditions(self, scene: str) -> Dict[str, bool]:
        """Waymo labels each segment Day, Dawn/Dusk or Night; Dawn/Dusk counts as day here."""
        c = self.segment(scene).conditions
        return {"night": c["night"], "rain": c["rain"]}

    def ground_truth(self, meta: dict, canvas_size, boxes: np.ndarray, min_depth: float) -> List[FrameTruth]:
        from drivetrust3d.gt.waymo_projection import project_waymo_lidar

        seg = self.segment(meta["scene"])
        per_step = []
        for ts in meta["timestamps"]:
            lidar = seg.lidar(ts)
            labels = motion_labels(transform_points(lidar.lidar_to_global, lidar.points), seg.boxes(ts))
            per_step.append((seg.cameras(ts, with_images=False), lidar, seg.waymo_projection(ts), labels))
        out = []
        for step, ch, box in zip(meta["steps"], meta["channels"], boxes):
            cams, lidar, projection, labels = per_step[step]
            pr = project_waymo_lidar(lidar, cams[ch], projection, min_depth=min_depth,
                                     image_size=(int(box[2]), int(box[3])))
            out.append(place((pr.depth_map, _label_map(pr.index_map, labels)), box, canvas_size))
        return out


def open_source(ds: dict, dataroot: Path):
    fmt = ds.get("format", "nuscenes")
    if fmt == "nuscenes":
        return NuScenesSource(dataroot, ds["version"])
    if fmt == "waymo":
        return WaymoSource(dataroot)
    raise ValueError(f"Unknown dataset format {fmt!r}")
