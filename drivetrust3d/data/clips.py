"""Clip sampler: groups camera frames from consecutive keyframes into one backbone input.

A clip is num_steps keyframes x 6 cameras, ordered step-major (all cameras at step 0, then all
at step 1, ...). CAM_FRONT comes first in every step, because feed-forward models such as VGGT
express all poses and points in the frame of the first image.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence

from drivetrust3d.data.nuscenes import CameraFrame, NuScenes, Sample

# Front first, then clockwise around the car (seen from above).
CLIP_CAMERA_ORDER = (
    "CAM_FRONT",
    "CAM_FRONT_RIGHT",
    "CAM_BACK_RIGHT",
    "CAM_BACK",
    "CAM_BACK_LEFT",
    "CAM_FRONT_LEFT",
)


@dataclass(frozen=True)
class Clip:
    clip_id: str  # "<scene>_<first keyframe index>", unique within a dataset
    scene_name: str
    samples: List[Sample]  # one per step, in time order
    frames: List[CameraFrame]  # step-major
    steps: List[int]  # step index of each frame

    @property
    def channels(self) -> List[str]:
        return [f.channel for f in self.frames]

    def __len__(self) -> int:
        return len(self.frames)


def make_clip(
    nusc: NuScenes,
    scene: str,
    start: int,
    num_steps: int = 1,
    stride: int = 1,
    cameras: Sequence[str] = CLIP_CAMERA_ORDER,
) -> Clip:
    """Clip of num_steps keyframes starting at keyframe index `start`, every `stride` keyframes (2 Hz)."""
    tokens = nusc.scene_sample_tokens(scene)
    indices = [start + i * stride for i in range(num_steps)]
    if start < 0 or indices[-1] >= len(tokens):
        raise IndexError(f"{scene} has {len(tokens)} keyframes; clip needs indices {indices}")
    samples = [nusc.get_sample(tokens[i]) for i in indices]
    frames, steps = [], []
    for step, sample in enumerate(samples):
        for channel in cameras:
            frames.append(sample.cameras[channel])
            steps.append(step)
    return Clip(clip_id=f"{scene}_{start:03d}", scene_name=scene, samples=samples, frames=frames, steps=steps)


def scene_clip_starts(nusc: NuScenes, scene: str, num_steps: int, stride: int, clip_stride: int) -> List[int]:
    """Start indices of every clip that fits in the scene, `clip_stride` keyframes apart."""
    n = len(nusc.scene_sample_tokens(scene))
    span = (num_steps - 1) * stride
    return list(range(0, n - span, clip_stride))
