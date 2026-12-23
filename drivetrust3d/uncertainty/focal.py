"""Camera level: check and correct each camera's depth scale with the intrinsics a stack already has.

A feed-forward model infers each camera's lens from the image. When it reads a lens as narrower
than it is (predicted focal length above the true one), it places everything that camera sees
too far, by about the same factor, because it sizes objects by what it has learned: an object
of a known size spanning w pixels sits at depth f * size / w. On nuScenes both VGGT and Pi3X read
the 89° CAM_BACK as much narrower (VGGT 1.28x, Pi3X 1.41x by day) and put its depth 20-30% too
far relative to the rig's other cameras; no per-pixel confidence can flag that, since every pixel
of the camera shares it (scripts/known_intrinsics.py).

A driving stack knows its true intrinsics, and the backbones report the focal length they assume
(VGGT directly, Pi3X through a pinhole fitted to its rays). Two uses, both without LiDAR:

- correction: multiply the camera's depth by true / predicted focal length. With one scale per
  clip, this cut VGGT's failed CAM_BACK pixels from 55% to 27% and Pi3X's from 78% to 21% (170
  nuScenes scenes), and VGGT's failed pixels on Waymo from 15.7% to 12.9%. Pi3X given the true
  intrinsics as input did only about a point better than this correction.
- reliability: |log(predicted / true focal)| per camera, a view-level trust score that needs no
  ground truth.

The idea that depth scales with focal length is the canonical-camera argument of monocular
metric depth (Metric3D); here it is applied after the fact to a multi-camera rig.
"""

from __future__ import annotations

from typing import Sequence, Tuple

import numpy as np

from drivetrust3d.backbones.base import BackboneOutput
from drivetrust3d.backbones.images import input_intrinsics


def focal_factor(focal_true, focal_pred) -> np.ndarray:
    """Depth multiplier per image: true over predicted focal length."""
    return np.asarray(focal_true, dtype=np.float64) / np.asarray(focal_pred, dtype=np.float64)


def lens_disagreement(focal_true, focal_pred) -> np.ndarray:
    """|log(predicted / true focal length)| per image; 0 = the backbone reads the lens right."""
    return np.abs(np.log(focal_factor(focal_true, focal_pred)))


def correct_depth(output: BackboneOutput, intrinsics: Sequence[np.ndarray],
                  source_sizes: Sequence[Tuple[int, int]]) -> Tuple[np.ndarray, np.ndarray]:
    """Depth (S, H, W) with each image multiplied by true / predicted focal length, and the factors.

    intrinsics: each image's true 3x3 intrinsics at its source size; source_sizes: (width,
    height) of each image before the backbone resized it. The backbone's intrinsics are for its
    input, so the true ones are brought to the same size and place first.
    """
    true_K = input_intrinsics(intrinsics, source_sizes, output.content_boxes())
    factor = focal_factor(true_K[:, 0, 0], output.intrinsics[:, 0, 0])
    return (output.depth * factor[:, None, None]).astype(output.depth.dtype), factor
