"""The uncertainty module: from a backbone's output and the car's calibration to trust per pixel
and per camera image, in one call.

    from drivetrust3d.backbones.images import input_intrinsics
    from drivetrust3d.uncertainty import TrustModule, lidar_scale

    module = TrustModule.load("outputs/models/vggt_nuscenes.json")   # scripts/fit_module.py
    K = input_intrinsics(clip.intrinsics, clip.source_sizes, output.content_boxes())
    trust = module.apply(output, K, clip.channels, scale, cam_to_rig=extrinsics, steps=clip.steps)
    trust.depth, trust.lower, trust.upper    # (S, H, W) metres, a 90% interval per pixel
    trust.views.flagged                      # (S,) camera images not to trust

It joins the module's three parts, each using only what a driving stack has at run time:
- camera (focal.py): each image's depth times true / predicted focal length, and the lens check
  |log(predicted / true focal)|;
- pixel (calibrator.py): an interval on the corrected depth from the backbone's confidence, the
  depth itself and the camera, calibrated on LiDAR;
- camera (rig.py): how far the backbone places each camera from its known orientation on the rig,
  and the image's mean confidence ranked against the calibration images'.

The module is fitted per backbone and rig on LiDAR-scored data (scripts/fit_module.py) and needs
no LiDAR when applied, except for one metric scale per clip: the backbones' depth is not metric,
and the calibrator's depth bands are in metres. The benchmark takes that scale from LiDAR as the
median ratio over the clip (lidar_scale); a stack may use any metric source, but the intervals are
calibrated for that one. They are calibrated where LiDAR returns between 1 and 80 m: sky and
farther surfaces get intervals too, and nothing has checked them.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Sequence, Union

import numpy as np

from drivetrust3d.backbones.base import BackboneOutput
from drivetrust3d.eval.depth import MIN_ALIGNED_DEPTH
from drivetrust3d.eval.uncertainty import LEVELS
from drivetrust3d.uncertainty.calibrator import N_CONF_BINS, PixelCalibrator
from drivetrust3d.uncertainty.focal import focal_factor, lens_disagreement
from drivetrust3d.uncertainty.rig import rig_rotation_errors

# Each backbone's confidence on a log scale: VGGT's is 1 + exp(x), Pi3X's is the logit x itself.
LOG_CONFIDENCE = {"vggt": np.log, "pi3x": lambda c: c}
RANKS = np.linspace(0.0, 1.0, 101)  # the calibration images' confidence is kept at these shares
LOW_CONFIDENCE = 0.1  # flag images less confident than this share of the calibration images
RIG_FLAG_DEG = 30.0  # flag images whose camera the backbone turns more than this off the rig
FORMAT = 1


def view_confidence(output: BackboneOutput, backbone: str) -> np.ndarray:
    """(S,) the backbone's mean log-scale confidence over each image (padding left out)."""
    log_conf = LOG_CONFIDENCE[backbone]
    return np.array([np.mean(log_conf(output.depth_conf[i, y0:y0 + h, x0:x0 + w].astype(np.float64)))
                     for i, (x0, y0, w, h) in enumerate(output.content_boxes())])


def input_focal_factor(output: BackboneOutput, intrinsics: np.ndarray) -> np.ndarray:
    """(S,) true over predicted focal length; intrinsics: the true ones for the backbone's input."""
    return focal_factor(np.asarray(intrinsics)[:, 0, 0], output.intrinsics[:, 0, 0])


def lidar_scale(output: BackboneOutput, intrinsics: np.ndarray, lidar_depth: np.ndarray) -> float:
    """One metric scale for a clip, as the benchmark fits it (clip_scale_focal): the median of
    LiDAR depth over focal-corrected predicted depth, over every pixel with a return.

    lidar_depth: (S, H, W) metres at the backbone input, 0 where there is no return (or where
    the return is out of the range to score).
    """
    factor = input_focal_factor(output, intrinsics)
    has = lidar_depth > 0
    image = np.nonzero(has)[0]
    return float(np.median(lidar_depth[has].astype(np.float64) / (factor[image] * output.depth[has])))


@dataclass
class ViewTrust:
    """Per camera image of the clip."""

    channels: List[str]
    lens: np.ndarray  # |log(predicted / true focal length)|; 0 = the backbone read the lens right
    rig_error: np.ndarray  # degrees between predicted and true camera orientation; NaN without a rig
    confidence: np.ndarray  # mean log-scale backbone confidence over the image
    confidence_rank: np.ndarray  # share of the calibration images less confident than this one
    flagged: np.ndarray  # bool: rig_error above the rig threshold, or confidence_rank below its share


@dataclass
class Trust:
    """What the module says about one clip. Arrays are (S, H, W) at the backbone input; padding is NaN."""

    depth: np.ndarray  # float32 metres: the backbone's depth times focal_factor times scale
    bound: np.ndarray  # float32: |log(depth / truth)| <= bound with probability `level`
    level: float
    focal_factor: np.ndarray  # (S,) true / predicted focal length, already in `depth`
    scale: float
    views: ViewTrust

    @property
    def lower(self) -> np.ndarray:
        return self.depth * np.exp(-self.bound)

    @property
    def upper(self) -> np.ndarray:
        return self.depth * np.exp(self.bound)


@dataclass
class TrustModule:
    backbone: str  # a key of LOG_CONFIDENCE
    calibrator: PixelCalibrator
    view_quantiles: np.ndarray  # the calibration images' view confidence at RANKS
    meta: dict = field(default_factory=dict)

    @classmethod
    def fit(cls, backbone: str, conf: np.ndarray, depth: np.ndarray, err: np.ndarray, camera: np.ndarray,
            camera_names: Sequence[str], view_conf: np.ndarray, meta: Optional[dict] = None) -> "TrustModule":
        """Fit on LiDAR-scored calibration data of one backbone and rig.

        Per LiDAR pixel: the backbone's confidence, its focal-corrected depth after the clip's
        scale (metres), err = |log(depth / LiDAR depth)| and the camera as an index into
        camera_names. Per calibration image: view_confidence().
        """
        if backbone not in LOG_CONFIDENCE:
            raise ValueError(f"unknown backbone {backbone!r}; known: {sorted(LOG_CONFIDENCE)}")
        cal = PixelCalibrator.fit(conf, depth, err, LEVELS, camera=camera, camera_names=camera_names,
                                  n_conf_bins=N_CONF_BINS)
        quantiles = np.quantile(np.asarray(view_conf, dtype=np.float64), RANKS)
        return cls(backbone, cal, quantiles, dict(meta or {}, images=int(len(view_conf))))

    def save(self, path: Union[str, Path]) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"format": FORMAT, "backbone": self.backbone, "meta": self.meta,
                                    "view_quantiles": self.view_quantiles.tolist(),
                                    "calibrator": self.calibrator.to_dict()}))

    @classmethod
    def load(cls, path: Union[str, Path]) -> "TrustModule":
        d = json.loads(Path(path).read_text())
        if d.get("format") != FORMAT:
            raise ValueError(f"{path} has format {d.get('format')}, this code reads {FORMAT}")
        return cls(d["backbone"], PixelCalibrator.from_dict(d["calibrator"]), np.array(d["view_quantiles"]),
                   d.get("meta", {}))

    def apply(self, output: BackboneOutput, intrinsics: np.ndarray, channels: Sequence[str], scale: float,
              cam_to_rig: Optional[np.ndarray] = None, steps: Optional[Sequence[int]] = None,
              level: float = 0.9, low_confidence: float = LOW_CONFIDENCE,
              rig_deg: float = RIG_FLAG_DEG) -> Trust:
        """Trust for one clip of this module's backbone.

        intrinsics: (S, 3, 3) each image's true intrinsics at the backbone input
            (backbones.images.input_intrinsics turns native ones into these).
        channels: each image's camera name, as the calibration data names them; a camera it never
            saw gets the intervals of all its cameras together.
        scale: metres per unit of focal-corrected backbone depth (lidar_scale, or another source).
        cam_to_rig: (S, 4, 4) each camera's pose in a frame shared by the cameras of one moment
            (the vehicle frame from calibration, or global poses); None skips the rig check.
        steps: the moment of each image; None = all images are of one moment.
        level: one of the calibrated levels (0.1 ... 0.9).
        """
        levels = self.calibrator.levels
        j = np.flatnonzero(np.isclose(levels, level))
        if len(j) != 1:
            raise ValueError(f"level {level} is not calibrated; choose one of {levels.tolist()}")
        S, H, W = output.depth.shape
        if len(channels) != S or np.shape(intrinsics) != (S, 3, 3):
            raise ValueError(f"{S} images, but {len(channels)} channels and intrinsics of shape {np.shape(intrinsics)}")

        factor = input_focal_factor(output, intrinsics)
        depth = np.maximum((factor * scale)[:, None, None] * output.depth, MIN_ALIGNED_DEPTH)
        camera = np.broadcast_to(np.arange(S)[:, None, None], (S, H, W))
        rows = self.calibrator.index(output.depth_conf, depth, camera, list(channels))
        bound = self.calibrator.table()[:, j[0]][rows].astype(np.float32)
        depth = depth.astype(np.float32)
        inside = np.zeros((S, H, W), dtype=bool)
        for i, (x0, y0, w, h) in enumerate(output.content_boxes()):
            inside[i, y0:y0 + h, x0:x0 + w] = True
        depth[~inside] = np.nan
        bound[~inside] = np.nan

        conf = view_confidence(output, self.backbone)
        rank = np.interp(conf, self.view_quantiles, RANKS)
        if cam_to_rig is None:
            rig = np.full(S, np.nan)
        else:
            rig = rig_rotation_errors(output.cam_from_world, cam_to_rig, output.intrinsics, intrinsics,
                                      np.zeros(S, dtype=int) if steps is None else steps)
        flagged = (rank < low_confidence) | (np.nan_to_num(rig, nan=0.0) > rig_deg)
        views = ViewTrust(list(channels), lens_disagreement(np.asarray(intrinsics)[:, 0, 0], output.intrinsics[:, 0, 0]),
                          rig, conf, rank, flagged)
        return Trust(depth, bound, float(levels[j[0]]), factor, float(scale), views)
