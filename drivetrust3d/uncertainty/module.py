"""The uncertainty module: from a backbone's output and the car's calibration to trust per pixel
and per camera image, in one call.

    from drivetrust3d.backbones.images import input_intrinsics
    from drivetrust3d.uncertainty import TrustModule, lidar_scale

    module = TrustModule.load("outputs/models/vggt_nuscenes.json")   # scripts/fit_module.py
    K = input_intrinsics(clip.intrinsics, clip.source_sizes, output.content_boxes())
    trust = module.apply(output, K, clip.channels, scale, cam_to_rig=extrinsics, steps=clip.steps)
    trust.depth, trust.lower, trust.upper    # (S, H, W) metres, a 90% interval per pixel
    trust.views.flagged                      # (S,) camera images not to trust

A module with an error head (head.py, trained by scripts/train_head.py) also needs the backbone's
patch tokens: output, tokens = backbone.predict_with_tokens(clip.images), then
module.apply(output, K, ..., tokens=tokens). The tokens also give the similarity check below, with
or without a head.

It joins the module's three parts, each using only what a driving stack has at run time:
- camera (focal.py): each image's depth times true / predicted focal length, and the lens check
  |log(predicted / true focal)|;
- pixel (calibrator.py): an interval on the corrected depth from the backbone's confidence, the
  depth itself and the camera, calibrated on LiDAR. With an error head, the head's score replaces
  the backbone's confidence: the head reads the backbone's tokens and ranks pixels by error, the
  calibrator (fitted per rig on pixels the head never trained on) turns its score into intervals;
- camera (rig.py): how far the backbone places each camera from its known orientation on the rig,
  and the image's mean confidence ranked against the calibration images'. Given the backbone's
  tokens (VGGT), also how alike each image's last-layer features are to the first image's
  (RobustVGGT's feature similarity), ranked against the same camera's calibration images. An image
  of another place keeps the narrow intervals of a sharp one; this check looks for it.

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
from drivetrust3d.baselines.robustvggt import feature_scores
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
LOW_SIMILARITY = 0.1  # flag images less like the first image than this share of their camera's calibration images
MIN_SIMILARITY_IMAGES = 20  # a camera needs this many calibration images for the similarity check
FORMAT = 3  # 2: an optional error head, saved next to the JSON file; 3: per-camera feature similarity
READS = (1, 2, 3)
HEAD_SUFFIX = ".head.pt"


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


def first_image_similarity(tokens: np.ndarray) -> np.ndarray:
    """(S,) each image's last-layer feature similarity with the clip's first image (RobustVGGT's
    raw feature score); tokens (S, h, w, C) or (S, 1, h, w, C) as predict_with_tokens returns them."""
    tokens = np.asarray(tokens)
    if tokens.ndim == 5 and tokens.shape[1] == 1:
        tokens = tokens[:, 0]
    if tokens.ndim != 4:
        raise ValueError(f"tokens of shape {tokens.shape}; expected (S, h, w, C) or (S, 1, h, w, C)")
    return feature_scores(tokens)


def similarity_quantiles(similarity: np.ndarray, channels: Sequence[str]) -> dict:
    """{camera: its calibration images' similarity at RANKS}, over the finite values (each clip's
    first image is the reference and has none); cameras with too few images are left out."""
    similarity, channels = np.asarray(similarity, dtype=np.float64), np.asarray(channels)
    out = {}
    for name in dict.fromkeys(channels.tolist()):
        values = similarity[(channels == name) & np.isfinite(similarity)]
        if len(values) >= MIN_SIMILARITY_IMAGES:
            out[name] = np.quantile(values, RANKS)
    return out


@dataclass
class ViewTrust:
    """Per camera image of the clip."""

    channels: List[str]
    lens: np.ndarray  # |log(predicted / true focal length)|; 0 = the backbone read the lens right
    rig_error: np.ndarray  # degrees between predicted and true camera orientation; NaN without a rig
    confidence: np.ndarray  # mean log-scale backbone confidence over the image
    confidence_rank: np.ndarray  # share of the calibration images less confident than this one
    flagged: np.ndarray  # bool: rig_error above the rig threshold, or either rank below its share
    # Feature similarity with the first image, and the share of the same camera's calibration images
    # less similar; NaN for the first image, without tokens, or for a camera the module never saw.
    similarity: Optional[np.ndarray] = None
    similarity_rank: Optional[np.ndarray] = None


@dataclass
class Trust:
    """What the module says about one clip. Arrays are (S, H, W) at the backbone input; padding is NaN."""

    depth: np.ndarray  # float32 metres: the backbone's depth times focal_factor times scale
    bound: np.ndarray  # float32: |log(depth / truth)| <= bound with probability `level`
    level: float
    focal_factor: np.ndarray  # (S,) true / predicted focal length, already in `depth`
    scale: float
    views: ViewTrust
    cells: Optional[np.ndarray] = None  # (S, H, W) int32: each pixel's row of the calibrator's table; -1 = padding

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
    head: Optional[object] = None  # head.ErrorHead; with one, the calibrator reads head_score, not the confidence
    head_meta: dict = field(default_factory=dict)  # as scripts/train_head.py saves it: patch size, camera names, ...
    similarity_quantiles: dict = field(default_factory=dict)  # {camera: calibration images' similarity at RANKS}
    typical_scale: Optional[float] = None  # median LiDAR scale of the calibration clips, for a clip without LiDAR

    @classmethod
    def fit(cls, backbone: str, conf: np.ndarray, depth: np.ndarray, err: np.ndarray, camera: np.ndarray,
            camera_names: Sequence[str], view_conf: np.ndarray, meta: Optional[dict] = None,
            head=None, head_meta: Optional[dict] = None, view_similarity: Optional[np.ndarray] = None,
            view_channels: Optional[Sequence[str]] = None, typical_scale: Optional[float] = None) -> "TrustModule":
        """Fit on LiDAR-scored calibration data of one backbone and rig.

        Per LiDAR pixel: the backbone's confidence (with a head: the head's score, head_score, on
        pixels it did not train on), its focal-corrected depth after the clip's scale (metres),
        err = |log(depth / LiDAR depth)| and the camera as an index into camera_names. Per
        calibration image: view_confidence(), and optionally first_image_similarity() (NaN for each
        clip's first image) with the image's camera in view_channels. typical_scale: the median of
        the calibration clips' LiDAR scales (benchmark_pixels.typical_scale), kept for clips without LiDAR.
        """
        if backbone not in LOG_CONFIDENCE:
            raise ValueError(f"unknown backbone {backbone!r}; known: {sorted(LOG_CONFIDENCE)}")
        cal = PixelCalibrator.fit(conf, depth, err, LEVELS, camera=camera, camera_names=camera_names,
                                  n_conf_bins=N_CONF_BINS)
        quantiles = np.quantile(np.asarray(view_conf, dtype=np.float64), RANKS)
        similar = {} if view_similarity is None else similarity_quantiles(view_similarity, view_channels)
        return cls(backbone, cal, quantiles, dict(meta or {}, images=int(len(view_conf))), head, dict(head_meta or {}),
                   similar, None if typical_scale is None else float(typical_scale))

    def rescaled(self, err: np.ndarray, cells: np.ndarray, typical_scale: Optional[float] = None,
                 info: Optional[dict] = None) -> "TrustModule":
        """This module adapted to another rig from a little of its LiDAR: each level's bounds scaled
        by one factor (calibrator.level_factors), fitted on that rig's LiDAR pixels; everything else
        kept (the head, the cells, the image checks' thresholds).

        err: |log(depth / LiDAR depth)| per LiDAR pixel of the new rig's clips, with the module's
        own depth (Trust.depth); cells: those pixels' Trust.cells. typical_scale: the new rig's
        (the median LiDAR scale of its clips). On Waymo, with the nuScenes module, 10 segments
        (80 clips) brought 90% intervals from 96% to 89.7% coverage on other segments
        (README, "How much LiDAR a new rig needs").
        """
        from drivetrust3d.uncertainty.calibrator import level_factors

        factors = level_factors(err, self.calibrator.table()[np.asarray(cells)], self.calibrator.levels)
        meta = dict(self.meta, rescaled=dict(info or {}, factors=factors.tolist(), pixels=int(len(err))))
        return TrustModule(self.backbone, self.calibrator.rescaled(factors), self.view_quantiles, meta, self.head,
                           self.head_meta, self.similarity_quantiles,
                           self.typical_scale if typical_scale is None else float(typical_scale))

    def save(self, path: Union[str, Path]) -> None:
        """One JSON file; a head goes next to it as <name>.head.pt."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        record = {"format": FORMAT, "backbone": self.backbone, "meta": self.meta,
                  "view_quantiles": self.view_quantiles.tolist(), "calibrator": self.calibrator.to_dict(),
                  "similarity_quantiles": {k: np.asarray(v).tolist() for k, v in self.similarity_quantiles.items()},
                  "typical_scale": self.typical_scale}
        if self.head is not None:
            from drivetrust3d.uncertainty.head import save_head

            record["head"] = path.stem + HEAD_SUFFIX
            save_head(path.with_name(record["head"]), self.head, self.head_meta)
        path.write_text(json.dumps(record))

    @classmethod
    def load(cls, path: Union[str, Path], device: str = "cpu") -> "TrustModule":
        path = Path(path)
        d = json.loads(path.read_text())
        if d.get("format") not in READS:
            raise ValueError(f"{path} has format {d.get('format')}, this code reads {READS}")
        head, head_meta = None, {}
        if d.get("head"):
            from drivetrust3d.uncertainty.head import load_head

            head, head_meta = load_head(path.with_name(d["head"]), device)
        similar = {k: np.array(v) for k, v in d.get("similarity_quantiles", {}).items()}
        return cls(d["backbone"], PixelCalibrator.from_dict(d["calibrator"]), np.array(d["view_quantiles"]),
                   d.get("meta", {}), head, head_meta, similar, d.get("typical_scale"))

    def head_score(self, output: BackboneOutput, depth: np.ndarray, tokens: np.ndarray,
                   channels: Sequence[str]) -> np.ndarray:
        """(S, H, W) float32: minus the head's score (its 90% error quantile; higher = more trusted,
        as a confidence), NaN outside each image's content.

        depth: the corrected depth in metres, as apply computes it; tokens: (S, h, w, C) or
        (S, 1, h, w, C) as VGGTBackbone.predict_with_tokens returns them, of the layer the head
        was trained on.
        """
        import torch

        from drivetrust3d.uncertainty.head import bilinear_corners

        tokens = np.asarray(tokens)
        if tokens.ndim == 5 and tokens.shape[1] == 1:
            tokens = tokens[:, 0]
        S, H, W = depth.shape
        patch = int(self.head_meta.get("patch", 14))
        if tokens.ndim != 4 or tokens.shape[:3] != (S, H // patch, W // patch):
            raise ValueError(f"tokens of shape {tokens.shape} for {S} images of {W} x {H} at patch {patch}")
        grid = tokens.shape[1:3]
        names = list(self.head_meta.get("camera_names", []))
        if self.head.n_cameras and any(c not in names for c in channels):
            raise ValueError(f"the head knows cameras {names}, not {list(channels)}")
        device = self.head.levels.device
        log_conf = LOG_CONFIDENCE[self.backbone]
        score = np.full((S, H, W), np.nan, dtype=np.float32)
        with torch.no_grad():
            for i, (x0, y0, w, h) in enumerate(output.content_boxes()):
                vv, uu = np.mgrid[y0:y0 + h, x0:x0 + w]
                u, v = uu.ravel().astype(np.float64), vv.ravel().astype(np.float64)
                corners, weights = bilinear_corners(u, v, grid, patch)
                uv = np.stack([(u + 0.5 - x0) / w, (v + 0.5 - y0) / h], 1).astype(np.float32)
                conf = log_conf(output.depth_conf[i, y0:y0 + h, x0:x0 + w].astype(np.float64)).ravel()
                dep = np.log(depth[i, y0:y0 + h, x0:x0 + w].astype(np.float64)).ravel()
                camera = names.index(channels[i]) if self.head.n_cameras else 0
                inputs = [torch.from_numpy(tokens[i:i + 1]).float(), torch.zeros(len(u), dtype=torch.long),
                          torch.from_numpy(corners), torch.from_numpy(weights),
                          torch.from_numpy(conf.astype(np.float32)), torch.from_numpy(dep.astype(np.float32)),
                          torch.from_numpy(uv), torch.full((len(u),), camera, dtype=torch.long)]
                out = self.head(*[t.to(device) for t in inputs]).cpu().numpy()
                score[i, y0:y0 + h, x0:x0 + w] = -self.head.predictions(out)[1].reshape(h, w)
        return score

    def apply(self, output: BackboneOutput, intrinsics: np.ndarray, channels: Sequence[str], scale: float,
              cam_to_rig: Optional[np.ndarray] = None, steps: Optional[Sequence[int]] = None,
              level: float = 0.9, low_confidence: float = LOW_CONFIDENCE,
              rig_deg: float = RIG_FLAG_DEG, tokens: Optional[np.ndarray] = None,
              low_similarity: float = LOW_SIMILARITY) -> Trust:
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
        tokens: the backbone's last-layer patch tokens for this clip (predict_with_tokens); needed
            if the module has a head, and they give the similarity check if it was fitted with one.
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
        if self.head is None:
            conf = output.depth_conf
        elif tokens is None:
            raise ValueError("this module has an error head: pass the backbone's tokens (predict_with_tokens)")
        else:
            conf = np.nan_to_num(self.head_score(output, depth, tokens, channels))  # padding: any bin, NaN later
        rows = self.calibrator.index(conf, depth, camera, list(channels))
        bound = self.calibrator.table()[:, j[0]][rows].astype(np.float32)
        cells = rows.astype(np.int32)
        depth = depth.astype(np.float32)
        inside = np.zeros((S, H, W), dtype=bool)
        for i, (x0, y0, w, h) in enumerate(output.content_boxes()):
            inside[i, y0:y0 + h, x0:x0 + w] = True
        depth[~inside] = np.nan
        bound[~inside] = np.nan
        cells[~inside] = -1

        conf = view_confidence(output, self.backbone)
        rank = np.interp(conf, self.view_quantiles, RANKS)
        if cam_to_rig is None:
            rig = np.full(S, np.nan)
        else:
            rig = rig_rotation_errors(output.cam_from_world, cam_to_rig, output.intrinsics, intrinsics,
                                      np.zeros(S, dtype=int) if steps is None else steps)
        similarity, similarity_rank = np.full(S, np.nan), np.full(S, np.nan)
        if tokens is not None and self.similarity_quantiles:
            similarity = first_image_similarity(tokens)
            similarity[0] = np.nan  # the reference
            for i in range(1, S):
                q = self.similarity_quantiles.get(channels[i])
                if q is not None:
                    similarity_rank[i] = np.interp(similarity[i], q, RANKS)
        flagged = ((rank < low_confidence) | (np.nan_to_num(rig, nan=0.0) > rig_deg)
                   | (np.nan_to_num(similarity_rank, nan=1.0) < low_similarity))
        views = ViewTrust(list(channels), lens_disagreement(np.asarray(intrinsics)[:, 0, 0], output.intrinsics[:, 0, 0]),
                          rig, conf, rank, flagged, similarity, similarity_rank)
        return Trust(depth, bound, float(levels[j[0]]), factor, float(scale), views, cells)
