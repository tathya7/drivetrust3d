"""One clip through VGGT and the uncertainty module: what the `drivetrust3d` command runs.

    from drivetrust3d.backbones.vggt import VGGTBackbone
    from drivetrust3d.run import load_module, run_clip, save_result

    backbone = VGGTBackbone()
    module = load_module("outputs/models/vggt_nuscenes_head.json")
    result = run_clip(backbone, module, images, channels, intrinsics=K, cam_to_rig=poses, lidar=lidar_fn)
    result.trust.depth, result.trust.lower, result.trust.upper   # (S, H, W) metres, 90% interval
    result.trust.views.flagged                                   # (S,) images not to trust
    save_result(result, "outputs/demo/scene-0061", title="scene-0061")

The module needs one metric scale per clip. run_clip takes it from LiDAR when given (the median
ratio over returns between 1 and 80 m, as the module was calibrated), else from `scale`, else it
assumes the module's typical scale (the median over its calibration clips). The depth is then
relative: on nuScenes only half the clips' scales are within 1.25x of the typical one. But the
intervals, calibrated in metric depth bands, keep about their widths (within 0.1x per camera on a
test clip), and the image flags do not depend on the scale.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional, Sequence, Union

import numpy as np

from drivetrust3d.backbones.base import BackboneOutput
from drivetrust3d.backbones.images import image_sizes, input_intrinsics
from drivetrust3d.uncertainty.module import LOW_CONFIDENCE, LOW_SIMILARITY, RIG_FLAG_DEG, Trust, TrustModule, lidar_scale

MIN_DEPTH, MAX_DEPTH = 1.0, 80.0  # metres: the LiDAR range the module was calibrated on
HF_PREFIX = "hf:"


@dataclass
class ClipResult:
    trust: Trust
    images: np.ndarray  # (S, H, W, 3) in [0, 1]: the images as the backbone saw them
    lidar: Optional[np.ndarray]  # (S, H, W) LiDAR depth at the backbone input, 0 = none; None without LiDAR
    scale_source: str  # "lidar", "given", "typical" (the module's) or "none"


def load_module(spec: Union[str, Path], device: str = "cpu") -> TrustModule:
    """A module file (its .head.pt beside it), or hf:<user>/<repo>/<file>.json on the Hugging Face Hub."""
    spec = str(spec)
    if not spec.startswith(HF_PREFIX):
        return TrustModule.load(spec, device)
    from huggingface_hub import hf_hub_download

    parts = spec[len(HF_PREFIX):].split("/", 2)
    if len(parts) != 3 or not parts[2].endswith(".json"):
        raise ValueError(f"{spec!r}: expected hf:<user>/<repo>/<file>.json")
    repo, name = "/".join(parts[:2]), parts[2]
    path = Path(hf_hub_download(repo, name))
    head = json.loads(path.read_text()).get("head")
    if head:
        hf_hub_download(repo, str(Path(name).with_name(head)))  # lands beside the JSON file
    return TrustModule.load(path, device)


def run_clip(backbone, module: TrustModule, images: Sequence, channels: Sequence[str],
             intrinsics: Optional[Sequence[np.ndarray]] = None, cam_to_rig: Optional[np.ndarray] = None,
             steps: Optional[Sequence[int]] = None,
             lidar: Optional[Callable[[BackboneOutput], np.ndarray]] = None,
             scale: Optional[float] = None) -> ClipResult:
    """Run the backbone on one clip and apply the module.

    images: the clip's camera images (paths or H x W x 3 arrays), the first camera first; the
        similarity check compares every image with the first.
    channels: each image's camera name, as the module knows them (module.calibrator.cameras); a
        camera it never saw gets the intervals of all its cameras and no similarity check.
    intrinsics: each image's 3 x 3 intrinsics at its own size; None trusts the backbone's focal
        lengths (no focal correction, and the lens check reads 0).
    cam_to_rig: (S, 4, 4) each camera's pose in a frame its cameras share (vehicle or world);
        None skips the rig check.
    steps: the moment of each image; None = one moment.
    lidar: a function of the backbone output giving (S, H, W) LiDAR depth in metres at the
        backbone input (0 = none), for the clip's scale and the figure.
    scale: metres per unit of focal-corrected backbone depth, if known without LiDAR; without
        either, the module's typical scale (or 1 for a module saved without one).
    """
    if len(images) != len(channels):
        raise ValueError(f"{len(images)} images but {len(channels)} camera names")
    if module.backbone != backbone.name:
        raise ValueError(f"the module is for {module.backbone}, the backbone is {backbone.name}")
    output, tokens = backbone.predict_with_tokens(images)
    boxes = output.content_boxes()
    if intrinsics is None:
        K = output.intrinsics.astype(np.float64)
    else:
        K = input_intrinsics([np.asarray(k, dtype=np.float64) for k in intrinsics], image_sizes(images), boxes)
    depth = None
    if lidar is not None:
        depth = np.asarray(lidar(output), dtype=np.float32)
        depth = np.where((depth > MIN_DEPTH) & (depth <= MAX_DEPTH), depth, 0.0).astype(np.float32)
        if not (depth > 0).any():
            raise ValueError("the LiDAR gives no return between 1 and 80 m in these images")
        clip_scale, source = lidar_scale(output, K, depth), "lidar"
    elif scale is not None:
        clip_scale, source = float(scale), "given"
    elif module.typical_scale is not None:
        clip_scale, source = module.typical_scale, "typical"
    else:
        clip_scale, source = 1.0, "none"
    trust = module.apply(output, K, list(channels), clip_scale, cam_to_rig=cam_to_rig, steps=steps, tokens=tokens)
    from drivetrust3d.viz import input_images

    return ClipResult(trust, input_images(images), depth, source)


def depth_at_input(depth: np.ndarray, box, canvas_size) -> np.ndarray:
    """A sparse LiDAR depth map at an image's own size (H x W metres, 0 = no return) moved to where
    the image sits in the backbone input (box: x0, y0, width, height; canvas_size: width, height):
    each return goes to the input pixel holding its pixel's centre, the nearest return winning."""
    depth = np.asarray(depth, dtype=np.float32)
    H, W = depth.shape
    x0, y0, w, h = (int(b) for b in box)
    v, u = np.nonzero(depth > 0)
    d = depth[v, u]
    ui = np.minimum(np.floor((u + 0.5) * w / W).astype(np.int64), w - 1) + x0
    vi = np.minimum(np.floor((v + 0.5) * h / H).astype(np.int64), h - 1) + y0
    out = np.zeros((int(canvas_size[1]), int(canvas_size[0])), dtype=np.float32)
    order = np.argsort(-d, kind="stable")  # farthest first, so the nearest is written last
    out[vi[order], ui[order]] = d[order]
    return out


def lidar_pixels(result: ClipResult):
    """(err, cells) over the clip's LiDAR returns: |log(depth / LiDAR depth)| with the module's
    depth, and each pixel's calibrator cell (Trust.cells), for rescaling and coverage."""
    if result.lidar is None:
        raise ValueError("this clip was run without LiDAR")
    t = result.trust
    m = (result.lidar > 0) & np.isfinite(t.depth) & (t.cells >= 0)
    return np.abs(np.log(t.depth[m].astype(np.float64) / result.lidar[m])), t.cells[m]


def rescale_module(module: TrustModule, pixels: Sequence, scales: Sequence[float],
                   info: Optional[dict] = None) -> TrustModule:
    """The module adapted to another rig from clips of it run with LiDAR (run_clip with lidar):
    pixels, lidar_pixels() of each clip; scales, their LiDAR scales. TrustModule.rescaled on the
    pixels, with the median scale as the rig's typical scale."""
    err = np.concatenate([e for e, _ in pixels])
    cells = np.concatenate([c for _, c in pixels])
    return module.rescaled(err, cells, float(np.median(scales)) if len(scales) else None,
                           dict(info or {}, clips=len(pixels)))


def coverage(module: TrustModule, pixels: Sequence, level: float = 0.9) -> float:
    """Share of the LiDAR depths (lidar_pixels() of each clip) inside the module's interval at
    level. The clips may have been run with another module of the same cells, e.g. the one this
    module was rescaled from: rescaling keeps every pixel's cell."""
    j = int(np.flatnonzero(np.isclose(module.calibrator.levels, level))[0])
    err = np.concatenate([e for e, _ in pixels])
    cells = np.concatenate([c for _, c in pixels])
    return float((err <= module.calibrator.table()[cells, j]).mean())


def _number(x) -> Optional[float]:
    x = float(x)
    return None if math.isnan(x) else round(x, 4)


def summary(result: ClipResult) -> dict:
    """What the module says about each camera image, as plain numbers."""
    from drivetrust3d.viz import flag_reason

    t, v = result.trust, result.trust.views
    cameras = []
    for i, channel in enumerate(v.channels):
        bound = t.bound[i][np.isfinite(t.bound[i])]
        cameras.append({
            "camera": channel,
            "flagged": bool(v.flagged[i]),
            "why": flag_reason(v, i, RIG_FLAG_DEG, LOW_CONFIDENCE, LOW_SIMILARITY) or None,
            "median_interval": _number(np.exp(np.median(bound))),  # depth within this factor, 90% of the time
            "rig_error_deg": _number(v.rig_error[i]),
            "focal_factor": _number(t.focal_factor[i]),
            "confidence_rank": _number(v.confidence_rank[i]),
            "similarity_rank": _number(v.similarity_rank[i]) if v.similarity_rank is not None else None,
        })
    return {"scale": round(t.scale, 6), "scale_source": result.scale_source, "level": t.level,
            "flagged": int(v.flagged.sum()), "cameras": cameras}


def save_result(result: ClipResult, out_dir: Union[str, Path], title: str = "", subtitle: str = "",
                figure: bool = True, extra: Optional[dict] = None) -> dict:
    """Write trust.npz (depth, lower, upper, flags), summary.json (with extra's keys) and trust.png
    to out_dir; returns the summary."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t = result.trust
    np.savez_compressed(out_dir / "trust.npz", depth=t.depth, lower=t.lower.astype(np.float32),
                        upper=t.upper.astype(np.float32), flagged=t.views.flagged,
                        channels=np.array(t.views.channels), scale=t.scale)
    info = dict(extra or {}, **summary(result), figure=figure)
    (out_dir / "summary.json").write_text(json.dumps(info, indent=1))
    if figure:
        import matplotlib.pyplot as plt

        from drivetrust3d.viz import trust_figure

        fig = trust_figure(result.images, t, lidar=result.lidar, title=title, subtitle=subtitle)
        fig.savefig(out_dir / "trust.png", dpi=130)
        plt.close(fig)
    return info
