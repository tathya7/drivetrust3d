"""The demo's GPU side: the module on uploaded camera images, as a RunPod Serverless worker.

    python -m drivetrust3d.serve

runs the worker (it needs the `serve` extra, the RunPod SDK); demo/runpod/Dockerfile builds it.
Locally, handle({"input": ...}) runs one job.

A job's input:

    {"images": [{"camera": "CAM_FRONT", "data": "<base64 JPEG or PNG>"}, ...], "scale": 24.0}

one image per camera of one moment, the front camera first (the similarity check compares every
image with the first); "scale" is optional and metric, else the module's typical scale. Output:

    {"summary": <drivetrust3d.run.summary>, "figure_png": "<base64 PNG of the trust figure>"}

or {"error": "..."}, which RunPod reports as a failed job. No image is kept after the job.

VGGT's weights come from RunPod's cached model (the endpoint's Model field set to
facebook/VGGT-1B) when present, else download from the Hugging Face Hub on the first start.
"""

from __future__ import annotations

import base64
import io
import os
from pathlib import Path

import numpy as np

MODULE = os.environ.get("DRIVETRUST3D_MODULE", "hf:tathyab/drivetrust3d/vggt_nuscenes_head.json")
RUNPOD_CACHE = Path("/runpod-volume/huggingface-cache/hub")
MAX_IMAGES = 6
MAX_WIDTH = 1600  # wider images are shrunk first; VGGT sees them at 518 px wide anyway
MAX_PIXELS = 40_000_000
TITLE = "Your images: what the module trusts"
SUBTITLE = ("VGGT, its own focal lengths; no LiDAR, so the rig's typical scale: the depth is relative, "
            "the intervals and flags hold.")

_loaded = {}


def vggt_checkpoint(cache: Path = RUNPOD_CACHE) -> str:
    """The cached VGGT-1B snapshot folder on a RunPod worker, else the Hub name."""
    from drivetrust3d.backbones.vggt import DEFAULT_CHECKPOINT

    found = sorted((cache / "models--facebook--VGGT-1B" / "snapshots").glob("*/model.safetensors"))
    return str(found[-1].parent) if found else DEFAULT_CHECKPOINT


def load():
    """(backbone, module), loaded once per worker."""
    if not _loaded:
        from drivetrust3d.backbones.vggt import VGGTBackbone
        from drivetrust3d.run import load_module

        backbone = VGGTBackbone(vggt_checkpoint())
        _loaded["pair"] = (backbone, load_module(MODULE, backbone.device))
    return _loaded["pair"]


def decode(data: str) -> np.ndarray:
    """A base64 JPEG or PNG -> (H, W, 3) uint8 RGB, at most MAX_WIDTH wide."""
    from PIL import Image

    Image.MAX_IMAGE_PIXELS = MAX_PIXELS
    img = Image.open(io.BytesIO(base64.b64decode(data, validate=True)))
    img = img.convert("RGB")
    if img.width > MAX_WIDTH:
        img = img.resize((MAX_WIDTH, round(img.height * MAX_WIDTH / img.width)), Image.Resampling.BICUBIC)
    return np.asarray(img)


def figure_png(result, title: str = TITLE, subtitle: str = SUBTITLE, dpi: int = 100) -> bytes:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from drivetrust3d.viz import trust_figure

    fig = trust_figure(result.images, result.trust, title=title, subtitle=subtitle)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi)
    plt.close(fig)
    return buf.getvalue()


def handle(job: dict) -> dict:
    from drivetrust3d.run import run_clip, summary

    inp = job.get("input") or {}
    items = inp.get("images")
    if not isinstance(items, list) or not 1 <= len(items) <= MAX_IMAGES:
        return {"error": f"send 1 to {MAX_IMAGES} images, one per camera, the front camera first"}
    scale = inp.get("scale")
    if scale is not None and not (isinstance(scale, (int, float)) and 0 < scale < 1e4):
        return {"error": "scale must be a positive number (metres per unit of VGGT depth)"}
    images, channels = [], []
    for k, item in enumerate(items):
        camera = item.get("camera") if isinstance(item, dict) else None
        if not isinstance(camera, str) or not 0 < len(camera) <= 40:
            return {"error": f"image {k + 1}: give its camera's name"}
        try:
            images.append(decode(item.get("data") or ""))
        except Exception:
            return {"error": f"image {k + 1} ({camera}) is not a JPEG or PNG this worker can read"}
        channels.append(camera)
    backbone, module = load()
    try:
        result = run_clip(backbone, module, images, channels, scale=scale)
    except ValueError as e:  # e.g. a portrait image, which VGGT would crop
        return {"error": str(e)}
    return {"summary": summary(result), "figure_png": base64.b64encode(figure_png(result)).decode("ascii")}


def main() -> None:
    import runpod

    load()  # before the first job, so the worker is ready when it reports in
    runpod.serverless.start({"handler": handle})


if __name__ == "__main__":
    main()
