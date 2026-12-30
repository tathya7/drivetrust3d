"""DriveTrust3D on Hugging Face Spaces (ZeroGPU): which of VGGT's depths and camera images to trust.

Two tabs. nuScenes examples: figures made by make_presets.py (VGGT, the module and LiDAR, on
nuScenes-mini), served as files. Your images: VGGT and the module run here, on ZeroGPU, which
attaches a GPU only while a @spaces.GPU function runs. Each visitor has a daily GPU allowance; a
run takes a few seconds of it. Off ZeroGPU (e.g. on a Mac) the decorator does nothing and the
model runs on whatever device there is.
"""

from __future__ import annotations

import io
import json
import os
from pathlib import Path

import gradio as gr
import numpy as np
import spaces
import torch
from PIL import Image

from drivetrust3d.backbones.images import pick_device
from drivetrust3d.backbones.vggt import VGGTBackbone
from drivetrust3d.run import load_module, run_clip, summary

HERE = Path(__file__).parent
PRESETS = json.loads((HERE / "presets" / "presets.json").read_text())
MODULE = "hf:tathyab/drivetrust3d/vggt_nuscenes_head.json"
MAX_WIDTH = 1600  # VGGT sees 518 px wide anyway
# In the order the module expects: the front camera first, then clockwise seen from above.
CAMERAS = [("CAM_FRONT", "Front"), ("CAM_FRONT_RIGHT", "Front right"), ("CAM_BACK_RIGHT", "Back right"),
           ("CAM_BACK", "Back"), ("CAM_BACK_LEFT", "Back left"), ("CAM_FRONT_LEFT", "Front left")]
LABELS = dict(CAMERAS)
HEADERS = ["camera", "90% interval", "verdict"]

# On ZeroGPU, CUDA must not start before a @spaces.GPU call: say cuda and bf16 up front.
DEVICE = "cuda" if os.environ.get("SPACES_ZERO_GPU") else pick_device("auto")
backbone = VGGTBackbone(device=DEVICE, dtype=torch.bfloat16 if DEVICE == "cuda" else None)
module = load_module(MODULE, DEVICE)

INTRO = """# DriveTrust3D: which of VGGT's depths and camera images to trust

[VGGT](https://huggingface.co/facebook/VGGT-1B) turns a car's camera images into depth in one pass.
The [DriveTrust3D module](https://huggingface.co/tathyab/drivetrust3d) adds a calibrated 90%
interval to every pixel's depth and flags camera images not to trust. It was fitted against LiDAR on
170 nuScenes scenes. [Code and results](https://github.com/tathya7/drivetrust3d).

Under each camera image is its interval map: the depth is within that factor of the truth 90% of
the time, and darker means trust it less. A red frame marks a flagged image, with the reason."""

CREDIT = """Camera images in the examples: [nuScenes](https://www.nuscenes.org) by Motional, CC BY-NC-SA
4.0; this demo is not endorsed by Motional. The module is CC BY-NC-SA 4.0 and VGGT-1B CC BY-NC 4.0:
non-commercial use only. A research demo: not for operating a vehicle."""

UPLOAD_HELP = """Up to six landscape images of one moment from a car's surround cameras, placed as on the car.
The front image is required: the module compares every other image with it. Uploads run on a GPU
here and are not kept.

Without LiDAR the module assumes the nuScenes rig's typical scale, so the depth is relative. The
intervals and flags still hold, but they were calibrated on nuScenes' cameras and are approximate on
other cameras."""


def rows(s: dict) -> list:
    out = []
    for c in s["cameras"]:
        width = f"×{c['median_interval']:.2f}" if c["median_interval"] else "-"
        verdict = f"flagged: {c['why']}" if c["flagged"] else "ok"
        out.append([LABELS.get(c["camera"], c["camera"]), width, verdict])
    return out


def show_preset(title: str):
    p = next(p for p in PRESETS if p["title"] == title)
    s = p["summary"]
    note = (f"LiDAR scale for this clip: {s['scale']:.1f}. {s['flagged']} of {len(s['cameras'])} images flagged. "
            "Orange dots: LiDAR returns where VGGT's depth is off by 1.25× or more.")
    if p.get("note"):
        note += f"\n\n{p['note']}"
    return str(HERE / "presets" / p["figure"]), rows(s), note


def shrink(img: Image.Image) -> np.ndarray:
    img = img.convert("RGB")
    if img.width > MAX_WIDTH:
        img = img.resize((MAX_WIDTH, round(img.height * MAX_WIDTH / img.width)), Image.Resampling.BICUBIC)
    return np.asarray(img)


# ZeroGPU starts a call only if the visitor's daily allowance holds this much, while charging the
# seconds used (a few): a short reservation lets anonymous visitors (2 minutes a day) run it often.
@spaces.GPU(duration=30)
def analyse(images: list, channels: list):
    return run_clip(backbone, module, images, channels)


def figure(result) -> Image.Image:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from drivetrust3d.viz import trust_figure

    fig = trust_figure(result.images, result.trust, title="Your images: what the module trusts",
                       subtitle="VGGT, its own focal lengths; no LiDAR, so the rig's typical scale: the depth is "
                                "relative, the intervals and flags hold.")
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=100)
    plt.close(fig)
    return Image.open(io.BytesIO(buf.getvalue()))


def run_uploads(*images):
    if images[0] is None:
        raise gr.Error("Add the front camera's image: the module compares every other image with it.")
    pairs = [(cam, shrink(img)) for (cam, _), img in zip(CAMERAS, images) if img is not None]
    try:
        result = analyse([img for _, img in pairs], [cam for cam, _ in pairs])
    except ValueError as e:  # a portrait image, which VGGT would crop
        raise gr.Error(f"Use landscape images. {e}")
    s = summary(result)
    note = (f"{s['flagged']} of {len(s['cameras'])} images flagged. No LiDAR: the depth is relative "
            f"(the rig's typical scale, {s['scale']:.1f}).")
    return figure(result), rows(s), note


with gr.Blocks(title="DriveTrust3D") as demo:
    gr.Markdown(INTRO)
    with gr.Tab("nuScenes examples"):
        choice = gr.Dropdown([p["title"] for p in PRESETS], value=PRESETS[0]["title"], label="Example")
        preset_note = gr.Markdown()
        preset_figure = gr.Image(type="filepath", show_label=False)
        preset_table = gr.Dataframe(headers=HEADERS, interactive=False)
        choice.change(show_preset, choice, [preset_figure, preset_table, preset_note], api_name="preset")
        demo.load(show_preset, choice, [preset_figure, preset_table, preset_note])
    with gr.Tab("Your images"):
        gr.Markdown(UPLOAD_HELP)
        slots = {}
        for row in (("CAM_FRONT_LEFT", "CAM_FRONT", "CAM_FRONT_RIGHT"), ("CAM_BACK_LEFT", "CAM_BACK", "CAM_BACK_RIGHT")):
            with gr.Row():
                for cam in row:
                    label = LABELS[cam] + (" (required)" if cam == "CAM_FRONT" else "")
                    slots[cam] = gr.Image(type="pil", label=label, sources=["upload"], height=180)
        button = gr.Button("Run", variant="primary")
        upload_note = gr.Markdown()
        upload_figure = gr.Image(type="pil", show_label=False)
        upload_table = gr.Dataframe(headers=HEADERS, interactive=False)
        button.click(run_uploads, [slots[cam] for cam, _ in CAMERAS], [upload_figure, upload_table, upload_note],
                     api_name="run")
    gr.Markdown(CREDIT)

if __name__ == "__main__":
    demo.launch()
