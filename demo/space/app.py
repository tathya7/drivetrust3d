"""DriveTrust3D on Hugging Face Spaces: which of VGGT's depths and camera images to trust.

Two tabs. nuScenes examples: figures made by make_presets.py (VGGT, the module and LiDAR, on
nuScenes-mini), served as files. Your images: sent to the RunPod Serverless worker
(drivetrust3d/serve.py), which runs VGGT and the module on a GPU. The Space itself needs no GPU.

Secrets (Space settings): RUNPOD_API_KEY and RUNPOD_ENDPOINT_ID; without them the upload tab
says it is off. DAILY_LIMIT (default 200) caps GPU jobs per day, one job at a time.
"""

from __future__ import annotations

import base64
import datetime
import io
import json
import os
import threading
import time
from pathlib import Path

import gradio as gr
import requests
from PIL import Image

HERE = Path(__file__).parent
PRESETS = json.loads((HERE / "presets" / "presets.json").read_text())
API = os.environ.get("RUNPOD_API_BASE", "https://api.runpod.ai/v2")
ENDPOINT = os.environ.get("RUNPOD_ENDPOINT_ID", "")
API_KEY = os.environ.get("RUNPOD_API_KEY", "")
DAILY_LIMIT = int(os.environ.get("DAILY_LIMIT", "200"))
WAIT_S = 240  # a cold GPU worker takes about a minute to load VGGT
MAX_WIDTH = 1600
# In the order the module expects: the front camera first, then clockwise seen from above.
CAMERAS = [("CAM_FRONT", "Front"), ("CAM_FRONT_RIGHT", "Front right"), ("CAM_BACK_RIGHT", "Back right"),
           ("CAM_BACK", "Back"), ("CAM_BACK_LEFT", "Back left"), ("CAM_FRONT_LEFT", "Front left")]
LABELS = dict(CAMERAS)
HEADERS = ["camera", "90% interval", "verdict"]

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

UPLOAD_HELP = """Up to six images of one moment from a car's surround cameras, placed as on the car.
The front image is required: the module compares every other image with it. Uploads run on a GPU
and are not kept. The first run can take a minute while a GPU starts.

Without LiDAR the module assumes the nuScenes rig's typical scale, so the depth is relative. The
intervals and flags still hold, but they were calibrated on nuScenes' cameras and are approximate on
other cameras."""


def rows(summary: dict) -> list:
    out = []
    for c in summary["cameras"]:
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


def encode(img: Image.Image) -> str:
    img = img.convert("RGB")
    if img.width > MAX_WIDTH:
        img = img.resize((MAX_WIDTH, round(img.height * MAX_WIDTH / img.width)), Image.Resampling.BICUBIC)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    return base64.b64encode(buf.getvalue()).decode("ascii")


_jobs = {"day": None, "count": 0}
_lock = threading.Lock()


def take_a_job() -> bool:
    with _lock:
        today = datetime.date.today()
        if _jobs["day"] != today:
            _jobs["day"], _jobs["count"] = today, 0
        if _jobs["count"] >= DAILY_LIMIT:
            return False
        _jobs["count"] += 1
        return True


def run_on_gpu(job_input: dict) -> dict:
    """POST the job, poll until it ends; the worker's output, or gr.Error."""
    headers = {"Authorization": f"Bearer {API_KEY}"}
    r = requests.post(f"{API}/{ENDPOINT}/run", json={"input": job_input}, headers=headers, timeout=30)
    r.raise_for_status()
    job_id = r.json()["id"]
    deadline = time.time() + WAIT_S
    while time.time() < deadline:
        time.sleep(2)
        s = requests.get(f"{API}/{ENDPOINT}/status/{job_id}", headers=headers, timeout=30).json()
        if s.get("status") == "COMPLETED":
            out = s.get("output") or {}
            if "error" in out:
                raise gr.Error(out["error"])
            return out
        if s.get("status") in ("FAILED", "CANCELLED", "TIMED_OUT"):
            raise gr.Error(f"The GPU job failed: {s.get('error') or s.get('status')}")
    requests.post(f"{API}/{ENDPOINT}/cancel/{job_id}", headers=headers, timeout=30)
    raise gr.Error("No GPU was free in time. Try again in a minute.")


def run_uploads(*images):
    if not (ENDPOINT and API_KEY):
        raise gr.Error("Running your own images is switched off at the moment; the nuScenes examples still work.")
    if images[0] is None:
        raise gr.Error("Add the front camera's image: the module compares every other image with it.")
    if not take_a_job():
        raise gr.Error("Today's GPU runs are used up. Try again tomorrow, or run it yourself from the GitHub repo.")
    job = {"images": [{"camera": cam, "data": encode(img)} for (cam, _), img in zip(CAMERAS, images) if img is not None]}
    out = run_on_gpu(job)
    figure = Image.open(io.BytesIO(base64.b64decode(out["figure_png"])))
    s = out["summary"]
    note = (f"{s['flagged']} of {len(s['cameras'])} images flagged. No LiDAR: the depth is relative "
            f"(the rig's typical scale, {s['scale']:.1f}).")
    return figure, rows(s), note


with gr.Blocks(title="DriveTrust3D") as demo:
    gr.Markdown(INTRO)
    with gr.Tab("nuScenes examples"):
        choice = gr.Dropdown([p["title"] for p in PRESETS], value=PRESETS[0]["title"], label="Example")
        preset_note = gr.Markdown()
        preset_figure = gr.Image(type="filepath", label="What the module trusts", show_label=False)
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
        button = gr.Button("Run on a GPU", variant="primary")
        upload_note = gr.Markdown()
        upload_figure = gr.Image(type="pil", show_label=False)
        upload_table = gr.Dataframe(headers=HEADERS, interactive=False)
        button.click(run_uploads, [slots[cam] for cam, _ in CAMERAS], [upload_figure, upload_table, upload_note],
                     concurrency_limit=1, api_name="run")
    gr.Markdown(CREDIT)

if __name__ == "__main__":
    demo.launch()
