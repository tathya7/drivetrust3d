"""The Space's preset clips: nuScenes-mini keyframes through VGGT and the module, with LiDAR scale.

    python demo/space/make_presets.py --dataroot data/nuscenes --module hf:tathyab/drivetrust3d/vggt_nuscenes_head.json

writes one trust figure per preset and presets.json to outputs/space/presets (git-ignored: the
figures hold nuScenes images, which never go in this repository; they go to the Space only, under
CC BY-NC-SA 4.0 with credit, as presets/). Two presets break one camera: a black frame, and the same camera's
image from another scene, as in scripts/stress_test.py.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from drivetrust3d.cli import NUSCENES_CREDIT, ROLE_NOTES, nuscenes_keyframe, seen_as  # noqa: E402

# (id, title, scene, keyframe, broken camera, how: "black" or another scene)
PRESETS = [
    ("singapore_day", "Day, Singapore: a parking lot (scene-0916)", "scene-0916", 20, None, None),
    ("boston_day", "Day, Boston: pedestrians and cyclists (scene-0103)", "scene-0103", 10, None, None),
    ("boston_intersection", "Day, Boston: a busy intersection (scene-0757)", "scene-0757", 10, None, None),
    ("night_street", "Night, Singapore: a big street at speed (scene-1077)", "scene-1077", 10, None, None),
    ("night_lighting", "Night, Singapore: difficult lighting (scene-1100)", "scene-1100", 10, None, None),
    ("night_rain", "Night, Singapore: after rain (scene-1094)", "scene-1094", 10, None, None),
    ("broken_black", "Broken camera: the back camera sends a black frame (scene-0916)", "scene-0916", 20,
     "CAM_BACK", "black"),
    ("broken_swapped", "Broken camera: the back-left image is from Boston (scene-0916, scene-0103)", "scene-0916",
     20, "CAM_BACK_LEFT", "scene-0103"),
]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataroot", type=Path, required=True)
    p.add_argument("--version", default="v1.0-mini")
    p.add_argument("--module", required=True)
    p.add_argument("--out", type=Path, default=REPO_ROOT / "outputs" / "space" / "presets")
    p.add_argument("--device", default="auto")
    args = p.parse_args()

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from drivetrust3d.backbones.images import pick_device
    from drivetrust3d.backbones.vggt import VGGTBackbone
    from drivetrust3d.data.sources import NuScenesSource
    from drivetrust3d.run import load_module, run_clip, summary
    from drivetrust3d.viz import trust_figure

    source = NuScenesSource(args.dataroot, args.version)
    device = pick_device(args.device)
    module = load_module(args.module, device)
    backbone = VGGTBackbone(device=device)
    args.out.mkdir(parents=True, exist_ok=True)
    index = []
    for pid, title, scene, keyframe, camera, how in PRESETS:
        clip, cam_to_world, lidar = nuscenes_keyframe(source, scene, keyframe)
        images, notes = list(clip.images), {}
        if camera:
            view = list(clip.channels).index(camera)
            if how == "black":
                from PIL import Image

                w, h = Image.open(images[view]).size
                images[view], notes[view] = np.zeros((h, w, 3), np.uint8), "black frame"
            else:
                other, _, _ = nuscenes_keyframe(source, how, keyframe)
                images[view], notes[view] = other.images[list(other.channels).index(camera)], f"image from {how}"
        result = run_clip(backbone, module, images, clip.channels, intrinsics=clip.intrinsics, cam_to_rig=cam_to_world,
                          steps=clip.steps, lidar=lidar)
        role = seen_as(module, scene)
        note = ROLE_NOTES[role].format(scene=scene) if role else None
        subtitle = (f"VGGT, focal-corrected, one LiDAR scale for the clip. {NUSCENES_CREDIT}"
                    + (f"\n{note}" if note else ""))
        fig = trust_figure(result.images, result.trust, lidar=result.lidar, title=title, subtitle=subtitle, notes=notes)
        fig.savefig(args.out / f"{pid}.png", dpi=110)
        plt.close(fig)
        info = summary(result)
        index.append({"id": pid, "title": title, "scene": scene, "keyframe": keyframe, "broken": camera,
                      "seen_as": role, "note": note, "figure": f"{pid}.png", "summary": info})
        print(f"{pid}: {info['flagged']} of {len(info['cameras'])} flagged, scale {info['scale']:.2f}", flush=True)
    (args.out / "presets.json").write_text(json.dumps(index, indent=1))
    print(f"Wrote {len(index)} presets to {args.out}")


if __name__ == "__main__":
    main()
