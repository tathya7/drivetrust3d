"""Lens test, part two: what field of view does the backbone assume for a camera seen alone?

scripts/lens_test.py crops one camera inside the usual six-camera clip. This runs single images
instead (one camera, one moment, nothing else in the input), on the same clips, to separate what the
backbone reads from the image itself from what it borrows from the other cameras:

  CAM_BACK            the wide-angle back camera as recorded (about 89 degrees)
  CAM_FRONT           a normal camera as recorded (about 65 degrees)
  CAM_FRONT x2.0      CAM_FRONT centre-cropped to half its field of view (about 35 degrees)

    python scripts/lens_alone.py --config configs/experiments/pi3x_nuscenes_trainval01.yaml

For each, the predicted horizontal focal length over the true one at the input size, and the field
of view that implies. Compare with the same cameras inside the clip in lens_test.py's summary.md.
Writes outputs/lens_test/<experiment>/alone.csv and alone.md.
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from drivetrust3d.backbones import load_backbone  # noqa: E402
from drivetrust3d.data.sources import open_source  # noqa: E402
from drivetrust3d.geometry import centre_crop_box  # noqa: E402
from lens_test import pick_clips, resolve  # noqa: E402

CASES = [("CAM_BACK", 1.0), ("CAM_FRONT", 1.0), ("CAM_FRONT", 2.0)]


def fov_deg(width: float, focal: float) -> float:
    return float(np.degrees(2 * np.arctan(width / (2 * focal))))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, required=True, help="experiment YAML (nuScenes)")
    p.add_argument("--dataroot", type=Path, help="overrides the dataset config's dataroot")
    p.add_argument("--scenes", type=int, default=40, help="scenes to sample, one clip each")
    p.add_argument("--device", default="auto")
    args = p.parse_args()

    from PIL import Image

    exp_path = resolve(args.config)
    exp = yaml.safe_load(exp_path.read_text())
    ds = yaml.safe_load(resolve(exp["dataset"]).read_text())
    if ds.get("format", "nuscenes") != "nuscenes":
        sys.exit("lens_alone.py needs a nuScenes dataset (CAM_BACK is nuScenes' wide-angle camera)")
    source = open_source(ds, args.dataroot.resolve() if args.dataroot else resolve(ds["dataroot"]))
    clips_cfg = {**exp["clips"], "num_steps": 1}
    backbone = load_backbone(exp["backbone"], device=args.device)
    picks = pick_clips(source, clips_cfg, args.scenes)

    rows, t0 = [], time.time()
    for k, (scene, start) in enumerate(picks, 1):
        clip = source.clip(scene, start, clips_cfg)
        sample = source.nusc.get_sample(clip.meta["sample_tokens"][0])
        for ch, zoom in CASES:
            cam = sample.cameras[ch]
            img = Image.open(clip.images[clip.channels.index(ch)]).convert("RGB")
            width, fx = cam.width, cam.intrinsics[0, 0]
            if zoom != 1.0:
                x0, y0, width, h = centre_crop_box((cam.width, cam.height), zoom)
                img = img.crop((x0, y0, x0 + width, y0 + h))
            out = backbone.predict([np.asarray(img)])
            true_f = fx * out.image_size[0] / width  # the crop's focal, at the backbone's input width
            pred_f = float(out.intrinsics[0][0, 0])
            rows.append({"clip_id": clip.clip_id, "camera": ch, "zoom": zoom,
                         "fov_true": fov_deg(width, fx), "focal_ratio": pred_f / true_f,
                         "fov_assumed": fov_deg(out.image_size[0], pred_f)})
        print(f"[{k}/{len(picks)}] {clip.clip_id} ({time.time() - t0:.0f} s)", flush=True)

    model = exp["backbone"]["name"]
    lines = [f"# Lens test, cameras alone: {model}", "",
             f"{len(picks)} clips, one per scene; each camera run as a single image. Medians.", "",
             "| camera | zoom | field of view, true | focal, pred / true | field of view, assumed |",
             "|---|---:|---:|---:|---:|"]
    for ch, zoom in CASES:
        r = [x for x in rows if x["camera"] == ch and x["zoom"] == zoom]
        lines.append(f"| {ch} | x{zoom:g} | {np.median([x['fov_true'] for x in r]):.0f}° | "
                     f"{np.median([x['focal_ratio'] for x in r]):.2f} | {np.median([x['fov_assumed'] for x in r]):.0f}° |")
    out_dir = REPO_ROOT / "outputs/lens_test" / exp_path.stem
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "alone.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (out_dir / "alone.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"Wrote {out_dir}")


if __name__ == "__main__":
    main()
