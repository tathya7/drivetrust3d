"""Score each cached view's camera orientation against the true rig (drivetrust3d/eval/pose.py).

    python scripts/score_poses.py --config configs/experiments/vggt_nuscenes_trainval01.yaml

Reads only the cache and the dataset's calibration and poses (no LiDAR), and writes, next to the
experiment's benchmark (outputs/benchmark/<experiment>/):
  poses.csv   one row per image: clip, step, camera, rotation error against the rig (degrees),
              and the backbone's mean log-scale confidence over the image (a view-level score)
and prints the error per camera, day and night.
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from drivetrust3d.cache.clip_cache import load_clip  # noqa: E402
from drivetrust3d.data.sources import open_source  # noqa: E402
from drivetrust3d.eval.pose import rig_rotation_errors  # noqa: E402

# Each backbone's confidence on a log scale: VGGT's is 1 + exp(x), Pi3X's is the logit x itself.
LOG_CONFIDENCE = {"vggt": np.log, "pi3x": lambda c: c}
THRESHOLDS = (10.0, 30.0, 90.0)  # degrees, for the summary


def resolve(path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else REPO_ROOT / path


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, required=True, help="experiment YAML")
    p.add_argument("--dataroot", type=Path, help="overrides the dataset config's dataroot")
    p.add_argument("--out", type=Path, help="output folder (default outputs/benchmark/<experiment>)")
    args = p.parse_args()

    exp_path = resolve(args.config)
    exp = yaml.safe_load(exp_path.read_text())
    ds = yaml.safe_load(resolve(exp["dataset"]).read_text())
    backbone = exp["backbone"]["name"]
    dataroot = args.dataroot.resolve() if args.dataroot else resolve(ds["dataroot"])
    out_dir = args.out.resolve() if args.out else REPO_ROOT / "outputs/benchmark" / exp_path.stem
    clip_files = sorted((resolve(exp["cache_root"]) / backbone / ds["name"]).glob("*/*.npz"))
    if not clip_files:
        sys.exit(f"No cached clips for {exp_path.stem}")
    source = open_source(ds, dataroot)
    log_conf = LOG_CONFIDENCE[backbone]

    rows = []
    for k, path in enumerate(clip_files, 1):
        output, meta = load_clip(path)
        boxes = output.content_boxes()
        truth = source.camera_poses(meta, boxes)
        err = rig_rotation_errors(output.cam_from_world, np.stack([t[0] for t in truth]),
                                  output.intrinsics, [t[1] for t in truth], meta["steps"])
        night = source.conditions(meta["scene"])["night"]
        for i, (x0, y0, w, h) in enumerate(boxes):
            conf = output.depth_conf[i, y0:y0 + h, x0:x0 + w]
            rows.append({"clip_id": meta["clip_id"], "scene": meta["scene"], "step": meta["steps"][i],
                         "channel": meta["channels"][i], "night": night,
                         "rotation_error": round(float(err[i]), 4),
                         "view_confidence": round(float(np.mean(log_conf(conf.astype(np.float64)))), 6)})
        if k % 100 == 0 or k == len(clip_files):
            print(f"[{k}/{len(clip_files)}] {meta['clip_id']}", flush=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "poses.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("\n" + summary(rows, f"{backbone} on {exp_path.stem}"))
    print(f"Wrote {out_dir / 'poses.csv'}")


def summary(rows, title) -> str:
    groups = defaultdict(list)
    for r in rows:
        groups[(r["channel"], r["night"])].append(r["rotation_error"])
        groups[("all", r["night"])].append(r["rotation_error"])
    head = "| camera | light | views | median | " + " | ".join(f"> {t:g}°" for t in THRESHOLDS) + " |"
    lines = [f"Rotation error against the rig, {title}", "", head, "|---|---|---:|---:|" + "---:|" * len(THRESHOLDS)]
    for (ch, night), e in sorted(groups.items(), key=lambda kv: (kv[0][0] == "all", kv[0][0], kv[0][1])):
        e = np.asarray(e)
        cells = " | ".join(f"{np.mean(e > t):.0%}" for t in THRESHOLDS)
        lines.append(f"| {ch} | {'night' if night else 'day'} | {len(e)} | {np.median(e):.1f}° | {cells} |")
    return "\n".join(lines)


if __name__ == "__main__":
    main()
