"""Run a frozen backbone once per clip and cache its outputs.

    python scripts/extract_features.py --config configs/experiments/vggt_nuscenes_mini.yaml --max-clips 1
    python scripts/extract_features.py --config configs/experiments/vggt_nuscenes_mini.yaml --scenes scene-1077
    python scripts/extract_features.py ... --dataroot /kaggle/input/nuscenes-mini --cache-root /kaggle/working/cache
    python scripts/extract_features.py --config configs/experiments/vggt_waymo_val.yaml

Clips already in the cache are skipped, so an interrupted run resumes where it stopped.
"""

from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from drivetrust3d.backbones import load_backbone  # noqa: E402
from drivetrust3d.cache.clip_cache import clip_path, git_state, save_clip  # noqa: E402
from drivetrust3d.data.sources import open_source  # noqa: E402


def resolve(path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else REPO_ROOT / path


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, required=True, help="experiment YAML")
    p.add_argument("--dataroot", type=Path, help="overrides the dataset config's dataroot")
    p.add_argument("--cache-root", type=Path, help="overrides the experiment's cache_root")
    p.add_argument("--scenes", nargs="+", help="only these scenes (default: all)")
    p.add_argument("--clips-per-scene", type=int, help="only this many clips per scene, spread evenly")
    p.add_argument("--max-clips", type=int, help="stop after this many new clips")
    p.add_argument("--device", default="auto", help="cuda, mps, cpu or auto")
    p.add_argument("--overwrite", action="store_true", help="recompute clips already in the cache")
    args = p.parse_args()

    exp = yaml.safe_load(resolve(args.config).read_text())
    ds = yaml.safe_load(resolve(exp["dataset"]).read_text())
    dataroot = args.dataroot.resolve() if args.dataroot else resolve(ds["dataroot"])
    cache_root = args.cache_root.resolve() if args.cache_root else resolve(exp["cache_root"])
    clips_cfg = exp["clips"]

    source = open_source(ds, dataroot)
    scenes = args.scenes or source.scenes()
    jobs = []
    for scene in scenes:
        starts = source.clip_starts(scene, clips_cfg)
        if args.clips_per_scene and len(starts) > args.clips_per_scene:
            # evenly spaced, away from the scene's ends; one clip per scene is the middle one
            n = args.clips_per_scene
            starts = [starts[round((len(starts) - 1) * (k + 1) / (n + 1))] for k in range(n)]
        for start in starts:
            out = clip_path(cache_root, exp["backbone"]["name"], ds["name"], scene, f"{scene}_{start:03d}")
            if args.overwrite or not out.exists():
                jobs.append((scene, start, out))
    if args.max_clips is not None:
        jobs = jobs[: args.max_clips]
    print(f"{len(jobs)} clips to compute in {len(scenes)} scenes -> {cache_root}")
    if not jobs:
        return

    git = git_state(REPO_ROOT)
    if git["dirty"] or git["commit"] is None:
        print("warning: uncommitted changes; these results will not map to an exact commit")
    t0 = time.time()
    backbone = load_backbone(exp["backbone"], args.device)
    print(f"Loaded {backbone.describe()} in {time.time() - t0:.0f} s")

    for i, (scene, start, out) in enumerate(jobs, 1):
        t = time.time()
        clip = source.clip(scene, start, clips_cfg)
        if "intrinsics" in exp["backbone"].get("conditions", ()):
            if clip.intrinsics is None:
                sys.exit(f"{ds['name']} clips carry no intrinsics, which this backbone needs as input")
            output = backbone.predict(clip.images, intrinsics=clip.intrinsics)
        else:
            output = backbone.predict(clip.images)
        meta = {
            "clip_id": clip.clip_id,
            "scene": scene,
            "dataset": ds["name"],
            "version": ds["version"],
            "start": start,
            **clip.meta,
            "channels": clip.channels,
            "steps": clip.steps,
            "image_size": list(output.image_size),
            "source_size": list(clip.source_sizes[0]),
            "source_sizes": [list(s) for s in clip.source_sizes],
            "backbone": backbone.describe(),
            "experiment": exp,
            "git": git,
            "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        save_clip(out, output, meta)
        print(f"[{i}/{len(jobs)}] {clip.clip_id}: {len(clip.images)} frames in {time.time() - t:.1f} s -> {out.relative_to(cache_root)}", flush=True)


if __name__ == "__main__":
    main()
