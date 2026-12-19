"""Write a small nuScenes index covering only the scenes on disk, keyframes only.

    python scripts/slim_nuscenes.py --dataroot data/nuscenes-trainval --out-version v1.0-trainval-part01

The full v1.0-trainval tables describe all 850 scenes and every 20 Hz sweep (sample_data.json is
1.3 GB), which takes about 10 GB of memory to load. Each file blob holds only about 85 scenes, and
the benchmark uses keyframes only. This script loads one table at a time, keeps the scenes whose
keyframe files all exist, and writes the trimmed tables to <dataroot>/<out-version>/, which the
loader opens like any release: NuScenes(dataroot, "v1.0-trainval-part01").

Rerun it after downloading more blobs; it rescans the files on disk. To index a new blob on its
own, so earlier indexes and their caches stay as they are, exclude the scenes already indexed:

    python scripts/slim_nuscenes.py --dataroot data/nuscenes-trainval --out-version v1.0-trainval-part10 \\
        --exclude-version v1.0-trainval-part01
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

COPY_AS_IS = ("calibrated_sensor", "sensor", "category", "attribute", "visibility", "log", "map")


def load(table_dir: Path, name: str) -> list:
    t = time.time()
    with open(table_dir / f"{name}.json") as f:
        records = json.load(f)
    print(f"  {name}: {len(records):,} records ({time.time() - t:.0f} s)")
    return records


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataroot", type=Path, required=True)
    p.add_argument("--version", default="v1.0-trainval")
    p.add_argument("--out-version", required=True)
    p.add_argument("--exclude-version", nargs="*", default=[],
                   help="slim indexes whose scenes to leave out, e.g. v1.0-trainval-part01")
    args = p.parse_args()

    src = args.dataroot / args.version
    dst = args.dataroot / args.out_version
    if dst.resolve() == src.resolve():
        raise SystemExit("--out-version must differ from --version")
    print(f"Reading {src}")

    excluded = set()
    for v in args.exclude_version:
        with open(args.dataroot / v / "scene.json") as f:
            excluded |= {s["token"] for s in json.load(f)}
    scenes = [s for s in load(src, "scene") if s["token"] not in excluded]
    if excluded:
        print(f"  leaving out {len(excluded)} scenes already in {', '.join(args.exclude_version)}")
    samples = load(src, "sample")

    # Keyframe sample_data only; this is the largest table, so drop the rest straight away.
    sample_data = [sd for sd in load(src, "sample_data") if sd["is_key_frame"]]
    gc.collect()
    data_by_sample: dict = {}
    for sd in sample_data:
        data_by_sample.setdefault(sd["sample_token"], []).append(sd)

    # A scene is usable when every keyframe file of every one of its samples is on disk.
    samples_by_scene: dict = {}
    for s in samples:
        samples_by_scene.setdefault(s["scene_token"], []).append(s["token"])
    keep_scenes = set()
    for scene in scenes:
        tokens = samples_by_scene.get(scene["token"], [])
        if tokens and all((args.dataroot / sd["filename"]).exists()
                          for t in tokens for sd in data_by_sample.get(t, [])):
            keep_scenes.add(scene["token"])
    keep_samples = {t for sc in keep_scenes for t in samples_by_scene[sc]}
    print(f"Scenes with all keyframe files on disk: {len(keep_scenes)} of {len(scenes)}")
    if not keep_scenes:
        raise SystemExit("No complete scenes found; check that the blobs are extracted into --dataroot")

    out = {
        "scene": [s for s in scenes if s["token"] in keep_scenes],
        "sample": [s for s in samples if s["token"] in keep_samples],
        "sample_data": [sd for sd in sample_data if sd["sample_token"] in keep_samples],
    }
    del sample_data, data_by_sample
    gc.collect()

    keep_poses = {sd["ego_pose_token"] for sd in out["sample_data"]}
    out["ego_pose"] = [e for e in load(src, "ego_pose") if e["token"] in keep_poses]
    gc.collect()
    out["sample_annotation"] = [a for a in load(src, "sample_annotation") if a["sample_token"] in keep_samples]
    gc.collect()
    keep_instances = {a["instance_token"] for a in out["sample_annotation"]}
    out["instance"] = [i for i in load(src, "instance") if i["token"] in keep_instances]
    for name in COPY_AS_IS:
        out[name] = load(src, name)

    dst.mkdir(exist_ok=True)
    for name, records in out.items():
        with open(dst / f"{name}.json", "w") as f:
            json.dump(records, f)
    size = sum(f.stat().st_size for f in dst.glob("*.json")) / 1e6
    print(f"Wrote {dst} ({size:.0f} MB): {len(out['scene'])} scenes, {len(out['sample']):,} keyframes, "
          f"{len(out['sample_annotation']):,} annotations")


if __name__ == "__main__":
    main()
