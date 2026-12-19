"""Pick Waymo v2 segments by time of day and download the components the benchmark reads.

    python scripts/download_waymo.py --count 50 --dry-run
    python scripts/download_waymo.py --count 50

Needs gcloud signed in with an account that accepted the Waymo licence, and the `stats`
component of the split on disk (about 5 MB for validation, which this script fetches if absent).

Selection is deterministic: every Night segment, then Day segments spread evenly over the three
locations (Phoenix, San Francisco, other) in a fixed shuffled order, until --count is reached.
Dawn/Dusk segments are left out so the day/night slice stays clean. Segments already on disk
are always kept. The chosen list is written to configs/datasets/waymo_<split>_segments.txt, so a
results table can name exactly which segments it used. About 575 MB per segment.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
BUCKET = "gs://waymo_open_dataset_v_2_0_1"
COMPONENTS = ("camera_image", "camera_calibration", "lidar", "lidar_calibration", "lidar_pose",
              "vehicle_pose", "lidar_box", "lidar_camera_projection")


def gcloud() -> str:
    exe = shutil.which("gcloud") or str(Path.home() / "google-cloud-sdk/bin/gcloud")
    if not Path(exe).exists():
        sys.exit("gcloud not found; see README, Waymo")
    return exe


def read_stats(stats_dir: Path) -> dict:
    import pyarrow.parquet as pq

    c = "[StatsComponent]"
    out = {}
    for f in sorted(stats_dir.glob("*.parquet")):
        t = pq.read_table(f, columns=[f"{c}.time_of_day", f"{c}.location"]).to_pydict()
        out[f.stem] = (t[f"{c}.time_of_day"][0], t[f"{c}.location"][0])
    return out


def select(stats: dict, count: int, keep: set, seed: int = 0) -> list:
    chosen = set(keep) | {s for s, (tod, _) in stats.items() if tod == "Night"}
    by_loc = defaultdict(list)
    for s, (tod, loc) in sorted(stats.items()):
        if tod == "Day" and s not in chosen:
            by_loc[loc].append(s)
    rng = np.random.default_rng(seed)
    queues = [list(rng.permutation(v)) for _, v in sorted(by_loc.items())]
    while len(chosen) < count and any(queues):
        for q in queues:
            if q and len(chosen) < count:
                chosen.add(str(q.pop(0)))
    return sorted(chosen)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", default="validation")
    p.add_argument("--count", type=int, default=50, help="total segments, including those on disk")
    p.add_argument("--root", type=Path, default=REPO_ROOT / "data/waymo/v2.0.1")
    p.add_argument("--dry-run", action="store_true", help="print the selection, download nothing")
    args = p.parse_args()

    split_dir = args.root / args.split
    stats_dir = split_dir / "stats"
    if not any(stats_dir.glob("*.parquet")):
        stats_dir.mkdir(parents=True, exist_ok=True)
        subprocess.run([gcloud(), "storage", "cp", f"{BUCKET}/{args.split}/stats/*.parquet", str(stats_dir)], check=True)
    stats = read_stats(stats_dir)
    on_disk = {f.stem for f in (split_dir / "camera_image").glob("*.parquet")}
    segments = select(stats, args.count, on_disk)

    groups = defaultdict(int)
    for s in segments:
        groups[stats[s]] += 1
    print(f"{len(segments)} segments ({len(on_disk)} already on disk):")
    for (tod, loc), n in sorted(groups.items()):
        print(f"  {n:3d}  {tod:<10} {loc}")
    list_file = REPO_ROOT / f"configs/datasets/waymo_{args.split}_segments.txt"
    list_file.write_text("\n".join(segments) + "\n")
    print(f"Wrote {list_file.relative_to(REPO_ROOT)}")
    if args.dry_run:
        return

    for comp in COMPONENTS:
        (split_dir / comp).mkdir(parents=True, exist_ok=True)
        missing = [s for s in segments if not (split_dir / comp / f"{s}.parquet").exists()]
        print(f"{comp}: {len(missing)} to download")
        if missing:
            urls = "\n".join(f"{BUCKET}/{args.split}/{comp}/{s}.parquet" for s in missing)
            subprocess.run([gcloud(), "storage", "cp", "-I", str(split_dir / comp)], input=urls, text=True, check=True)


if __name__ == "__main__":
    main()
