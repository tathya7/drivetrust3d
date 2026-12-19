"""Check ground truth accumulated from neighbouring LiDAR sweeps against the current sweep.

    python scripts/check_accumulated_gt.py --config configs/experiments/vggt_nuscenes_trainval01_ms.yaml
    python scripts/check_accumulated_gt.py --config configs/experiments/vggt_waymo_val_ms.yaml --clips 40

For a sample of cached clips, builds depth from the neighbouring sweeps only (the current
sweep held out) and compares it with the current sweep's depth at the pixels where both exist,
under three settings: no filtering, the occlusion filter, and ICP registration plus the
occlusion filter (drivetrust3d/gt/accumulate.py, drivetrust3d/gt/registration.py). A pixel disagrees when
the two depths differ by a factor of 1.25 or more, the same threshold that marks a backbone
failure, so added ground truth should disagree far less often than the backbone fails. It also
reports how many pixels the added sweeps contribute. Pixels where the current sweep has a
return are where the comparison is possible; added depths elsewhere are assumed to behave alike.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from drivetrust3d.cache.clip_cache import load_clip  # noqa: E402
from drivetrust3d.data.sources import open_source  # noqa: E402
from drivetrust3d.eval.benchmark_pixels import DISTANCE_BANDS  # noqa: E402


def resolve(path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else REPO_ROOT / path


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, required=True, help="experiment YAML with ground_truth.extra_sweeps")
    p.add_argument("--clips", type=int, default=30, help="clips to sample (spread over scenes)")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    exp = yaml.safe_load(resolve(args.config).read_text())
    ds = yaml.safe_load(resolve(exp["dataset"]).read_text())
    extra = exp["ground_truth"]["extra_sweeps"]
    min_depth, max_depth = exp["eval"]["min_depth"], exp["eval"]["max_depth"]
    source = open_source(ds, resolve(ds["dataroot"]))
    files = sorted((resolve(exp["cache_root"]) / exp["backbone"]["name"] / ds["name"]).glob("*/*.npz"))
    rng = np.random.default_rng(args.seed)
    files = sorted(rng.choice(files, size=min(args.clips, len(files)), replace=False))

    settings = {"none": dict(occlusion_filter=False, register=False),
                "occlusion": dict(occlusion_filter=True, register=False),
                "ICP + occlusion": dict(occlusion_filter=True, register=True)}
    pairs = {name: [] for name in settings}  # -> [(current depth, held-out depth)] per image
    n_base = n_full = 0
    for k, path in enumerate(files, 1):
        output, meta = load_clip(path)
        size, boxes = output.image_size, output.content_boxes()
        full = source.ground_truth(meta, size, boxes, min_depth, extra_sweeps=extra)  # source's defaults
        for name, kw in settings.items():
            held = source.ground_truth(meta, size, boxes, min_depth, extra_sweeps=extra, holdout=True, **kw)
            for f, h in zip(full, held):
                cur = np.where(f.accumulated, 0, f.depth)
                m = (cur > min_depth) & (cur <= max_depth) & (h.depth > 0)
                pairs[name].append((cur[m], h.depth[m]))
        for f in full:
            ok = (f.depth > min_depth) & (f.depth <= max_depth)
            n_base += int((ok & ~f.accumulated).sum())
            n_full += int(ok.sum())
        print(f"[{k}/{len(files)}] {meta['clip_id']}", flush=True)

    print(f"\n{ds['name']}: {len(files)} clips, extra sweeps {extra}")
    n_images = len(pairs["none"])
    print(f"LiDAR pixels per image: {n_base / n_images:,.0f} from the current sweep, "
          f"{n_full / n_images:,.0f} with added sweeps, the source's default settings (x{n_full / n_base:.2f})")
    print("\nHeld-out check: added depth vs current sweep where both exist")
    print(f"{'filtering':<18}{'range':<10}{'pixels':>10}{'off >=1.25x':>13}{'off >=1.05x':>13}{'median |rel|':>14}")
    for setting in settings:
        cur = np.concatenate([c for c, _ in pairs[setting]])
        held = np.concatenate([h for _, h in pairs[setting]])
        err = np.abs(np.log(held / cur))
        for name, m in [("all", np.ones_like(cur, bool))] + [
                (f"{lo:.0f}-{hi:.0f} m", (cur > lo) & (cur <= hi)) for lo, hi in DISTANCE_BANDS]:
            print(f"{setting:<18}{name:<10}{m.sum():>10,}{np.mean(err[m] >= np.log(1.25)):>13.2%}"
                  f"{np.mean(err[m] >= np.log(1.05)):>13.2%}{np.median(np.abs(held[m] / cur[m] - 1)):>14.3f}")


if __name__ == "__main__":
    main()
