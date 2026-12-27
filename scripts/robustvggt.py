"""RobustVGGT baseline (drivetrust3d/baselines/robustvggt.py): each image's feature score, from
the cached VGGT tokens (scripts/cache_tokens.py).

    python scripts/robustvggt.py --config configs/experiments/vggt_nuscenes_trainval01.yaml
    python scripts/robustvggt.py --config configs/experiments/vggt_waymo_val.yaml

Writes outputs/baselines/robustvggt/<benchmark>.csv: clip_id, step, channel, the raw mean cosine
similarity with the clip's first view, and the min-max normalised score the method thresholds.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from drivetrust3d.baselines.robustvggt import feature_scores, min_max  # noqa: E402
from drivetrust3d.cache.token_cache import load_tokens, tokens_root  # noqa: E402
from drivetrust3d.eval.benchmark_pixels import benchmark_runs  # noqa: E402

OUT_ROOT = REPO_ROOT / "outputs" / "baselines" / "robustvggt"


def resolve(path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else REPO_ROOT / path


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, required=True, help="a VGGT experiment YAML whose tokens are cached")
    args = p.parse_args()
    exp = yaml.safe_load(resolve(args.config).read_text())
    ds = yaml.safe_load(resolve(exp["dataset"]).read_text())
    (bench_dir,), _, _ = benchmark_runs(REPO_ROOT, [args.config])
    with open(Path(bench_dir) / "frames.csv") as f:
        frames = list(csv.DictReader(f))
    clips = list(dict.fromkeys(r["clip_id"] for r in frames))
    root = tokens_root(resolve(exp["cache_root"]), "vggt", ds["name"])
    files = {f.stem: f for f in root.glob("*/*.npz")}
    missing = [c for c in clips if c not in files]
    if missing:
        sys.exit(f"{len(missing)} benchmarked clips have no cached tokens, e.g. {missing[:3]}")
    out = OUT_ROOT / f"{Path(bench_dir).name}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["clip_id", "step", "channel", "cosine", "score"])
        for i, clip_id in enumerate(clips, 1):
            tokens, meta = load_tokens(files[clip_id])
            if meta["layers"] != [23]:
                sys.exit(f"{clip_id}: tokens of layers {meta['layers']}, not the last (23)")
            raw = feature_scores(tokens[:, 0])
            for step, channel, c, s in zip(meta["steps"], meta["channels"], raw, min_max(raw)):
                w.writerow([clip_id, step, channel, f"{c:.6f}", f"{s:.6f}"])
            if i % 200 == 0:
                print(f"[{i}/{len(clips)}] {clip_id}", flush=True)
    print(f"Wrote {out} ({len(clips)} clips)")


if __name__ == "__main__":
    main()
