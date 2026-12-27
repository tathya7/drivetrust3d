"""Is one method's failure-detection AUROC above another's beyond scene-to-scene chance?

    python scripts/compare_paired.py --config configs/experiments/vggt_nuscenes_trainval01.yaml configs/experiments/vggt_nuscenes_trainval10.yaml --pair outputs/head/vggt_nuscenes/predictions.npz "head (tokens) + calibrator" outputs/head/trust3r_nuscenes/predictions.npz "head (evidential (Trust3R)) + calibrator" --out outputs/baselines/vggt_nuscenes

Each --pair names two methods saved by train_head.py (file, method, file, method), scored on the
same LiDAR pixels. Per slice: both pooled AUROCs, a 95% interval of their difference from
resampling whole scenes (1000 resamples), and the number of scenes on which each is better
(scenes with at least 100 failed and 100 good pixels in the slice). The interval covers which
scenes were drawn, not a second training run of either method.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from drivetrust3d.cache.clip_cache import git_state  # noqa: E402
from drivetrust3d.eval.benchmark_pixels import (  # noqa: E402
    FOCAL_CORRECTED,
    benchmark_runs,
    load_benchmark_pixels,
    slice_panels,
)
from drivetrust3d.eval.uncertainty import DELTA_THRESHOLD  # noqa: E402
from drivetrust3d.uncertainty.intervals import Features  # noqa: E402

SLICES = ("moving objects", "night", "rain", "CAM_BACK", "40–80 m")
N_BINS = 4096  # score quantile bins; AUROC from the bin counts, ties within a bin counted half
N_RESAMPLES = 1000
MIN_PIXELS = 100


def resolve(path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else REPO_ROOT / path


def binned_auroc(pos: np.ndarray, neg: np.ndarray) -> np.ndarray:
    """AUROC from failed (pos) and good (neg) pixel counts per score bin, bins in increasing score
    along the last axis."""
    below = np.cumsum(neg, axis=-1) - neg
    return (pos * (below + 0.5 * neg)).sum(-1) / (pos.sum(-1) * neg.sum(-1))


def scene_counts(score, failed, scene, n_scenes):
    """(n_scenes, N_BINS) counts of failed and good pixels per score bin."""
    edges = np.quantile(score, np.linspace(0, 1, N_BINS + 1)[1:-1])
    key = scene * N_BINS + np.searchsorted(edges, score, side="right")
    count = lambda k: np.bincount(k, minlength=n_scenes * N_BINS).reshape(n_scenes, N_BINS).astype(np.float64)
    return count(key[failed]), count(key[~failed])


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, nargs="+", required=True, help="VGGT experiment YAML(s) of one rig")
    p.add_argument("--pair", nargs=4, action="append", required=True, metavar=("FILE_A", "METHOD_A", "FILE_B", "METHOD_B"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    bench_dirs, _, data_label = benchmark_runs(REPO_ROOT, args.config)
    px = load_benchmark_pixels(bench_dirs, FOCAL_CORRECTED)
    failed = Features(px).err >= np.log(DELTA_THRESHOLD)
    scene_of_frame = np.array([f["scene"] for f in px.frames])
    scenes, scene = np.unique(scene_of_frame[px.frame_id], return_inverse=True)
    groups = {"all": np.ones(len(px), dtype=bool)}
    groups |= {g: m for _, gs in slice_panels(px) for g, m in gs if g in SLICES}
    resamples = np.random.default_rng(args.seed).integers(0, len(scenes), size=(N_RESAMPLES, len(scenes)))
    weights = np.stack([np.bincount(r, minlength=len(scenes)) for r in resamples]).astype(np.float64)

    results = {"meta": {"data": data_label, "scenes": len(scenes), "resamples": N_RESAMPLES, "seed": args.seed,
                        "git": git_state(REPO_ROOT)}, "pairs": []}
    lines = [f"# Paired comparisons: VGGT on {data_label}", "",
             f"{len(scenes)} scenes. Difference: AUROC of the first method minus the second, with a 95% interval "
             f"from {N_RESAMPLES} resamples of whole scenes; scenes better: on how many scenes each is ahead "
             f"(scenes with at least {MIN_PIXELS} failed and {MIN_PIXELS} good pixels in the slice). One training run "
             "of each method: the interval does not cover a second run."]
    for file_a, name_a, file_b, name_b in args.pair:
        a = np.load(resolve(file_a))[name_a.replace(" ", "_")].astype(np.float64)
        b = np.load(resolve(file_b))[name_b.replace(" ", "_")].astype(np.float64)
        rows = {}
        for g, m in groups.items():
            ca = scene_counts(a[m], failed[m], scene[m], len(scenes))
            cb = scene_counts(b[m], failed[m], scene[m], len(scenes))
            auc_a, auc_b = binned_auroc(ca[0].sum(0), ca[1].sum(0)), binned_auroc(cb[0].sum(0), cb[1].sum(0))
            diffs = binned_auroc(weights @ ca[0], weights @ ca[1]) - binned_auroc(weights @ cb[0], weights @ cb[1])
            ok = (ca[0].sum(1) >= MIN_PIXELS) & (ca[1].sum(1) >= MIN_PIXELS)
            per_a, per_b = binned_auroc(ca[0][ok], ca[1][ok]), binned_auroc(cb[0][ok], cb[1][ok])
            lo, hi = np.percentile(diffs, [2.5, 97.5])
            rows[g] = {"auroc_a": float(auc_a), "auroc_b": float(auc_b), "difference": float(auc_a - auc_b),
                       "interval95": [float(lo), float(hi)], "scenes": int(ok.sum()),
                       "scenes_a_better": int((per_a > per_b).sum()), "scenes_b_better": int((per_b > per_a).sum())}
        results["pairs"].append({"a": [file_a, name_a], "b": [file_b, name_b], "slices": rows})
        lines += ["", f"## {name_a} ({Path(file_a).parent.name}) against {name_b} ({Path(file_b).parent.name})", "",
                  "| slice | AUROC, first | AUROC, second | difference | 95% interval | scenes better, first | scenes better, second |",
                  "|---|---:|---:|---:|---:|---:|---:|"]
        for g, r in rows.items():
            lo, hi = r["interval95"]
            lines.append(f"| {g} | {r['auroc_a']:.3f} | {r['auroc_b']:.3f} | {r['difference']:+.4f} | "
                         f"{lo:+.4f} to {hi:+.4f} | {r['scenes_a_better']} of {r['scenes']} | {r['scenes_b_better']} of {r['scenes']} |")
    out_dir = resolve(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    md = "\n".join(lines) + "\n"
    (out_dir / "paired.json").write_text(json.dumps(results, indent=1))
    (out_dir / "paired.md").write_text(md)
    print(md)
    print(f"Wrote {out_dir / 'paired.md'}")


if __name__ == "__main__":
    main()
