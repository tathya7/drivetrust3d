"""Score the backbone's own confidence as an uncertainty estimate, per slice.

    python scripts/eval_uncertainty.py --config configs/experiments/vggt_nuscenes_mini.yaml
    python scripts/eval_uncertainty.py --config ... --alignment frame_scale_shift

Reads outputs/benchmark/<experiment>/ from run_benchmark.py and writes, next to it:
  uncertainty_<alignment>.md     ranking, failure detection and calibration per slice
  uncertainty_<alignment>.json   the same numbers, for comparing methods later
  calibration_<alignment>.png    coverage vs nominal level per slice (on the diagonal = calibrated)

Ranking and failure detection use the backbone's confidence as it is. Calibration needs intervals, so
confidence is mapped to error quantiles per confidence bin (drivetrust3d/eval/uncertainty.py),
fitted on half the scenes and scored on the other half, then the other way round. A constant
interval fitted the same way is the no-information baseline. See the module docstring for the
definitions.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from drivetrust3d.eval.benchmark_pixels import backbone_label, benchmark_runs, load_benchmark_pixels, slice_panels  # noqa: E402
from drivetrust3d.eval.depth import ALIGNMENTS  # noqa: E402
from drivetrust3d.eval.plot_style import ALIGNMENT_LABEL, RC, TEXT, TEXT_2, group_colors, style_axes  # noqa: E402
from drivetrust3d.eval.uncertainty import (  # noqa: E402
    DELTA_THRESHOLD,
    LEVELS,
    BinnedQuantiles,
    assign_bins,
    auroc,
    interval_ece,
    log_ratio_error,
    sparsification,
)

N_CALIBRATION_BINS = 20
I90 = list(LEVELS).index(0.9)


def scene_folds(scenes: np.ndarray, night: np.ndarray) -> np.ndarray:
    """Fold 0 or 1 per pixel: scenes sorted by (night, name) and dealt alternately, so both
    folds get day and night scenes."""
    names = sorted(set(zip(night, scenes)))
    fold_of = {scene: i % 2 for i, (_, scene) in enumerate(names)}
    return np.array([fold_of[s] for s in scenes], dtype=np.int8)


def cross_fitted(conf: np.ndarray, err: np.ndarray, folds: np.ndarray, n_bins: int):
    """Per pixel, from a model fitted on the other fold: index of the first level whose interval
    covers it (len(LEVELS) if none), and the 90% bound."""
    first = np.full(len(err), len(LEVELS), dtype=np.int8)
    bound90 = np.empty(len(err), dtype=np.float32)
    for f in (0, 1):
        held_out = folds == f
        model = BinnedQuantiles.fit(conf[~held_out], err[~held_out], LEVELS, n_bins)
        b = assign_bins(conf[held_out], model.interior_edges)
        e = err[held_out]
        idx = np.full(len(e), len(LEVELS), dtype=np.int8)
        for j in reversed(range(len(LEVELS))):  # bounds grow with level: keep the lowest that covers
            idx[e <= model.quantiles[b, j]] = j
        first[held_out] = idx
        bound90[held_out] = model.quantiles[b, I90]
    return first, bound90


def slice_metrics(mask, abs_rel, log_err, conf, calib) -> dict:
    a, le, c = abs_rel[mask], log_err[mask], conf[mask]
    failed = le >= np.log(DELTA_THRESHOLD)
    sp = sparsification(a, -c)
    out = {
        "pixels": int(mask.sum()),
        "abs_rel": float(a.mean()),
        "failure_rate": float(failed.mean()),
        "ause": sp.ause,
        "oracle_gain": sp.oracle_gain,
        "auroc": auroc(-c, failed),
        "curve": sp.model.round(5).tolist(),
        "oracle_curve": sp.oracle.round(5).tolist(),
    }
    for name, (first, bound90) in calib.items():
        cov = np.array([(first[mask] <= j).mean() for j in range(len(LEVELS))])
        out[name] = {
            "coverage": cov.round(4).tolist(),
            "coverage90": float(cov[I90]),
            "ece": interval_ece(cov, LEVELS),
            "width90": float(np.exp(bound90[mask].astype(np.float64)).mean()),
        }
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, nargs="+", required=True,
                   help="experiment YAML(s); several are pooled, e.g. a day and a night blob")
    p.add_argument("--alignment", choices=ALIGNMENTS, default="clip_scale")
    p.add_argument("--bench-dir", type=Path, nargs="+", default=[],
                   help="default outputs/benchmark/<experiment>, one per config")
    args = p.parse_args()

    bench_dirs, bench, data_label = benchmark_runs(REPO_ROOT, args.config, args.bench_dir)
    model = backbone_label(REPO_ROOT, args.config)
    px = load_benchmark_pixels(bench_dirs, args.alignment)
    bench.mkdir(parents=True, exist_ok=True)
    abs_rel = np.abs(px.aligned - px.gt) / px.gt
    log_err = log_ratio_error(px.aligned, px.gt)
    folds = scene_folds(px.frame_column("scene"), px.frame_column("night"))
    calib = {
        "constant": cross_fitted(px.conf, log_err, folds, n_bins=1),
        "backbone": cross_fitted(px.conf, log_err, folds, n_bins=N_CALIBRATION_BINS),
    }

    panels = slice_panels(px)
    groups = [("All pixels", "all", np.ones(len(px), dtype=bool))]
    groups += [(title, name, mask) for title, gs in panels for name, mask in gs]
    results = {name: {"panel": title, **slice_metrics(mask, abs_rel, log_err, px.conf, calib)}
               for title, name, mask in groups}

    a = args.alignment
    meta = {"alignment": a, "images": len(px.frames), "pixels": len(px),
            "scenes": len(set(px.frame_column("scene"))), "levels": LEVELS.tolist(),
            "calibration_bins": N_CALIBRATION_BINS, "backbone": model}
    (bench / f"uncertainty_{a}.json").write_text(json.dumps({"meta": meta, "slices": results}, indent=1))
    md = render(results, meta)
    (bench / f"uncertainty_{a}.md").write_text(md)
    png = bench / f"calibration_{a}.png"
    draw_calibration(panels, results, data_label, meta, png)
    print(md)
    print(f"Wrote {bench / f'uncertainty_{a}.md'}\nWrote {bench / f'uncertainty_{a}.json'}\nWrote {png}")


def draw_calibration(panels, results, data_label, meta, out: Path) -> None:
    """Observed coverage of confidence-derived intervals against their nominal level, per slice."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(RC)
    ncols = min(len(panels), 2)
    nrows = -(-len(panels) // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.0 * ncols, 4.4 * nrows + 0.6), sharey=True,
                             layout="constrained", squeeze=False)
    axes = axes.ravel()
    x = 100 * np.asarray(LEVELS)
    for ax, (title, groups) in zip(axes, panels):
        ax.plot([0, 100], [0, 100], color=TEXT_2, lw=1, ls=(0, (4, 3)), zorder=1,
                label="calibrated (and all pixels)")
        for (name, _), color in zip(groups, group_colors(groups)):
            cov = 100 * np.asarray(results[name]["backbone"]["coverage"])
            ax.plot(x, cov, color=color, lw=2, marker="o", ms=6, mec="white", mew=1.5, label=name, zorder=3)
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 100)
        ax.set_xticks([0, 20, 40, 60, 80, 100])
        ax.set_yticks([0, 20, 40, 60, 80, 100])
        ax.set_aspect("equal")
        ax.set_xlabel("interval level claimed (%)")
        style_axes(ax, title)
        ax.legend(frameon=False, loc="upper left", labelcolor=TEXT, fontsize=9)
    for ax in axes[len(panels):]:
        ax.set_visible(False)
    for ax in axes[::ncols]:
        ax.set_ylabel("LiDAR depths inside the interval (%)")
    fig.suptitle(
        f"Intervals from {meta['backbone']}'s confidence, calibrated on all pixels: do they hold per slice?\n"
        f"{data_label}, {meta['images']} images, {meta['pixels'] / 1e6:.1f}M LiDAR pixels\n"
        f"alignment: {ALIGNMENT_LABEL[meta['alignment']]}\nIntervals fitted and scored on different scenes; "
        f"below the diagonal = overconfident.",
        x=0.01, ha="left", fontsize=11, color=TEXT,
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, facecolor="white")
    plt.close(fig)


def render(results: dict, meta: dict) -> str:
    m = meta["backbone"]
    lines = [
        f"# {meta['backbone']} confidence as an uncertainty estimate ({meta['alignment']})",
        "",
        f"{meta['scenes']} scenes, {meta['images']} images, {meta['pixels']:,} LiDAR pixels. "
        "A pixel fails when its depth is off by a factor of 1.25 or more (the complement of δ<1.25).",
        "",
        "## Ranking and failure detection",
        "",
        "Oracle gain: share of the best possible improvement from discarding the least confident "
        "pixels first (1 = confidence orders errors perfectly, 0 = no better than discarding at "
        "random). AUSE is the gap to that best case in AbsRel units, lower is better. AUROC: "
        "chance that a failed pixel gets lower confidence than a good one (0.5 = chance).",
        "",
        "| slice | pixels | AbsRel | failed | oracle gain | AUSE | AUROC |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, r in results.items():
        lines.append(f"| {name} | {r['pixels']:,} | {r['abs_rel']:.3f} | {r['failure_rate']:.1%} | "
                     f"{r['oracle_gain']:.2f} | {r['ause']:.3f} | {r['auroc']:.2f} |")
    lines += [
        "",
        "## Calibration of 90% intervals",
        "",
        "Intervals are fitted on half the scenes and scored on the other half (both ways), on "
        f"all pixels together. \"Constant\" gives every pixel the same interval; \"{m}\" gives "
        "each confidence bin its own. Coverage should be 90% in every slice. Width is the mean "
        "factor k such that LiDAR depth lies within [prediction / k, prediction × k]; at equal "
        "coverage, narrower is better. ECE is the mean |coverage - level| over levels 10%..90%.",
        "",
        f"| slice | coverage, constant | coverage, {m} | width, constant | width, {m} | ECE, constant | ECE, {m} |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, r in results.items():
        c, v = r["constant"], r["backbone"]
        lines.append(f"| {name} | {c['coverage90']:.1%} | {v['coverage90']:.1%} | ×{c['width90']:.2f} | "
                     f"×{v['width90']:.2f} | {c['ece']:.3f} | {v['ece']:.3f} |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
