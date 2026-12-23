"""Score uncertainty estimates per slice: the backbone's own confidence and the calibrator.

    python scripts/eval_uncertainty.py --config configs/experiments/vggt_nuscenes_mini.yaml
    python scripts/eval_uncertainty.py --config ... --alignment clip_scale_focal
    python scripts/eval_uncertainty.py --config configs/experiments/vggt_waymo_val.yaml --alignment clip_scale_focal --calibrate-on configs/experiments/vggt_nuscenes_trainval01.yaml configs/experiments/vggt_nuscenes_trainval10.yaml

Reads outputs/benchmark/<experiment>/ from run_benchmark.py and writes, next to it:
  uncertainty_<alignment>.md     ranking, failure detection and calibration per slice
  uncertainty_<alignment>.json   the same numbers, for comparing methods
  calibration_<alignment>.png    coverage vs nominal level per slice for the backbone's confidence

Interval methods, each mapping a pixel to error quantiles (drivetrust3d/eval/uncertainty.py,
drivetrust3d/uncertainty/calibrator.py):
  constant     one interval for every pixel: the no-information baseline
  backbone     the backbone's confidence, per confidence bin (the v0.1 mapping)
  calibrator   confidence bin x predicted depth band x camera

Ranking and failure detection use the backbone's confidence as it is, and the calibrator's 90%
bound. By default every interval method is fitted on half the scenes and scored on the other half,
then the other way round. With --calibrate-on, they are fitted on all of another benchmark (e.g.
nuScenes) and scored on this one (e.g. Waymo), to see whether they carry over to another rig;
the outputs then end in _calibrated-on-<experiments>.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from drivetrust3d.eval.benchmark_pixels import (  # noqa: E402
    PIXEL_ALIGNMENTS,
    BenchmarkPixels,
    backbone_label,
    benchmark_runs,
    load_benchmark_pixels,
    slice_panels,
)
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
from drivetrust3d.uncertainty.calibrator import PixelCalibrator  # noqa: E402

N_CALIBRATION_BINS = 20
I90 = list(LEVELS).index(0.9)
METHODS = ("constant", "backbone", "calibrator")
RANKED = ("calibrator",)  # ranked by their 90% bound; the backbone is ranked by its raw confidence


class Features:
    """Per-pixel inputs and target of the interval methods; camera as integer codes."""

    def __init__(self, px: BenchmarkPixels):
        self.conf = px.conf
        self.depth = px.aligned
        self.err = log_ratio_error(px.aligned, px.gt)
        self.camera_names = sorted({f["channel"] for f in px.frames})
        codes = np.searchsorted(self.camera_names, [f["channel"] for f in px.frames])
        self.camera = codes[px.frame_id]

    def subset(self, mask: np.ndarray) -> "Features":
        out = object.__new__(Features)
        out.conf, out.depth, out.err, out.camera = self.conf[mask], self.depth[mask], self.err[mask], self.camera[mask]
        out.camera_names = self.camera_names
        return out


class ConfidenceBins:
    """BinnedQuantiles behind the same table/index interface as PixelCalibrator."""

    def __init__(self, x: Features, n_bins: int):
        self.model = BinnedQuantiles.fit(x.conf, x.err, LEVELS, n_bins)

    def table(self) -> np.ndarray:
        return self.model.quantiles

    def index(self, x: Features) -> np.ndarray:
        return assign_bins(x.conf, self.model.interior_edges)


class Calibrator:
    def __init__(self, x: Features):
        self.model = PixelCalibrator.fit(x.conf, x.depth, x.err, LEVELS, camera=x.camera,
                                         camera_names=x.camera_names, n_conf_bins=N_CALIBRATION_BINS)

    def table(self) -> np.ndarray:
        return self.model.table()

    def index(self, x: Features) -> np.ndarray:
        return self.model.index(x.conf, x.depth, x.camera, x.camera_names)


def fit_method(name: str, x: Features):
    if name == "constant":
        return ConfidenceBins(x, 1)
    if name == "backbone":
        return ConfidenceBins(x, N_CALIBRATION_BINS)
    return Calibrator(x)


def first_covering(table: np.ndarray, rows: np.ndarray, err: np.ndarray):
    """Index of the first level whose bound covers each pixel (len(LEVELS) if none), and the 90% bound."""
    first = np.full(len(err), len(LEVELS), dtype=np.int8)
    for j in reversed(range(len(LEVELS))):  # bounds grow with level: keep the lowest that covers
        first[err <= table[rows, j]] = j
    return first, table[rows, I90].astype(np.float32)


def scene_folds(px: BenchmarkPixels) -> np.ndarray:
    """Fold 0 or 1 per pixel: scenes sorted by (night, name) and dealt alternately, so both
    folds get day and night scenes."""
    frames = [px.frames[i] for i in np.unique(px.frame_id)]
    names = sorted({(f["night"], f["scene"]) for f in frames})
    fold_of = {scene: i % 2 for i, (_, scene) in enumerate(names)}
    per_frame = np.array([fold_of.get(f["scene"], 0) for f in px.frames], dtype=np.int8)
    return per_frame[px.frame_id]


def cross_fitted(name: str, x: Features, folds: np.ndarray):
    first = np.empty(len(x.err), dtype=np.int8)
    bound90 = np.empty(len(x.err), dtype=np.float32)
    for f in (0, 1):
        held_out = folds == f
        model = fit_method(name, x.subset(~held_out))
        test = x.subset(held_out)
        first[held_out], bound90[held_out] = first_covering(model.table(), model.index(test), test.err)
    return first, bound90


def transferred(name: str, x: Features, calibration: Features):
    model = fit_method(name, calibration)
    return first_covering(model.table(), model.index(x), x.err)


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
        if name in RANKED:
            b = bound90[mask]
            sp_m = sparsification(a, b)
            out[name].update({"auroc": auroc(b, failed), "oracle_gain": sp_m.oracle_gain, "ause": sp_m.ause})
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, nargs="+", required=True,
                   help="experiment YAML(s); several are pooled, e.g. a day and a night blob")
    p.add_argument("--alignment", choices=PIXEL_ALIGNMENTS, default="clip_scale")
    p.add_argument("--bench-dir", type=Path, nargs="+", default=[],
                   help="default outputs/benchmark/<experiment>, one per config")
    p.add_argument("--calibrate-on", type=Path, nargs="+", default=[],
                   help="fit the interval methods on these experiments instead (same backbone)")
    args = p.parse_args()

    bench_dirs, bench, data_label = benchmark_runs(REPO_ROOT, args.config, args.bench_dir)
    model = backbone_label(REPO_ROOT, [*args.config, *args.calibrate_on])
    px = load_benchmark_pixels(bench_dirs, args.alignment)
    bench.mkdir(parents=True, exist_ok=True)
    abs_rel = np.abs(px.aligned - px.gt) / px.gt
    x = Features(px)
    a = args.alignment
    suffix, fitted_on = "", "half the scenes, scored on the other half (both ways)"
    if args.calibrate_on:
        cal_dirs, _, cal_label = benchmark_runs(REPO_ROOT, args.calibrate_on)
        calibration = Features(load_benchmark_pixels(cal_dirs, a))
        calib = {m: transferred(m, x, calibration) for m in METHODS}
        del calibration
        suffix = "_calibrated-on-" + "+".join(Path(c).stem for c in args.calibrate_on)
        fitted_on = f"all of {cal_label}, scored here"
    else:
        folds = scene_folds(px)
        calib = {m: cross_fitted(m, x, folds) for m in METHODS}

    panels = slice_panels(px)
    groups = [("All pixels", "all", np.ones(len(px), dtype=bool))]
    groups += [(title, name, mask) for title, gs in panels for name, mask in gs]
    results = {name: {"panel": title, **slice_metrics(mask, abs_rel, x.err, px.conf, calib)}
               for title, name, mask in groups}

    meta = {"alignment": a, "images": len(px.frames), "pixels": len(px),
            "scenes": len(set(f["scene"] for f in px.frames)), "levels": LEVELS.tolist(),
            "calibration_bins": N_CALIBRATION_BINS, "backbone": model, "fitted_on": fitted_on}
    stem = f"uncertainty_{a}{suffix}"
    (bench / f"{stem}.json").write_text(json.dumps({"meta": meta, "slices": results}, indent=1))
    md = render(results, meta)
    (bench / f"{stem}.md").write_text(md)
    png = bench / f"calibration_{a}{suffix}.png"
    draw_calibration(panels, results, data_label, meta, png)
    print(md)
    print(f"Wrote {bench / f'{stem}.md'}\nWrote {bench / f'{stem}.json'}\nWrote {png}")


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
        f"# {meta['backbone']} uncertainty estimates ({meta['alignment']})",
        "",
        f"{meta['scenes']} scenes, {meta['images']} images, {meta['pixels']:,} LiDAR pixels. "
        "A pixel fails when its depth is off by a factor of 1.25 or more (the complement of δ<1.25).",
        "",
        "## Ranking and failure detection",
        "",
        "Oracle gain: share of the best possible improvement from discarding the least confident "
        "pixels first (1 = the score orders errors perfectly, 0 = no better than discarding at "
        "random). AUSE is the gap to that best case in AbsRel units, lower is better. AUROC: "
        "chance that a failed pixel looks less certain than a good one (0.5 = chance). "
        f"\"{m}\" ranks by its raw confidence, the calibrator by its 90% bound.",
        "",
        f"| slice | pixels | AbsRel | failed | oracle gain, {m} | AUSE, {m} | AUROC, {m} | "
        "oracle gain, calibrator | AUROC, calibrator |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, r in results.items():
        k = r["calibrator"]
        lines.append(f"| {name} | {r['pixels']:,} | {r['abs_rel']:.3f} | {r['failure_rate']:.1%} | "
                     f"{r['oracle_gain']:.2f} | {r['ause']:.3f} | {r['auroc']:.2f} | "
                     f"{k['oracle_gain']:.2f} | {k['auroc']:.2f} |")
    lines += [
        "",
        "## Calibration of 90% intervals",
        "",
        f"Intervals are fitted on {meta['fitted_on']}, on all pixels together. \"Constant\" gives "
        f"every pixel the same interval; \"{m}\" gives each confidence bin its own; the calibrator "
        "each (confidence bin, predicted depth band, camera) cell. Coverage should be 90% in every "
        "slice. Width is the mean factor k such that LiDAR depth lies within [prediction / k, "
        "prediction × k]; at equal coverage, narrower is better. ECE is the mean |coverage - level| "
        "over levels 10%..90%.",
        "",
        "| slice | " + " | ".join(f"coverage, {n}" for n in ("constant", m, "calibrator")) + " | "
        + " | ".join(f"width, {n}" for n in ("constant", m, "calibrator")) + " | "
        + " | ".join(f"ECE, {n}" for n in ("constant", m, "calibrator")) + " |",
        "|---|" + "---:|" * 9,
    ]
    for name, r in results.items():
        ms = [r["constant"], r["backbone"], r["calibrator"]]
        lines.append(f"| {name} | " + " | ".join(f"{v['coverage90']:.1%}" for v in ms) + " | "
                     + " | ".join(f"×{v['width90']:.2f}" for v in ms) + " | "
                     + " | ".join(f"{v['ece']:.3f}" for v in ms) + " |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
