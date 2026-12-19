"""Day 6: does the backbone's own confidence track its depth error?

    python scripts/plot_confidence.py --config configs/experiments/vggt_nuscenes_mini.yaml
    python scripts/plot_confidence.py --config ... --alignment frame_scale_shift

Reads outputs/benchmark/<experiment>/{pixels.npz, frames.csv} from run_benchmark.py, aligns each
prediction with the chosen alignment, and bins pixels by confidence percentile, with bins shared by
every group. A trustworthy confidence gives error that falls steadily from left to right, and the
same error for the same confidence in every group.

VGGT's confidence is 1 + exp(x), and on nuScenes about 28% of LiDAR pixels sit exactly at the
floor of 1.0. Equal-count bins cannot split a tie, so tied pixels share one bin and each bin is
drawn at the middle of the percentile range it covers. Writes, next to the inputs:
  confidence_vs_error_<alignment>.png   error per confidence decile: motion, camera, lighting, distance
  confidence_<alignment>.md             the same numbers as tables
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from drivetrust3d.eval.benchmark_pixels import backbone_label, benchmark_runs, load_benchmark_pixels, slice_panels  # noqa: E402
from drivetrust3d.eval.depth import ALIGNMENTS  # noqa: E402
from drivetrust3d.eval.plot_style import ALIGNMENT_LABEL, RC, TEXT, TEXT_2, group_colors, style_axes  # noqa: E402
from drivetrust3d.eval.uncertainty import assign_bins, confidence_bin_edges  # noqa: E402

N_BINS = 10
MIN_PIXELS_PER_BIN = 200  # bins with fewer pixels are not drawn
MIN_FLOOR_SHARE = 0.01  # shade the tied-at-minimum region only when it is this large


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    rx = np.argsort(np.argsort(x)).astype(np.float64)
    ry = np.argsort(np.argsort(y)).astype(np.float64)
    return float(np.corrcoef(rx, ry)[0, 1])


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
    a = args.alignment

    px = load_benchmark_pixels(bench_dirs, a)
    bench.mkdir(parents=True, exist_ok=True)
    err = np.abs(px.aligned - px.gt) / px.gt  # per-pixel AbsRel
    conf = px.conf
    bin_of = assign_bins(conf, confidence_bin_edges(conf, N_BINS))  # ties stay in one bin
    n_bins = int(bin_of.max()) + 1
    share = np.bincount(bin_of, minlength=n_bins) / len(conf)
    bin_mid = 100 * (np.cumsum(share) - share / 2)  # percentile at the middle of each bin
    top = conf >= np.quantile(conf, 0.8)
    floor = float(conf.min())
    floor_share = float((conf == floor).mean())
    panels = slice_panels(px)

    stats = {}
    for _, groups in panels:
        for name, mask in groups:
            per_bin = []
            for b in range(n_bins):
                k = mask & (bin_of == b)
                per_bin.append((int(k.sum()), float(err[k].mean()) if k.any() else np.nan))
            k_top = mask & top
            stats[name] = {
                "n": int(mask.sum()),
                "abs_rel": float(err[mask].mean()),
                "top20_share": float(k_top.sum() / max(mask.sum(), 1)),
                "top20_abs_rel": float(err[k_top].mean()) if k_top.any() else np.nan,
                "spearman": spearman(conf[mask], -err[mask]) if mask.sum() > 2 else np.nan,
                "bins": per_bin,
            }

    n_frames = len(px.frames)
    png = bench / f"confidence_vs_error_{a}.png"
    draw(panels, stats, a, model, data_label, n_frames, len(err), bin_mid, floor_share, png)
    md = bench / f"confidence_{a}.md"
    md.write_text(render_tables(panels, stats, a, model, n_frames, len(err), share, floor, floor_share))
    print(md.read_text())
    print(f"Wrote {png}\nWrote {md}")


def draw(panels, stats, alignment, model, data_label, n_frames, n_pixels, bin_mid, floor_share, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(RC)
    ncols = min(len(panels), 2)
    nrows = -(-len(panels) // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.4 * ncols, 4.2 * nrows + 0.5), sharey=True,
                             layout="constrained", squeeze=False)
    axes = axes.ravel()
    x = bin_mid
    for ax, (title, groups) in zip(axes, panels):
        for (name, _), color in zip(groups, group_colors(groups)):
            n, y = zip(*stats[name]["bins"])
            y = np.where(np.array(n) >= MIN_PIXELS_PER_BIN, y, np.nan)
            ax.plot(x, y, color=color, lw=2, marker="o", ms=6, mec="white", mew=1.5, label=name, zorder=3)
        if floor_share >= MIN_FLOOR_SHARE:
            ax.axvspan(0, 100 * floor_share, color="#f3f3f3", zorder=0, lw=0)
        ax.set_xlim(0, 100)
        ax.set_xticks([0, 20, 40, 60, 80, 100])
        ax.set_xlabel(f"{model} confidence percentile (least → most confident)")
        style_axes(ax, title)
        ax.legend(frameon=False, loc="upper right", labelcolor=TEXT)
    for ax in axes[len(panels):]:
        ax.set_visible(False)
    for ax in axes[::ncols]:
        ax.set_ylabel("mean depth error (AbsRel)")
    axes[0].set_ylim(bottom=0)
    if floor_share >= MIN_FLOOR_SHARE:
        axes[0].text(100 * floor_share / 2, 0.01, "confidence\nat its floor", ha="center", va="bottom",
                     fontsize=8, color=TEXT_2, transform=axes[0].get_xaxis_transform())
    fig.suptitle(
        f"Does {model}'s confidence track its depth error?\n{data_label}, {n_frames} images, "
        f"{n_pixels / 1e6:.1f}M LiDAR pixels\nalignment: {ALIGNMENT_LABEL[alignment]}",
        x=0.01, ha="left", fontsize=11, color=TEXT,
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, facecolor="white")
    plt.close(fig)


def render_tables(panels, stats, alignment, model, n_frames, n_pixels, share, floor, floor_share) -> str:
    lines = [
        f"# Confidence vs depth error ({alignment})",
        "",
        f"{n_frames} images, {n_pixels:,} LiDAR pixels; alignment: {ALIGNMENT_LABEL[alignment]}. "
        f"Error is per-pixel AbsRel. Deciles of {model}'s depth confidence are shared across groups; "
        "\"top 20%\" means the two most confident deciles. Spearman is the rank correlation between "
        "confidence and accuracy (1 = confidence orders errors perfectly). "
        f"{floor_share:.1%} of pixels have the minimum confidence ({floor:.3g}), so bins are equal-count "
        "except where ties force a larger bin.",
        "",
        "| group | pixels | mean AbsRel | share in top 20% confidence | AbsRel in top 20% | Spearman |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for _, groups in panels:
        for name, _ in groups:
            s = stats[name]
            lines.append(f"| {name} | {s['n']:,} | {s['abs_rel']:.3f} | {s['top20_share']:.1%} | "
                         f"{s['top20_abs_rel']:.3f} | {s['spearman']:.2f} |")
    bounds = np.concatenate([[0], np.cumsum(share)]) * 100
    lines += ["", "## Mean AbsRel per confidence bin (percentile range)", "",
              "| group | " + " | ".join(f"{lo:.0f}–{hi:.0f}" for lo, hi in zip(bounds[:-1], bounds[1:])) + " |",
              "|---|" + "---:|" * len(share)]
    for _, groups in panels:
        for name, _ in groups:
            cells = [f"{e:.3f}" if n >= MIN_PIXELS_PER_BIN else "–" for n, e in stats[name]["bins"]]
            lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
