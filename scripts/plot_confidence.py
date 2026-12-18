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
  confidence_vs_error_<alignment>.png   error per confidence decile: motion, camera, lighting
  confidence_<alignment>.md             the same numbers as tables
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

from drivetrust3d.eval.depth import ALIGNMENTS, MIN_ALIGNED_DEPTH  # noqa: E402
from drivetrust3d.gt.motion import BACKGROUND, MOVING_OBJECT, STATIC_OBJECT  # noqa: E402

N_BINS = 10
MIN_PIXELS_PER_BIN = 200  # bins with fewer pixels are not drawn

# Reference palette, first three categorical slots (validated together); text and grid inks.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"

ALIGNMENT_LABEL = {
    "frame_scale_shift": "scale and shift fitted per image",
    "frame_scale": "one scale per image",
    "clip_scale": "one scale per clip, shared by all six cameras",
}


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    rx = np.argsort(np.argsort(x)).astype(np.float64)
    ry = np.argsort(np.argsort(y)).astype(np.float64)
    return float(np.corrcoef(rx, ry)[0, 1])


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, required=True, help="experiment YAML (names the benchmark folder)")
    p.add_argument("--alignment", choices=ALIGNMENTS, default="clip_scale")
    p.add_argument("--bench-dir", type=Path, help="default outputs/benchmark/<experiment>")
    args = p.parse_args()

    bench = args.bench_dir or REPO_ROOT / "outputs/benchmark" / args.config.stem
    exp_path = args.config if args.config.is_absolute() else REPO_ROOT / args.config
    ds_path = Path(yaml.safe_load(exp_path.read_text())["dataset"])
    ds = yaml.safe_load((ds_path if ds_path.is_absolute() else REPO_ROOT / ds_path).read_text())
    data_label = f"nuScenes {ds['version']}"
    px = np.load(bench / "pixels.npz")
    frames = list(csv.DictReader(open(bench / "frames.csv")))
    a = args.alignment

    scale = np.array([float(f[f"{a}/scale"]) for f in frames])
    shift = np.array([float(f[f"{a}/shift"]) for f in frames])
    channel = np.array([f["channel"] for f in frames])
    night = np.array([f["night"] == "True" for f in frames])

    fid = px["frame_id"]
    gt = px["gt"].astype(np.float64)
    aligned = np.maximum(scale[fid] * px["pred"] + shift[fid], MIN_ALIGNED_DEPTH)
    err = np.abs(aligned - gt) / gt  # per-pixel AbsRel
    conf = px["conf"]
    edges = np.unique(np.quantile(conf, np.linspace(0, 1, N_BINS + 1)))
    bin_of = np.searchsorted(edges[1:-1], conf, side="right")  # ties stay in one bin
    n_bins = len(edges) - 1
    share = np.bincount(bin_of, minlength=n_bins) / len(conf)
    bin_mid = 100 * (np.cumsum(share) - share / 2)  # percentile at the middle of each bin
    top = conf >= np.quantile(conf, 0.8)
    floor_share = float((conf == conf.min()).mean())

    motion = px["motion"]
    is_back = channel[fid] == "CAM_BACK"
    is_night = night[fid]
    panels = [
        ("Moving objects", [
            ("background", motion == BACKGROUND, BLUE),
            ("static objects", motion == STATIC_OBJECT, AQUA),
            ("moving objects", motion == MOVING_OBJECT, ORANGE),
        ]),
        ("Wide-angle back camera", [
            ("other 5 cameras", ~is_back, BLUE),
            ("CAM_BACK", is_back, ORANGE),
        ]),
        ("Night", [
            ("day", ~is_night, BLUE),
            ("night", is_night, ORANGE),
        ]),
    ]

    # A group with no pixels (e.g. no night scenes in this data) is dropped, and so is a panel
    # left with fewer than two groups to compare.
    panels = [(t, [g for g in gs if g[1].any()]) for t, gs in panels]
    panels = [(t, gs) for t, gs in panels if len(gs) >= 2]

    stats = {}
    for _, groups in panels:
        for name, mask, _ in groups:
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

    png = bench / f"confidence_vs_error_{a}.png"
    draw(panels, stats, a, data_label, len(frames), len(err), bin_mid, floor_share, png)
    md = bench / f"confidence_{a}.md"
    md.write_text(render_tables(panels, stats, a, len(frames), len(err), share, floor_share))
    print(md.read_text())
    print(f"Wrote {png}\nWrote {md}")


def draw(panels, stats, alignment, data_label, n_frames, n_pixels, bin_mid, floor_share, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.size": 10, "text.color": TEXT, "axes.labelcolor": TEXT_2, "xtick.color": TEXT_2,
        "ytick.color": TEXT_2, "axes.edgecolor": GRID, "axes.titlecolor": TEXT,
    })
    fig, axes = plt.subplots(1, len(panels), figsize=(5 * len(panels), 4.9), sharey=True,
                             layout="constrained", squeeze=False)
    axes = axes[0]
    x = bin_mid
    for ax, (title, groups) in zip(axes, panels):
        for name, _, color in groups:
            n, y = zip(*stats[name]["bins"])
            y = np.where(np.array(n) >= MIN_PIXELS_PER_BIN, y, np.nan)
            ax.plot(x, y, color=color, lw=2, marker="o", ms=6, mec="white", mew=1.5, label=name, zorder=3)
        ax.set_title(title, loc="left", fontsize=11, fontweight="bold")
        ax.axvspan(0, 100 * floor_share, color="#f3f3f3", zorder=0, lw=0)
        ax.set_xlim(0, 100)
        ax.set_xticks([0, 20, 40, 60, 80, 100])
        ax.set_xlabel("VGGT confidence percentile (least → most confident)")
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.tick_params(length=0)
        ax.legend(frameon=False, loc="upper right", labelcolor=TEXT)
    axes[0].set_ylabel("mean depth error (AbsRel)")
    axes[0].set_ylim(bottom=0)
    axes[0].text(100 * floor_share / 2, 0.01, "confidence\nat its floor", ha="center", va="bottom",
                 fontsize=8, color=TEXT_2, transform=axes[0].get_xaxis_transform())
    fig.suptitle(
        f"Does VGGT's confidence track its depth error?\n{data_label}, {n_frames} images, "
        f"{n_pixels / 1e6:.1f}M LiDAR pixels; alignment: {ALIGNMENT_LABEL[alignment]}",
        x=0.01, ha="left", fontsize=11, color=TEXT,
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, facecolor="white")
    plt.close(fig)


def render_tables(panels, stats, alignment, n_frames, n_pixels, share, floor_share) -> str:
    lines = [
        f"# Confidence vs depth error ({alignment})",
        "",
        f"{n_frames} images, {n_pixels:,} LiDAR pixels; alignment: {ALIGNMENT_LABEL[alignment]}. "
        "Error is per-pixel AbsRel. Deciles of VGGT's depth confidence are shared across groups; "
        "\"top 20%\" means the two most confident deciles. Spearman is the rank correlation between "
        "confidence and accuracy (1 = confidence orders errors perfectly). "
        f"{floor_share:.1%} of pixels have the minimum confidence (1.0), so bins are equal-count "
        "except where ties force a larger bin.",
        "",
        "| group | pixels | mean AbsRel | share in top 20% confidence | AbsRel in top 20% | Spearman |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for _, groups in panels:
        for name, _, _ in groups:
            s = stats[name]
            lines.append(f"| {name} | {s['n']:,} | {s['abs_rel']:.3f} | {s['top20_share']:.1%} | "
                         f"{s['top20_abs_rel']:.3f} | {s['spearman']:.2f} |")
    bounds = np.concatenate([[0], np.cumsum(share)]) * 100
    lines += ["", "## Mean AbsRel per confidence bin (percentile range)", "",
              "| group | " + " | ".join(f"{lo:.0f}–{hi:.0f}" for lo, hi in zip(bounds[:-1], bounds[1:])) + " |",
              "|---|" + "---:|" * len(share)]
    for _, groups in panels:
        for name, _, _ in groups:
            cells = [f"{e:.3f}" if n >= MIN_PIXELS_PER_BIN else "–" for n, e in stats[name]["bins"]]
            lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
