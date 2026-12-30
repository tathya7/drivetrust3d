"""How much LiDAR a new rig needs: the README figure from train_head.py --budget.

    python scripts/plot_budget.py --results outputs/head/lidar_budget_waymo/results.json

writes docs/figures/lidar_budget.png: for the nuScenes error head applied to Waymo, the 90%
coverage and the AUROC on held-out segments against the number of Waymo segments whose LiDAR
fitted the calibrator (k = 0: the head's nuScenes calibrator as it is). Lines are the mean over
every fit (both nuScenes heads, both halves, every draw of k segments); the band spans the 10th
to the 90th percentile of the fits (the README gives the worst).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from drivetrust3d.eval.plot_style import AQUA, BLUE, GRID, RC, TEXT, TEXT_2, style_axes  # noqa: E402

OUT = REPO_ROOT / "docs/figures/lidar_budget.png"
BAND = (10, 90)  # percentiles of the fits
# (label, colour, the end of the budget entries' names it pools, whether k = 0 is the head's own calibrator)
SERIES = (
    ("error head, its nuScenes calibrator rescaled", BLUE, "+ its own calibrator rescaled on k scenes", True),
    ("error head, calibrator refitted", AQUA, "+ calibrator refitted on k scenes", False),
    ("VGGT's confidence, calibrator refitted", TEXT_2, "(VGGT confidence) refitted on k scenes", False),
)


def series(results: dict, suffix: str, with_own: bool):
    """k -> the metric values of every fit whose method name ends with suffix (k = 0: the shipped
    head's own calibrator, nothing fitted here)."""
    out = {}
    for name, records in results["budget"].items():
        if name.endswith(suffix) and (name.startswith("head (tokens,") or "VGGT" in name):
            for r in records:
                out.setdefault(r["k"], []).append(r)
    if with_own:
        out[0] = [r for k, r in results["slices"]["all"].items()
                  if k.startswith("head (tokens,") and k.endswith("its own calibrator")]
    return dict(sorted(out.items()))


def draw(results: dict, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(RC)
    ks = sorted({0} | {r["k"] for rs in results["budget"].values() for r in rs})
    pos = {k: i for i, k in enumerate(ks)}
    clips = {}
    for rs in results["budget"].values():
        for r in rs:
            clips.setdefault(r["k"], []).append(r["clips"])
    sweeps = {k: np.mean(v) for k, v in clips.items()}  # one LiDAR sweep per clip (one moment)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), layout="constrained")
    for ax, metric, ylabel in ((axes[0], "coverage90", "share of LiDAR depths inside the 90% interval"),
                               (axes[1], "auroc", "AUROC: failed pixels ranked above the rest")):
        if metric == "coverage90":
            ax.axhline(0.9, color=TEXT_2, lw=1, ls="--", zorder=1)
            ax.text(-0.3, 0.901, "target 90%", ha="left", va="bottom", fontsize=8, color=TEXT_2)
        for label, colour, suffix, with_own in SERIES:
            s = series(results, suffix, with_own)
            x = [pos[k] for k in s]
            values = [np.array([r[metric] for r in rs]) for rs in s.values()]
            ax.fill_between(x, [np.percentile(v, BAND[0]) for v in values], [np.percentile(v, BAND[1]) for v in values],
                            color=colour, alpha=0.12, lw=0)
            ax.plot(x, [v.mean() for v in values], color=colour, lw=2, marker="o", ms=6, mec="white", mew=1.5,
                    label=label, zorder=3)
        ax.set_xticks(range(len(ks)))
        ax.set_xticklabels(["0\n(as is)" if k == 0 else f"{k}\n({sweeps[k]:.0f})" for k in ks])
        ax.set_xlabel("Waymo segments whose LiDAR fitted the calibrator (LiDAR sweeps)")
        ax.set_ylabel(ylabel)
        style_axes(ax, "Coverage" if metric == "coverage90" else "Ranking")
        ax.grid(axis="y", color=GRID, lw=0.8)
    axes[0].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    axes[1].legend(frameon=False, loc="lower right", labelcolor=TEXT, fontsize=8.5)
    meta = results["meta"]
    fig.suptitle(
        "How much LiDAR does a new rig need?\n"
        f"The nuScenes error head on Waymo ({meta['scenes']} segments, {meta['pixels'] / 1e6:.0f}M LiDAR pixels), "
        "scored on segments no calibrator saw.\nLine: mean over every fit (two heads, two halves, up to 25 draws of "
        "k segments); band: 10th to 90th percentile of the fits",
        x=0.01, ha="left", fontsize=11, color=TEXT,
    )
    fig.savefig(out, dpi=150, facecolor="white")
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", type=Path, required=True, help="train_head.py --budget's results.json")
    p.add_argument("--out", type=Path, default=OUT)
    args = p.parse_args()
    results = json.loads(args.results.read_text())
    if not results.get("budget"):
        sys.exit(f"{args.results} has no budget: run train_head.py with --heads-from and --budget")
    draw(results, args.out)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
