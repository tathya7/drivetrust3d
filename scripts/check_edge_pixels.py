"""How many far LiDAR pixels sit next to a much nearer return: points seen past an object's edge?

The LiDAR is mounted higher than the cameras and slightly behind them, so it sees past the edges
of nearby objects where the camera cannot. Such a return lands on a pixel that shows the near
object, with the depth of whatever lies behind it: the model is right about the pixel and the
ground truth is wrong. With sparse LiDAR there is often no nearer return on that same pixel to
hide it, but there is one close by.

For every LiDAR pixel 40–80 m away, this looks for a return at least 20% nearer within a small
window (9 px across at Pi3X's 672 px input width, scaled with the input width; 7 px for VGGT's
518), then reports, per confidence decile, the share of such edge pixels and the mean error with
them removed, with one scale per clip.

    python scripts/check_edge_pixels.py --config configs/experiments/pi3x_nuscenes_trainval01.yaml configs/experiments/pi3x_nuscenes_trainval10.yaml

Writes edge_pixels.md next to the benchmark output (the pooled folder for several configs).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from drivetrust3d.eval.benchmark_pixels import backbone_label, benchmark_runs, load_benchmark_pixels  # noqa: E402
from drivetrust3d.eval.uncertainty import DELTA_THRESHOLD, auroc  # noqa: E402

FAR = (40.0, 80.0)
NEARER = 0.8  # a return at most this fraction of the pixel's depth counts as nearer
WINDOW_AT_672 = 9  # px across at 672 px input width
N_BINS = 10
MIN_PIXELS = 100


def edge_pixels(frame_id, u, v, gt, candidate, half: int) -> np.ndarray:
    """True where a candidate pixel has a LiDAR return >= 20% nearer within (2 half + 1)^2 px."""
    from scipy.ndimage import minimum_filter

    H, W = int(v.max()) + 1, int(u.max()) + 1
    edge = np.zeros(len(gt), dtype=bool)
    order = np.argsort(frame_id, kind="stable")
    bounds = np.searchsorted(frame_id[order], np.arange(frame_id.max() + 2))
    for f in np.unique(frame_id[candidate]):
        idx = order[bounds[f]:bounds[f + 1]]
        img = np.full((H, W), np.inf, dtype=np.float32)
        img[v[idx], u[idx]] = gt[idx]
        nearest = minimum_filter(img, size=2 * half + 1, mode="constant", cval=np.inf)
        sel = idx[candidate[idx]]
        edge[sel] = nearest[v[sel], u[sel]] < NEARER * gt[sel]
    return edge


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, nargs="+", required=True, help="experiment YAML(s); several are pooled")
    args = p.parse_args()

    bench_dirs, out_dir, data_label = benchmark_runs(REPO_ROOT, args.config)
    model = backbone_label(REPO_ROOT, args.config)
    px = load_benchmark_pixels(bench_dirs, "clip_scale")
    u = np.concatenate([np.load(d / "pixels.npz")["u"] for d in bench_dirs]).astype(np.int64)
    v = np.concatenate([np.load(d / "pixels.npz")["v"] for d in bench_dirs]).astype(np.int64)
    width = int(u.max()) + 1
    half = max(1, round(WINDOW_AT_672 * width / 672) // 2)

    err = np.abs(px.aligned - px.gt) / px.gt
    fail = np.maximum(px.aligned / px.gt, px.gt / px.aligned) >= DELTA_THRESHOLD
    cut = np.quantile(px.conf, np.arange(N_BINS + 1) / N_BINS)
    decile = np.clip(np.searchsorted(cut, px.conf, side="right") - 1, 0, N_BINS - 1)
    far = (px.gt > FAR[0]) & (px.gt <= FAR[1])
    edge = edge_pixels(px.frame_id, u, v, px.gt, far, half)

    back = px.frame_column("channel") == "CAM_BACK"
    night = px.frame_column("night") == "True"
    groups = [("all cameras", far)]
    if back.any():
        groups = [("other cameras, day", far & ~back & ~night), ("other cameras, night", far & ~back & night),
                  ("CAM_BACK", far & back)]
    elif night.any():
        groups = [("day", far & ~night), ("night", far & night)]

    def cells(values, fmt):
        return " | ".join("–" if np.isnan(x) else fmt.format(x) for x in values)

    head = "| group | pixels | AUROC, all | AUROC, edge pixels removed | " + " | ".join(
        f"{10 * d}–{10 * d + 10}" for d in range(N_BINS)) + " |"
    sep = "|---|---:|---:|---:|" + "---:|" * N_BINS
    share_rows, err_rows = [head, sep], [head, sep]
    for name, g in groups:
        clean = g & ~edge
        share = [edge[g & (decile == d)].mean() if (g & (decile == d)).sum() >= MIN_PIXELS else np.nan
                 for d in range(N_BINS)]
        e = [err[clean & (decile == d)].mean() if (clean & (decile == d)).sum() >= MIN_PIXELS else np.nan
             for d in range(N_BINS)]
        lead = f"| {name} | {g.sum():,} | {auroc(-px.conf[g], fail[g]):.2f} | {auroc(-px.conf[clean], fail[clean]):.2f} | "
        share_rows.append(lead + cells([100 * s for s in share], "{:.0f}%") + " |")
        err_rows.append(lead + cells(e, "{:.2f}") + " |")

    text = "\n".join([
        f"# Far LiDAR pixels at object edges: {model}", "",
        f"{data_label}; LiDAR pixels {FAR[0]:.0f}–{FAR[1]:.0f} m; one scale per clip. An edge pixel has a "
        f"LiDAR return at least {100 * (1 - NEARER):.0f}% nearer within {2 * half + 1} px "
        f"(input {width} px wide). Columns: {model} confidence deciles over all pixels, least to most "
        f"confident; empty where a decile has under {MIN_PIXELS} pixels.", "",
        "## Share of edge pixels", "", *share_rows, "",
        "## Mean AbsRel with edge pixels removed", "", *err_rows, "",
    ])
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "edge_pixels.md").write_text(text)
    print(text)
    print(f"Wrote {out_dir / 'edge_pixels.md'}")


if __name__ == "__main__":
    main()
