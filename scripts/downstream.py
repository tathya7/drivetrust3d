"""Downstream test: what dropping the least-trusted pixels and views buys a driving stack.

    python scripts/downstream.py --config configs/experiments/vggt_nuscenes_trainval01.yaml configs/experiments/vggt_nuscenes_trainval10.yaml

Needs run_benchmark.py's output and score_poses.py's poses.csv in each benchmark folder, and
writes next to them (a pooled folder for several configs):
  downstream.md     the tables
  downstream.json   the same numbers

Depth. A stack drops the pixels, or whole camera images, it trusts least and uses the rest, so
what matters is how good the kept depth is. Kept pixels are scored at fixed shares dropped, with
one LiDAR scale per clip as in the benchmark:
  as is             the backbone's depth (clip_scale), dropped by its own confidence
  focal corrected   each image's depth times true / predicted focal first (clip_scale_focal),
                    then dropped by
    backbone confidence  per pixel
    calibrator           per pixel, by its 90% bound; fitted on half the scenes, scored on the other
    view confidence      whole images, by the backbone's mean log-scale confidence over the image
    rig check            whole images, by how far the predicted camera orientation is from the
                         true rig (known calibration; no LiDAR)
    oracle               per pixel, by the true error: the most any score could buy
Dropping at random leaves the error where it is (in expectation), so "keep all" is that baseline.

Pose. Each image's camera orientation error against the rig (score_poses.py), per camera, day and
night, and whether the view-level scores flag the images that are badly off.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from drivetrust3d.eval.benchmark_pixels import (  # noqa: E402
    FOCAL_CORRECTED,
    backbone_label,
    benchmark_runs,
    load_benchmark_pixels,
    slice_panels,
)
from drivetrust3d.eval.selection import drop_least_trusted, drop_least_trusted_views  # noqa: E402
from drivetrust3d.eval.uncertainty import DELTA_THRESHOLD, auroc  # noqa: E402
from drivetrust3d.uncertainty.focal import lens_disagreement  # noqa: E402
from drivetrust3d.uncertainty.intervals import Features, cross_fitted, scene_folds  # noqa: E402

SHARES = (0.1, 0.2, 0.5)  # share of pixels dropped
SLICE_SHARE = 0.2  # the share the per-slice table is shown at
SLICES = ("CAM_BACK", "night", "rain", "moving objects", "40–80 m")
POSE_FAIL_DEG = 30.0  # a view is badly off the rig beyond this
VIEW_SHARES = (0.1, 0.2)  # share of views dropped in the pose table
MIN_BAD_VIEWS = 20  # fewer badly-off views than this: no AUROC for that group
SEED = 0


def view_columns(bench_dirs, frames):
    """Per frame (in the pooled order): rotation error against the rig and view confidence."""
    table = {}
    for d in bench_dirs:
        path = Path(d) / "poses.csv"
        if not path.exists():
            sys.exit(f"{path} is missing; run scripts/score_poses.py for this experiment first")
        with open(path) as f:
            for r in csv.DictReader(f):
                table[(r["clip_id"], r["step"], r["channel"])] = (float(r["rotation_error"]), float(r["view_confidence"]))
    rows = [table[(f["clip_id"], f["step"], f["channel"])] for f in frames]
    return np.array([r[0] for r in rows]), np.array([r[1] for r in rows])


class Scored:
    """Kept-pixel depth metrics for one alignment."""

    def __init__(self, px):
        self.px = px
        ratio = np.maximum(px.aligned / px.gt, px.gt / px.aligned)
        self.failed = ratio >= DELTA_THRESHOLD
        self.abs_rel = np.abs(px.aligned - px.gt) / px.gt
        names = dict(g for _, groups in slice_panels(px) for g in groups)
        self.slices = {s: names[s] for s in SLICES if s in names}

    def metrics(self, keep) -> dict:
        out = {"kept": float(keep.mean()), "abs_rel": float(self.abs_rel[keep].mean()),
               "failure_rate": float(self.failed[keep].mean()), "slices": {}}
        for name, m in self.slices.items():
            k = keep[m]
            out["slices"][name] = {"kept": float(k.mean()),
                                   "failure_rate": float(self.failed[m][k].mean()) if k.any() else float("nan")}
        return out


def depth_results(bench_dirs, rotation_error, view_confidence) -> dict:
    """{method: {"0%": metrics, "10%": ...}} for the as-is and focal-corrected depth."""
    out = {}
    rng = np.random.default_rng(SEED)
    keep_all = None

    def run(name, scored, keep_for):
        out[name] = {f"{s:.0%}": scored.metrics(keep_for(s)) for s in SHARES}
        out[name]["0%"] = scored.metrics(keep_all)

    s = Scored(load_benchmark_pixels(bench_dirs, "clip_scale"))
    keep_all = np.ones(len(s.failed), dtype=bool)
    out["as is: keep all"] = {f"{x:.0%}": s.metrics(keep_all) for x in (0.0, *SHARES)}
    run("as is: backbone confidence", s, lambda x: drop_least_trusted(-s.px.conf, x, rng))
    del s

    px = load_benchmark_pixels(bench_dirs, FOCAL_CORRECTED)
    s = Scored(px)
    out["focal corrected: keep all"] = {f"{x:.0%}": s.metrics(keep_all) for x in (0.0, *SHARES)}
    _, bound90 = cross_fitted("calibrator", Features(px), scene_folds(px))
    pixel_scores = {"backbone confidence": -px.conf, "calibrator": bound90, "oracle": s.abs_rel}
    view_scores = {"view confidence": -view_confidence, "rig check": rotation_error}
    for name, score in pixel_scores.items():
        if name == "oracle":
            continue
        run(f"focal corrected: {name}", s, lambda x, sc=score: drop_least_trusted(sc, x, rng))
    for name, score in view_scores.items():
        run(f"focal corrected: {name}", s, lambda x, sc=score: drop_least_trusted_views(sc, px.frame_id, x, rng))
    run("focal corrected: oracle", s, lambda x: drop_least_trusted(pixel_scores["oracle"], x, rng))
    return out


def pose_results(frames, rotation_error, view_confidence) -> dict:
    channel = np.array([f["channel"] for f in frames])
    night = np.array([f["night"] == "True" for f in frames])
    lens = lens_disagreement([float(f["focal_true"]) for f in frames], [float(f["focal_pred"]) for f in frames])
    bad = rotation_error > POSE_FAIL_DEG
    per_camera = {}
    for ch in list(dict.fromkeys(channel)) + ["all"]:
        m = np.ones(len(channel), bool) if ch == "all" else channel == ch
        per_camera[ch] = {}
        for light, lm in (("day", ~night), ("night", night)):
            e = rotation_error[m & lm]
            if len(e):
                per_camera[ch][light] = {"views": int(len(e)), "median": float(np.median(e)),
                                         **{f"over_{t:g}": float(np.mean(e > t)) for t in (10, 30, 90)}}
    detection = {}
    rng = np.random.default_rng(SEED)
    for light, lm in (("all", np.ones(len(bad), bool)), ("day", ~night), ("night", night)):
        if bad[lm].sum() < MIN_BAD_VIEWS or (~bad[lm]).sum() < MIN_BAD_VIEWS:
            continue
        row = {"views": int(lm.sum()), "badly_off": float(bad[lm].mean()),
               "auroc_view_confidence": auroc(-view_confidence[lm], bad[lm]),
               "auroc_lens_check": auroc(lens[lm], bad[lm])}
        for share in VIEW_SHARES:
            keep = drop_least_trusted(-view_confidence[lm], share, rng)
            row[f"badly_off_after_dropping_{share:.0%}"] = float(bad[lm][keep].mean())
        detection[light] = row
    return {"fail_deg": POSE_FAIL_DEG, "per_camera": per_camera, "detection": detection}


def pct(x) -> str:
    return "–" if x is None or np.isnan(x) else f"{x:.1%}"


def render(depth, pose, title, n_scenes, n_images) -> str:
    shares = [f"{s:.0%}" for s in SHARES]
    lines = [f"# Downstream test: {title}", "",
             f"{n_scenes} scenes, {n_images} images. A pixel fails when its depth is off by a factor of "
             f"{DELTA_THRESHOLD} or more. Dropping at random leaves both numbers where \"keep all\" has them.", "",
             "## Depth of the kept pixels", "",
             "Each column drops that share of the LiDAR pixels, least trusted first (view methods drop whole "
             "images until the share is reached), and scores the rest.", "",
             "| method | " + " | ".join(f"failed, drop {s} | AbsRel, drop {s}" for s in shares) + " |",
             "|---|" + "---:|---:|" * len(shares)]
    for name, r in depth.items():
        cells = " | ".join(f"{pct(r[s]['failure_rate'])} | {r[s]['abs_rel']:.3f}" for s in shares)
        lines.append(f"| {name} | {cells} |")
    first = next(iter(depth.values()))["0%"]["slices"]
    if first:
        share = f"{SLICE_SHARE:.0%}"
        methods = [m for m in depth if m.startswith("focal corrected")]
        lines += ["", f"## Where the dropped {share} come from (focal corrected)", "",
                  "Per slice: the share of its pixels dropped, then the failure rate of the ones kept.", "",
                  "| slice | failed, keep all | " + " | ".join(m.split(": ")[1] for m in methods[1:]) + " |",
                  "|---|---:|" + "---:|" * (len(methods) - 1)]
        for sl in first:
            cells = []
            for m in methods[1:]:
                r = depth[m][share]["slices"][sl]
                cells.append(f"{1 - r['kept']:.0%} dropped, {pct(r['failure_rate'])}")
            lines.append(f"| {sl} | {pct(depth[methods[0]]['0%']['slices'][sl]['failure_rate'])} | {' | '.join(cells)} |")

    lines += ["", "## Camera orientation against the rig", "",
              "Degrees between each image's predicted and true camera orientation, after rotating the clip onto "
              "the rig (scripts/score_poses.py). A driving stack knows its rig, so these poses are not needed "
              "within one moment; an image placed facing the wrong way is one the backbone misread.", "",
              "| camera | day: median | day: > 30° | night: median | night: > 30° | night: > 90° |",
              "|---|---:|---:|---:|---:|---:|"]
    for ch, r in pose["per_camera"].items():
        d, n = r.get("day"), r.get("night")
        lines.append(f"| {ch} | {d['median']:.1f}° | {pct(d['over_30'])} | "
                     + (f"{n['median']:.1f}° | {pct(n['over_30'])} | {pct(n['over_90'])} |" if n else "– | – | – |"))
    lines += ["", f"Can the view-level scores flag images off by more than {pose['fail_deg']:g}°? AUROC 0.5 is "
              f"chance. Lens check: |log(predicted / true focal)|. Groups with fewer than {MIN_BAD_VIEWS} badly-off "
              "views are left out.", "",
              "| views | badly off | AUROC, view confidence | AUROC, lens check | "
              + " | ".join(f"badly off after dropping {s:.0%} least confident" for s in VIEW_SHARES) + " |",
              "|---|---:|---:|---:|" + "---:|" * len(VIEW_SHARES)]
    for light, r in pose["detection"].items():
        drops = " | ".join(pct(r[f"badly_off_after_dropping_{s:.0%}"]) for s in VIEW_SHARES)
        lines.append(f"| {light} ({r['views']}) | {pct(r['badly_off'])} | {r['auroc_view_confidence']:.2f} | "
                     f"{r['auroc_lens_check']:.2f} | {drops} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, nargs="+", required=True,
                   help="experiment YAML(s); several are pooled, e.g. a day and a night blob")
    args = p.parse_args()

    bench_dirs, bench, data_label = benchmark_runs(REPO_ROOT, args.config)
    model = backbone_label(REPO_ROOT, args.config)
    frames = []  # in load_benchmark_pixels' order: each folder's frames.csv in turn
    for d in bench_dirs:
        with open(Path(d) / "frames.csv") as f:
            frames += list(csv.DictReader(f))
    rotation_error, view_confidence = view_columns(bench_dirs, frames)
    depth = depth_results(bench_dirs, rotation_error, view_confidence)
    pose = pose_results(frames, rotation_error, view_confidence)

    n_scenes = len({f["scene"] for f in frames})
    md = render(depth, pose, f"{model} on {data_label}", n_scenes, len(frames))
    bench.mkdir(parents=True, exist_ok=True)
    meta = {"backbone": model, "data": data_label, "scenes": n_scenes, "images": len(frames),
            "shares": SHARES, "seed": SEED}
    (bench / "downstream.json").write_text(json.dumps({"meta": meta, "depth": depth, "pose": pose}, indent=1))
    (bench / "downstream.md").write_text(md)
    print(md)
    print(f"Wrote {bench / 'downstream.md'} and downstream.json")


if __name__ == "__main__":
    main()
