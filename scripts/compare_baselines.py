"""Compare the module with the published baselines on the same LiDAR pixels and camera images.

    python scripts/compare_baselines.py --config configs/experiments/vggt_nuscenes_trainval01.yaml configs/experiments/vggt_nuscenes_trainval10.yaml --predictions outputs/head/vggt_nuscenes/predictions.npz outputs/head/trust3r_nuscenes/predictions.npz --out outputs/baselines/vggt_nuscenes

Pixels: every method in the given train_head.py predictions (each pixel's 90% bound, scored as
the module would use it: fitted on the other half of the scenes), VGGT's own confidence, and,
on the scenes scripts/revar3r.py has run, ReVar3R's spreads (raw, and through a calibrator fitted
on the other half of those scenes). Ranking is by the bound (or score): failure-detection AUROC
overall and on the plan's slices, coverage and log width of the 90% bound, and the failure rate
of the pixels kept after dropping the least trusted 20% and 50%.

Images: VGGT's mean confidence over the image, RobustVGGT's feature score (scripts/robustvggt.py),
and the module's mean 90% bound over the image's LiDAR pixels, ranked against images whose camera
VGGT turns more than 30 degrees off the rig, and by the failure rate of the LiDAR pixels kept after
dropping the least trusted 20% of images.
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

from drivetrust3d.cache.clip_cache import git_state  # noqa: E402
from drivetrust3d.eval.benchmark_pixels import (  # noqa: E402
    FOCAL_CORRECTED,
    benchmark_runs,
    load_benchmark_pixels,
    slice_panels,
    view_scores,
)
from drivetrust3d.eval.uncertainty import DELTA_THRESHOLD, auroc  # noqa: E402
from drivetrust3d.uncertainty.intervals import Features, cross_fitted, frame_folds  # noqa: E402
from drivetrust3d.uncertainty.module import RIG_FLAG_DEG  # noqa: E402

SLICES = ("moving objects", "night", "rain", "CAM_BACK", "40–80 m")  # the plan's success slices and the hard ones
DROPS = (0.2, 0.5)
IMAGE_DROP = 0.2
ROBUST_THRESHOLD = 0.4  # RobustVGGT code's default rejection threshold on the min-max score
REVAR3R = REPO_ROOT / "outputs" / "baselines" / "revar3r"
ROBUSTVGGT = REPO_ROOT / "outputs" / "baselines" / "robustvggt"


def resolve(path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else REPO_ROOT / path


def pixel_rows(methods: dict, err, failed, groups: dict) -> dict:
    """methods: name -> (90% bound or None, score: higher = less trusted)."""
    out = {}
    for name, (bound, score) in methods.items():
        r = {"auroc": {g: auroc(score[m], failed[m]) for g, m in groups.items()}}
        if bound is not None:
            b = bound.astype(np.float64)
            r["coverage90"], r["log_width90"] = float(np.mean(err <= b)), float(b.mean())
        ranked = np.argsort(score, kind="stable")
        r["drop"] = {f"{d:.0%}": float(failed[ranked[:int(round(len(score) * (1 - d)))]].mean()) for d in DROPS}
        out[name] = r
    ranked = np.argsort(err, kind="stable")
    out["oracle (LiDAR)"] = {"drop": {f"{d:.0%}": float(failed[ranked[:int(round(len(err) * (1 - d)))]].mean())
                                      for d in DROPS}}
    return out


def pixel_table(rows: dict, groups) -> list:
    head = ["method", "AUROC"] + [f"AUROC {g}" for g in groups if g != "all"] + \
        ["coverage90", "log width90"] + [f"failed after dropping {d:.0%}" for d in DROPS]
    lines = ["| " + " | ".join(head) + " |", "|---|" + "---:|" * (len(head) - 1)]
    for name, r in rows.items():
        cells = [f"{r['auroc'][g]:.3f}" for g in groups] if "auroc" in r else [""] * len(groups)
        cells += [f"{r['coverage90']:.1%}", f"{r['log_width90']:.3f}"] if "coverage90" in r else ["", ""]
        cells += [f"{r['drop'][f'{d:.0%}']:.1%}" for d in DROPS]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return lines


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, nargs="+", required=True, help="VGGT experiment YAML(s) of one rig")
    p.add_argument("--predictions", type=Path, nargs="+", required=True, help="train_head.py predictions.npz files")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    out_dir = resolve(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    bench_dirs, _, data_label = benchmark_runs(REPO_ROOT, args.config)
    px = load_benchmark_pixels(bench_dirs, FOCAL_CORRECTED)
    x = Features(px)
    n = len(px)
    folds = frame_folds(px)[px.frame_id]
    failed = x.err >= np.log(DELTA_THRESHOLD)

    methods = {"VGGT confidence": (cross_fitted("backbone", x, folds)[1], -x.conf)}
    for path in args.predictions:
        saved = np.load(resolve(path))
        if not np.array_equal(saved["fold"], folds):
            sys.exit(f"{path} scored other pixels or halves than these benchmarks give")
        for key in saved.files:
            if key not in ("fold", "pixel"):
                name = key.replace("_", " ")
                if name not in methods:
                    methods[name] = (saved[key], saved[key])
    groups = {"all": np.ones(n, dtype=bool)}
    groups |= {g: m for _, gs in slice_panels(px) for g, m in gs if g in SLICES}
    print(f"{n:,} pixels; methods: {', '.join(methods)}", flush=True)
    results = {"meta": {"data": data_label, "pixels": n, "failed": float(failed.mean()),
                        "predictions": [str(p) for p in args.predictions], "git": git_state(REPO_ROOT)},
               "all": pixel_rows(methods, x.err, failed, groups)}

    # ReVar3R, on the scenes it has run.
    offset, parts = 0, []
    for d in bench_dirs:
        size = len(np.load(Path(d) / "pixels.npz")["frame_id"])
        for f in sorted((REVAR3R / Path(d).name).glob("*/*.npz")):
            with np.load(f) as r:
                parts.append({k: r[k] for k in ("pixel", "order", "photometric", "eq")})
                parts[-1]["pixel"] = parts[-1]["pixel"] + offset
        offset += size
    lines_subset = []
    if parts:
        rv = {k: np.concatenate([q[k] for q in parts]) for k in parts[0]}
        sub = np.zeros(n, dtype=bool)
        sub[rv["pixel"]] = True
        order = np.argsort(rv["pixel"])
        rv = {k: v[order] for k, v in rv.items()}
        xs = x.subset(sub)
        sub_methods = {k: (b[sub] if b is not None else None, s[sub]) for k, (b, s) in methods.items()}
        for key, label in (("order", "ReVar3R, view-order spread"), ("photometric", "ReVar3R, photometric spread"),
                           ("eq", "ReVar3R-EQ")):
            sub_methods[label] = (None, rv[key].astype(np.float64))
        for key, label in (("photometric", "ReVar3R, photometric spread + calibrator"),
                           ("eq", "ReVar3R-EQ + calibrator")):
            xr = x.subset(sub)
            xr.conf = -rv[key].astype(np.float64)
            bound = cross_fitted("calibrator", xr, folds[sub])[1]
            sub_methods[label] = (bound, bound)
        sub_groups = {g: m[sub] for g, m in groups.items()}
        scenes = sorted({px.frames[i]["scene"] for i in np.unique(px.frame_id[sub])})
        results["revar3r_subset"] = {"scenes": scenes, "pixels": int(sub.sum()),
                                     "failed": float(failed[sub].mean()),
                                     "rows": pixel_rows(sub_methods, xs.err, failed[sub], sub_groups)}
        lines_subset = ["", f"## ReVar3R's scenes ({len(scenes)} scenes, {int(sub.sum()):,} LiDAR pixels, "
                            f"{failed[sub].mean():.1%} failed)", "",
                        "ReVar3R reruns VGGT 8 times per clip, so it has run on every fifth scene (sorted by night "
                        "and name). Its spreads are raw rankings; with a calibrator, one fitted on the other half of "
                        "these scenes turns them into intervals.", ""] + \
            pixel_table(results["revar3r_subset"]["rows"], sub_groups)

    # Images.
    rot, view_conf = view_scores(bench_dirs, px.frames)
    n_frames = len(px.frames)
    counts = np.bincount(px.frame_id, minlength=n_frames)
    fail_count = np.bincount(px.frame_id, weights=failed, minlength=n_frames)
    robust = {}
    for d in bench_dirs:
        path = ROBUSTVGGT / f"{Path(d).name}.csv"
        if path.exists():
            with open(path) as f:
                for r in csv.DictReader(f):
                    robust[(r["clip_id"], r["step"], r["channel"])] = (float(r["cosine"]), float(r["score"]))
    image_scores = {"VGGT mean confidence": -view_conf}
    if robust:
        rows = [robust[(f["clip_id"], str(f["step"]), f["channel"])] for f in px.frames]
        image_scores["RobustVGGT, feature similarity"] = -np.array([r[0] for r in rows])
        image_scores["RobustVGGT, min-max score"] = -np.array([r[1] for r in rows])
    for name, (bound, _) in methods.items():
        if bound is not None and name != "VGGT confidence":
            image_scores[f"{name}, mean 90% bound"] = np.bincount(px.frame_id, weights=bound, minlength=n_frames) \
                / np.maximum(counts, 1)
    off = rot > RIG_FLAG_DEG
    night = np.array([f["night"] in ("True", True) for f in px.frames])
    image_rows = {}
    for name, s in image_scores.items():
        ranked = np.argsort(s, kind="stable")
        kept = ranked[:int(round(n_frames * (1 - IMAGE_DROP)))]
        image_rows[name] = {"pose_auroc": auroc(s, off) if off.any() and not off.all() else None,
                            "pose_auroc_night": auroc(s[night], off[night]) if off[night].any() else None,
                            "failed_after_drop": float(fail_count[kept].sum() / counts[kept].sum())}
    if robust:
        score = -image_scores["RobustVGGT, min-max score"]
        rejected = score < ROBUST_THRESHOLD
        image_rows["RobustVGGT, min-max score"]["rejected_at_threshold"] = float(rejected.mean())
        image_rows["RobustVGGT, min-max score"]["failed_rejected"] = float(fail_count[rejected].sum() / counts[rejected].sum())
        image_rows["RobustVGGT, min-max score"]["failed_kept"] = float(fail_count[~rejected].sum() / counts[~rejected].sum())
    results["images"] = {"images": n_frames, "off_rig": float(off.mean()), "failed_all": float(fail_count.sum() / counts.sum()),
                         "rows": image_rows}

    a = results["all"]
    lines = [f"# The module against the baselines: VGGT on {data_label}", "",
             f"{n:,} LiDAR pixels, {failed.mean():.1%} failed (off by a factor of {DELTA_THRESHOLD} or more after the "
             "focal correction and one LiDAR scale per clip). AUROC: how well each score ranks failed pixels above the "
             "rest (0.5 = chance). Every learned or fitted method is scored on scenes it was not fitted on.", ""] + \
        pixel_table(a, groups) + lines_subset
    lines += ["", f"## Camera images ({n_frames}; {off.mean():.1%} more than {RIG_FLAG_DEG:g}° off the rig)", "",
              "Pose AUROC: how well the score ranks images whose camera VGGT turns more than 30° off the rig above "
              f"the rest (all images, and night only). Failed after dropping {IMAGE_DROP:.0%}: failure rate of the LiDAR "
              f"pixels in the images kept ({results['images']['failed_all']:.1%} keeping all). RobustVGGT's reference "
              "view is each clip's first image, which it never rejects.", "",
              "| score | pose AUROC | pose AUROC, night | failed after dropping 20% of images |", "|---|---:|---:|---:|"]
    for name, r in image_rows.items():
        pa = "–" if r["pose_auroc"] is None else f"{r['pose_auroc']:.3f}"
        pn = "–" if r["pose_auroc_night"] is None else f"{r['pose_auroc_night']:.3f}"
        lines.append(f"| {name} | {pa} | {pn} | {r['failed_after_drop']:.1%} |")
    if robust:
        r = image_rows["RobustVGGT, min-max score"]
        lines += ["", f"At the code's threshold ({ROBUST_THRESHOLD} on the min-max score) RobustVGGT rejects "
                      f"{r['rejected_at_threshold']:.1%} of images; their LiDAR pixels fail {r['failed_rejected']:.1%}, "
                      f"the kept images' {r['failed_kept']:.1%}."]
    md = "\n".join(lines) + "\n"
    (out_dir / "results.json").write_text(json.dumps(results, indent=1))
    (out_dir / "report.md").write_text(md)
    print("\n" + md)
    print(f"Wrote {out_dir / 'report.md'}")


if __name__ == "__main__":
    main()
