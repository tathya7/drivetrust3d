"""Check the uncertainty module against the evaluation, through the API a driving stack would use.

    python scripts/check_module.py --config configs/experiments/vggt_nuscenes_trainval01.yaml configs/experiments/vggt_nuscenes_trainval10.yaml
    python scripts/check_module.py --config configs/experiments/vggt_nuscenes_trainval01.yaml configs/experiments/vggt_nuscenes_trainval10.yaml --head-run outputs/head/vggt_nuscenes
    python scripts/check_module.py --config configs/experiments/vggt_nuscenes_trainval01.yaml configs/experiments/vggt_nuscenes_trainval10.yaml --head-run outputs/head/vggt_nuscenes_ship

For each half of the scenes, the module is fitted on the other half (as fit_module.py fits it) and
applied to every cached clip of this half with TrustModule.apply: the clip's backbone output, the
true intrinsics and rig from the dataset, and one scale per clip from the benchmark's LiDAR pixels
(lidar_scale). At those pixels its 90% bound must equal eval_uncertainty.py's cross-fitted
calibrator, its depth the clip_scale_focal alignment, and its per-image checks score_poses.py's
poses.csv. For VGGT, once scripts/robustvggt.py has run, the module also gets the similarity
check: each clip's cached tokens are passed, and each image's similarity must equal robustvggt.py's.
It then prints the module's coverage, width and failure detection next to the evaluation's, and
what its per-image flags catch, and writes the same to module_check.md next to
the benchmark (a pooled folder for several configs).

With --head-run (a scripts/train_head.py output folder), each half's module is the camera-free
token head trained on the other half with the calibrator fitted with it, applied with the clip's
cached tokens; its 90% bound must equal train_head.py's "head (tokens) + calibrator", and
module_check.md goes to that folder. A --ship run instead names one saved module file: it is
loaded as a driving stack would load it and applied to the scenes that run scored (its stopping
scenes), and only those are checked.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from drivetrust3d.cache.clip_cache import load_clip  # noqa: E402
from drivetrust3d.cache.token_cache import load_tokens, tokens_path  # noqa: E402
from drivetrust3d.data.sources import open_source  # noqa: E402
from drivetrust3d.eval.benchmark_pixels import (  # noqa: E402
    FOCAL_CORRECTED,
    backbone_key,
    backbone_label,
    benchmark_runs,
    focal_factors,
    load_benchmark_pixels,
    view_scores,
    view_similarity,
)
from drivetrust3d.eval.uncertainty import DELTA_THRESHOLD, auroc  # noqa: E402
from drivetrust3d.uncertainty.calibrator import PixelCalibrator  # noqa: E402
from drivetrust3d.uncertainty.head import load_head  # noqa: E402
from drivetrust3d.uncertainty.intervals import Features, cross_fitted, frame_folds, scene_folds  # noqa: E402
from drivetrust3d.uncertainty.module import (  # noqa: E402
    LOW_CONFIDENCE,
    LOW_SIMILARITY,
    RANKS,
    RIG_FLAG_DEG,
    TrustModule,
    lidar_scale,
    similarity_quantiles,
)

HEAD = "head (tokens) + calibrator"  # train_head.py's name for the module with the shipped head
SIMILARITY_DIR = REPO_ROOT / "outputs" / "baselines" / "robustvggt"  # scripts/robustvggt.py's output


def resolve(path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else REPO_ROOT / path


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, nargs="+", required=True,
                   help="experiment YAML(s) of one backbone and rig; several are pooled")
    p.add_argument("--head-run", type=Path, help="a train_head.py output folder: check the module with its token head")
    args = p.parse_args()
    run = resolve(args.head_run) if args.head_run else None

    bench_dirs, bench, data_label = benchmark_runs(REPO_ROOT, args.config)
    backbone = backbone_key(REPO_ROOT, args.config)
    title = f"{backbone_label(REPO_ROOT, args.config)} on {data_label}" + (", with the error head" if run else "")
    px = load_benchmark_pixels(bench_dirs, FOCAL_CORRECTED)
    x = Features(px)
    folds, frame_fold = scene_folds(px), frame_folds(px)
    n_frames = len(px.frames)

    ref_rot, ref_conf = view_scores(bench_dirs, px.frames)
    channels = [f["channel"] for f in px.frames]
    ref_sim = None
    if backbone == "vggt":
        try:
            ref_sim = view_similarity(SIMILARITY_DIR, bench_dirs, px.frames)
        except FileNotFoundError as e:
            print(f"No similarity check: {e}", flush=True)
    ref_factor = focal_factors(px.frames)
    modules = []
    scored = np.ones(len(px.frame_id), dtype=bool)  # the pixels checked
    ship = json.loads((run / "results.json").read_text())["meta"].get("ship") if run else None
    if ship:
        print(f"Evaluation path: {HEAD} from {run}", flush=True)
        saved = np.load(run / "predictions.npz")
        scored[:] = False
        scored[saved["pixel"]] = True
        ref_bound = np.full(len(scored), np.nan, dtype=np.float32)
        ref_bound[saved["pixel"]] = saved[HEAD.replace(" ", "_")]
        print(f"Module: {ship['module']}, loaded from disk", flush=True)
        modules = [TrustModule.load(resolve(ship["module"]))] * 2
    elif run:
        print(f"Evaluation path: {HEAD} from {run}", flush=True)
        saved = np.load(run / "predictions.npz")
        if not np.array_equal(saved["fold"], folds):
            sys.exit(f"{run} scored other pixels or halves than these benchmarks give")
        ref_bound = saved[HEAD.replace(" ", "_")]
        print("Module: the head trained on each half and its calibrator", flush=True)
        for f in (0, 1):
            stem = run / "heads" / f"tokens_trained_on_half{1 - f}"
            head, head_meta = load_head(stem.with_suffix(".pt"))
            similar = {} if ref_sim is None else similarity_quantiles(
                ref_sim[frame_fold != f], [c for c, k in zip(channels, frame_fold) if k != f])
            modules.append(TrustModule(backbone, PixelCalibrator.from_json(f"{stem}_calibrator.json"),
                                       np.quantile(ref_conf[frame_fold != f], RANKS), {}, head, head_meta, similar))
    else:
        print("Evaluation path: cross-fitted calibrator", flush=True)
        _, ref_bound = cross_fitted("calibrator", x, folds)
        print("Module: fitted on each half of the scenes", flush=True)
        for f in (0, 1):
            t = x.subset(folds != f)
            modules.append(TrustModule.fit(backbone, t.conf, t.depth, t.err, t.camera, t.camera_names,
                                           ref_conf[frame_fold != f],
                                           view_similarity=None if ref_sim is None else ref_sim[frame_fold != f],
                                           view_channels=[c for c, k in zip(channels, frame_fold) if k != f]))
            del t

    u = np.concatenate([np.load(Path(d) / "pixels.npz")["u"] for d in bench_dirs]).astype(np.int64)
    v = np.concatenate([np.load(Path(d) / "pixels.npz")["v"] for d in bench_dirs]).astype(np.int64)
    gt = px.gt.astype(np.float32)  # as stored; the module builds its scale from the same values
    starts = np.searchsorted(px.frame_id, np.arange(n_frames + 1))
    clip_frames = {}
    for i, f in enumerate(px.frames):
        clip_frames.setdefault(f["clip_id"], []).append(i)
    scored_frames = np.zeros(n_frames, dtype=bool)
    scored_frames[px.frame_id[scored]] = True

    got_bound = np.full(len(gt), np.nan, dtype=np.float32)
    got_depth = np.full(len(gt), np.nan, dtype=np.float32)
    got_rot, got_conf, got_rank, got_factor, got_sim, got_srank = (np.full(n_frames, np.nan) for _ in range(6))
    with_tokens = bool(run) or any(m.similarity_quantiles for m in modules)
    got_flag = np.zeros(n_frames, dtype=bool)
    done = 0
    for cfg in args.config:
        exp = yaml.safe_load(resolve(cfg).read_text())
        ds = yaml.safe_load(resolve(exp["dataset"]).read_text())
        source = open_source(ds, resolve(ds["dataroot"]))
        for path in sorted((resolve(exp["cache_root"]) / exp["backbone"]["name"] / ds["name"]).glob("*/*.npz")):
            output, meta = load_clip(path)
            g = np.array(clip_frames[meta["clip_id"]])
            if not scored_frames[g].any():
                continue
            if not (np.array_equal(g, np.arange(g[0], g[0] + len(output)))
                    and [px.frames[i]["channel"] for i in g] == list(meta["channels"])):
                sys.exit(f"{meta['clip_id']}: the cache and frames.csv disagree")
            truth = source.camera_poses(meta, output.content_boxes())
            K, rig = np.stack([t[1] for t in truth]), np.stack([t[0] for t in truth])
            a, b = starts[g[0]], starts[g[-1] + 1]
            image = px.frame_id[a:b] - g[0]
            lidar = np.zeros(output.depth.shape, dtype=np.float32)
            lidar[image, v[a:b], u[a:b]] = gt[a:b]
            tokens = None
            if with_tokens:
                tokens, _ = load_tokens(tokens_path(resolve(exp["cache_root"]), "vggt", ds["name"], meta["scene"],
                                                    meta["clip_id"]))
            trust = modules[frame_fold[g[0]]].apply(output, K, meta["channels"], lidar_scale(output, K, lidar),
                                                    cam_to_rig=rig, steps=meta["steps"], tokens=tokens)
            got_bound[a:b] = trust.bound[image, v[a:b], u[a:b]]
            got_depth[a:b] = trust.depth[image, v[a:b], u[a:b]]
            got_rot[g], got_conf[g], got_rank[g] = trust.views.rig_error, trust.views.confidence, trust.views.confidence_rank
            got_factor[g], got_flag[g] = trust.focal_factor, trust.views.flagged
            got_sim[g], got_srank[g] = trust.views.similarity, trust.views.similarity_rank
            done += 1
            if done % 200 == 0:
                print(f"[{done}] {meta['clip_id']}", flush=True)

    how = (f"The module saved by {run} ({ship['module']}) is loaded from disk and applied with TrustModule.apply "
           "to the cached clips of the scenes that run scored, which none of its calibrators saw."
           if ship else "The module is fitted on half the scenes and applied to the other half's cached clips with "
           "TrustModule.apply, then the other way round.")
    lines = [f"# Module check: {title}", "",
             f"{len({px.frames[i]['scene'] for i in np.flatnonzero(scored_frames)})} scenes, {scored_frames.sum()} "
             f"images, {scored.sum():,} LiDAR pixels, {done} clips. {how}", "",
             "## Same numbers as the evaluation", ""]
    same = (got_bound == ref_bound)[scored]
    reference = f"train_head.py's {HEAD}" if run else "eval_uncertainty.py's cross-fitted calibrator"
    rel_depth = np.abs(got_depth.astype(np.float64) - px.aligned) / px.aligned
    lines += [f"- 90% bound: {same.mean():.4%} of pixels identical to {reference} "
              f"(largest difference {np.nanmax(np.abs(got_bound - ref_bound)):.2g})",
              f"- depth: largest relative difference from clip_scale_focal {np.nanmax(rel_depth):.2g} "
              "(the module returns float32)",
              f"- focal factor: largest relative difference {np.nanmax(np.abs(got_factor / ref_factor - 1)):.2g}",
              f"- rotation error against the rig: largest difference from poses.csv "
              f"{np.nanmax(np.abs(got_rot - ref_rot)):.2g}° (poses.csv rounds to 1e-4)",
              f"- view confidence: largest difference from poses.csv {np.nanmax(np.abs(got_conf - ref_conf)):.2g} "
              "(rounded to 1e-6)"]
    if ref_sim is not None and np.isfinite(got_sim).any():
        lines.append(f"- feature similarity: largest difference from robustvggt.py's "
                     f"{np.nanmax(np.abs(got_sim - ref_sim)):.2g} (rounded to 1e-6); first images "
                     f"{'the same' if np.array_equal(np.isnan(got_sim[scored_frames]), np.isnan(ref_sim[scored_frames])) else 'DIFFER'}")
    lines.append("")

    err = x.err[scored]
    failed = err >= np.log(DELTA_THRESHOLD)
    b64 = got_bound[scored].astype(np.float64)
    ours = {"coverage90": float(np.mean(err <= b64)), "width90": float(np.exp(b64).mean()),
            "auroc": auroc(b64, failed)}
    if run:
        theirs = json.loads((run / "results.json").read_text())["slices"]["all"][HEAD]
    else:
        eval_json = bench / f"uncertainty_{FOCAL_CORRECTED}.json"
        theirs = json.loads(eval_json.read_text())["slices"]["all"].get("calibrator", {}) if eval_json.exists() else {}
    lines += [f"| all pixels | module | {'train_head.py' if run else 'eval_uncertainty.py'} |", "|---|---:|---:|"]
    for key, fmt in (("coverage90", "{:.2%}"), ("width90", "×{:.3f}"), ("auroc", "{:.4f}")):
        lines.append(f"| {key} | {fmt.format(ours[key])} | {fmt.format(theirs[key]) if key in theirs else '–'} |")

    night = np.array([f["night"] in ("True", True) for f in px.frames])
    low, off = got_rank < LOW_CONFIDENCE, got_rot > RIG_FLAG_DEG
    unlike = np.nan_to_num(got_srank, nan=1.0) < LOW_SIMILARITY
    lines += ["", "## What the per-image flags catch", "",
              f"An image is flagged when it is less confident than {LOW_CONFIDENCE:.0%} of the calibration images, "
              f"when the backbone turns its camera more than {RIG_FLAG_DEG:g}° off the rig, or (with the similarity "
              f"check) when its features are less like the first image's than {LOW_SIMILARITY:.0%} of the same "
              f"camera's calibration images. Failed: share of LiDAR pixels off by a factor of {DELTA_THRESHOLD} or "
              f"more. Similarity check: {'on' if np.isfinite(got_srank).any() else 'off'}.", "",
              "| images | flagged | low confidence | off the rig | unlike the first image | LiDAR pixels in flagged | "
              "failed, flagged | failed, not flagged | failed, all |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    failed = np.zeros(len(scored), dtype=bool)
    failed[scored] = x.err[scored] >= np.log(DELTA_THRESHOLD)
    for name, m in (("all", scored_frames), ("day", ~night & scored_frames), ("night", night & scored_frames)):
        if not m.any():
            continue
        pm = m[px.frame_id]
        fl = got_flag[px.frame_id] & pm
        kept = ~got_flag[px.frame_id] & pm

        def rate(mask):
            return f"{failed[mask].mean():.1%}" if mask.any() else "–"

        lines.append(f"| {name} ({m.sum()}) | {got_flag[m].mean():.1%} | {low[m].mean():.1%} | {off[m].mean():.1%} | "
                     f"{unlike[m].mean():.1%} | {fl.sum() / pm.sum():.1%} | {rate(fl)} | {rate(kept)} | {rate(pm)} |")

    md = "\n".join(lines) + "\n"
    out_dir = run or bench
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "module_check.md").write_text(md)
    print("\n" + md)
    print(f"Wrote {out_dir / 'module_check.md'}")


if __name__ == "__main__":
    main()
