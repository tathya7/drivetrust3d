"""Stress tests: does the module notice a corrupted camera, and do its intervals still hold?

    python scripts/stress_test.py --config configs/experiments/vggt_nuscenes_trainval01.yaml configs/experiments/vggt_nuscenes_trainval10.yaml --head-run outputs/head/vggt_nuscenes --every 5 --clips-per-scene 2 --out outputs/stress/vggt_nuscenes

Clips: every k-th scene of each benchmark sorted by night and name (the scenes revar3r.py --every
picks), and --clips-per-scene of each scene's cached clips, evenly spread. In each clip one
camera image is corrupted (drivetrust3d/corrupt): Gaussian noise, blur, a black frame, an outlier
view (the same camera's image from another scene of the same benchmark, so also by day or by
night), or the image left out. The corrupted image rotates over the clip's images after the first,
which is never corrupted: VGGT puts the world frame there. VGGT runs once per condition, and once
clean; the clean run must reproduce the cached depth.

Each scene is scored by modules fitted on the other half of the scenes, as in check_module.py:
with the error head (--head-run, a train_head.py run: the head trained on the other half and its
calibrator) and without one (the calibrator fitted on the other half's LiDAR pixels). Each clip
gets one metric scale from its LiDAR pixels (lidar_scale), as everywhere here.

Reported per condition: on the corrupted image and on the clip's other images, the share of LiDAR
pixels failed, the coverage and log width of each module's 90% bound, and failure-detection AUROC;
per image, how well each score singles out the corrupted image (the module's mean bound over the
image, VGGT's mean confidence, RobustVGGT's feature score, the rotation error against the rig, the
module's similarity rank) and how often the module flags it, by each of its checks. Both modules
have the similarity check (scripts/robustvggt.py's output for the calibration images). One file
per clip in <out>/clips: an interrupted run resumes.

--figures CLIP_ID ... reruns those clips (of the selected ones) and draws each condition as the
module sees it (drivetrust3d/viz.py) into <out>/figures.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from drivetrust3d.backbones import load_backbone  # noqa: E402
from drivetrust3d.backbones.images import pick_device  # noqa: E402
from drivetrust3d.baselines.robustvggt import THRESHOLD as ROBUST_THRESHOLD, feature_scores, min_max  # noqa: E402
from drivetrust3d.cache.clip_cache import git_state, load_clip  # noqa: E402
from drivetrust3d.corrupt import (  # noqa: E402
    BATCH_CORRUPTIONS,
    BLUR_SIGMA_AT_224,
    CORRUPTIONS,
    NOISE_SIGMA,
    batch_corruption,
    drop_view,
    outlier_images,
)
from drivetrust3d.data.sources import open_source  # noqa: E402
from drivetrust3d.eval.benchmark_pixels import (  # noqa: E402
    FOCAL_CORRECTED,
    backbone_key,
    benchmark_runs,
    load_benchmark_pixels,
    view_scores,
    view_similarity,
)
from drivetrust3d.eval.uncertainty import DELTA_THRESHOLD, auroc  # noqa: E402
from drivetrust3d.gt.motion import MOVING_OBJECT  # noqa: E402
from drivetrust3d.uncertainty.calibrator import PixelCalibrator  # noqa: E402
from drivetrust3d.uncertainty.head import load_head  # noqa: E402
from drivetrust3d.uncertainty.intervals import Features, frame_folds  # noqa: E402
from drivetrust3d.uncertainty.module import (  # noqa: E402
    LOW_CONFIDENCE,
    LOW_SIMILARITY,
    RANKS,
    RIG_FLAG_DEG,
    TrustModule,
    lidar_scale,
    similarity_quantiles,
)

CONDITIONS = ("clean",) + CORRUPTIONS
SIMILARITY_DIR = REPO_ROOT / "outputs" / "baselines" / "robustvggt"  # scripts/robustvggt.py's output
MODULES = ("head", "calibrator")
FAILED = np.log(DELTA_THRESHOLD)


def resolve(path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else REPO_ROOT / path


def spread(items: list, n: int) -> list:
    """n items evenly spaced, away from the ends (as extract_features.py --clips-per-scene)."""
    if len(items) <= n:
        return list(items)
    return [items[round((len(items) - 1) * (k + 1) / (n + 1))] for k in range(n)]


def select_jobs(configs, every: int, clips_per_scene: int):
    """[(config index, scene, partner scene, cached clip path)]; the partner is the scene half way
    round the benchmark's scenes of the same light (day or night), for the outlier view."""
    jobs = []
    for c, cfg in enumerate(configs):
        exp = yaml.safe_load(resolve(cfg).read_text())
        ds = yaml.safe_load(resolve(exp["dataset"]).read_text())
        (bench_dir,), _, _ = benchmark_runs(REPO_ROOT, [cfg])
        with open(Path(bench_dir) / "frames.csv") as f:
            night = {r["scene"]: r["night"] == "True" for r in csv.DictReader(f)}
        ordered = sorted(night, key=lambda s: (night[s], s))
        clips_dir = resolve(exp["cache_root"]) / "vggt" / ds["name"]
        for scene in ordered[::every]:
            same = [s for s in ordered if night[s] == night[scene]]
            partner = same[(same.index(scene) + len(same) // 2) % len(same)]
            for path in spread(sorted((clips_dir / scene).glob("*.npz")), clips_per_scene):
                jobs.append((c, scene, partner, path))
    return jobs


def build_modules(px, x, bench_dirs, run: Path, backbone: str, device: str):
    """modules[name][f]: the module that scores fold f, fitted on the other fold."""
    frame_fold = frame_folds(px)
    folds = frame_fold[px.frame_id]
    _, ref_conf = view_scores(bench_dirs, px.frames)
    ref_sim = view_similarity(SIMILARITY_DIR, bench_dirs, px.frames)
    channels = np.array([f["channel"] for f in px.frames])
    modules = {name: [] for name in MODULES}
    for f in (0, 1):
        quantiles = np.quantile(ref_conf[frame_fold != f], RANKS)
        similar = similarity_quantiles(ref_sim[frame_fold != f], channels[frame_fold != f])
        stem = run / "heads" / f"tokens_trained_on_half{1 - f}"
        head, head_meta = load_head(stem.with_suffix(".pt"), device)
        modules["head"].append(TrustModule(backbone, PixelCalibrator.from_json(f"{stem}_calibrator.json"),
                                           quantiles, {}, head, head_meta, similar))
        t = x.subset(folds != f)
        modules["calibrator"].append(TrustModule.fit(backbone, t.conf, t.depth, t.err, t.camera, t.camera_names,
                                                     ref_conf[frame_fold != f], view_similarity=ref_sim[frame_fold != f],
                                                     view_channels=channels[frame_fold != f]))
        del t
    return modules, frame_fold


def run_clip(backbone, modules, source, clips_cfg, job, j, truth_px, figure_dir: Path = None) -> dict:
    """Every condition for one clip -> arrays to save (pixels and images of all conditions); with
    figure_dir, also a figure per condition."""
    c, scene, partner, path = job
    cached, meta = load_clip(path)
    S = len(cached)
    view = 1 + j % (S - 1)
    clip = source.clip(scene, meta["start"], clips_cfg)
    if list(clip.channels) != list(meta["channels"]):
        raise RuntimeError(f"{meta['clip_id']}: the source and the cache disagree on cameras")
    starts = source.clip_starts(partner, clips_cfg)
    other = source.clip(partner, min(starts, key=lambda s: abs(s - meta["start"])), clips_cfg)
    truth = source.camera_poses(meta, cached.content_boxes())
    K, rig = np.stack([t[1] for t in truth]), np.stack([t[0] for t in truth])
    image, u, v, gt, motion, fold = truth_px
    lidar_full = np.zeros(cached.depth.shape, dtype=np.float32)
    lidar_full[image, v, u] = gt

    px_rows, view_rows, clean_diff = [], [], None
    for k, cond in enumerate(CONDITIONS):
        images, keep, transform = clip.images, np.arange(S), None
        if cond in BATCH_CORRUPTIONS:
            transform = batch_corruption(cond, view, seed=j)
        elif cond == "outlier":
            images = outlier_images(clip.images, view, other.images[view])
        elif cond == "dropped":
            images, keep = drop_view(clip.images, view), drop_view(keep, view)
        out, tokens = backbone.predict_with_tokens(images, transform=transform)
        if cond == "clean":
            clean_diff = float(np.max(np.abs(out.depth - cached.depth) / cached.depth))
        channels = [meta["channels"][i] for i in keep]
        steps = [meta["steps"][i] for i in keep]
        scale = lidar_scale(out, K[keep], lidar_full[keep])
        trust = {name: modules[name][fold].apply(out, K[keep], channels, scale, cam_to_rig=rig[keep], steps=steps,
                                                 tokens=tokens if name == "head" else None)
                 for name in MODULES}
        new = np.full(S, -1)
        new[keep] = np.arange(len(keep))
        sel = new[image] >= 0
        ii, vv, uu = new[image[sel]], v[sel], u[sel]
        depth = trust["head"].depth[ii, vv, uu]
        px_rows.append({
            "cond": np.full(sel.sum(), k, dtype=np.int8),
            "err": np.abs(np.log(depth.astype(np.float64) / gt[sel])).astype(np.float32),
            "bound_head": trust["head"].bound[ii, vv, uu],
            "bound_calibrator": trust["calibrator"].bound[ii, vv, uu],
            "log_conf": np.log(out.depth_conf[ii, vv, uu]).astype(np.float32),
            "corrupted": image[sel] == view,
            "moving": motion[sel] == MOVING_OBJECT,
        })
        robust = min_max(feature_scores(np.asarray(tokens)[:, 0]))
        views = trust["head"].views
        if figure_dir is not None:
            import matplotlib.pyplot as plt

            from drivetrust3d.viz import input_images, trust_figure

            what = "clean" if cond == "clean" else f"{cond}, {meta['channels'][view]}"
            note = {"noise": "noise", "blur": "blurred", "black": "black frame",
                    "outlier": f"image from {other.clip_id.rsplit('_', 1)[0]}"}.get(cond)
            fig = trust_figure(input_images(images, transform), trust["head"], lidar=lidar_full[keep],
                               title=f"{meta['clip_id']} ({what})", notes={int(new[view]): note} if note else None,
                               subtitle="VGGT, focal-corrected, one LiDAR scale per clip; the module (error head and "
                                        "calibrator) was fitted on the other half of the scenes.")
            fig.savefig(figure_dir / f"{meta['clip_id']}_{cond}.png", dpi=130)
            plt.close(fig)
        view_rows.append({
            "v_cond": np.full(len(keep), k, dtype=np.int8), "v_image": keep, "v_corrupted": keep == view,
            "v_flagged": views.flagged, "v_rank": views.confidence_rank, "v_rig": views.rig_error,
            "v_conf": views.confidence, "v_robust": robust, "v_sim": views.similarity, "v_srank": views.similarity_rank,
            **{f"v_bound_{name}": np.nanmean(trust[name].bound.reshape(len(keep), -1), axis=1) for name in MODULES},
        })
    arrays = {key: np.concatenate([r[key] for r in px_rows]) for key in px_rows[0]}
    arrays |= {key: np.concatenate([r[key] for r in view_rows]) for key in view_rows[0]}
    arrays["meta"] = json.dumps({"clip_id": meta["clip_id"], "scene": scene, "partner": partner,
                                 "partner_clip": other.clip_id, "view": int(view), "channel": meta["channels"][view],
                                 "fold": int(fold), "clean_max_rel_diff": clean_diff})
    return arrays


def pixel_metrics(d: dict, mask: np.ndarray) -> dict:
    err = d["err"][mask].astype(np.float64)
    failed = err >= FAILED
    out = {"pixels": int(mask.sum()), "failed": float(failed.mean())}
    for name in MODULES:
        b = d[f"bound_{name}"][mask].astype(np.float64)
        out[f"coverage_{name}"] = float(np.mean(err <= b))
        out[f"log_width_{name}"] = float(b.mean())
        out[f"auroc_{name}"] = auroc(b, failed) if 0 < failed.sum() < len(failed) else float("nan")
    out["auroc_vggt"] = auroc(-d["log_conf"][mask].astype(np.float64), failed) if 0 < failed.sum() < len(failed) else float("nan")
    return out


def view_metrics(d: dict, mask: np.ndarray) -> dict:
    pos = d["v_corrupted"][mask]
    srank = np.nan_to_num(d["v_srank"][mask], nan=1.0)  # no rank (a camera never seen) = not flagged
    scores = {f"module bound ({name})": d[f"v_bound_{name}"][mask] for name in MODULES}
    scores |= {"VGGT confidence": -d["v_conf"][mask], "RobustVGGT": -d["v_robust"][mask], "rig error": d["v_rig"][mask],
               "similarity rank": -srank}
    out = {"images": int(mask.sum()), "corrupted": int(pos.sum())}
    out["auroc"] = {k: auroc(s.astype(np.float64), pos) if 0 < pos.sum() < len(pos) else float("nan") for k, s in scores.items()}
    low, off = d["v_rank"][mask] < LOW_CONFIDENCE, d["v_rig"][mask] > RIG_FLAG_DEG
    rules = {"low confidence": low, "off the rig": off, "unlike the first image": srank < LOW_SIMILARITY,
             "confidence or rig": low | off, "flagged": d["v_flagged"][mask],
             "RobustVGGT rejects": d["v_robust"][mask] < ROBUST_THRESHOLD}
    out["rates"] = {k: {"corrupted": float(r[pos].mean()) if pos.any() else float("nan"), "other": float(r[~pos].mean())}
                    for k, r in rules.items()}
    return out


def report(clip_files, out_dir: Path, header: dict) -> None:
    parts = [dict(np.load(p)) for p in clip_files]
    metas = [json.loads(str(p.pop("meta"))) for p in parts]
    d = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    results = {"meta": header | {"clips": len(parts), "scenes": len({m["scene"] for m in metas}),
                                 "clean_max_rel_diff": max(m["clean_max_rel_diff"] for m in metas)},
               "pixels": {}, "images": {}}
    for k, cond in enumerate(CONDITIONS):
        c = d["cond"] == k
        results["pixels"][cond] = {"corrupted image": pixel_metrics(d, c & d["corrupted"]),
                                   "other images": pixel_metrics(d, c & ~d["corrupted"]),
                                   "other images, moving objects": pixel_metrics(d, c & ~d["corrupted"] & d["moving"])}
        # View 0 is never corrupted and scores as the most ordinary image by construction (RobustVGGT compares
        # every view with it, and it sets the frame), so the corrupted image is ranked among views 1 to S-1.
        results["images"][cond] = view_metrics(d, (d["v_cond"] == k) & (d["v_image"] != 0))
    (out_dir / "results.json").write_text(json.dumps(results, indent=1))

    pct = lambda x: f"{100 * x:.1f}%"
    f3 = lambda x: f"{x:.3f}"
    lines = [f"# Stress test: {header['title']}", "",
             f"{len(parts)} clips in {results['meta']['scenes']} scenes. One camera image per clip is corrupted (never the "
             f"first, where VGGT puts the world frame): Gaussian noise (sigma {NOISE_SIGMA}), blur (sigma "
             f"{BLUR_SIGMA_AT_224:g} px at 224 px wide, scaled to the input), a black frame, an outlier view (the same "
             "camera's image from another scene of the same light), or the image left out. The clean rows are the same "
             "images uncorrupted. Each scene is scored by modules fitted on the other half of the scenes; one LiDAR scale "
             f"per clip. Clean rerun against the cache: largest relative depth difference "
             f"{results['meta']['clean_max_rel_diff']:.2g}.", ""]
    cols = ("| condition | LiDAR pixels | failed | coverage, head | coverage, calibrator | log width, head | "
            "AUROC, head | AUROC, calibrator | AUROC, VGGT confidence |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for group in ("corrupted image", "other images", "other images, moving objects"):
        lines += [f"## Depth on the {group}", "", cols]
        for cond in CONDITIONS:
            m = results["pixels"][cond][group]
            if m["pixels"] == 0:
                continue
            lines.append(f"| {cond} | {m['pixels']:,} | {pct(m['failed'])} | {pct(m['coverage_head'])} | "
                         f"{pct(m['coverage_calibrator'])} | {f3(m['log_width_head'])} | {f3(m['auroc_head'])} | "
                         f"{f3(m['auroc_calibrator'])} | {f3(m['auroc_vggt'])} |")
        lines.append("")
    names = list(results["images"]["noise"]["auroc"])
    lines += ["## Finding the corrupted image", "",
              "Each image is compared with the clip's other images except the first (never corrupted, and ordinary by "
              "construction to RobustVGGT, the rig check and the similarity check). AUROC of each per-image score for "
              "the corrupted image, higher = less trusted: the module's mean 90% bound, minus VGGT's mean confidence, "
              "minus RobustVGGT's min-max feature score, the rotation error against the rig, minus the module's "
              "similarity rank (the image's similarity to the first, ranked against its camera's calibration images).",
              "", "| condition | " + " | ".join(names) + " |", "|---|" + "---:|" * len(names)]
    for cond in CONDITIONS:
        m = results["images"][cond]
        lines.append(f"| {cond} | " + " | ".join(f3(m["auroc"][n]) if not np.isnan(m["auroc"][n]) else "–"
                                                 for n in names) + " |")
    rules = list(results["images"]["noise"]["rates"])
    lines += ["", f"Share of the corrupted images / of the other images that each rule marks: the module's checks "
              f"(less confident than {LOW_CONFIDENCE:.0%} of the calibration images, more than {RIG_FLAG_DEG:g}° off "
              f"the rig, less like the first image than {LOW_SIMILARITY:.0%} of the camera's calibration images), the "
              f"first two together (the flag before the similarity check), the module's flag (any of the three), and "
              f"RobustVGGT's rejection (below its code's threshold, {ROBUST_THRESHOLD:g}, on the min-max score).", "",
              "| condition | " + " | ".join(rules) + " |", "|---|" + "---:|" * len(rules)]
    for cond in CONDITIONS:
        r = results["images"][cond]["rates"]
        cells = [(pct(r[k]["corrupted"]) if not np.isnan(r[k]["corrupted"]) else "–") + " / " + pct(r[k]["other"])
                 for k in rules]
        lines.append(f"| {cond} | " + " | ".join(cells) + " |")
    (out_dir / "report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"Wrote {out_dir / 'report.md'}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, nargs="+", required=True, help="VGGT experiment YAML(s) of one rig")
    p.add_argument("--head-run", type=Path, required=True, help="train_head.py output folder with the halves' heads")
    p.add_argument("--every", type=int, default=5, help="every k-th scene of each benchmark, sorted by night and name")
    p.add_argument("--clips-per-scene", type=int, default=2)
    p.add_argument("--max-clips", type=int, help="stop after this many new clips")
    p.add_argument("--figures", nargs="+", default=[], metavar="CLIP_ID", help="rerun these clips and draw each condition")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="auto")
    args = p.parse_args()

    out_dir = resolve(args.out)
    (out_dir / "clips").mkdir(parents=True, exist_ok=True)
    run = resolve(args.head_run)
    backbone_name = backbone_key(REPO_ROOT, args.config)
    if backbone_name != "vggt":
        sys.exit("only VGGT exposes tokens for the error head")
    bench_dirs, _, data_label = benchmark_runs(REPO_ROOT, args.config)
    jobs = select_jobs(args.config, args.every, args.clips_per_scene)
    todo = [(j, job) for j, job in enumerate(jobs) if not (out_dir / "clips" / job[3].name).exists()]
    if args.max_clips is not None:
        todo = todo[:args.max_clips]
    unknown = set(args.figures) - {job[3].stem for job in jobs}
    if unknown:
        sys.exit(f"--figures: {sorted(unknown)} are not among the selected clips")
    figures = [(j, job) for j, job in enumerate(jobs) if job[3].stem in args.figures]
    print(f"{len(jobs)} clips in {len({j[1] for j in jobs})} scenes, {len(todo)} to run -> {out_dir}", flush=True)
    git = git_state(REPO_ROOT)

    if todo or figures:
        device = pick_device(args.device)
        px = load_benchmark_pixels(bench_dirs, FOCAL_CORRECTED)
        x = Features(px)
        modules, frame_fold = build_modules(px, x, bench_dirs, run, backbone_name, device)
        u = np.concatenate([np.load(Path(d) / "pixels.npz")["u"] for d in bench_dirs]).astype(np.int64)
        v = np.concatenate([np.load(Path(d) / "pixels.npz")["v"] for d in bench_dirs]).astype(np.int64)
        starts = np.searchsorted(px.frame_id, np.arange(len(px.frames) + 1))
        clip_frames = {}
        for i, f in enumerate(px.frames):
            clip_frames.setdefault(f["clip_id"], []).append(i)
        truth = {}
        for j, job in todo + figures:
            g = clip_frames[job[3].stem]
            a, b = starts[g[0]], starts[g[-1] + 1]
            truth[j] = (px.frame_id[a:b] - g[0], u[a:b], v[a:b], px.gt[a:b].astype(np.float64), px.motion[a:b],
                        int(frame_fold[g[0]]))
        del px, x, u, v
        gc.collect()

        exps = [yaml.safe_load(resolve(c).read_text()) for c in args.config]
        dss = [yaml.safe_load(resolve(e["dataset"]).read_text()) for e in exps]
        sources = [open_source(ds, resolve(ds["dataroot"])) for ds in dss]
        backbone = load_backbone(exps[0]["backbone"], args.device)
        print(f"Loaded {backbone.describe()}", flush=True)
        for n, (j, job) in enumerate(todo, 1):
            t = time.time()
            arrays = run_clip(backbone, modules, sources[job[0]], exps[job[0]]["clips"], job, j, truth[j])
            np.savez(out_dir / "clips" / job[3].name, **arrays)
            print(f"[{n}/{len(todo)}] {job[3].stem}: {len(CONDITIONS)} conditions in {time.time() - t:.0f} s", flush=True)
        if figures:
            (out_dir / "figures").mkdir(exist_ok=True)
        for j, job in figures:
            run_clip(backbone, modules, sources[job[0]], exps[job[0]]["clips"], job, j, truth[j], out_dir / "figures")
            print(f"Drew {job[3].stem} -> {out_dir / 'figures'}", flush=True)

    done = [out_dir / "clips" / job[3].name for job in jobs if (out_dir / "clips" / job[3].name).exists()]
    if done:
        report(done, out_dir, {"title": f"VGGT on {data_label}", "data": data_label, "head_run": str(args.head_run),
                               "every": args.every, "clips_per_scene": args.clips_per_scene,
                               "noise_sigma": NOISE_SIGMA, "blur_sigma_at_224": BLUR_SIGMA_AT_224, "git": git})


if __name__ == "__main__":
    main()
