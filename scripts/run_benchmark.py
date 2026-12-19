"""Score cached backbone depth against LiDAR, under each alignment, and save per-pixel results.

    python scripts/run_benchmark.py --config configs/experiments/vggt_nuscenes_mini.yaml

Reads every clip in the experiment's cache and writes, under outputs/benchmark/<experiment>/:
  frames.csv   one row per image: clip, camera, night/rain, alignment fits and metrics
  pixels.npz   every evaluated LiDAR pixel: raw prediction, LiDAR depth, native confidence,
               motion label (background / static object / moving object), pixel position and
               frame index (the input for confidence-vs-error analysis); with
               ground_truth.extra_sweeps in the config, also whether each depth comes from an
               added neighbouring sweep (drivetrust3d/gt/accumulate.py)
  summary.md   mean metrics overall, per camera and day vs night, with the git commit
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from drivetrust3d.cache.clip_cache import git_state, load_clip  # noqa: E402
from drivetrust3d.data.sources import open_source  # noqa: E402
from drivetrust3d.eval.depth import ALIGNMENTS, evaluate_clip, valid_mask  # noqa: E402

METRICS = ("abs_rel", "delta1", "rmse")


def resolve(path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else REPO_ROOT / path


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, required=True, help="experiment YAML")
    p.add_argument("--dataroot", type=Path, help="overrides the dataset config's dataroot")
    p.add_argument("--cache-root", type=Path, help="overrides the experiment's cache_root")
    p.add_argument("--out", type=Path, help="output folder (default outputs/benchmark/<experiment>)")
    args = p.parse_args()

    exp_path = resolve(args.config)
    exp = yaml.safe_load(exp_path.read_text())
    ds = yaml.safe_load(resolve(exp["dataset"]).read_text())
    dataroot = args.dataroot.resolve() if args.dataroot else resolve(ds["dataroot"])
    cache_root = args.cache_root.resolve() if args.cache_root else resolve(exp["cache_root"])
    out_dir = args.out.resolve() if args.out else REPO_ROOT / "outputs/benchmark" / exp_path.stem
    min_depth, max_depth = exp["eval"]["min_depth"], exp["eval"]["max_depth"]
    extra_sweeps = exp.get("ground_truth", {}).get("extra_sweeps", [])

    clip_files = sorted((cache_root / exp["backbone"]["name"] / ds["name"]).glob("*/*.npz"))
    if not clip_files:
        sys.exit(f"No cached clips under {cache_root}; run scripts/extract_features.py first")
    source = open_source(ds, dataroot)

    frames, pixels = [], defaultdict(list)
    commits = set()
    for k, path in enumerate(clip_files, 1):
        output, meta = load_clip(path)
        commits.add((meta["git"]["commit"], meta["git"]["dirty"]))
        cond = source.conditions(meta["scene"])
        truth = source.ground_truth(meta, output.image_size, output.content_boxes(), min_depth,
                                    **({"extra_sweeps": extra_sweeps} if extra_sweeps else {}))
        gt = np.stack([t.depth for t in truth])
        rows = evaluate_clip(output.depth, gt, min_depth, max_depth)

        for i, row in enumerate(rows):
            frame_id = len(frames)
            frames.append({
                "frame_id": frame_id, "clip_id": meta["clip_id"], "scene": meta["scene"],
                "step": meta["steps"][i], "channel": meta["channels"][i],
                "night": cond["night"], "rain": cond["rain"],
                "focal_true": truth[i].focal, "focal_pred": float(output.intrinsics[i][0, 0]), **row,
            })
            m = valid_mask(gt[i], min_depth, max_depth)
            v, u = np.nonzero(m)
            pixels["frame_id"].append(np.full(len(u), frame_id, dtype=np.int32))
            pixels["u"].append(u.astype(np.int16))
            pixels["v"].append(v.astype(np.int16))
            pixels["pred"].append(output.depth[i][m])
            pixels["gt"].append(gt[i][m])
            pixels["conf"].append(output.depth_conf[i][m])
            pixels["motion"].append(truth[i].motion[m])
            if extra_sweeps:
                pixels["accumulated"].append(truth[i].accumulated[m])
        print(f"[{k}/{len(clip_files)}] {meta['clip_id']}: clip_scale AbsRel "
              f"{np.nanmean([r['clip_scale/abs_rel'] for r in rows]):.3f}")

    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "frames.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(frames[0]))
        writer.writeheader()
        writer.writerows(frames)
    np.savez_compressed(out_dir / "pixels.npz", **{k: np.concatenate(v) for k, v in pixels.items()})

    summary = render_summary(frames, exp, ds, commits, git_state(REPO_ROOT), exp_path, source.camera_order)
    (out_dir / "summary.md").write_text(summary)
    print("\n" + summary)
    print(f"Wrote {out_dir}")


def group_means(frames, key) -> dict:
    groups = defaultdict(list)
    for fr in frames:
        if fr["n_pixels"] > 0:
            groups[key(fr)].append(fr)
    return {g: (len(rs), {f"{a}/{m}": float(np.mean([r[f"{a}/{m}"] for r in rs]))
                          for a in ALIGNMENTS for m in METRICS})
            for g, rs in groups.items()}


def render_summary(frames, exp, ds, commits, git_now, exp_path, camera_order) -> str:
    header = "| | frames | " + " | ".join(f"{a} AbsRel | {a} δ<1.25" for a in ALIGNMENTS) + " |"
    sep = "|---|---:|" + "---:|---:|" * len(ALIGNMENTS)

    def table(groups, order=None):
        lines = [header, sep]
        for g in order or sorted(groups):
            if g not in groups:
                continue
            n, m = groups[g]
            cells = " | ".join(f"{m[f'{a}/abs_rel']:.3f} | {m[f'{a}/delta1']:.3f}" for a in ALIGNMENTS)
            lines.append(f"| {g} | {n} | {cells} |")
        return "\n".join(lines)

    n_clips = len({f["clip_id"] for f in frames})
    commit_note = ", ".join(f"{c[:7] if c else 'none'}{' (dirty)' if d else ''}" for c, d in sorted(commits, key=str))
    return "\n".join([
        f"# Depth benchmark: {exp_path.stem}",
        "",
        f"{exp['backbone']['name']} ({exp['backbone'].get('checkpoint', '')}) on {ds['name']} {ds['version']}: "
        f"{n_clips} clips, {len(frames)} images. LiDAR depth in ({exp['eval']['min_depth']}, "
        f"{exp['eval']['max_depth']}] m; mean of per-image metrics. Ground truth: "
        + (f"current sweep plus static points from sweeps at offsets {exp['ground_truth']['extra_sweeps']}."
           if exp.get("ground_truth", {}).get("extra_sweeps") else "the current LiDAR sweep only."),
        "",
        f"Features from commit {commit_note}; scored at commit {(git_now['commit'] or 'none')[:7]}"
        f"{' (dirty)' if git_now['dirty'] else ''}.",
        "",
        "Alignments, most to least lenient: frame_scale_shift fits scale and shift per image; "
        "frame_scale fits one scale per image; clip_scale fits one scale for all cameras of a clip.",
        "",
        "## Overall",
        "",
        table(group_means(frames, lambda f: "all")),
        "",
        "## By lighting",
        "",
        table(group_means(frames, lambda f: "night" if f["night"] else "day"), ["day", "night"]),
        "",
        "## By camera",
        "",
        table(group_means(frames, lambda f: f["channel"]), list(camera_order)),
        "",
        "## Camera geometry",
        "",
        "Medians per camera. Focal: predicted horizontal focal length over the true one at the "
        "same input size (1 = right; above 1 = the model thinks the lens is narrower than it is). "
        "Own scale: the camera's own best depth scale (frame_scale) over its clip's shared scale "
        "(clip_scale); below 1 = depth predicted too far relative to the rig's other cameras.",
        "",
        camera_geometry(frames, camera_order),
        "",
    ])


def camera_geometry(frames, camera_order) -> str:
    lines = ["| camera | frames | focal, predicted / true | own scale / clip scale |", "|---|---:|---:|---:|"]
    for ch in camera_order:
        rs = [f for f in frames if f["channel"] == ch and f["n_pixels"] > 0]
        if not rs:
            continue
        focal = np.median([f["focal_pred"] / f["focal_true"] for f in rs])
        scale = np.median([f["frame_scale/scale"] / f["clip_scale/scale"] for f in rs])
        lines.append(f"| {ch} | {len(rs)} | {focal:.2f} | {scale:.2f} |")
    return "\n".join(lines)


if __name__ == "__main__":
    main()
