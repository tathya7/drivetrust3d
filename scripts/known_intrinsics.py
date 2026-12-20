"""Known intrinsics: does knowing each camera's true lens fix the per-camera depth scale errors?

A driving stack always knows its cameras' intrinsics; the benchmark gives the backbones images
only. Both backbones misread nuScenes' wide CAM_BACK lens and put its depth too far relative to
the rig's other cameras. Two ways to use the true intrinsics, scored on the same clips with one
depth scale shared by the cameras of a clip (the benchmark's clip_scale):

  images only        the benchmark
  focal-corrected    the same predictions, each image's depth multiplied by its true over
                     predicted focal length before the shared scale is fitted. No new run and no
                     LiDAR: every backbone here reports its own focal length (VGGT directly, Pi3X
                     through a pinhole fitted to its rays). If a model sizes what it sees by what
                     it has learned, it puts an object at depth f * size / pixels, so a focal
                     length read as f_pred instead of f puts every pixel f_pred / f too far.
  known intrinsics   Pi3X given each camera's true intrinsics as input (the *_known_k configs)
  known intrinsics, focal-corrected
                     the same correction applied to that run's remaining focal error

    python scripts/known_intrinsics.py --config configs/experiments/vggt_nuscenes_trainval01.yaml configs/experiments/vggt_nuscenes_trainval10.yaml
    python scripts/known_intrinsics.py --config configs/experiments/pi3x_nuscenes_trainval01.yaml configs/experiments/pi3x_nuscenes_trainval10.yaml --known-k configs/experiments/pi3x_nuscenes_trainval01_known_k.yaml configs/experiments/pi3x_nuscenes_trainval10_known_k.yaml

Run run_benchmark.py for every config first. With --known-k, every setting is scored on the
clips of the known-intrinsics run only. Writes outputs/known_intrinsics/<experiments>/summary.md
and frames.csv (one row per image and setting).
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from drivetrust3d.eval.benchmark_pixels import backbone_label  # noqa: E402
from drivetrust3d.eval.uncertainty import DELTA_THRESHOLD, auroc  # noqa: E402

TARGET = "CAM_BACK"
NUMERIC = ("focal_true", "focal_pred", "frame_scale/scale", "clip_scale/scale")


def resolve(path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else REPO_ROOT / path


def load_runs(configs, clip_ids=None):
    """Frames and pixels of one or more benchmark runs pooled, optionally only some clips."""
    frames, parts = [], []
    for c in configs:
        bench = REPO_ROOT / "outputs/benchmark" / resolve(c).stem
        with open(bench / "frames.csv") as f:
            rows = list(csv.DictReader(f))
        for r in rows:
            r["n_pixels"] = int(r["n_pixels"])
            for k in NUMERIC:
                r[k] = float(r[k]) if r[k] not in ("", "None", "nan") else np.nan
        z = np.load(bench / "pixels.npz")
        px = {k: z[k] for k in ("frame_id", "pred", "gt", "conf")}
        if clip_ids is not None:
            keep = np.array([r["clip_id"] in clip_ids for r in rows])
            m = keep[px["frame_id"]]
            px = {k: v[m] for k, v in px.items()}
            px["frame_id"] = (np.cumsum(keep) - 1)[px["frame_id"]]
            rows = [r for r, k in zip(rows, keep) if k]
        px["frame_id"] = px["frame_id"].astype(np.int64) + len(frames)
        frames += rows
        parts.append(px)
    return frames, {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def clip_scales(frames, px, factor: np.ndarray) -> np.ndarray:
    """Per frame: median gt / (factor * pred) over the pixels of its clip (the benchmark's clip_scale)."""
    clip_of = {}
    clip_idx = np.array([clip_of.setdefault(r["clip_id"], len(clip_of)) for r in frames])
    c = clip_idx[px["frame_id"]]
    ratio = px["gt"].astype(np.float64) / (factor[px["frame_id"]] * px["pred"])
    order = np.argsort(c, kind="stable")
    bounds = np.searchsorted(c[order], np.arange(len(clip_of) + 1))
    ratio = ratio[order]
    per_clip = np.array([np.median(ratio[a:b]) if b > a else np.nan for a, b in zip(bounds[:-1], bounds[1:])])
    return per_clip[clip_idx]


def score(frames, px, setting: str, correct_focal: bool):
    """Per-frame rows and per-pixel failure under one depth scale per clip."""
    n = len(frames)
    f_true = np.array([r["focal_true"] for r in frames])
    f_pred = np.array([r["focal_pred"] for r in frames])
    factor = f_true / f_pred if correct_focal else np.ones(n)
    shared = clip_scales(frames, px, factor)
    own = np.array([r["frame_scale/scale"] for r in frames]) / factor  # median gt / (factor * pred)
    fid = px["frame_id"]
    aligned = (shared * factor)[fid] * px["pred"]
    gt = px["gt"].astype(np.float64)
    rel = np.abs(aligned - gt) / gt
    count = np.bincount(fid, minlength=n)
    abs_rel = np.bincount(fid, weights=rel, minlength=n) / np.maximum(count, 1)
    failed = np.maximum(aligned / gt, gt / aligned) >= DELTA_THRESHOLD
    rows = [{
        "setting": setting, "clip_id": r["clip_id"], "scene": r["scene"], "channel": r["channel"],
        "night": r["night"], "n_pixels": r["n_pixels"], "focal_ratio": r["focal_pred"] / r["focal_true"],
        "focal_factor": factor[i], "shared_scale": shared[i], "own_over_shared": own[i] / shared[i],
        "abs_rel_shared": abs_rel[i],
    } for i, r in enumerate(frames) if r["n_pixels"] >= 2]
    return rows, failed, shared


def summarise(results, frames_by_setting, px_by_setting, model, n_clips, scenes, cameras) -> str:
    lines = [
        f"# Known intrinsics: {model}",
        "",
        f"{n_clips} clips from {len(scenes)} scenes. Depth scale: one per clip, shared by its cameras. "
        "Focal: predicted over true focal length (median). Own / shared: the image's own best scale over "
        "the shared one (median; below 1 = depth too far relative to the rig). Failed: pixels off by "
        "1.25x or more. AUROC: how well the backbone's confidence ranks failed pixels (0.5 = chance).",
        "",
    ]
    others = [c for c in cameras if c != TARGET]
    groups = [(f"all {len(cameras)}", cameras)]
    if TARGET in cameras:  # nuScenes' wide rear camera; Waymo has none
        groups = [(TARGET, [TARGET]), (f"other {len(others)}", others)] + groups
    for light, night in (("All scenes", None), ("Day", "False"), ("Night", "True")):
        block = []
        for setting, (rows, failed, _) in results.items():
            frames, px = frames_by_setting[setting], px_by_setting[setting]
            ch = np.array([r["channel"] for r in frames])[px["frame_id"]]
            nt = np.array([r["night"] for r in frames])[px["frame_id"]]
            for label, cams in groups:
                rs = [r for r in rows if r["channel"] in cams and (night is None or r["night"] == night)]
                if not rs:
                    continue
                m = np.isin(ch, cams) & ((nt == night) if night is not None else True)
                block.append(
                    f"| {setting} | {label} | {len(rs)} | {np.median([r['focal_ratio'] for r in rs]):.2f} | "
                    f"{np.median([r['own_over_shared'] for r in rs]):.2f} | "
                    f"{np.mean([r['abs_rel_shared'] for r in rs]):.3f} | {failed[m].mean():.1%} | "
                    f"{auroc(-px['conf'][m], failed[m]):.2f} |")
        if block:
            lines += [f"## {light}", "",
                      "| setting | cameras | images | focal, pred / true | own / shared scale | AbsRel | failed | AUROC |",
                      "|---|---|---:|---:|---:|---:|---:|---:|", *block, ""]
    lines += ["## Per camera, all scenes", "", "Focal, pred / true, and own / shared scale (medians).", "",
              "| camera | " + " | ".join(results) + " |", "|---|" + "---:|" * len(results)]
    for cam in cameras:
        cells = []
        for rows, _, _ in results.values():
            rs = [r for r in rows if r["channel"] == cam]
            cells.append(f"{np.median([r['focal_ratio'] for r in rs]):.2f} / "
                         f"{np.median([r['own_over_shared'] for r in rs]):.2f}" if rs else "–")
        lines.append(f"| {cam} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, nargs="+", required=True,
                   help="images-only experiment YAML(s), pooled (e.g. a day and a night blob)")
    p.add_argument("--known-k", type=Path, nargs="+", default=[],
                   help="the matching known-intrinsics experiment YAML(s) (Pi3X only)")
    args = p.parse_args()

    model = backbone_label(REPO_ROOT, [*args.config, *args.known_k])
    k_frames = k_px = None
    clip_ids = None
    if args.known_k:
        k_frames, k_px = load_runs(args.known_k)
        clip_ids = {r["clip_id"] for r in k_frames}
    frames, px = load_runs(args.config, clip_ids)
    if clip_ids is not None and {r["clip_id"] for r in frames} != clip_ids:
        sys.exit("some known-intrinsics clips are missing from the images-only benchmark")

    # The benchmark's shared scale, recomputed from pixels: checks that the pixels are read right.
    base_shared = score(frames, px, "images only", False)[2]
    np.testing.assert_allclose(base_shared, [r["clip_scale/scale"] for r in frames], rtol=1e-4)

    settings = [("images only", frames, px, False), ("focal-corrected", frames, px, True)]
    if k_frames is not None:
        settings += [("known intrinsics", k_frames, k_px, False),
                     ("known intrinsics, focal-corrected", k_frames, k_px, True)]
    results, frames_by, px_by = {}, {}, {}
    for name, fr, p_, correct in settings:
        results[name] = score(fr, p_, name, correct)
        frames_by[name], px_by[name] = fr, p_

    cameras = list(dict.fromkeys(r["channel"] for r in frames))
    scenes = {r["scene"] for r in frames}
    summary = summarise(results, frames_by, px_by, model, len({r["clip_id"] for r in frames}), scenes, cameras)
    stems = [resolve(c).stem for c in args.config]
    out_dir = REPO_ROOT / "outputs/known_intrinsics" / "+".join(stems)
    out_dir.mkdir(parents=True, exist_ok=True)
    all_rows = [r for rows, _, _ in results.values() for r in rows]
    with open(out_dir / "frames.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0]))
        writer.writeheader()
        writer.writerows(all_rows)
    (out_dir / "summary.md").write_text(summary)
    print(summary)
    print(f"Wrote {out_dir}")


if __name__ == "__main__":
    main()
