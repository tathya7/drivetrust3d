"""Temporal check: does seeing each camera at several moments fix the per-camera scale errors?

The benchmark gives the backbone one moment: the six nuScenes cameras captured together. Here
each clip holds four consecutive keyframes (0.5 s apart, 1.5 s in all), so the backbone sees every
camera from four positions along the drive, with the parallax a single moment lacks. The clips
start where the one-moment benchmark's clips of the same id start, so step 0 is the same six
images the benchmark scored.

Extract and benchmark the *_t4 config first (its cache is kept apart), then:

    python scripts/temporal_check.py --config configs/experiments/pi3x_nuscenes_trainval01_t4.yaml

It compares, per camera, with outputs/benchmark/<config name without _t4>/ on the same clips.
Settings:
  one moment               the benchmark: 6 images; depth scale shared by the 6
  four moments, step 0     the same 6 images, predicted together with 18 more; scale shared by the 6
  four moments, all steps  all 24 images; scale shared by the 6 images of each moment
  four moments, one scale  all 24 images; one scale for the whole 1.5 s clip

Writes outputs/temporal_check/<experiment>/: summary.md and frames.csv.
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

SETTINGS = ("one moment", "four moments, step 0", "four moments, all steps", "four moments, one scale")
TARGET = "CAM_BACK"


def resolve(path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else REPO_ROOT / path


def load_run(bench_dir: Path, clip_ids=None):
    """frames (list of dicts, numeric fields as floats) and pixels, optionally only some clips."""
    with open(bench_dir / "frames.csv") as f:
        frames = list(csv.DictReader(f))
    for r in frames:
        for k in ("frame_id", "step", "n_pixels"):
            r[k] = int(r[k])
        for k in ("focal_true", "focal_pred", "frame_scale/scale", "frame_scale/abs_rel", "clip_scale/scale"):
            r[k] = float(r[k]) if r[k] not in ("", "None") else np.nan
    z = np.load(bench_dir / "pixels.npz")
    px = {k: z[k] for k in ("frame_id", "pred", "gt", "conf")}
    if clip_ids is not None:
        keep = np.array([r["clip_id"] in clip_ids for r in frames])
        m = keep[px["frame_id"]]
        px = {k: v[m] for k, v in px.items()}
        px["frame_id"] = (np.cumsum(keep) - 1)[px["frame_id"]]  # index into the kept frames
        frames = [r for r in frames if r["clip_id"] in clip_ids]
    return frames, px


def group_scales(frame_ids: np.ndarray, pred: np.ndarray, gt: np.ndarray, frame_group: np.ndarray) -> np.ndarray:
    """Median gt / pred (fit_scale) over the pixels of each group of frames; NaN for empty groups."""
    g = frame_group[frame_ids]
    order = np.argsort(g, kind="stable")
    ratio = (gt / pred)[order]
    bounds = np.searchsorted(g[order], np.arange(frame_group.max() + 2))
    return np.array([np.median(ratio[a:b]) if b > a else np.nan for a, b in zip(bounds[:-1], bounds[1:])])


def per_frame_abs_rel(frame_ids, pred, gt, scale_of_frame, n_frames) -> np.ndarray:
    err = np.abs(scale_of_frame[frame_ids] * pred - gt) / gt
    n = np.bincount(frame_ids, minlength=n_frames)
    return np.bincount(frame_ids, weights=err, minlength=n_frames) / np.maximum(n, 1)


def score(frames, px, shared_scale: np.ndarray, setting: str, keep=None):
    """Rows for frames.csv and the pooled pixels needed for AUROC, under one shared scale per frame."""
    n = len(frames)
    fid = px["frame_id"]
    own = np.array([r["frame_scale/scale"] for r in frames])
    abs_rel_shared = per_frame_abs_rel(fid, px["pred"], px["gt"], shared_scale, n)
    abs_rel_own = per_frame_abs_rel(fid, px["pred"], px["gt"], own, n)
    keep = np.ones(n, dtype=bool) if keep is None else keep
    rows = []
    for i, r in enumerate(frames):
        if not keep[i] or r["n_pixels"] < 2:
            continue
        rows.append({
            "setting": setting, "clip_id": r["clip_id"], "scene": r["scene"], "step": r["step"],
            "channel": r["channel"], "n_pixels": r["n_pixels"],
            "focal_ratio": r["focal_pred"] / r["focal_true"],
            "shared_scale": shared_scale[i], "own_over_shared_scale": own[i] / shared_scale[i],
            "abs_rel_shared": abs_rel_shared[i], "abs_rel_own": abs_rel_own[i],
        })
    pm = keep[fid]
    s_sh, s_own = shared_scale[fid[pm]], own[fid[pm]]
    pixels = {"channel": np.array([r["channel"] for r in frames])[fid[pm]], "conf": px["conf"][pm],
              "fail_shared": fails(s_sh * px["pred"][pm], px["gt"][pm]),
              "fail_own": fails(s_own * px["pred"][pm], px["gt"][pm])}
    return rows, pixels


def fails(pred, gt):
    return np.maximum(pred / gt, gt / pred) >= DELTA_THRESHOLD


def moment_scales(frames, px):
    """Scale shared by the images of each (clip, step): the four-moment analogue of the benchmark's."""
    keys = {}
    group = np.array([keys.setdefault((r["clip_id"], r["step"]), len(keys)) for r in frames])
    per_group = group_scales(px["frame_id"], px["pred"], px["gt"], group)
    return per_group[group], group, keys


def drift(frames, scale_of_frame) -> float:
    """Median |log(moment scale at step k / at step 0)| over clips and k = 1..3."""
    by_clip = {}
    for r, s in zip(frames, scale_of_frame):
        by_clip.setdefault(r["clip_id"], {})[r["step"]] = s
    d = [abs(np.log(steps[k] / steps[0])) for steps in by_clip.values() for k in steps if k > 0 and 0 in steps]
    return float(np.median(d)) if d else np.nan


def summarise(rows, pixels, model: str, n_clips: int, n_scenes: int, cameras, drift_value: float) -> str:
    def block(cams):
        out = []
        for setting in SETTINGS:
            rs = [r for r in rows if r["setting"] == setting and r["channel"] in cams]
            p = pixels[setting]
            m = np.isin(p["channel"], cams)
            out.append((setting, rs, p, m))
        return out

    lines = [
        f"# Temporal check: {model}",
        "",
        f"{n_clips} clips from {n_scenes} scenes. \"One moment\" is the benchmark (6 images); the "
        "four-moment runs give the backbone the same clip's next three keyframes as well (24 images, 1.5 s). "
        "Shared scale: one depth scale for the 6 images of a moment (as in the benchmark), or for the whole "
        "clip in the last setting. Focal: predicted over true focal length. Own scale / shared: the image's "
        "own best scale over the shared one (below 1 = depth too far relative to the rig). AUROC: how well "
        "confidence ranks failed pixels (off by 1.25x or more; 0.5 = chance).",
        "",
        f"Moment-to-moment drift of the shared scale within a clip (median |log ratio| to step 0): "
        f"{drift_value:.3f}.",
        "",
        "| setting | cameras | images | focal, pred / true | own scale / shared | AbsRel, shared scale | "
        "AbsRel, own scale | AUROC, shared scale | AUROC, own scale |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    others = [c for c in cameras if c != TARGET]
    for label, cams in ((TARGET, [TARGET]), ("other five", others)):
        for setting, rs, p, m in block(cams):
            if not rs:
                continue
            lines.append(
                f"| {setting} | {label} | {len(rs)} | {np.median([r['focal_ratio'] for r in rs]):.2f} | "
                f"{np.median([r['own_over_shared_scale'] for r in rs]):.2f} | "
                f"{np.mean([r['abs_rel_shared'] for r in rs]):.3f} | {np.mean([r['abs_rel_own'] for r in rs]):.3f} | "
                f"{auroc(-p['conf'][m], p['fail_shared'][m]):.2f} | {auroc(-p['conf'][m], p['fail_own'][m]):.2f} |"
            )
    lines += ["", "Per camera: focal, pred / true, and own scale / shared scale.", "",
              "| camera | " + " | ".join(SETTINGS) + " |", "|---|" + "---:|" * len(SETTINGS)]
    for cam in cameras:
        cells = []
        for setting in SETTINGS:
            rs = [r for r in rows if r["setting"] == setting and r["channel"] == cam]
            cells.append(f"{np.median([r['focal_ratio'] for r in rs]):.2f} / "
                         f"{np.median([r['own_over_shared_scale'] for r in rs]):.2f}" if rs else "–")
        lines.append(f"| {cam} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, required=True, help="the four-moment (*_t4) experiment YAML")
    p.add_argument("--baseline", type=Path, help="one-moment experiment YAML (default: --config without _t4)")
    args = p.parse_args()

    config = resolve(args.config)
    baseline = resolve(args.baseline) if args.baseline else config.with_name(config.name.replace("_t4", ""))
    if baseline == config or not baseline.exists():
        sys.exit(f"No one-moment config at {baseline}; pass --baseline")
    model = backbone_label(REPO_ROOT, [config, baseline])
    t4_dir = REPO_ROOT / "outputs/benchmark" / config.stem
    base_dir = REPO_ROOT / "outputs/benchmark" / baseline.stem

    t4_frames, t4_px = load_run(t4_dir)
    clip_ids = {r["clip_id"] for r in t4_frames}
    base_frames, base_px = load_run(base_dir, clip_ids)
    base_ids = {r["clip_id"] for r in base_frames}
    if base_ids != clip_ids:
        sys.exit(f"{len(clip_ids - base_ids)} four-moment clips are missing from {base_dir}")

    # The benchmark's shared scale, recomputed from pixels to check that the pixels are read right.
    base_scale = np.array([r["clip_scale/scale"] for r in base_frames])
    t4_clip_scale = np.array([r["clip_scale/scale"] for r in t4_frames])
    moment, _, _ = moment_scales(t4_frames, t4_px)
    base_moment, _, _ = moment_scales(base_frames, base_px)
    np.testing.assert_allclose(base_moment, base_scale, rtol=1e-4)

    step0 = np.array([r["step"] == 0 for r in t4_frames])
    rows, pixels = [], {}
    for setting, frames, px, scale, keep in (
        ("one moment", base_frames, base_px, base_scale, None),
        ("four moments, step 0", t4_frames, t4_px, moment, step0),
        ("four moments, all steps", t4_frames, t4_px, moment, None),
        ("four moments, one scale", t4_frames, t4_px, t4_clip_scale, None),
    ):
        r, pixels[setting] = score(frames, px, scale, setting, keep)
        rows += r

    cameras = list(dict.fromkeys(r["channel"] for r in base_frames))
    summary = summarise(rows, pixels, model, len(clip_ids), len({r["scene"] for r in t4_frames}), cameras,
                        drift(t4_frames, moment))
    out_dir = REPO_ROOT / "outputs/temporal_check" / config.stem
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "frames.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (out_dir / "summary.md").write_text(summary)
    print(summary)
    print(f"Wrote {out_dir}")


if __name__ == "__main__":
    main()
