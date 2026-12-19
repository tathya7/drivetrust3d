"""Lens test: does a camera's field of view drive the focal and depth-scale errors, and does the
backbone's confidence notice?

On nuScenes, the backbones misjudge the wide-angle CAM_BACK's focal length and so put its depth at
the wrong scale relative to the other cameras. CAM_BACK differs from the other five in more than
its lens (it looks backwards, often at the ego car's boot), so this test changes the lens alone.
Each clip is run several times, each time with one camera centre-cropped, which narrows its field
of view by the zoom factor while keeping its aspect ratio, so the backbone input size does not
change:

  none              all cameras as recorded (the benchmark's setting)
  CAM_BACK x1.25    CAM_BACK narrowed part of the way to the other cameras' field of view
  CAM_BACK match    CAM_BACK cropped to the front camera's field of view (zoom = f_front / f_back)
  CAM_BACK x2.0     CAM_BACK narrower than the other cameras
  CAM_FRONT x1.25, x1.5, x2.0   a normal camera narrowed into a telephoto lens

If the lens is the cause, CAM_BACK's errors should vanish at "match", and narrowing CAM_FRONT
should produce the mirror error (focal predicted too short, depth too near). Ground truth is
LiDAR projected with the cropped camera's intrinsics. Per setting, for the cropped camera:
predicted over true focal length, its own best depth scale over the clip's shared one, AbsRel
with each, how well confidence ranks its failures (AUROC), and how much of it sits in the clip's
most confident 20%.

    python scripts/lens_test.py --config configs/experiments/vggt_nuscenes_trainval01.yaml
    python scripts/lens_test.py --config configs/experiments/pi3x_nuscenes_trainval01.yaml --scenes 40

Writes outputs/lens_test/<experiment>/: frames.csv, summary.md, target_pixels.npz.
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from drivetrust3d.backbones import load_backbone  # noqa: E402
from drivetrust3d.data.sources import NuScenesSource, open_source  # noqa: E402
from drivetrust3d.eval.depth import evaluate_clip, valid_mask  # noqa: E402
from drivetrust3d.eval.uncertainty import DELTA_THRESHOLD, auroc  # noqa: E402
from drivetrust3d.geometry import centre_crop_box, crop_intrinsics  # noqa: E402
from drivetrust3d.gt.lidar_projection import project_lidar  # noqa: E402

SETTINGS = [
    ("none", None, 1.0),
    ("CAM_BACK x1.25", "CAM_BACK", 1.25),
    ("CAM_BACK match", "CAM_BACK", "match"),
    ("CAM_BACK x2.0", "CAM_BACK", 2.0),
    ("CAM_FRONT x1.25", "CAM_FRONT", 1.25),
    ("CAM_FRONT x1.5", "CAM_FRONT", 1.5),
    ("CAM_FRONT x2.0", "CAM_FRONT", 2.0),
]
TOP_SHARE = 0.2


def resolve(path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else REPO_ROOT / path


def pick_clips(source, clips_cfg: dict, n_scenes: int):
    """One clip from the middle of each of n_scenes scenes spread evenly over the dataset."""
    scenes = source.scenes()
    idx = np.unique(np.linspace(0, len(scenes) - 1, min(n_scenes, len(scenes))).round().astype(int))
    out = []
    for i in idx:
        starts = source.clip_starts(scenes[i], clips_cfg)
        if starts:
            out.append((scenes[i], starts[len(starts) // 2]))
    return out


def run_setting(backbone, source: NuScenesSource, clip, meta, target, zoom, min_depth, max_depth):
    """Predict with one camera cropped; return per-frame rows and the target camera's pixels."""
    from PIL import Image

    samples = {t: source.nusc.get_sample(t) for t in meta["sample_tokens"]}
    step_tokens = meta["sample_tokens"]
    images, cams = [], []
    for path, ch, step in zip(clip.images, clip.channels, clip.steps):
        cam = samples[step_tokens[step]].cameras[ch]
        img = Image.open(path).convert("RGB")
        if ch == target:
            z = zoom
            if zoom == "match":
                front = samples[step_tokens[step]].cameras["CAM_FRONT"]
                z = front.intrinsics[0, 0] / cam.intrinsics[0, 0]
            box = centre_crop_box((cam.width, cam.height), z)
            img = img.crop((box[0], box[1], box[0] + box[2], box[1] + box[3]))
            cam = replace(cam, intrinsics=crop_intrinsics(cam.intrinsics, box), width=box[2], height=box[3])
        images.append(np.asarray(img))
        cams.append(cam)

    out = backbone.predict(images)
    if out.content_box is not None:
        raise RuntimeError("a crop changed the input size; crops must keep the aspect ratio")
    size = out.image_size
    gt = []
    for cam, step in zip(cams, clip.steps):
        s = samples[step_tokens[step]]
        pts = s.lidar.load_raw()[:, :3].astype(np.float64)
        gt.append(project_lidar(s.lidar, cam, pts, min_depth=min_depth, image_size=size).depth_map)
    gt = np.stack(gt)
    rows = evaluate_clip(out.depth, gt, min_depth, max_depth)

    # Confidence as a percentile within the clip, so backbones with different scales compare.
    masks = [valid_mask(g, min_depth, max_depth) for g in gt]
    conf_all = np.concatenate([c[m] for c, m in zip(out.depth_conf, masks)])
    order = np.sort(conf_all)
    top_cut = np.quantile(conf_all, 1 - TOP_SHARE)

    frames, target_px = [], None
    for i, (row, cam, ch) in enumerate(zip(rows, cams, clip.channels)):
        m = masks[i]
        conf = out.depth_conf[i][m]
        pct = np.searchsorted(order, conf, side="right") / len(order)
        true_f = cam.intrinsics[0, 0] * size[0] / cam.width
        frames.append({
            "channel": ch, "cropped": ch == target, "true_focal": true_f,
            "fov_deg": float(np.degrees(2 * np.arctan(cam.width / (2 * cam.intrinsics[0, 0])))),
            "focal_ratio": float(out.intrinsics[i][0, 0] / true_f),
            "own_over_clip_scale": row["frame_scale/scale"] / row["clip_scale/scale"],
            "abs_rel_frame": row["frame_scale/abs_rel"], "abs_rel_clip": row["clip_scale/abs_rel"],
            "n_pixels": row["n_pixels"], "conf_pct_mean": float(pct.mean()) if len(pct) else np.nan,
            "top20_share": float((conf >= top_cut).mean()) if len(conf) else np.nan,
        })
        if ch == (target or "CAM_BACK") or (target is None and ch == "CAM_FRONT"):
            px = {
                "conf": conf, "gt": gt[i][m],
                "pred_clip": out.depth[i][m] * row["clip_scale/scale"],
                "pred_frame": out.depth[i][m] * row["frame_scale/scale"],
            }
            target_px = (target_px or {}) | {ch: px}
    return frames, target_px


def fails(pred, gt):
    return np.maximum(pred / gt, gt / pred) >= DELTA_THRESHOLD


def summarise(frames, pixels, model: str, n_clips: int) -> str:
    lines = [
        f"# Lens test: {model}",
        "",
        f"{n_clips} clips, one per scene. Each row crops one camera (zoom = how much narrower its "
        "field of view becomes); \"none\" is the benchmark setting. Values are for that camera. "
        "Focal: predicted over true horizontal focal length (above 1 = the model thinks the lens is "
        "narrower than it is). Own scale: the camera's own best depth scale over the clip's shared "
        "scale (below 1 = depth too far relative to the rig). AUROC: how well confidence ranks "
        "the camera's failed pixels (off by 1.25x or more; 0.5 = chance), with the clip's shared "
        f"scale and with the camera's own. Top {TOP_SHARE:.0%}: share of the camera's LiDAR pixels "
        f"in the clip's most confident {TOP_SHARE:.0%} ({TOP_SHARE:.0%} = average).",
        "",
        "| setting | camera | field of view | focal, pred / true | own scale / clip scale | AbsRel, own scale | "
        "AbsRel, clip scale | AUROC, clip scale | AUROC, own scale | top 20% |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, target, _ in SETTINGS:
        cams = [target] if target else ["CAM_BACK", "CAM_FRONT"]
        for cam in cams:
            rs = [f for f in frames if f["setting"] == name and f["channel"] == cam and f["n_pixels"] > 1]
            if not rs:
                continue
            px = pixels.get((name, cam))
            au_c = au_f = np.nan
            if px is not None:
                au_c = auroc(-px["conf"], fails(px["pred_clip"], px["gt"]))
                au_f = auroc(-px["conf"], fails(px["pred_frame"], px["gt"]))

            def med(k):
                return float(np.nanmedian([r[k] for r in rs]))

            def mean(k):
                return float(np.nanmean([r[k] for r in rs]))

            lines.append(
                f"| {name} | {cam} | {med('fov_deg'):.0f}° | {med('focal_ratio'):.2f} | "
                f"{med('own_over_clip_scale'):.2f} | {mean('abs_rel_frame'):.3f} | {mean('abs_rel_clip'):.3f} | "
                f"{au_c:.2f} | {au_f:.2f} | {mean('top20_share'):.0%} |"
            )
    return "\n".join(lines) + "\n"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, required=True, help="experiment YAML (a nuScenes dataset)")
    p.add_argument("--scenes", type=int, default=40, help="scenes to sample, one clip each")
    p.add_argument("--device", default="auto")
    p.add_argument("--out", type=Path, help="default outputs/lens_test/<experiment>")
    args = p.parse_args()

    exp_path = resolve(args.config)
    exp = yaml.safe_load(exp_path.read_text())
    ds = yaml.safe_load(resolve(exp["dataset"]).read_text())
    if ds.get("format", "nuscenes") != "nuscenes":
        sys.exit("the lens test uses nuScenes (CAM_BACK is its wide-angle camera)")
    source = open_source(ds, resolve(ds["dataroot"]))
    clips_cfg = exp["clips"]
    if clips_cfg["num_steps"] != 1:
        sys.exit("the lens test expects one-moment clips")
    min_depth, max_depth = exp["eval"]["min_depth"], exp["eval"]["max_depth"]
    out_dir = args.out or REPO_ROOT / "outputs/lens_test" / exp_path.stem

    jobs = pick_clips(source, clips_cfg, args.scenes)
    backbone = load_backbone(exp["backbone"], args.device)
    model = {"vggt": "VGGT", "pi3x": "Pi3X", "pi3": "π3"}.get(backbone.name, backbone.name)
    print(f"{len(jobs)} clips x {len(SETTINGS)} settings on {backbone.describe()}")

    frames, pixels = [], {}
    for k, (scene, start) in enumerate(jobs, 1):
        t = time.time()
        clip = source.clip(scene, start, clips_cfg)
        meta = {"scene": scene, **clip.meta, "channels": clip.channels, "steps": clip.steps}
        for name, target, zoom in SETTINGS:
            rows, px = run_setting(backbone, source, clip, meta, target, zoom, min_depth, max_depth)
            frames += [{"setting": name, "clip_id": clip.clip_id, **r} for r in rows]
            for cam, arrays in (px or {}).items():
                acc = pixels.setdefault((name, cam), {key: [] for key in arrays})
                for key, v in arrays.items():
                    acc[key].append(v)
        print(f"[{k}/{len(jobs)}] {clip.clip_id} in {time.time() - t:.0f} s")

    pixels = {key: {k: np.concatenate(v) for k, v in d.items()} for key, d in pixels.items()}
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "frames.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(frames[0]))
        writer.writeheader()
        writer.writerows(frames)
    np.savez_compressed(out_dir / "target_pixels.npz",
                        **{f"{s}|{c}|{k}": v for (s, c), d in pixels.items() for k, v in d.items()})
    summary = summarise(frames, pixels, model, len(jobs))
    (out_dir / "summary.md").write_text(summary)
    print("\n" + summary)
    print(f"Wrote {out_dir}")


if __name__ == "__main__":
    main()
