"""The `drivetrust3d` command: one clip in, depth with 90% intervals and a verdict per camera out.

    drivetrust3d nuscenes --dataroot data/nuscenes --scene scene-0061 --module outputs/models/vggt_nuscenes_head.json
    drivetrust3d images front.jpg front_right.jpg back_right.jpg --cameras cameras.json --module outputs/models/vggt_nuscenes_head.json
    drivetrust3d rescale --clips my_rig.json --module outputs/models/vggt_nuscenes_head.json --save outputs/models/my_rig.json

nuscenes: one keyframe of a nuScenes scene (any version you have, e.g. v1.0-mini): its six
cameras, their calibration (focal correction, rig check) and its LiDAR (the clip's metric scale,
as the module was calibrated). Without --scene it lists the scenes.

images: your own images of one moment, the front camera first. --cameras names a JSON file with
"channels" (camera names as the module knows them), and optionally "intrinsics" (3 x 3 per image,
at the image's own size) and "cam_to_rig" (4 x 4 per image). Without a metric --scale the module
assumes its rig's typical scale: the depth is then relative (often off by 1.25x or more), but the
interval widths and the image flags hold.

Both write trust.npz, summary.json and trust.png to --out/<name> and print the verdict per camera.

rescale: adapt the module to another rig from a few clips of it with LiDAR. Each interval level
gets one factor, fitted so the module's intervals cover that level's share of these clips' LiDAR
depths; everything else stays. On Waymo, the nuScenes module's 90% intervals cover 96% as they
are, and 89.7% on other segments after rescaling on 10 segments (80 clips). The clips: --clips, a
JSON file of your own ({"clips": [{"images": [...], "channels": [...], "intrinsics": [...],
"lidar": [...]}]}, "lidar" naming one .npy per image: H x W depth in metres at the image's own
size, 0 = no return; clips with "check": true are held out to measure coverage), or the scenes of
a nuScenes or Waymo copy (--dataset, --dataroot; --scenes to fit on, or --fit N and --check N).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

NUSCENES_CREDIT = "Camera images: nuScenes (Motional), CC BY-NC-SA 4.0."


ROLE_NOTES = {"train": "The module's head trained on {scene}, so its intervals here are optimistic.",
              "validation": "The module's head chose its training epoch on {scene}, so its intervals here are "
                            "slightly optimistic.",
              "calibration": "The module's intervals were calibrated on {scene}, so their coverage here is optimistic."}


def seen_as(module, scene: str):
    """The role a scene had in fitting the module, if any (from the head's training record)."""
    for role, scenes in (module.head_meta.get("scenes") or {}).items():
        if role in ROLE_NOTES and scene in scenes:
            return role
    return None


def print_summary(info: dict, out_dir: Path) -> None:
    scale = {"lidar": "from LiDAR", "given": "given", "typical": "the rig's typical scale: the depth is relative",
             "none": "none: the depth is relative and the intervals meaningless"}[info["scale_source"]]
    print(f"\nScale: {info['scale']:.4g} ({scale}); {info['flagged']} of {len(info['cameras'])} images flagged")
    print(f"{'camera':<18}{'90% interval':>13}  verdict")
    for c in info["cameras"]:
        width = f"x{c['median_interval']:.2f}" if c["median_interval"] else "-"
        verdict = f"flagged: {c['why']}" if c["flagged"] else "ok"
        print(f"{c['camera']:<18}{width:>13}  {verdict}")
    if info.get("seen_as"):
        print("Note: " + ROLE_NOTES[info["seen_as"]].format(scene=info["scene"]))
    files = ["trust.npz", "summary.json"] + (["trust.png"] if info.get("figure") else [])
    print(f"\nWrote {', '.join(str(out_dir / f) for f in files)}")


def nuscenes_keyframe(source, scene: str, keyframe: int):
    """(clip, cam_to_world, lidar) for run_clip: one keyframe's six cameras, their poses and a
    function giving its LiDAR depth at the backbone input."""
    from drivetrust3d.backbones.vggt import preprocess
    from drivetrust3d.run import MIN_DEPTH

    clip = source.clip(scene, keyframe, {"num_steps": 1, "stride": 1})
    meta = dict(clip.meta, scene=clip.scene, steps=clip.steps, channels=clip.channels)
    _, boxes = preprocess(clip.images)  # where each image sits in the backbone input
    cam_to_world = np.stack([pose for pose, _ in source.camera_poses(meta, boxes)])

    def lidar(output):
        return np.stack([t.depth for t in source.ground_truth(meta, output.image_size, output.content_boxes(),
                                                                MIN_DEPTH)])

    return clip, cam_to_world, lidar


def nuscenes(args, load) -> None:
    from drivetrust3d.data.sources import NuScenesSource
    from drivetrust3d.run import run_clip, save_result

    source = NuScenesSource(Path(args.dataroot), args.version)
    if not args.scene:
        print("\n".join(source.scenes()))
        return
    clip, cam_to_world, lidar = nuscenes_keyframe(source, args.scene, args.keyframe)
    backbone, module = load()
    result = run_clip(backbone, module, clip.images, clip.channels, intrinsics=clip.intrinsics,
                      cam_to_rig=cam_to_world, steps=clip.steps, lidar=lidar)
    out_dir = Path(args.out) / clip.clip_id
    role = seen_as(module, clip.scene)
    note = f" Not new to the module ({role} scene)." if role else ""
    info = save_result(result, out_dir, title=f"{clip.clip_id}: what the module trusts",
                       subtitle=f"VGGT, focal-corrected, one LiDAR scale for the clip.{note} {NUSCENES_CREDIT}",
                       figure=not args.no_figure,
                       extra={"scene": clip.scene, "keyframe": args.keyframe, "seen_as": role})
    print_summary(info, out_dir)


def images(args, load) -> None:
    from drivetrust3d.run import run_clip, save_result

    cams = json.loads(Path(args.cameras).read_text()) if args.cameras else {}
    channels = cams.get("channels") or [f"camera_{i}" for i in range(len(args.images))]
    intrinsics = cams.get("intrinsics")
    rig = np.asarray(cams["cam_to_rig"], dtype=np.float64) if cams.get("cam_to_rig") else None
    for key, value in (("channels", channels), ("intrinsics", intrinsics), ("cam_to_rig", rig)):
        if value is not None and len(value) != len(args.images):
            raise SystemExit(f"--cameras gives {len(value)} {key} for {len(args.images)} images")
    backbone, module = load()
    unknown = [c for c in channels if c not in module.calibrator.cameras]
    if unknown:
        print(f"Cameras the module never saw (pooled intervals, no similarity check): {', '.join(unknown)}")
    result = run_clip(backbone, module, args.images, channels, intrinsics=intrinsics, cam_to_rig=rig,
                      scale=args.scale)
    out_dir = Path(args.out) / args.name
    what = "focal-corrected" if intrinsics is not None else "the backbone's own focal lengths"
    info = save_result(result, out_dir, title=f"{args.name}: what the module trusts",
                       subtitle=f"VGGT, {what}; " + ("metric scale given." if args.scale else
                                                      "no LiDAR: the rig's typical scale, so the depth is relative."),
                       figure=not args.no_figure, extra={"images": [str(i) for i in args.images]})
    print_summary(info, out_dir)


DATASET_CLIPS = {"nuscenes": {"num_steps": 1, "stride": 1, "clip_stride": 5},  # 8 keyframes, one per 2.5 s
                 "waymo": {"num_steps": 1, "stride": 5, "clip_stride": 25}}  # as the benchmark: 8 per segment


def dataset_clips(source, scenes, cfg):
    """(images, channels, intrinsics, lidar function) of every clip of these scenes, as the
    benchmark cut them; the LiDAR is the clip's own sweep, as the module was calibrated."""
    from drivetrust3d.run import MIN_DEPTH

    for scene in scenes:
        for start in source.clip_starts(scene, cfg):
            clip = source.clip(scene, start, cfg)
            meta = dict(clip.meta, scene=clip.scene, steps=clip.steps, channels=clip.channels)

            def lidar(output, meta=meta):
                truth = source.ground_truth(meta, output.image_size, output.content_boxes(), MIN_DEPTH)
                return np.stack([t.depth for t in truth])

            yield clip.clip_id, clip.images, clip.channels, clip.intrinsics, lidar


def manifest_clips(clips, root: Path):
    """The same for the clips of a --clips file; paths are relative to the file."""
    from drivetrust3d.run import depth_at_input

    for n, c in enumerate(clips):
        images = [str(root / i) for i in c["images"]]
        lidar_files = [root / f for f in c["lidar"]]
        if not (len(images) == len(c["channels"]) == len(lidar_files)):
            raise SystemExit(f"clip {n}: {len(images)} images, {len(c['channels'])} channels, {len(lidar_files)} LiDAR maps")

        def lidar(output, files=lidar_files):
            return np.stack([depth_at_input(np.load(f), box, output.image_size)
                             for f, box in zip(files, output.content_boxes())])

        yield c.get("name", f"clip {n}"), images, c["channels"], c.get("intrinsics"), lidar


def rescale(args, load) -> None:
    from drivetrust3d.run import coverage, lidar_pixels, rescale_module, run_clip

    if args.clips:
        spec = json.loads(Path(args.clips).read_text())["clips"]
        root = Path(args.clips).parent
        fit_clips = manifest_clips([c for c in spec if not c.get("check")], root)
        check_clips = manifest_clips([c for c in spec if c.get("check")], root)
        what = {"data": str(args.clips)}
    else:
        if not (args.dataset and args.dataroot):
            raise SystemExit("give --clips, or --dataset and --dataroot")
        from drivetrust3d.data.sources import NuScenesSource, WaymoSource

        source = (NuScenesSource(Path(args.dataroot), args.version) if args.dataset == "nuscenes"
                  else WaymoSource(Path(args.dataroot)))
        every = sorted(source.scenes())
        fit = args.scenes or every[:args.fit]
        unknown = sorted(set(fit) - set(every))
        if unknown:
            raise SystemExit(f"not in {args.dataroot}: {', '.join(unknown)}")
        check = [s for s in every if s not in fit][:args.check]
        cfg = DATASET_CLIPS[args.dataset]
        fit_clips, check_clips = dataset_clips(source, fit, cfg), dataset_clips(source, check, cfg)
        what = {"data": f"{args.dataset} {args.dataroot}", "scenes": list(fit)}

    backbone, module = load()

    def run(clips, label):
        pixels, scales = [], []
        for n, (name, images, channels, intrinsics, lidar) in enumerate(clips, 1):
            result = run_clip(backbone, module, images, channels, intrinsics=intrinsics, lidar=lidar)
            pixels.append(lidar_pixels(result))
            scales.append(result.trust.scale)
            print(f"  {label} {n}: {name}, {len(pixels[-1][0]):,} LiDAR pixels", flush=True)
        return pixels, scales

    pixels, scales = run(fit_clips, "fit")
    if not pixels:
        raise SystemExit("no clips to fit on")
    rescaled = rescale_module(module, pixels, scales, what)
    rescaled.save(args.save)
    r = rescaled.meta["rescaled"]
    j = int(np.flatnonzero(np.isclose(rescaled.calibrator.levels, 0.9))[0])
    was = "none" if module.typical_scale is None else f"{module.typical_scale:.4g}"
    print(f"\nFitted on {r['clips']} clips ({r['pixels']:,} LiDAR pixels): 90% bounds (log depth) x{r['factors'][j]:.3f}; "
          f"typical scale {rescaled.typical_scale:.4g} (was {was})")
    check, _ = run(check_clips, "check")
    if check:
        print(f"90% intervals on {len(check)} held-out clips: cover {coverage(module, check):.1%} as they were, "
              f"{coverage(rescaled, check):.1%} rescaled")
    print(f"Wrote {args.save}")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="drivetrust3d", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    base = argparse.ArgumentParser(add_help=False)
    base.add_argument("--module", required=True,
                      help="the module's JSON file, or hf:<user>/<repo>/<file>.json on the Hugging Face Hub")
    base.add_argument("--device", default="auto", help="cuda, mps or cpu (default: the fastest available)")
    common = argparse.ArgumentParser(add_help=False, parents=[base])
    common.add_argument("--out", default="outputs/demo", help="results go to <out>/<clip>")
    common.add_argument("--no-figure", action="store_true", help="skip trust.png")

    n = sub.add_parser("nuscenes", parents=[common], help="one keyframe of a nuScenes scene, with its calibration and LiDAR")
    n.add_argument("--dataroot", required=True, help="the nuScenes folder (holding v1.0-mini/, samples/, ...)")
    n.add_argument("--version", default="v1.0-mini")
    n.add_argument("--scene", help="e.g. scene-0061; without it, list the scenes")
    n.add_argument("--keyframe", type=int, default=0, help="the keyframe's index in the scene (2 per second)")

    m = sub.add_parser("images", parents=[common], help="your own images of one moment, the front camera first")
    m.add_argument("images", nargs="+")
    m.add_argument("--cameras", help="JSON: channels, and optionally intrinsics and cam_to_rig per image")
    m.add_argument("--scale", type=float, help="metres per unit of corrected backbone depth, if known")
    m.add_argument("--name", default="clip", help="the results folder's name under --out")

    r = sub.add_parser("rescale", parents=[base], help="adapt the module to another rig from a few clips of it with LiDAR")
    r.add_argument("--save", required=True, help="where to write the rescaled module (JSON; its head goes beside it)")
    r.add_argument("--clips", help="JSON file of your own clips with LiDAR (see above)")
    r.add_argument("--dataset", choices=sorted(DATASET_CLIPS), help="or the scenes of a nuScenes or Waymo copy")
    r.add_argument("--dataroot", help="its folder (nuScenes: holding v1.0-*/; Waymo: the v2 split's folder)")
    r.add_argument("--version", default="v1.0-mini", help="nuScenes version")
    r.add_argument("--scenes", nargs="+", help="the scenes to fit on (default: the first --fit, sorted by name)")
    r.add_argument("--fit", type=int, default=10, help="scenes to fit on, without --scenes (default 10)")
    r.add_argument("--check", type=int, default=0, help="other scenes to measure coverage on (default 0)")
    args = p.parse_args(argv)

    import matplotlib

    matplotlib.use("Agg")

    def load():
        from drivetrust3d.backbones.images import pick_device
        from drivetrust3d.backbones.vggt import VGGTBackbone
        from drivetrust3d.run import load_module

        device = pick_device(args.device)
        module = load_module(args.module, device)
        print(f"Loading VGGT-1B on {device} (the weights, about 5 GB, download on first use)", flush=True)
        return VGGTBackbone(device=device), module

    {"nuscenes": nuscenes, "images": images, "rescale": rescale}[args.command](args, load)


if __name__ == "__main__":
    main()
