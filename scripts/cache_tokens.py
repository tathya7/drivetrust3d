"""Cache VGGT's patch tokens for clips already in the output cache, for a head trained on frozen features.

    python scripts/cache_tokens.py --config configs/experiments/vggt_nuscenes_trainval01.yaml --scenes scene-0001 scene-0005
    python scripts/cache_tokens.py --config configs/experiments/vggt_nuscenes_trainval01.yaml

Reruns VGGT on each cached clip of the given scenes (default: every cached scene) (the same frames, rebuilt from the dataset) and
keeps the aggregator's patch tokens at --layers: (S, layers, h, w, 2048) float16 per clip, under
<cache_root>/tokens/vggt/<dataset>/<scene>/<clip_id>.npz. One layer is about 3.2 MB per nuScenes
image. The rerun's depth must match the cached depth (largest relative difference below
--max-depth-diff), so the tokens belong to the predictions every benchmark number comes from; the
difference is stored with the tokens. Clips already cached are skipped, so a run resumes.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from drivetrust3d.backbones import load_backbone  # noqa: E402
from drivetrust3d.backbones.vggt import LAST_LAYER, PATCH_SIZE  # noqa: E402
from drivetrust3d.cache.clip_cache import git_state, load_clip  # noqa: E402
from drivetrust3d.cache.token_cache import TOKENS_DIR, save_tokens, tokens_path  # noqa: E402
from drivetrust3d.data.sources import open_source  # noqa: E402

def resolve(path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else REPO_ROOT / path


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, required=True, help="a VGGT experiment YAML whose clips are cached")
    p.add_argument("--scenes", nargs="+", help="default: every scene in the clip cache")
    p.add_argument("--layers", type=int, nargs="+", default=[LAST_LAYER], help="aggregator blocks, 0-23")
    p.add_argument("--max-depth-diff", type=float, default=1e-3,
                   help="largest relative depth difference from the cache that is accepted")
    p.add_argument("--device", default="auto")
    args = p.parse_args()

    exp = yaml.safe_load(resolve(args.config).read_text())
    if exp["backbone"]["name"] != "vggt":
        sys.exit("only VGGT tokens are supported")
    ds = yaml.safe_load(resolve(exp["dataset"]).read_text())
    cache_root = resolve(exp["cache_root"])
    clips_dir = cache_root / "vggt" / ds["name"]
    scenes = args.scenes or sorted(d.name for d in clips_dir.iterdir() if d.is_dir())
    jobs = []
    for scene in scenes:
        cached = sorted((clips_dir / scene).glob("*.npz"))
        if not cached:
            sys.exit(f"no cached clips for {scene} in {clips_dir}")
        jobs += [c for c in cached if not tokens_path(cache_root, "vggt", ds["name"], scene, c.stem).exists()]
    print(f"{len(jobs)} clips to compute in {len(scenes)} scenes -> {cache_root / TOKENS_DIR}", flush=True)
    if not jobs:
        return

    source = open_source(ds, resolve(ds["dataroot"]))
    git = git_state(REPO_ROOT)
    backbone = load_backbone(exp["backbone"], args.device)
    print(f"Loaded {backbone.describe()}", flush=True)
    worst = 0.0
    for i, path in enumerate(jobs, 1):
        t = time.time()
        cached, meta = load_clip(path)
        clip = source.clip(meta["scene"], meta["start"], meta["experiment"]["clips"])
        if clip.clip_id != meta["clip_id"] or list(clip.channels) != list(meta["channels"]):
            sys.exit(f"{path}: the dataset no longer gives the cached clip's frames")
        out, tokens = backbone.predict_with_tokens(clip.images, args.layers)
        diff = float(np.max(np.abs(out.depth - cached.depth) / cached.depth))
        if diff > args.max_depth_diff:
            sys.exit(f"{meta['clip_id']}: depth differs from the cache by up to {diff:.2g} (relative)")
        if not np.isfinite(tokens).all():
            sys.exit(f"{meta['clip_id']}: tokens overflow float16")
        worst = max(worst, diff)
        record = {"clip_id": meta["clip_id"], "scene": meta["scene"], "dataset": ds["name"],
                  "channels": meta["channels"], "steps": meta["steps"], "layers": args.layers,
                  "patch_size": PATCH_SIZE, "image_size": list(out.image_size),
                  "content_boxes": out.content_boxes().tolist(),
                  "depth_max_rel_diff": diff, "backbone": backbone.describe(), "git": git}
        dest = tokens_path(cache_root, "vggt", ds["name"], meta["scene"], meta["clip_id"])
        save_tokens(dest, tokens, record)
        print(f"[{i}/{len(jobs)}] {meta['clip_id']}: {time.time() - t:.1f} s, depth diff {diff:.1g}, "
              f"{dest.stat().st_size / 1e6:.0f} MB", flush=True)
    print(f"Done. Largest depth difference from the cache: {worst:.2g}")


if __name__ == "__main__":
    main()
