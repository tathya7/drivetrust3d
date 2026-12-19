"""Backbone outputs on disk: one .npz per clip, written once and read by every later step.

Layout: <cache_root>/<backbone>/<dataset>/<scene>/<clip_id>.npz

Each file holds the BackboneOutput arrays plus a JSON `meta` record with the clip's sample
tokens, camera channels and the config and git commit that produced it, so any number in a
results table can be traced back to code. Writes go to a temporary file first and are renamed
into place, so an interrupted run never leaves a half-written clip that looks complete.

World points and their confidence are stored as float16 (no metric reads them; they are kept for
visualisation), which cuts a clip by a third; depth, depth confidence, poses and intrinsics keep
full precision. load_clip returns float32 either way.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Tuple, Union

import numpy as np

from drivetrust3d.backbones.base import BackboneOutput

PathLike = Union[str, Path]
HALF_PRECISION = ("world_points", "world_points_conf")


def clip_path(cache_root: PathLike, backbone: str, dataset: str, scene: str, clip_id: str) -> Path:
    return Path(cache_root) / backbone / dataset / scene / f"{clip_id}.npz"


def save_clip(path: PathLike, output: BackboneOutput, meta: dict) -> None:
    output.validate()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        arrays = {k: v.astype(np.float16) if k in HALF_PRECISION else v for k, v in output.arrays().items()}
        np.savez(f, meta=np.array(json.dumps(meta)), **arrays)
    os.replace(tmp, path)


def load_clip(path: PathLike) -> Tuple[BackboneOutput, dict]:
    with np.load(path) as data:
        meta = json.loads(str(data["meta"]))
        arrays = {k: data[k] for k in data.files if k != "meta"}
    for k in HALF_PRECISION:
        if k in arrays:
            arrays[k] = arrays[k].astype(np.float32)
    return BackboneOutput(**arrays), meta


def git_state(repo: PathLike) -> dict:
    """Commit hash and whether the working tree has uncommitted changes."""

    def run(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, check=True).stdout.strip()

    try:
        commit = run("rev-parse", "HEAD")
    except (subprocess.CalledProcessError, FileNotFoundError):
        return {"commit": None, "dirty": None}
    return {"commit": commit, "dirty": bool(run("status", "--porcelain", "--untracked-files=no"))}
