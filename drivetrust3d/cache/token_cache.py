"""Backbone patch tokens on disk, for heads trained on frozen features.

Layout: <cache_root>/tokens/<backbone>/<dataset>/<scene>/<clip_id>.npz, next to the clip cache
(clip_cache.py). Each file holds `tokens` (S, layers, h, w, C) float16 and a JSON `meta` record.
Writes go to a temporary file that is renamed into place.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Tuple, Union

import numpy as np

PathLike = Union[str, Path]
TOKENS_DIR = "tokens"


def tokens_root(cache_root: PathLike, backbone: str, dataset: str) -> Path:
    return Path(cache_root) / TOKENS_DIR / backbone / dataset


def tokens_path(cache_root: PathLike, backbone: str, dataset: str, scene: str, clip_id: str) -> Path:
    return tokens_root(cache_root, backbone, dataset) / scene / f"{clip_id}.npz"


def save_tokens(path: PathLike, tokens: np.ndarray, meta: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        np.savez(f, tokens=tokens, meta=np.array(json.dumps(meta)))
    os.replace(tmp, path)


def load_tokens(path: PathLike) -> Tuple[np.ndarray, dict]:
    """(tokens (S, layers, h, w, C) float16, meta dict)."""
    with np.load(path) as data:
        return data["tokens"], json.loads(str(data["meta"]))
