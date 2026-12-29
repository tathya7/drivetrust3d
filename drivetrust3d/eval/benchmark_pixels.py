"""Read run_benchmark.py's output back as aligned per-pixel arrays, and slice it.

Both the confidence plot and the uncertainty metrics start from here, so they see the same
pixels, the same alignment and the same slices.

Besides run_benchmark.py's three alignments there is one derived from the stored pixels:
clip_scale_focal multiplies each image's depth by its true over predicted focal length, then fits
one scale per clip as clip_scale does. It uses no LiDAR beyond that shared scale and needs no new
backbone run: a driving stack knows its intrinsics, and the backbones report the focal length they
assume. A model that misreads a lens puts that whole camera's depth too far or too near by the
same factor (scripts/known_intrinsics.py); a per-image scale absorbs this anyway, so the
correction only matters with a shared scale.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple, Union

import numpy as np

from drivetrust3d.eval.depth import ALIGNMENTS, MIN_ALIGNED_DEPTH
from drivetrust3d.gt.motion import BACKGROUND, MOVING_OBJECT, STATIC_OBJECT

# LiDAR range bands, metres; about half of nuScenes' LiDAR pixels are within 10 m.
DISTANCE_BANDS = ((1.0, 10.0), (10.0, 20.0), (20.0, 40.0), (40.0, 80.0))

Panel = Tuple[str, List[Tuple[str, np.ndarray]]]  # (title, [(group name, pixel mask), ...])

FOCAL_CORRECTED = "clip_scale_focal"
PIXEL_ALIGNMENTS = ALIGNMENTS + (FOCAL_CORRECTED,)


def focal_factors(rows: Sequence[dict]) -> np.ndarray:
    """Per frame: true over predicted focal length, from frames.csv rows."""
    if not rows or "focal_pred" not in rows[0]:
        raise ValueError("frames.csv has no focal_true / focal_pred columns; rerun run_benchmark.py "
                         "(benchmarks scored before commit cf7e964 lack them)")
    from drivetrust3d.uncertainty.focal import focal_factor

    return focal_factor([float(r["focal_true"]) for r in rows], [float(r["focal_pred"]) for r in rows])


def clip_scales(clip_ids: Sequence[str], frame_id: np.ndarray, pred: np.ndarray, gt: np.ndarray,
                factor: np.ndarray) -> np.ndarray:
    """Per frame: median gt / (factor * pred) over the pixels of its clip, i.e. clip_scale for
    depth multiplied by a per-frame factor. clip_ids: one per frame."""
    index = {}
    clip_idx = np.array([index.setdefault(c, len(index)) for c in clip_ids])
    c = clip_idx[frame_id]
    order = np.argsort(c, kind="stable")
    ratio = (gt.astype(np.float64) / (factor[frame_id] * pred))[order]
    bounds = np.searchsorted(c[order], np.arange(len(index) + 1))
    per_clip = np.array([np.median(ratio[a:b]) if b > a else np.nan for a, b in zip(bounds[:-1], bounds[1:])])
    return per_clip[clip_idx]


@dataclass
class BenchmarkPixels:
    frames: List[dict]  # rows of frames.csv, values as strings
    frame_id: np.ndarray
    gt: np.ndarray  # LiDAR depth, metres
    aligned: np.ndarray  # prediction after the chosen alignment, metres
    conf: np.ndarray  # the backbone's own depth confidence
    motion: np.ndarray  # BACKGROUND / STATIC_OBJECT / MOVING_OBJECT
    accumulated: np.ndarray  # bool: depth from an added neighbouring sweep (False without them)
    # Per frame, for clip_scale_focal: the clip's LiDAR scale before each image's focal factor, as
    # lidar_scale() fits it for one clip. None for other alignments.
    clip_scale: Optional[np.ndarray] = None

    def __len__(self) -> int:
        return len(self.gt)

    def frame_column(self, name: str) -> np.ndarray:
        """A frames.csv column broadcast to every pixel."""
        return np.array([f[name] for f in self.frames])[self.frame_id]


def load_benchmark_pixels(bench_dirs: Union[Path, Sequence[Path]], alignment: str) -> BenchmarkPixels:
    """One benchmark folder, or several pooled (e.g. a day blob and a night blob of nuScenes).

    Pooled folders must not share scenes: nuScenes-mini's scenes also appear in trainval.
    """
    if isinstance(bench_dirs, (str, Path)):
        bench_dirs = [bench_dirs]
    frames, parts, seen, scales = [], [], {}, []
    for d in map(Path, bench_dirs):
        px = np.load(d / "pixels.npz")
        with open(d / "frames.csv") as f:
            rows = list(csv.DictReader(f))
        for scene in {r["scene"] for r in rows}:
            if scene in seen:
                raise ValueError(f"{scene} is in both {seen[scene]} and {d}; pooled runs must not overlap")
            seen[scene] = d
        fid = px["frame_id"]
        if alignment == FOCAL_CORRECTED:
            factor = focal_factors(rows)
            scales.append(clip_scales([f["clip_id"] for f in rows], fid, px["pred"], px["gt"], factor))
            scale = factor * scales[-1]
            shift = np.zeros(len(rows))
        else:
            scale = np.array([float(f[f"{alignment}/scale"]) for f in rows])
            shift = np.array([float(f[f"{alignment}/shift"]) for f in rows])
        acc = px["accumulated"] if "accumulated" in px.files else np.zeros(len(fid), dtype=bool)
        parts.append((fid + len(frames), px["gt"].astype(np.float64),
                      np.maximum(scale[fid] * px["pred"] + shift[fid], MIN_ALIGNED_DEPTH),
                      px["conf"], px["motion"], acc))
        frames += rows
    fid, gt, aligned, conf, motion, acc = (np.concatenate(a) for a in zip(*parts))
    return BenchmarkPixels(frames, fid, gt, aligned, conf, motion, acc, np.concatenate(scales) if scales else None)


def typical_scale(px: BenchmarkPixels) -> float:
    """The median clip scale over the clips of px (clip_scale_focal): the scale to assume for a clip
    without LiDAR. Its depth is then relative, off by that clip's own scale, but the depth bands the
    intervals were calibrated in stay roughly right."""
    if px.clip_scale is None:
        raise ValueError("typical_scale needs pixels loaded with the clip_scale_focal alignment")
    per_clip = {f["clip_id"]: s for f, s in zip(px.frames, px.clip_scale)}
    return float(np.median(list(per_clip.values())))


def view_scores(bench_dirs: Sequence[Path], frames: Sequence[dict]) -> Tuple[np.ndarray, np.ndarray]:
    """Per frame (in the order given): rotation error against the rig and view confidence, from
    the poses.csv that scripts/score_poses.py writes in each benchmark folder."""
    table = {}
    for d in bench_dirs:
        path = Path(d) / "poses.csv"
        if not path.exists():
            raise FileNotFoundError(f"{path} is missing; run scripts/score_poses.py for this experiment first")
        with open(path) as f:
            for r in csv.DictReader(f):
                table[(r["clip_id"], r["step"], r["channel"])] = (float(r["rotation_error"]), float(r["view_confidence"]))
    rows = [table[(f["clip_id"], str(f["step"]), f["channel"])] for f in frames]
    return np.array([r[0] for r in rows]), np.array([r[1] for r in rows])


def view_similarity(similarity_dir: Path, bench_dirs: Sequence[Path], frames: Sequence[dict]) -> np.ndarray:
    """Per frame (in the order given): last-layer feature similarity with the clip's first image,
    from the <benchmark>.csv that scripts/robustvggt.py writes in similarity_dir; NaN for each
    clip's first image, the reference."""
    table, seen = {}, set()
    for d in bench_dirs:
        path = Path(similarity_dir) / f"{Path(d).name}.csv"
        if not path.exists():
            raise FileNotFoundError(f"{path} is missing; run scripts/robustvggt.py for this experiment first")
        with open(path) as f:
            for r in csv.DictReader(f):
                first = r["clip_id"] not in seen  # rows follow the clip's image order
                seen.add(r["clip_id"])
                table[(r["clip_id"], r["step"], r["channel"])] = np.nan if first else float(r["cosine"])
    return np.array([table[(f["clip_id"], str(f["step"]), f["channel"])] for f in frames])


NEARER = 0.8  # a return at most this fraction of the pixel's depth counts as nearer


def edge_pixels(frame_id, u, v, gt, candidate, half: int) -> np.ndarray:
    """True where a candidate pixel has a LiDAR return >= 20% nearer within (2 half + 1)^2 px.

    The LiDAR sits higher than the cameras and behind them, so it sees past the edges of near
    objects: such a return lands on a pixel showing the near object, with the depth behind it.
    """
    from scipy.ndimage import minimum_filter

    H, W = int(v.max()) + 1, int(u.max()) + 1
    edge = np.zeros(len(gt), dtype=bool)
    order = np.argsort(frame_id, kind="stable")
    bounds = np.searchsorted(frame_id[order], np.arange(frame_id.max() + 2))
    for f in np.unique(frame_id[candidate]):
        idx = order[bounds[f]:bounds[f + 1]]
        img = np.full((H, W), np.inf, dtype=np.float32)
        img[v[idx], u[idx]] = gt[idx]
        nearest = minimum_filter(img, size=2 * half + 1, mode="constant", cval=np.inf)
        sel = idx[candidate[idx]]
        edge[sel] = nearest[v[sel], u[sel]] < NEARER * gt[sel]
    return edge


def slice_panels(px: BenchmarkPixels) -> List[Panel]:
    """The benchmark's slices, grouped into the panels they are compared within.

    A group with no pixels (e.g. no night scenes in this data) is dropped, and so is a panel left
    with fewer than two groups.
    """
    is_back = px.frame_column("channel") == "CAM_BACK"
    is_night = px.frame_column("night") == "True"
    is_rain = px.frame_column("rain") == "True"
    panels: List[Panel] = [
        ("Moving objects", [
            ("background", px.motion == BACKGROUND),
            ("static objects", px.motion == STATIC_OBJECT),
            ("moving objects", px.motion == MOVING_OBJECT),
        ]),
        ("Wide-angle back camera", [
            ("other 5 cameras", ~is_back),
            ("CAM_BACK", is_back),
        ]),
        ("Night", [
            ("day", ~is_night),
            ("night", is_night),
        ]),
        ("Rain", [
            ("dry", ~is_rain),
            ("rain", is_rain),
        ]),
        ("Ground truth source", [
            ("current sweep", ~px.accumulated),
            ("added sweeps", px.accumulated),
        ]),
        ("LiDAR distance", [
            (f"{lo:.0f}–{hi:.0f} m", (px.gt > lo) & (px.gt <= hi)) for lo, hi in DISTANCE_BANDS
        ]),
    ]
    panels = [(t, [g for g in gs if g[1].any()]) for t, gs in panels]
    return [(t, gs) for t, gs in panels if len(gs) >= 2]


def benchmark_runs(repo_root: Path, configs: Sequence[Path], bench_dirs: Sequence[Path] = ()):
    """Resolve experiment configs to (benchmark folders, output folder, dataset label).

    One config writes next to its own benchmark; several write to a pooled folder named after
    all of them, e.g. outputs/benchmark/vggt_nuscenes_trainval01+vggt_nuscenes_trainval10.
    """
    import yaml

    def resolve(path) -> Path:
        path = Path(path)
        return path if path.is_absolute() else repo_root / path

    labels = []
    for c in configs:
        ds = yaml.safe_load(resolve(yaml.safe_load(resolve(c).read_text())["dataset"]).read_text())
        labels.append(ds.get("label") or f"nuScenes {ds['version']}")
    stems = [Path(c).stem for c in configs]
    dirs = [Path(d) for d in bench_dirs] or [repo_root / "outputs/benchmark" / s for s in stems]
    out = dirs[0] if len(dirs) == 1 else repo_root / "outputs/benchmark" / "+".join(stems)
    if all(lb.startswith("nuScenes ") for lb in labels):  # "nuScenes v1 + v2", not "nuScenes v1 + nuScenes v2"
        return dirs, out, "nuScenes " + " + ".join(lb[len("nuScenes "):] for lb in labels)
    return dirs, out, " + ".join(labels)


BACKBONE_LABEL = {"vggt": "VGGT", "pi3": "π3", "pi3x": "Pi3X"}


def backbone_key(repo_root: Path, configs: Sequence[Path]) -> str:
    """The backbone the configs score, as they name it (e.g. vggt); pooling different backbones is refused."""
    import yaml

    names = set()
    for c in configs:
        path = Path(c) if Path(c).is_absolute() else repo_root / c
        names.add(yaml.safe_load(path.read_text())["backbone"]["name"])
    if len(names) != 1:
        raise ValueError(f"configs score different backbones: {sorted(names)}")
    return names.pop()


def backbone_label(repo_root: Path, configs: Sequence[Path]) -> str:
    """Display name of the backbone the configs score; pooling different backbones is refused."""
    name = backbone_key(repo_root, configs)
    return BACKBONE_LABEL.get(name, name)
