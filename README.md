# DriveTrust3D

Feed-forward 3D models (VGGT, DVGT, MapAnything, π3) turn camera images into depth, 3D points
and camera poses in one pass, but their confidence can't be trusted on driving data.
DriveTrust3D is an open benchmark and a plug-in uncertainty module that tell a driving stack
which pixels, poses and views to trust, checked against LiDAR on Waymo and nuScenes.

> Status: week 1. First results on nuScenes-mini below; Waymo, more backbones and the
> uncertainty module come next.

## First results: VGGT on nuScenes-mini

VGGT-1B, frozen, on 85 clips of one keyframe × 6 cameras (510 images, 1.8M LiDAR pixels with
depth in 1–80 m). Depth is aligned to LiDAR in three ways, from most to least lenient:

| Alignment | AbsRel ↓ | δ<1.25 ↑ |
|---|---:|---:|
| scale and shift per image | 0.140 | 0.829 |
| one scale per image | 0.159 | 0.810 |
| one scale per clip, shared by all six cameras | 0.200 | 0.719 |

The usual per-image protocol hides a 43% rise in error that a driving stack would see, since a
stack cannot refit each camera to LiDAR.

**Does VGGT's confidence track its error?** Pixels binned by VGGT's own depth confidence, with
one scale per clip:

![Mean depth error per VGGT confidence percentile, split by moving objects, camera and lighting](docs/figures/confidence_vs_error_clip_scale.png)

- **Confidently wrong on the wide-angle back camera.** CAM_BACK has a wider lens than the other
  five cameras (focal length 262 vs about 410 px at VGGT's input size). VGGT overestimates its
  focal length by 28% and its depth by 32% relative to the other cameras (medians over 85 clips).
  From the 30th confidence percentile up, CAM_BACK's error stays near 0.3 however confident VGGT
  is, against 0.08 for the other cameras' most confident pixels.
- **Moving objects get lower confidence, but not low enough.** Only 4% of their pixels are in
  VGGT's top 20% for confidence (21% for background), yet at the same confidence their error is
  higher than background in every bin, from 15% more to 2.2× as much.
- **Night is mostly handled.** VGGT lowers its confidence at night (5% of night pixels in its top
  20%, against 26% by day). At the same confidence, night pixels are slightly worse than day in
  the two least confident bins and better above them.
- **28% of LiDAR pixels**, mostly nearby road, sit exactly at the confidence floor of 1.0, so the
  confidence cannot rank them at all.

Caveats: 10 scenes (3 at night) from nuScenes-mini; moving-object labels come from annotated 3D
boxes; each clip covers one moment, without temporal context; the CAM_BACK effect appears only
when cameras share one scale.

Reproduce (after the setup and data steps below):

```bash
python scripts/extract_features.py --config configs/experiments/vggt_nuscenes_mini.yaml
python scripts/run_benchmark.py --config configs/experiments/vggt_nuscenes_mini.yaml
python scripts/plot_confidence.py --config configs/experiments/vggt_nuscenes_mini.yaml
```

## Setup

Python 3.10+ is required (VGGT and recent PyTorch need it). Install [uv](https://docs.astral.sh/uv/)
once, then open a new terminal so `uv` is on your PATH:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Then, from the repo folder:

```bash
cd ~/projects/DriveTrust3D
uv venv --python 3.11
source .venv/bin/activate
uv pip install -e ".[dev]"
pytest
```

`pytest` runs on synthetic data, so no download is needed. In each new terminal, `cd` into the
repo and run `source .venv/bin/activate` again before using the scripts.

## Data

Datasets are research-only and never committed; everything lives under `data/` (git-ignored).

**nuScenes-mini** (about 4 GB, enough for the Mac): sign in at
[nuscenes.org](https://www.nuscenes.org/nuscenes#download), download *Full dataset (v1.0) → Mini*,
then:

```bash
mkdir -p data/nuscenes && tar -xzf ~/Downloads/v1.0-mini.tgz -C data/nuscenes
ls data/nuscenes
```

The listing should show `maps`, `samples`, `sweeps` and `v1.0-mini`.

## Checking the projection

The first command checks the first keyframe of the first scene, the second a night scene, and
the third projects at VGGT's input resolution:

```bash
python scripts/check_projection.py
python scripts/check_projection.py --scene scene-1077
python scripts/check_projection.py --size 518 294
```

It prints per-camera point counts and depth ranges and writes a 2×3 overlay to
`outputs/projection_check/`. Every later number depends on this alignment, so look closely:

- **Correct:** points hug object outlines (car edges, poles, tree trunks); the road shows as
  smooth curved scan lines, near (dark) at the bottom of the image and far (bright) towards the
  horizon; nothing appears in the sky.
- **Whole cloud shifted or rotated:** the transform chain or quaternion order is wrong.
- **Mirrored, or points in the sky:** a frame axis convention is wrong.
- **Only moving cars are offset:** expected. Only ego motion is compensated, and other
  objects move between the LiDAR and camera timestamps. The moving-object mask handles this.
- **A few far points on near objects:** the LiDAR sits higher than the cameras and sees behind
  some edges. Small amounts are normal.

## Running VGGT

Install PyTorch and VGGT (pinned to a tested commit), then extract one clip:

```bash
uv pip install -e ".[vggt]"
python scripts/extract_features.py --config configs/experiments/vggt_nuscenes_mini.yaml --max-clips 1
```

The first run downloads the VGGT-1B weights (about 5 GB, CC-BY-NC-4.0). Each clip is saved once to
`cache/vggt/nuscenes/<scene>/<clip>.npz` with depth, native confidence, world points, poses and
intrinsics at VGGT's 518×294 input resolution, plus the config and git commit that produced it.
Clips already cached are skipped, so a stopped run resumes.

On a Mac this runs short clips (one keyframe × 6 cameras). For the 8–16-step benchmark clips use
a GPU: `notebooks/kaggle_extract_vggt.ipynb` runs the same script on Kaggle's free T4.

## Layout

```
configs/        one YAML per dataset, backbone and experiment
drivetrust3d/
  data/         dataset loaders (nuScenes now; Waymo v2, Argoverse 2 next) and the clip sampler
  gt/           LiDAR projection, multi-sweep densification, sky and moving-object masks
  backbones/    thin frozen wrappers: VGGT, DVGT, MapAnything, pi3
  cache/        backbone tokens and outputs, written once per clip
  uncertainty/  calibration, evidential head, view and pose probes
  baselines/    native confidence, Trust3R, ReVar3R, RobustVGGT
  corrupt/      stress tests: outlier view, dropped camera, noise, blur
  eval/         alignment, error and uncertainty metrics, slicing, reports
scripts/        command-line entry points
docs/figures/   figures shown in this README
notebooks/      Kaggle runners for GPU jobs
demo/           Gradio app for the Hugging Face Space
tests/          unit tests on a synthetic nuScenes fixture
```

Rules: every script resumes per scene, every result is a config plus a commit hash, and the
backbones never train.

## Conventions

- Quaternions are `[w, x, y, z]`; a transform `a_to_b` maps points in frame `a` to frame `b`.
- Depth is camera-frame z (along the optical axis), not the range to the point.
- Pixel centres are at integer coordinates (OpenCV convention).

## License

Code: MIT (see `LICENSE`). The VGGT-1B weights are CC-BY-NC-4.0 and are downloaded separately;
nuScenes, Waymo and Argoverse data are under their own research-only terms and are never
included in this repository.
