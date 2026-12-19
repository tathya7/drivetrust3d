# DriveTrust3D

Feed-forward 3D models (VGGT, DVGT, MapAnything, π3) turn camera images into depth, 3D points
and camera poses in one pass, but their confidence can't be trusted on driving data.
DriveTrust3D is an open benchmark and a plug-in uncertainty module that tell a driving stack
which pixels, poses and views to trust, checked against LiDAR on Waymo and nuScenes.

> Status: week 1. First results on nuScenes-mini below; Waymo, more backbones and the
> uncertainty module come next.

## First results: VGGT on nuScenes

VGGT-1B, frozen, on clips of one keyframe × 6 cameras, scored against LiDAR depth in 1–80 m. Two
sets: nuScenes-mini (10 scenes, 3 at night; 85 clips, 510 images, 1.8M LiDAR pixels) and the 85
scenes of nuScenes trainval part 1 (all daytime, 59 Singapore and 26 Boston; 683 clips, 4,098
images, 15.0M pixels). Depth is aligned to LiDAR in three ways, from most to least lenient:

| Alignment | mini AbsRel ↓ | mini δ<1.25 ↑ | trainval-01 AbsRel ↓ | trainval-01 δ<1.25 ↑ |
|---|---:|---:|---:|---:|
| scale and shift per image | 0.140 | 0.829 | 0.128 | 0.840 |
| one scale per image | 0.159 | 0.810 | 0.166 | 0.826 |
| one scale per clip, shared by all six cameras | 0.200 | 0.719 | 0.203 | 0.744 |

The usual per-image protocol hides a 43–59% rise in error that a driving stack would see, since a
stack cannot refit each camera to LiDAR.

**Does VGGT's confidence track its error?** Pixels binned by VGGT's own depth confidence, with
one scale per clip. Trainval part 1:

![Mean depth error per VGGT confidence percentile on nuScenes trainval part 1, split by moving objects, camera and LiDAR distance](docs/figures/confidence_vs_error_clip_scale_trainval01.png)

nuScenes-mini, which adds night:

![Mean depth error per VGGT confidence percentile on nuScenes-mini, split by moving objects, camera, lighting and LiDAR distance](docs/figures/confidence_vs_error_clip_scale.png)

- **Confidently wrong on the wide-angle back camera.** CAM_BACK has a wider lens than the other
  five cameras (focal length 262 vs about 410 px at VGGT's input size). VGGT predicts its focal
  length 28% too long (the other cameras are within 5%) and its depth 28–32% too far relative to
  the other cameras (medians per clip; the same in Singapore and Boston). With one scale per
  clip, CAM_BACK's AbsRel is 0.310 against 0.13–0.24 for the other cameras, and it is the worst
  camera in 71% of clips. From the 40th confidence percentile up its error stays at 0.26–0.29
  however confident VGGT is; its most confident fifth averages 0.27, against 0.10 for the other
  cameras.
- **Moving objects get lower confidence, but not low enough.** Only 4–6% of their pixels are in
  VGGT's top 20% for confidence (about 21% for background), yet at the same confidence their error
  is higher than background in every bin; in the top 20% it is 1.3× as high.
- **Night is mostly handled** (mini only). VGGT lowers its confidence at night (5% of night pixels
  in its top 20%, against 26% by day). At the same confidence, night pixels are slightly worse than
  day in the two least confident bins and better above them.
- **25–28% of LiDAR pixels**, mostly nearby road, sit exactly at the confidence floor of 1.0, so the
  confidence cannot rank them at all.

**Is the confidence usable as an uncertainty?** Standard uncertainty metrics, one scale per clip,
on trainval part 1 (mini in brackets); definitions are in `drivetrust3d/eval/uncertainty.py`:

- **A weak failure detector.** 27% of pixels are off by a factor of 1.25 or more. VGGT's confidence
  separates them from good pixels with AUROC 0.57 (0.60), where 0.5 is chance, and discarding the
  least confident pixels first achieves 29% (34%) of the best possible improvement. With a scale and
  shift fitted per image, AUROC is still only 0.60.
- **Calibrated on average, not where it matters.** Confidence mapped to intervals on half the scenes
  covers exactly 90% of LiDAR depths on the other half, but only 83% (85%) on moving objects and
  68% (67%) beyond 40 m. On CAM_BACK, the interval claiming 50% contains 16% of LiDAR depths.
- **No sharper than ignoring it.** These intervals are on average no narrower than one interval
  shared by every pixel (mean factor ×1.53 against ×1.49), which uses no confidence at all.

![Coverage of intervals derived from VGGT's confidence against their claimed level, per slice, on nuScenes trainval part 1](docs/figures/calibration_clip_scale_trainval01.png)

Caveats: one camera rig (nuScenes); night rests on 3 mini scenes; moving-object labels come from
annotated 3D boxes; each clip covers one moment, without temporal context; the CAM_BACK effect
appears only when cameras share one scale. LiDAR depth is ambiguous on see-through surfaces: in
Boston scenes 0096 and 0097 LiDAR hits a chain-link fence about 4 m away while VGGT sees the
buildings behind it, which lifts the mean AbsRel of the two right cameras in Boston from a median
of about 0.17 to 0.35–0.41.

Reproduce (after the setup and data steps below; for part 1, use the trainval01 config and see
the data section):

```bash
python scripts/extract_features.py --config configs/experiments/vggt_nuscenes_mini.yaml
python scripts/run_benchmark.py --config configs/experiments/vggt_nuscenes_mini.yaml
python scripts/plot_confidence.py --config configs/experiments/vggt_nuscenes_mini.yaml
python scripts/eval_uncertainty.py --config configs/experiments/vggt_nuscenes_mini.yaml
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

**nuScenes trainval, part 1** (about 30 GB download): from the same page, download the
*Metadata* archive and *File blob 1 of 10*, extract both into `data/nuscenes-trainval`, then
build a small index of the scenes on disk. The full index needs about 10 GB of memory to load;
the slim one is 88 MB and keeps keyframes only:

```bash
mkdir -p data/nuscenes-trainval
tar -xzf ~/Downloads/v1.0-trainval_meta.tgz -C data/nuscenes-trainval
tar -xzf ~/Downloads/v1.0-trainval01_blobs.tgz -C data/nuscenes-trainval
python scripts/slim_nuscenes.py --dataroot data/nuscenes-trainval --out-version v1.0-trainval-part01
```

Rerun the last command after extracting more blobs; it picks up every complete scene.

**Waymo Open Dataset v2.0.1** (about 600 MB per 20 s segment for the parts used here): accept the
licence at [waymo.com/open](https://waymo.com/open/download) with a Google account, install the
[Google Cloud CLI](https://cloud.google.com/sdk/docs/install), and sign in with that account.
Access can take a few minutes to arrive after accepting the licence. Check it with:

```bash
gcloud auth login
gcloud storage ls gs://waymo_open_dataset_v_2_0_1/
```

Each segment is split into components, one parquet file each. Download these nine for every
segment into `data/waymo/v2.0.1/<split>/<component>/`: `camera_image`, `camera_calibration`,
`lidar`, `lidar_calibration`, `lidar_pose`, `vehicle_pose`, `lidar_box`,
`lidar_camera_projection` and `stats`. For example, for one validation segment:

```bash
SEG=10203656353524179475_7625_000_7645_000
for c in camera_image camera_calibration lidar lidar_calibration lidar_pose vehicle_pose lidar_box lidar_camera_projection stats; do mkdir -p data/waymo/v2.0.1/validation/$c && gcloud storage cp gs://waymo_open_dataset_v_2_0_1/validation/$c/$SEG.parquet data/waymo/v2.0.1/validation/$c/; done
python scripts/check_waymo_projection.py --segment $SEG
```

Waymo's cameras have a rolling shutter: each image is read out column by column over about
44 ms, in which the car can move close to a metre. Ground truth takes each LiDAR return's pixel
from Waymo's own projection and its depth from the camera pose at the moment that column was
exposed. The check script re-derives Waymo's pixels with that timing model; it agrees to a
median of 1.4–1.8 px and a 95th percentile of about 3 px at full resolution (1920 px wide) on
all five cameras, against up to 20 px median with one pose per image at 18 m/s.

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
