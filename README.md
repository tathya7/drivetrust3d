# DriveTrust3D

Feed-forward 3D models (VGGT, DVGT, MapAnything, π3) turn camera images into depth, 3D points
and camera poses in one pass, but their confidence can't be trusted on driving data.
DriveTrust3D is an open benchmark and a plug-in uncertainty module that tell a driving stack
which pixels, poses and views to trust, checked against LiDAR on Waymo and nuScenes.

> Status: before v0.1. Results on nuScenes and Waymo below; more backbones and the uncertainty
> module come next.

## First results: VGGT on nuScenes and Waymo

VGGT-1B, frozen, on clips of one keyframe × 6 cameras, scored against LiDAR depth in 1–80 m on
three sets: nuScenes-mini, and two file blobs of nuScenes trainval, one all daytime (Singapore
and Boston) and one all night (Singapore, 16 scenes in rain). Depth is aligned to LiDAR in three
ways, from most to least lenient:

| Data | scenes | images | AbsRel, scale and shift per image | AbsRel, one scale per image | AbsRel, one scale per clip | δ<1.25, one scale per clip |
|---|---:|---:|---:|---:|---:|---:|
| nuScenes-mini | 10 (3 night) | 510 | 0.140 | 0.159 | 0.200 | 0.719 |
| trainval blob 1, day | 85 | 4,098 | 0.128 | 0.166 | 0.203 | 0.744 |
| trainval blob 10, night | 85 | 4,206 | 0.191 | 0.224 | 0.258 | 0.596 |
| Waymo val, 31 day + 19 night | 50 | 2,000 | 0.092 | 0.108 | 0.144 | 0.843 |

The usual per-image protocol hides a 35–59% rise in error that a driving stack would see, since
a stack cannot refit each camera to LiDAR (one scale per clip shares it across the rig).

**Does VGGT's confidence track its error?** Pixels of both trainval blobs (170 scenes, 30.5M
LiDAR pixels) binned by VGGT's own depth confidence, with one scale per clip:

![Mean depth error per VGGT confidence percentile on 170 nuScenes scenes, split by moving objects, camera, night, rain and LiDAR distance](docs/figures/confidence_vs_error_clip_scale.png)

- **Confidently wrong on the wide-angle back camera.** CAM_BACK has a wider lens than the other
  five cameras (focal length 262 vs about 410 px at VGGT's input size). VGGT predicts its focal
  length 28% too long (the other cameras are within 5%) and its depth 28–32% too far relative to
  the other cameras (medians per clip; the same in Singapore and Boston). With one scale per
  clip, CAM_BACK's AbsRel is 0.31 by day and by night, against 0.13–0.29 for the other cameras.
  From the 40th confidence percentile up its error stays at 0.26–0.29 however confident VGGT is;
  its most confident fifth averages 0.27, against 0.11 for the other cameras.
- **Moving objects get lower confidence, but not low enough.** Only 7% of their pixels are in
  VGGT's top 20% for confidence (20% for background), yet at the same confidence their error is
  higher than background in every bin; in the top 20% it is 1.8× as high (1.3× by day alone).
- **Night is harder, and VGGT knows it.** Within Singapore, night raises AbsRel from 0.128 to
  0.189 and drops δ<1.25 from 0.834 to 0.709, even with a scale and shift per image. VGGT
  responds: 8% of night pixels reach its top 20% for confidence, against 33% by day, and its
  confidence ranks errors better at night than by day (AUROC 0.64 against 0.57). Rain at night
  adds little (AbsRel 0.200 against 0.189), and there is no daytime rain in these blobs.
- **About a quarter of LiDAR pixels** (26%), mostly nearby road, sit exactly at the confidence
  floor of 1.0, so the confidence cannot rank them at all.

**Is the confidence usable as an uncertainty?** Standard uncertainty metrics on the same 170
scenes, one scale per clip; definitions are in `drivetrust3d/eval/uncertainty.py`:

- **A weak failure detector.** 34% of pixels are off by a factor of 1.25 or more. VGGT's confidence
  separates them from good pixels with AUROC 0.62, where 0.5 is chance, and discarding the least
  confident pixels first achieves 36% of the best possible improvement. On CAM_BACK alone, AUROC
  is 0.53.
- **Calibrated on average, not where it matters.** Confidence mapped to intervals on half the scenes
  covers 90% of LiDAR depths on the other half, and 89–91% by day, at night and in rain, but only
  83% on moving objects and 68% beyond 40 m. On CAM_BACK, the interval claiming 50% contains 25%
  of LiDAR depths.
- **Barely sharper than ignoring it.** These intervals are on average no narrower than one
  interval shared by every pixel (mean factor ×1.75 against ×1.72), which uses no confidence.

![Coverage of intervals derived from VGGT's confidence against their claimed level, per slice, on 170 nuScenes scenes](docs/figures/calibration_clip_scale.png)

**Same-lens control: Waymo.** 50 Waymo validation segments (Phoenix, San Francisco and other
locations; 19 at night), one frame × 5 cameras per clip, scored the same way. Waymo's five
cameras share one lens type and none faces backwards, so Waymo cannot test CAM_BACK itself; it
tests whether the rest holds on another rig. Neither dataset is in VGGT's training data. Waymo's
40.1M LiDAR pixels give, with one scale per clip:

- **Easier, and the confidence is far more useful.** 16% of pixels fail (34% on nuScenes);
  confidence detects them with AUROC 0.78 (0.62) and reaches 59% of the best possible
  sparsification gain (36%). Better images (1920×1280 against 1600×900) and denser LiDAR
  (64 beams against 32) may both contribute; this benchmark cannot separate them.
- **A smaller cross-camera scale offset without a wide lens, and the confidence sees it.** The
  side cameras' own best scale is 0.92 (SIDE_RIGHT) and 0.97 (SIDE_LEFT) of the rig's, against
  0.81 for nuScenes CAM_BACK and 1.00–1.04 for the front cameras. With one scale per clip their
  AbsRel is 0.22 and 0.16 against 0.11 for the front cameras. Unlike on CAM_BACK, VGGT is less
  confident there (15–16% of their pixels in its top 20%, against 22–25%) and its confidence
  still ranks their errors (AUROC 0.67–0.76, against 0.51–0.54 on CAM_BACK).
- **Night replicates.** Night raises AbsRel from 0.119 to 0.184 (+55%; +48% on nuScenes) and
  VGGT again compensates: its intervals cover 89.7% at night, where one shared interval covers
  83.8%.
- **Beyond 40 m replicates; moving objects do not.** Beyond 40 m, 34% of pixels fail, AUROC is
  the lowest of any slice (0.70) and the 90% interval covers 86%. On moving objects the ranking
  is weaker than on background (AUROC 0.69 against 0.78) but the intervals are, if anything, too
  wide (91% covered), unlike nuScenes (83%).
- **No sharper than ignoring it.** VGGT's 90% intervals average ×1.38 against ×1.35
  for one shared interval: the confidence moves width to night and far range rather than
  narrowing intervals overall.

![Coverage of intervals derived from VGGT's confidence against their claimed level, per slice, on 50 Waymo segments](docs/figures/waymo_calibration_clip_scale.png)

Caveats: the CAM_BACK result rests on one wide-angle camera on one rig (nuScenes); Waymo has
no equivalent camera, only a milder side-camera offset. nuScenes night and rain are Singapore
only, and Waymo's validation split has one rain segment, so rain is untested beyond that; moving-object labels come from annotated 3D boxes; each clip covers
one moment, without temporal context; the CAM_BACK effect appears only when cameras share one
scale. LiDAR depth is ambiguous on see-through surfaces: in Boston scenes 0096 and 0097 LiDAR hits
a chain-link fence about 4 m away while VGGT sees the buildings behind it, which lifts the mean
AbsRel of the two right cameras in Boston from a median of about 0.17 to 0.35–0.41.

**Denser ground truth.** One LiDAR sweep leaves most pixels empty. Adding the sweeps from about
a second before and after (nuScenes keyframes −2…+2, Waymo frames −10…+10) gives 3.6× as many
scored pixels on nuScenes and 2.2× on Waymo. Only static surfaces are added
(`drivetrust3d/gt/accumulate.py`):

- Points inside any box that moves, or whose speed is unknown, are dropped.
- Returns from the ego car's own body are dropped.
- Surfaces the current sweep shows to be hidden, such as a wall behind a parked car, are
  dropped, using the current sweep's range image.

Added depths only fill pixels the current sweep left empty, so the single-sweep pixels and depths
are unchanged. nuScenes ego poses have no height (z is 0 throughout) and only approximate roll
and pitch. On a slope, a sweep from 10 m away then sits 20–40 cm off in height, which near the horizon
lands ground returns on pixels whose true depth is much farther. Point-to-plane ICP against the
current sweep removes this (`drivetrust3d/gt/registration.py`). Waymo's poses are full 6-DoF, and
ICP there changes little.

Held-out check (`scripts/check_accumulated_gt.py`): depth from the neighbouring sweeps alone,
compared with the current sweep on pixels where both exist. "Off" means a ≥1.25× disagreement,
the same threshold as a failed pixel.

| added sweeps | nuScenes (day, 30 clips) off ≥1.25× | Waymo (30 clips) off ≥1.25× |
|---|---:|---:|
| no filtering | 7.0% | 5.1% |
| hidden surfaces dropped | 3.9% | 1.6% |
| ICP + hidden surfaces dropped (nuScenes default) | 3.0% | 1.5% |

That is a tenth of VGGT's failure rate on either dataset. What remains lies along object edges
and in foliage.

The findings above hold with the denser ground truth. On the 170 nuScenes scenes:

- CAM_BACK AUROC is 0.52 (0.53 before).
- Night ranks better than day: AUROC 0.63 against 0.56.
- Coverage beyond 40 m is 66% (68%).
- Coverage on moving objects is 80% (83%).

On Waymo:

- AUROC is 0.78 and the oracle gain 0.59, both unchanged.
- Beyond 40 m, coverage is 86.5%.

The added pixels lie on static surfaces, which VGGT gets right more often: on nuScenes 29% of
them fail, against 34% of current-sweep pixels. Pooled numbers therefore look a little better
(AbsRel 0.206 against 0.233, 31% failed against 34%), and moving objects shrink from 1.9% of
pixels to 0.5%. The tables above keep single-sweep ground truth; compare slices rather than
pooled numbers across the two.

Reproduce (after the setup and data steps below). For one dataset:

```bash
python scripts/extract_features.py --config configs/experiments/vggt_nuscenes_mini.yaml
python scripts/run_benchmark.py --config configs/experiments/vggt_nuscenes_mini.yaml
python scripts/plot_confidence.py --config configs/experiments/vggt_nuscenes_mini.yaml
python scripts/eval_uncertainty.py --config configs/experiments/vggt_nuscenes_mini.yaml
```

The figures above pool the two trainval blobs; run the first two commands for each blob's
config, then:

```bash
python scripts/plot_confidence.py --config configs/experiments/vggt_nuscenes_trainval01.yaml configs/experiments/vggt_nuscenes_trainval10.yaml
python scripts/eval_uncertainty.py --config configs/experiments/vggt_nuscenes_trainval01.yaml configs/experiments/vggt_nuscenes_trainval10.yaml
```

For multi-sweep ground truth, use the `_ms` configs, such as
`vggt_nuscenes_trainval01_ms.yaml` or `vggt_waymo_val_ms.yaml`, in `run_benchmark.py` and the
later steps. They reuse the cached VGGT outputs, so `extract_features.py` need not run again. The
held-out check samples 30 clips:

```bash
python scripts/check_accumulated_gt.py --config configs/experiments/vggt_nuscenes_trainval01_ms.yaml
python scripts/check_accumulated_gt.py --config configs/experiments/vggt_waymo_val_ms.yaml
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

For another blob (blob 10 holds the night scenes), extract it the same way and index only its
new scenes, so earlier indexes and caches stay valid:

```bash
tar -xzf ~/Downloads/v1.0-trainval10_blobs.tgz -C data/nuscenes-trainval
python scripts/slim_nuscenes.py --dataroot data/nuscenes-trainval --out-version v1.0-trainval-part10 --exclude-version v1.0-trainval-part01
```

**Waymo Open Dataset v2.0.1** (about 600 MB per 20 s segment for the parts used here): accept the
licence at [waymo.com/open](https://waymo.com/open/download) with a Google account, install the
[Google Cloud CLI](https://cloud.google.com/sdk/docs/install), and sign in with that account.
Access can take a few minutes to arrive after accepting the licence. Check it with:

```bash
gcloud auth login
gcloud storage ls gs://waymo_open_dataset_v_2_0_1/
```

Each segment is split into components, one parquet file each, under
`data/waymo/v2.0.1/<split>/<component>/`. The download script picks segments from the split's
`stats` (every Night segment, then Day segments spread over Phoenix, San Francisco and other
locations; Dawn/Dusk left out), writes the list to
`configs/datasets/waymo_validation_segments.txt` and downloads the eight components the
benchmark reads. 50 segments are about 29 GB; segments already on disk are kept, and a rerun
skips files already there:

```bash
python scripts/download_waymo.py --count 50 --dry-run
python scripts/download_waymo.py --count 50
python scripts/check_waymo_projection.py
```

Then run VGGT and score it exactly as for nuScenes, with the Waymo config:

```bash
PYTORCH_ENABLE_MPS_FALLBACK=1 python scripts/extract_features.py --config configs/experiments/vggt_waymo_val.yaml
python scripts/run_benchmark.py --config configs/experiments/vggt_waymo_val.yaml
python scripts/eval_uncertainty.py --config configs/experiments/vggt_waymo_val.yaml
python scripts/plot_confidence.py --config configs/experiments/vggt_waymo_val.yaml
```

Waymo's five cameras share one lens type (about 50° wide); there is no rear and no wide-angle
camera. Front cameras are 1920x1280 and side cameras 1920x886, so VGGT gets 518x350 and 518x238
inputs in one clip; the side images are centred on a white 518x350 canvas, as VGGT's own loader
does, and their ground truth is placed at the same offset (the padding is never scored).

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
