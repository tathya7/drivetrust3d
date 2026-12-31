# DriveTrust3D

Feed-forward 3D models such as VGGT and π3 turn camera images into depth, 3D points and camera
poses in one pass, and each pixel comes with a confidence. DriveTrust3D measures whether that
confidence can be trusted on driving data, checked against LiDAR on nuScenes and Waymo, and adds
a plug-in uncertainty module that tells a driving stack which pixels, poses and views to trust.

> Status: v1.1.0, released 2026-12-30. It holds the benchmark (tagged `v0.1`: two frozen backbones,
> VGGT-1B and Pi3X, on 170 nuScenes scenes and 50 Waymo segments) and the uncertainty module on
> top of it: a focal-length correction, a per-rig pixel calibrator, an error head on VGGT's own
> features and per-image checks, applied to a clip by one entry point. The module is compared with
> three published uncertainty methods and tested under one corrupted camera and as a filter. The
> `drivetrust3d` command runs it on a clip, and since v1.1 rescales it to a new rig from a few
> clips of that rig's LiDAR; try it in the browser:
> [huggingface.co/spaces/tathyab/drivetrust3d](https://huggingface.co/spaces/tathyab/drivetrust3d).
> The technical report's source is in `docs/report/`; its PDF is attached to the
> [v1.1.0 release](https://github.com/tathya7/drivetrust3d/releases/tag/v1.1.0).

## The uncertainty module

The module sits on a frozen backbone and uses only what a driving stack already has: its cameras'
calibration, LiDAR once per rig to fit the calibrator, and one metric depth scale per clip (from
LiDAR here, as throughout the benchmark). VGGT is the primary backbone; Pi3X checks
that the results carry over. Terms are as in v0.1 below: one depth scale per clip, shared by its
cameras; a pixel fails when its depth is off by a factor of 1.25 or more; AUROC 0.5 is chance.

**1. Correcting each camera's focal length removes the camera-wide scale error, with no LiDAR and
no training.** Each backbone reports the focal length it assumes. Multiplying each image's depth by
its true over predicted focal length before the shared scale is fitted
(`drivetrust3d/uncertainty/focal.py`) undoes the scale error of a misread lens, the cause of v0.1's
CAM_BACK finding. On the 170 nuScenes scenes:

| | failed, images only | failed, focal-corrected | AUROC, images only | AUROC, focal-corrected |
|---|---:|---:|---:|---:|
| VGGT, CAM_BACK | 55.5% | 27.0% | 0.53 | 0.66 |
| VGGT, all six cameras | 34.4% | 27.8% | 0.62 | 0.66 |
| Pi3X, CAM_BACK | 78.3% | 20.9% | 0.35 | 0.84 |
| Pi3X, all six cameras | 33.6% | 21.3% | 0.70 | 0.81 |

On Waymo it lowers VGGT's failure rate from 15.7% to 12.9% (its side cameras' scale offsets come
from focal errors too) and leaves Pi3X where it was (9.2% and 9.0%). Giving Pi3X the true
intrinsics as input instead (40 scenes, `scripts/known_intrinsics.py`) brings CAM_BACK to 18.8%
failed, against 21.2% for the correction on the same clips. The principle is known: Metric3D
rescales depth by focal length to a canonical camera. Every comparison below is made after this
correction, so no method can win just by learning that CAM_BACK is bad.

**2. A per-rig calibrator fixes calibration within slices, but does not narrow intervals.**
`drivetrust3d/uncertainty/calibrator.py` maps each pixel's confidence, predicted depth and camera
to error quantiles. It is fitted on half the scenes and scored on the other half, then the other
way round. Calibration error is the mean gap between claimed and actual coverage over the 10–90%
levels. For VGGT, focal-corrected:

- **Ranking:** on nuScenes, AUROC rises from 0.66 to 0.71 (0.74 on CAM_BACK). On Waymo, where one
  lens is shared, from 0.81 to 0.82.
- **Calibration by slice:** on nuScenes, calibration error falls from 0.135 to 0.051 at 20–40 m
  and from 0.065 to 0.023 at 1–10 m, and CAM_BACK's 90% intervals narrow from ×1.73 to ×1.62
  while still holding 90% of its LiDAR depths. On Waymo, error beyond 40 m falls from 0.143 to
  0.075.
- **Not fixed:** beyond 40 m on nuScenes, 90% intervals hold 67% of LiDAR depths (63% from
  confidence alone), and on moving objects 83% (84%). There the error is in the prediction, not in
  its uncertainty. The average interval is as wide as one shared by every pixel (×1.72 against
  ×1.73).
- **One fit per rig:** fitted on nuScenes and applied to Waymo, every method's 90% intervals hold
  96%, and the calibrator's calibration error (0.152) is worse than that of VGGT's confidence
  bins (0.129).

**3. Downstream: dropping the least-trusted pixels.** A driving stack would drop the pixels it
trusts least and use the rest (`scripts/downstream.py`). Failure rate of the kept pixels after
dropping 20%; dropping at random leaves it where "keep all" has it:

| | VGGT, nuScenes | VGGT, Waymo | Pi3X, nuScenes | Pi3X, Waymo |
|---|---:|---:|---:|---:|
| as is, keep all | 34.4% | 15.7% | 33.6% | 9.2% |
| as is, drop by the backbone's confidence | 32.2% | 10.3% | 28.2% | 3.2% |
| focal-corrected, keep all | 27.8% | 12.9% | 21.3% | 9.0% |
| focal-corrected, drop by the backbone's confidence | 25.3% | 7.4% | 13.4% | 3.2% |
| focal-corrected, drop by the calibrator | **22.6%** | 7.3% | 14.1% | 3.2% |
| focal-corrected, drop whole images by mean confidence | 23.5% | 9.5% | 18.7% | 8.7% |
| oracle: drop the pixels with the largest true error | 9.8% | 0.0% | 2.4% | 0.0% |

For VGGT on nuScenes, the correction and the calibrator take the kept pixels from 32.2% failed
(VGGT's own confidence) to 22.6%. Where one lens is shared (Waymo) or the backbone's confidence
already ranks well (Pi3X), the calibrator adds nothing over the backbone's confidence, and the
gain is the correction's. Dropping whole images comes close to dropping pixels at 10–20% for
VGGT on nuScenes and falls behind everywhere else. The oracle row is what a better score could
still buy.

**4. VGGT places the rear cameras facing the wrong way at night.** `scripts/score_poses.py`
compares each image's predicted camera orientation with the rig's calibration
(`drivetrust3d/uncertainty/rig.py`). Each clip is first rotated onto the rig by a fit that a
minority of misread cameras cannot pull, and the tilt that comes from assuming a centred principal
point is removed (2–3° on nuScenes; 5.5° on Waymo's side cameras, whose principal point sits about
200 px above the image centre). A driving stack knows its rig, so it never needs these poses within
one moment. But a camera placed facing the wrong way is one the model misread, and across moments,
without odometry, the poses are what the stack would use.
Share of images more than 30° off the rig (more than 90° off in brackets):

| | day | night | night, CAM_BACK |
|---|---:|---:|---:|
| VGGT, nuScenes | 1.7% (0.6%) | 25.5% (14.3%) | 64.8% (46.4%) |
| Pi3X, nuScenes | 0.0% (0.0%) | 2.5% (1.3%) | 2.4% (1.7%) |
| VGGT, Waymo | 0.6% (0.0%) | 10.1% (3.8%) | – |
| Pi3X, Waymo | 0.0% (0.0%) | 2.1% (1.4%) | – |

By day VGGT's orientations are good (median 2.5° on nuScenes). At night it turns CAM_BACK more
than 90° in 46% of nuScenes clips, and the two side-rear cameras in 16–19%. Pi3X, on the same
night images, is more than 30° off on 2.5%. The depth benchmark cannot see this, because depth
is scored in each camera's own frame. VGGT's mean confidence over an image flags the images more
than 30° off with AUROC 0.81 on nuScenes and 0.95 on Waymo. Much of that is night itself: within
the night scenes it is 0.71 on nuScenes (0.91 on Waymo).

**5. One call per clip.** `TrustModule` (`drivetrust3d/uncertainty/module.py`) puts the pieces
together. It is fitted once per backbone and rig (`scripts/fit_module.py`, one JSON file of about
100 KB), then applied to a clip's backbone output with the rig's intrinsics and extrinsics and the
clip's scale:

```python
from drivetrust3d.uncertainty import TrustModule

module = TrustModule.load("outputs/models/vggt_nuscenes.json")
trust = module.apply(output, K, channels, scale, cam_to_rig=extrinsics, steps=steps)
```

It returns focal-corrected depth in metres with a 90% interval per pixel. Per image it returns the
lens check, the rig check, the mean confidence ranked against the calibration images, and a flag.
An image is flagged when it is less confident than 10% of the calibration images, or turned more
than 30° off the rig. Given VGGT's tokens (`tokens=`, as for the error head), a third check flags
an image whose last-layer features are less like the first image's than those of 10% of the same
camera's calibration images; point 8 shows what it is for. `scripts/check_module.py` fits the
module on half the scenes and applies it to every cached clip of the other half, then the other way
round. All 141M LiDAR pixels of the four benchmarks get the same 90% bound as the evaluation above,
and the per-image checks match `score_poses.py` and `robustvggt.py`. Failure rate of the LiDAR
pixels in flagged images and in the rest (VGGT with all three checks, Pi3X with the first two):

| | images flagged | failed, flagged | failed, the rest | failed, all |
|---|---:|---:|---:|---:|
| VGGT, nuScenes | 22.4% (night 40.4%) | 42.0% | 23.3% | 27.8% |
| VGGT, Waymo | 17.0% (night 33.7%) | 28.0% | 9.8% | 12.9% |
| Pi3X, nuScenes | 10.8% (night 18.2%) | 34.1% | 19.8% | 21.3% |
| Pi3X, Waymo | 12.0% (night 14.2%) | 11.0% | 8.8% | 9.0% |

For VGGT the flags pick out the night images it misreads. Dropping them leaves 23.3% failed on
nuScenes, close to dropping 20% of pixels by the calibrator (22.6%). The similarity check adds
flags (nuScenes 19.5% of images flagged without it, Waymo 11.8%) on images that fail more often
than the rest, though less often than those the other two checks flag. For Pi3X, flagged images are
worse only at night. By day they are better than the rest (nuScenes 7.9% against 11.8%, Waymo
4.5% against 5.9%). A fixed share of least-confident images is the wrong rule for Pi3X.

**6. An error head on VGGT's own features finds the failures that its confidence misses, and
carries over to Waymo.** A small network (`drivetrust3d/uncertainty/head.py`, 0.7M parameters)
reads VGGT's last-layer patch tokens at each pixel, with the pixel's confidence, depth and position
in the image, and predicts quantiles of its depth error. VGGT stays frozen: its tokens are computed
once per clip and cached (`scripts/cache_tokens.py`, 19 MB per nuScenes clip). The head has no
camera input, so nothing in it belongs to one rig. The calibrator then turns the head's 90%
quantile, in place of VGGT's confidence, into intervals per depth band and camera.

`scripts/train_head.py` scores the head as the module would be used: each half of the scenes is
scored by a module fitted on the other half alone. There the head trains on 3 of every 5 scenes,
stops when its loss on the 4th stops falling, and its calibrator is fitted on the 5th; no scored
scene reaches any of them. VGGT, focal-corrected, 170 nuScenes scenes:

| | AUROC | 90% coverage | 90% bound, log space | failed after dropping 20% | after dropping 50% |
|---|---:|---:|---:|---:|---:|
| calibrator (the module without a head) | 0.710 | 89.9% | 0.504 | 22.6% | 15.3% |
| head on the pixel's own inputs, no tokens | 0.769 | 88.5% | 0.473 | 21.7% | 10.3% |
| head on VGGT's tokens | **0.830** | 89.0% | 0.453 | **18.9%** | **7.2%** |
| oracle: drop the pixels with the largest true error | | | | 9.8% | 0.0% |

- **Where it holds:** both halves (0.830 and 0.831) and 167 of the 170 scenes. By day AUROC goes
  from 0.67 to 0.85, at night from 0.71 to 0.79, on CAM_BACK from 0.74 to 0.84, on moving objects
  from 0.63 to 0.75 (their 90% coverage from 82.7% to 86.0%), and away from LiDAR returns seen
  past a nearer object's edge (see "What was checked" below) from 0.72 to 0.83.
- **Intervals:** the mean 90% bound in log space is 10.1% smaller, at 89.0% coverage. The head
  narrows easy pixels' intervals and widens hard ones', so the mean interval factor barely moves
  (×1.70 against ×1.72).
- **Not fixed:** beyond 40 m, 90% intervals still hold 69% of LiDAR depths (67%).
- **What the tokens add:** about half the gain needs no tokens (a continuous score and the
  pixel's position in the image). Giving the head the camera as an input adds nothing (0.829).

**Across rigs:** applied to Waymo with nothing refitted, the two nuScenes heads still rank pixels
(AUROC 0.837 and 0.844), but their intervals hold 95–96% instead of 90% (calibration error
0.15–0.20), as the calibrator's did in point 2. With the calibrator refitted on Waymo (fitted on
half its segments, scored on the other, both ways) they reach 0.840 and 0.842 against 0.818 for
Waymo's own calibrator, at 89.1–89.4% coverage and calibration error 0.005, though no narrower.
Dropping half the pixels leaves 1.8–1.9% failed against 2.8%. That beats a head trained on
Waymo's own segments (0.832; 15 training segments per half). The head without tokens does not
carry over (0.788, below Waymo's calibrator). So the module has one head per backbone and one
calibrator per rig. On Waymo the gain is small: VGGT's confidence already ranks well there (0.81).

**How much LiDAR a new rig needs:** `train_head.py --budget` fits the Waymo calibrator on only k of
the other half's segments (every single segment, and 25 random draws of 2, 5 and 10), each fit
scored on the held-out half, for both nuScenes heads. Two ways to use those segments: refit the
calibrator from scratch, or keep the head's nuScenes calibrator and rescale it, with one factor per
interval level (nine numbers) fitted so that each level covers its share of the new segments.
- **Rescaling needs little LiDAR.** With one segment (8 LiDAR sweeps), the intervals hold 88.5%
  on average and keep the head's ranking (AUROC 0.834), against 95.7–96.4% with nothing fitted.
  With 10 segments (80 sweeps, about 3 minutes of driving) they hold 89.7%, and the worst of 100
  fits holds 84.5%.
- **Refitting from scratch needs more.** With one segment the refitted calibrator holds 83.8% and
  ranks worse (AUROC 0.790); with 10, 88.2% and as well (0.835). Only with all 25 segments does it
  rank clearly better than the rescaled one (0.842 against 0.834), at 89.2% against 90.0%.
- **Which segment matters.** With one segment, 10% of fits hold less than 82.9% and the worst
  66.6%. Coverage follows how hard the calibration segment is (correlation 0.69 with its own 90%
  error): the worst segment is one where VGGT is unusually accurate (2.1% of pixels failed, against
  12.9% overall), and it teaches too small a factor.
- **Night stays under-covered** by 2–4 points with either method (rescaled with 10 segments: 87.7%
  at night, 90.9% by day): one factor per level cannot learn that night is worse on this rig.

So the calibrator does not have to be refitted on a new rig: rescaled on about 10 segments of its
LiDAR, it holds close to 90% and keeps the ranking the head brought. `drivetrust3d rescale` does
this from a rig's clips (Running the module on a clip). A rig with a different camera layout than
nuScenes and Waymo is untested.

![Coverage and AUROC of the nuScenes error head on held-out Waymo segments against the number of Waymo segments whose LiDAR fitted the calibrator, for its nuScenes calibrator rescaled, a calibrator refitted, and VGGT's confidence with a calibrator refitted](docs/figures/lidar_budget.png)

**More data:** trained on 1/8, 1/4 and 1/2 of their training scenes (two disjoint subsets each),
the nuScenes heads reach AUROC 0.807, 0.811, 0.821 and, with all 51 scenes, 0.830: about +0.01
per doubling. Most of the gain over the calibrator is there with 7 scenes.

**The module ships** one head trained on 102 of the 170 scenes, stopped on 17, with its calibrator
fitted on the other 51 (`train_head.py --ship`; `outputs/models/vggt_nuscenes_head.json`, 2.8 MB
with the head). On the 17 stopping scenes, which no calibrator saw, it reaches AUROC 0.852 against
0.824 for the half-trained heads on the same pixels and 0.704 for the calibrator, at 88.7%
coverage (87.3%; calibrator 89.0%). That is slightly optimistic, since the head chose its epoch on
these scenes. On Waymo it does no better than the half-trained heads (0.835 with the calibrator
refitted, against 0.836 to 0.842 for six half-trained heads from three training runs, point 7):
more nuScenes helps on nuScenes but not on a new rig. The shipped head is one training run. The
Waymo module (`vggt_waymo_head.json`) is the same head with a calibrator fitted on all 50 segments.
`check_module.py --head-run` loads the saved module and applies it clip by clip: 99.9998% of the
stopping scenes' LiDAR pixels get the evaluation's 90% bound, and coverage, width and AUROC match.
With a head, the module also needs the backbone's tokens:

```python
output, tokens = backbone.predict_with_tokens(clip.images)
module = TrustModule.load("outputs/models/vggt_nuscenes_head.json")
trust = module.apply(output, K, channels, scale, cam_to_rig=extrinsics, steps=steps, tokens=tokens)
```

**7. Against three published uncertainty methods, the head ranks failures best on every nuScenes
slice in each of three training runs, but only just ahead of Trust3R's evidential head on the same
features.** Each method was adapted to depth on VGGT (`drivetrust3d/baselines/`; Trust3R in
`drivetrust3d/uncertainty/head.py`):

- **Trust3R** ([arXiv 2605.19539](https://arxiv.org/abs/2605.19539)) trains an evidential head. Here
  it is the error head's network with Trust3R's output (a Normal-Inverse-Gamma prior), its loss and
  evidence weight, and its default score (the epistemic variance), through the same calibrator.
  Trust3R's head also corrects the depth. The benchmark scores VGGT's own depth, so that part is
  left out. It trains with this repository's protocol, not the paper's optimiser settings.
- **ReVar3R** ([arXiv 2610.07883](https://arxiv.org/abs/2610.07883)) reruns the model on perturbed
  inputs. Here VGGT runs 4 more times with a different first view and 4 more with photometric
  jitter, and each pixel gets the spread of its depth across the runs. ReVar3R-EQ fuses both
  spreads with VGGT's confidence. It costs 8 extra passes per clip (38 s on an M-series Mac), so it
  ran on every fifth scene: 34 nuScenes scenes (half at night) and 10 Waymo segments.
- **RobustVGGT** ([arXiv 2512.04012](https://arxiv.org/abs/2512.04012)) rejects views whose
  last-layer features differ from the first view's. It scores images, not pixels. Its attention
  score needs another VGGT pass with hooks and is left out; the feature score follows its code.

Every method is scored on scenes it was not fitted on, as in point 6
(`scripts/compare_baselines.py`). VGGT, focal-corrected, nuScenes, the first training run of each
head (three runs below):

| | AUROC | moving objects | night | rain | 40–80 m | failed after dropping 50% |
|---|---:|---:|---:|---:|---:|---:|
| VGGT's confidence | 0.657 | 0.624 | 0.672 | 0.664 | 0.649 | 17.5% |
| calibrator | 0.709 | 0.630 | 0.708 | 0.705 | 0.673 | 15.3% |
| Trust3R + calibrator | 0.824 | 0.744 | 0.782 | 0.793 | 0.772 | 7.5% |
| error head + calibrator | **0.830** | **0.748** | **0.790** | **0.803** | **0.784** | **7.2%** |
| *on ReVar3R's 34 scenes:* | | | | | | |
| calibrator | 0.709 | 0.633 | 0.710 | 0.682 | 0.665 | 15.1% |
| ReVar3R, view-order spread | 0.677 | 0.722 | 0.633 | 0.607 | 0.605 | 17.2% |
| ReVar3R, photometric spread | 0.726 | 0.732 | 0.701 | 0.684 | 0.591 | 14.2% |
| ReVar3R-EQ | 0.688 | 0.699 | 0.681 | 0.670 | 0.583 | 16.7% |
| Trust3R + calibrator | 0.824 | 0.749 | 0.770 | 0.771 | 0.783 | 7.2% |
| error head + calibrator | **0.832** | **0.763** | **0.782** | **0.779** | **0.788** | **7.1%** |

- **Trust3R:** the gap is small but holds across scenes and training runs. Both heads were
  trained three times (seeds 0, 1, 2: the initial weights and the order of batches; the scenes
  each half trains, stops and calibrates on stay fixed; `scripts/compare_seeds.py`). On nuScenes
  the head leads in every run on every slice: overall 0.832 against 0.825 on average, and its
  worst run (0.830) is above Trust3R's best (0.826). Resampling whole scenes within each run
  (`scripts/compare_paired.py`), the lead overall is 0.005 to 0.009, every 95% interval above zero
  (ahead on 106 to 128 of 170 scenes), and the same holds at night, in rain, on CAM_BACK and at
  40–80 m. Moving objects move most between runs (the head 0.748 to 0.767, Trust3R 0.727 to
  0.746). There the head leads by 0.016 on average: by 0.004 in the first run, whose interval
  includes zero (−0.009 to +0.017), and by 0.024 and 0.021 in the other two, whose intervals do
  not. On Waymo, with the calibrator refitted, there are six pairs (two nuScenes halves, three
  runs). The head leads overall in five, four of them beyond the interval (0.839 against 0.833 on
  average); in the third run the two are level (+0.003 and −0.002, both intervals include zero).
  On Waymo's moving objects it leads in four of six pairs, one of them beyond the interval. The
  gain over the calibrator comes from reading VGGT's tokens at each pixel and calibrating per rig;
  which of the two losses trains the head matters little.
- **Calibration** is the calibrator's for both: over the three runs their 90% intervals hold
  89.05% and 88.85% of LiDAR depths on average, with calibration error 0.008 to 0.010 and 0.006
  to 0.010. The head's intervals are slightly narrower (log width 0.452 against 0.459).
- **ReVar3R:** its photometric spread ranks failures better than VGGT's confidence and the
  calibrator, most of all on moving objects (0.73 against 0.63–0.65), but 0.1 below the head at 8
  times the compute. On ReVar3R's 34 scenes both heads stay above it on moving objects in all
  three runs (the head 0.763 to 0.792, Trust3R 0.739 to 0.771). Fusing (EQ) does worse than the
  photometric spread alone, since it averages in two weaker scores. On Waymo's 10 segments,
  where VGGT's confidence already ranks well, the photometric spread falls below it (0.837
  against 0.845; the head 0.870 and 0.875).
- **RobustVGGT:** as a filter for depth it does not help. Dropping the 20% of images it trusts
  least leaves 26.2% of LiDAR pixels failed, against 23.4% by VGGT's mean confidence and 22.6% by
  the head's mean bound (27.8% keeping all). At its threshold it rejects 44% of nuScenes images,
  and their pixels fail about as often as the kept ones' (28.7% against 27.0%): a rig's cameras
  see different things, which it reads as unrelated views. It does find the images VGGT turns more
  than 30° off the rig (point 4). At night on nuScenes it ranks them with AUROC 0.87, against 0.71
  for VGGT's confidence (Waymo, night: 0.94 against 0.91). The module's rig check finds those
  images exactly when the rig's extrinsics are known; without them, this score would be the better
  flag. Its raw similarity, ranked per camera, is now one of the module's checks (point 8).

**8. When one camera fails, the module widens its intervals for faults VGGT can see. A sharp image
of the wrong place keeps narrow intervals, and a check of its features against the first image's
flags it.** `scripts/stress_test.py` corrupts one camera image in each of 68 clips, two from each
of 34 nuScenes scenes (every fifth scene, half at night), in five ways (`drivetrust3d/corrupt/`):
Gaussian noise and blur at ImageNet-C's middle severity, a black frame, an outlier view (the same
camera's image from another scene of the same light), or the image left out. The first image,
where VGGT sets the world frame, is never corrupted. VGGT runs again on each clip, and modules
fitted on the other half of the scenes score it; rerun clean, the clips reproduce the cached depth
exactly. On the corrupted image (the head is the error head with its calibrator; flagged by
confidence or the rig check alone, and with the similarity check below):

| fault | failed | coverage, head | coverage, calibrator | log width, head | flagged, confidence or rig | flagged, with similarity |
|---|---:|---:|---:|---:|---:|---:|
| none (the same image, clean) | 27.2% | 90.1% | 90.8% | 0.457 | 23.5% | 29.4% |
| noise | 41.8% | 84.3% | 85.6% | 0.546 | 48.5% | 55.9% |
| blur | 53.7% | 78.8% | 72.7% | 0.773 | 64.7% | 73.5% |
| black frame | 99.3% | 4.7% | 2.9% | 1.506 | 100% | 100% |
| outlier view | 63.7% | 55.7% | 64.5% | 0.504 | 75.0% | 95.6% |

- **Noise and blur** lower VGGT's confidence, and the head widens its intervals (a typical
  interval of ×1.58 becomes ×1.73 and ×2.17), though by less than the error grows: coverage falls
  to 84% and 79%. Under blur the head keeps more coverage than the calibrator alone (79% against
  73%). The flag marks 56% of the noisy images and 74% of the blurred ones, against 30–31% of the
  clips' other images.
- **A black frame** is flagged every time. Its depth is all wrong (99% of LiDAR pixels fail) and
  no interval covers it, but a stack that heeds the flag does not use it.
- **An outlier view** gets past the intervals. VGGT is about as confident on the wrong image as on
  the right one, and so is the head: its intervals barely widen (×1.66), 64% of the depth fails,
  and the intervals hold 56% of it. Ranked against the clip's other images (the first left out),
  the module's mean bound finds the outlier at chance (AUROC 0.50). VGGT places three in four off
  the rig, where the rig check catches them (AUROC 0.80); the rest keep narrow intervals and,
  before this check, went unflagged. RobustVGGT's feature score finds them best (AUROC 0.97), but as
  its code applies it (min-max across the clip, threshold 0.4) it would also reject half the clean
  images (51%). So the module now uses the same score differently: each image's raw feature
  similarity with the first image, ranked against the same camera's calibration images (a back
  camera is typically far less like the front one than a side camera is), and flagged below 10%,
  the share of the confidence check. It finds the outliers with AUROC 0.96 and, with the other
  checks, flags 96% of them, while flagging 29% of the other images in those clips (28% before). It
  reads the tokens the head already reads, so it costs no extra pass.
- **The other cameras** change little when one image is corrupted or left out. 28.3% of their
  LiDAR pixels fail when clean and 28.7% with one camera dropped (the head's coverage 88.4% both),
  so the module runs on a clip missing a camera. A black frame disturbs them most (34.4% fail);
  there the head's intervals hold 85.7% of their depth and the calibrator's 90.5%.
- **The cost** of the similarity check is more flags on clean images: here 29% of them, against
  23% with confidence and the rig alone (over all scenes, point 5).

`scripts/stress_test.py --figures CLIP_ID ...` draws a clip under each fault
(`drivetrust3d/viz.py`): each camera's image above the module's 90% interval, the LiDAR returns
where the depth is off by 1.25× or more, and each flagged image with its reason.

### Limitations of the module

- The calibrator does not hold across rigs as it is. Rescaled on about 10 segments of a new
  rig's LiDAR it holds close to 90% on Waymo, though 2–4 points under at night (point 6), and
  `drivetrust3d rescale` does it for any rig; other rigs are untested.
- The downstream test scores the depth a stack keeps; it does not measure what dropping pixels
  does to planning.
- The pose check covers one moment per clip. Whether the night orientation errors also corrupt
  ego-motion across moments is untested: the four-moment clips (v0.1, finding 7) are all daytime.
- The module needs one metric scale per clip. Here it comes from LiDAR, as in the benchmark; a
  scale from another source has other errors, which the intervals were not fitted on.
- Intervals are fitted on LiDAR pixels between 1 and 80 m. Sky and farther surfaces get intervals
  that nothing has checked.
- The flag thresholds (10% least confident, 30° off the rig, 10% least like the first image) were
  set by hand, not tuned. The similarity share copies the confidence one and was fixed before the
  stress test was rerun with it.
- The error head is trained for VGGT only; Pi3X exposes no tokens here yet. Three training runs
  of the half-trained head and of Trust3R show how much training alone moves them: up to 0.003
  AUROC overall, up to 0.02 on moving objects. The shipped head, the learning curve's heads and
  Waymo's own head are one run each.
- The head transfers to Waymo, one other rig with one lens shared by its cameras. Whether a head
  trained on several rigs carries over better is untested.
- The baselines are adaptations: Trust3R without its depth correction and with this repository's
  training protocol, ReVar3R on a fifth of the scenes, and RobustVGGT without its attention score.
- The stress tests corrupt one camera at a time, at one severity, in 68 nuScenes clips; faults in
  several cameras at once, and Waymo, are untested. An outlier view keeps narrow intervals; 4% of
  them also escape the flag. The similarity check compares each image with the first, and a fault
  in the first image itself is untested (the stress test never corrupts it).

## v0.1 findings

Each clip is one moment seen by every camera of the car (6 on nuScenes, 5 on Waymo). Depth is
scored against LiDAR in 1–80 m. The models' depth has no metric scale, so it is aligned to LiDAR
first. The usual protocol fits a scale per image; a driving stack cannot refit each camera to
LiDAR, so the headline here fits **one scale per clip, shared by all its cameras**. A pixel
*fails* when its depth is off by a factor of 1.25 or more. AUROC measures how well the model's
own confidence picks out failed pixels: 0.5 is chance, below 0.5 the most confident pixels are
the most wrong.

| Data | Model | images | AbsRel, scale and shift per image | AbsRel, one scale per image | AbsRel, one scale per clip | failed, one scale per clip | AUROC, one scale per clip |
|---|---|---:|---:|---:|---:|---:|---:|
| nuScenes-mini, 10 scenes (3 night) | VGGT | 510 | 0.140 | 0.159 | 0.200 | 29.7% | 0.60 |
| | Pi3X | 510 | 0.104 | 0.112 | 0.169 | 28.5% | 0.71 |
| nuScenes trainval blob 1, 85 day scenes | VGGT | 4,098 | 0.128 | 0.166 | 0.203 | 27.0% | 0.57 |
| | Pi3X | 4,098 | 0.093 | 0.100 | 0.152 | 25.8% | 0.69 |
| nuScenes trainval blob 10, 85 night scenes | VGGT | 4,206 | 0.191 | 0.224 | 0.258 | 41.4% | 0.64 |
| | Pi3X | 4,206 | 0.166 | 0.187 | 0.238 | 41.1% | 0.66 |
| Waymo validation, 50 segments (19 night) | VGGT | 2,000 | 0.092 | 0.108 | 0.144 | 15.7% | 0.78 |
| | Pi3X | 2,000 | 0.072 | 0.079 | 0.090 | 9.2% | 0.87 |

**1. Per-image scoring hides much of the error a driving stack would see.** Sharing one scale
across the cameras raises AbsRel by 25–63% over a scale and shift per image, for both models on
every set.

**2. Both models are confidently wrong about nuScenes' wide-angle back camera.** CAM_BACK has an
89° lens; the other five cameras have 65°. With one scale per clip, CAM_BACK fails on 55% of its
pixels with VGGT and 78% with Pi3X (29% and 22% on the other five), and its error does not fall as
confidence rises (AUROC 0.53 and 0.35, over the 170 trainval scenes). On the other five cameras
the same confidences work (AUROC 0.65 and 0.81):

![Mean depth error per confidence percentile, CAM_BACK against the other five cameras, for VGGT and Pi3X on 170 nuScenes scenes](docs/figures/cam_back_confidence.png)

The error is a scale error over the whole camera: both models put CAM_BACK's depth too far
relative to the other cameras (its own best scale is 0.80–0.82 of the rig's for VGGT, 0.69–0.74
for Pi3X), so every pixel carries it, the confident ones included. Given CAM_BACK's own scale instead
of the shared one, it is an ordinary camera: 25% (VGGT) and 19% (Pi3X) of its pixels fail, and
Pi3X's AUROC there is 0.84. Per-pixel confidence cannot flag an error that is the same for every
pixel of a camera: intervals from either model's confidence that claim to hold 50% of CAM_BACK's
LiDAR depths hold 25% (VGGT) and 15% (Pi3X).

**3. Pi3X borrows the other cameras' lens; VGGT misreads this one camera.** The lens test
(`scripts/lens_test.py`, 40 day scenes) centre-crops one camera to narrow its field of view and
reruns the clip; `scripts/lens_alone.py` runs single cameras on their own:

![Field of view each model assumes against the true one, for CAM_BACK and CAM_FRONT cropped inside the clip and run alone](docs/figures/lens_fov.png)

- **Pi3X** reads CAM_BACK's 89° as 87° when it sees that camera alone, but as 71° inside the
  six-camera clip, pulled towards the other cameras' 65°. Cropped to 65°, CAM_BACK's problem
  disappears: depth scale 0.98 of the rig's (0.75 uncropped), AbsRel 0.107 (0.341) and AUROC 0.83
  (0.34). Narrowing CAM_FRONT to 35° produces the mirror error: Pi3X assumes 57°, puts the
  camera's depth 1.74× too near and its AUROC drops to 0.14. On Waymo, where all five cameras
  share one 50° lens, Pi3X's focal lengths are within 2%.
- **VGGT** follows the front camera's lens as it narrows (65°, 54°, 46°, 35° read as 67°, 55°,
  49°, 42°), but reads CAM_BACK 10–15° too narrow at every crop, and alone (80° for 89°).
  Cropped to 65°, CAM_BACK is still read as 50° and stays wrong (AbsRel 0.323). The crops also
  cut out the strip of the ego car's boot at the bottom of CAM_BACK, so the boot is not the cause
  either. This benchmark does not isolate what is.

**4. Elsewhere, Pi3X's confidence is far more useful than VGGT's.** Over the 170 trainval
scenes, Pi3X is more accurate and its confidence ranks failures better: on moving objects
(AbsRel 0.21 against 0.54; confidence-based 90% intervals cover 89% of LiDAR depths, against
83%), beyond 40 m (78% coverage, against 68%), and on Waymo (AUROC 0.87, against 0.78).

**5. Night is harder, and both models know it, but Pi3X misjudges every lens at night.**
Night raises AbsRel with one scale per clip by 27% (VGGT) and 57% (Pi3X) over the day scenes
(which also include Boston; the night scenes are all Singapore). Both models lower their
confidence at night: 8% (VGGT) and 5% (Pi3X) of night pixels reach their top 20% for confidence,
against 33% and 36% by day, and intervals from their confidence still cover 89–90% at night.
At night Pi3X overestimates every nuScenes camera's focal length (1.22× on the 65° cameras,
1.94× on CAM_BACK; about 1.0× and 1.4× by day). The shared scale absorbs a uniform error, but
CAM_BACK's AbsRel rises to 0.45. The same Singapore district (Queenstown) by day reads 0.97× (two
scenes in nuScenes-mini) against 1.21× at night, so the cause is darkness rather than place.
VGGT's focal lengths do not change at night.

**6. As intervals, neither confidence is sharper than none.** Mapped to intervals that cover
90% of LiDAR depths, either model's confidence gives intervals no narrower on average than one
interval shared by every pixel (nuScenes: ×1.75 against ×1.72 for VGGT, ×1.70 against ×1.67 for
Pi3X; Waymo: ×1.38 against ×1.35, ×1.24 against ×1.23). The confidence moves width towards
night, far range and moving objects rather than narrowing intervals overall.

**7. Seeing each camera at several moments does not fix it.** Each clip above is one moment.
On 20 day scenes, `scripts/temporal_check.py` gives the models four keyframes instead (1.5 s,
24 images), so they see every camera from four positions along the drive. The other five cameras
improve (AbsRel with a shared scale 0.174 to 0.154 for VGGT, 0.110 to 0.090 for Pi3X), but
CAM_BACK's lens and scale stay where they were: focal length 1.26× to 1.28× (VGGT) and 1.42× to
1.40× (Pi3X), own scale 0.78 both times (VGGT) and 0.74 to 0.76 (Pi3X) of the rig's. Pi3X's AUROC there stays
inverted (0.24 to 0.37 on these 20 clips). One scale holds across the 1.5 s: the shared scale moves
by 0.5–1.2% between moments.

Per-slice plots for each model, error against confidence and interval calibration (moving
objects, camera, night, rain, distance): VGGT
([error](docs/figures/vggt_nuscenes_confidence_vs_error.png),
[intervals](docs/figures/vggt_nuscenes_calibration.png)) and Pi3X
([error](docs/figures/pi3x_nuscenes_confidence_vs_error.png),
[intervals](docs/figures/pi3x_nuscenes_calibration.png)).

### What was checked

- **Ground truth.** LiDAR projection checked by overlay (`scripts/check_projection.py`) and, on
  Waymo, against Waymo's own rolling-shutter projection (1.4–1.8 px median at 1920 px wide).
  Denser multi-sweep ground truth disagrees with the current sweep on 3.0% (nuScenes) and 1.5%
  (Waymo) of held-out pixels, and the findings hold on it (below).
- **Pi3X wrapper.** Its preprocessing is pixel-identical to π3's own loader (a unit test). On a
  Mac (MPS) its depth matches CPU to 1e-6. π3 predicts a ray per pixel rather than intrinsics;
  the pinhole fitted to those rays is within 0.5 px median. Waymo's shorter side cameras are
  padded inside the clip; that changes their per-image AbsRel by 0.002 against running them
  alone.
- **Refactors.** Adding the second backbone changed no VGGT number: all three VGGT benchmarks
  were rerun and are identical.
- **The night lens error** was checked against location, as above.
- **Far-range edges.** Beyond 40 m, Pi3X's most confident pixels first looked as wrong as its
  least confident. Many are LiDAR returns seen past the edge of a nearer object: the LiDAR sits
  higher than the cameras and sees behind edges the camera cannot. At night, 53% of Pi3X's most
  confident tenth of far pixels have a LiDAR return at least 20% nearer within 4 px, against 10%
  of its least confident tenth (`scripts/check_edge_pixels.py`). Pi3X is right about the near
  object there and the ground truth is wrong. Without those pixels its far-range error still
  rises slightly at the most confident end (0.18 to 0.27 by day). CAM_BACK's most confident far
  pixels are rarely at edges (6–7%), and removing them leaves its AUROC unchanged.

### Limitations

- The CAM_BACK finding rests on one wide-angle camera on one rig (nuScenes). Waymo has no wide or
  rear camera; it serves as a same-lens control.
- nuScenes night and rain are Singapore only, and Waymo's validation split has one rain segment,
  so rain is barely tested.
- Sparse LiDAR is wrong at object edges (above) and on see-through surfaces: in Boston scenes
  0096 and 0097 it hits a chain-link fence about 4 m away while the models see the buildings
  behind it.
- Moving-object labels come from annotated 3D boxes.
- Neither nuScenes nor Waymo is in VGGT's training data. π3's paper lists no real-world driving
  dataset among its 15, but one is an unnamed internal dynamic-scene dataset, and Pi3X's
  training data is not documented.
- The VGGT-1B and Pi3X weights are CC-BY-NC-4.0: research use only.

## Denser ground truth

This was run with VGGT only. One LiDAR sweep leaves most pixels empty. Adding the sweeps from about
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

## Reproduce

After the setup and data steps below. On a Mac, run `export PYTORCH_ENABLE_MPS_FALLBACK=1` first.
Each experiment config names one backbone (`vggt` or `pi3x`) and one dataset (`nuscenes_mini`,
`nuscenes_trainval01`, `nuscenes_trainval10` or `waymo_val`). For one of them:

```bash
python scripts/extract_features.py --config configs/experiments/pi3x_nuscenes_mini.yaml
python scripts/run_benchmark.py --config configs/experiments/pi3x_nuscenes_mini.yaml
python scripts/plot_confidence.py --config configs/experiments/pi3x_nuscenes_mini.yaml
python scripts/eval_uncertainty.py --config configs/experiments/pi3x_nuscenes_mini.yaml
```

The nuScenes figures and numbers above pool the two trainval blobs; run the first two commands for
each blob's config, then:

```bash
python scripts/plot_confidence.py --config configs/experiments/pi3x_nuscenes_trainval01.yaml configs/experiments/pi3x_nuscenes_trainval10.yaml
python scripts/eval_uncertainty.py --config configs/experiments/pi3x_nuscenes_trainval01.yaml configs/experiments/pi3x_nuscenes_trainval10.yaml
python scripts/check_edge_pixels.py --config configs/experiments/pi3x_nuscenes_trainval01.yaml configs/experiments/pi3x_nuscenes_trainval10.yaml
```

The lens tests run the backbone again on 40 day scenes, about 1.5–2 hours per backbone on a
16 GB Mac for `lens_test.py` and a few minutes for `lens_alone.py`:

```bash
python scripts/lens_test.py --config configs/experiments/pi3x_nuscenes_trainval01.yaml
python scripts/lens_alone.py --config configs/experiments/pi3x_nuscenes_trainval01.yaml
```

The check with several moments uses its own configs and cache (`cache/t4`), one clip from the
middle of each of 20 scenes spread over blob 1; on a 16 GB Mac each 24-image clip takes 2–3
minutes:

```bash
python scripts/extract_features.py --config configs/experiments/pi3x_nuscenes_trainval01_t4.yaml --clips-per-scene 1 --scenes scene-0001 scene-0005 scene-0010 scene-0014 scene-0019 scene-0023 scene-0028 scene-0032 scene-0036 scene-0043 scene-0047 scene-0052 scene-0056 scene-0060 scene-0065 scene-0069 scene-0074 scene-0093 scene-0098 scene-0102
python scripts/run_benchmark.py --config configs/experiments/pi3x_nuscenes_trainval01_t4.yaml
python scripts/temporal_check.py --config configs/experiments/pi3x_nuscenes_trainval01_t4.yaml
```

Replace `pi3x` with `vggt` for the other backbone. With both done, `python scripts/plot_release.py`
redraws the two comparison figures.

For multi-sweep ground truth, use the `_ms` configs, such as `vggt_nuscenes_trainval01_ms.yaml`
or `vggt_waymo_val_ms.yaml`, in `run_benchmark.py` and the later steps. They reuse the cached
backbone outputs, so `extract_features.py` need not run again. The held-out check samples 30
clips:

```bash
python scripts/check_accumulated_gt.py --config configs/experiments/vggt_nuscenes_trainval01_ms.yaml
python scripts/check_accumulated_gt.py --config configs/experiments/vggt_waymo_val_ms.yaml
```

### The uncertainty module

The module's results reuse the cached backbone outputs and benchmarks above; none of these steps
runs a backbone. The focal correction is the `clip_scale_focal` alignment. The calibrator is scored
on nuScenes, on Waymo, and fitted on nuScenes and scored on Waymo:

```bash
python scripts/known_intrinsics.py --config configs/experiments/vggt_nuscenes_trainval01.yaml configs/experiments/vggt_nuscenes_trainval10.yaml
python scripts/eval_uncertainty.py --config configs/experiments/vggt_nuscenes_trainval01.yaml configs/experiments/vggt_nuscenes_trainval10.yaml --alignment clip_scale_focal
python scripts/eval_uncertainty.py --config configs/experiments/vggt_waymo_val.yaml --alignment clip_scale_focal
python scripts/eval_uncertainty.py --config configs/experiments/vggt_waymo_val.yaml --alignment clip_scale_focal --calibrate-on configs/experiments/vggt_nuscenes_trainval01.yaml configs/experiments/vggt_nuscenes_trainval10.yaml
```

The pose check reads each benchmark's cache and calibration (a few seconds per benchmark) and
writes `poses.csv` next to it; the downstream test needs it for every benchmark it pools:

```bash
python scripts/score_poses.py --config configs/experiments/vggt_nuscenes_trainval01.yaml
python scripts/score_poses.py --config configs/experiments/vggt_nuscenes_trainval10.yaml
python scripts/downstream.py --config configs/experiments/vggt_nuscenes_trainval01.yaml configs/experiments/vggt_nuscenes_trainval10.yaml
python scripts/score_poses.py --config configs/experiments/vggt_waymo_val.yaml
python scripts/downstream.py --config configs/experiments/vggt_waymo_val.yaml
```

The module is fitted once per backbone and rig into one JSON file, and checked against the
evaluation by applying it, fitted on half the scenes, to every cached clip of the other half (about
2–3 minutes and 6–7 GB of memory per benchmark). VGGT's similarity check needs its tokens, cached
below; until then its modules are fitted without it:

```bash
python scripts/fit_module.py --config configs/experiments/vggt_nuscenes_trainval01.yaml configs/experiments/vggt_nuscenes_trainval10.yaml --out outputs/models/vggt_nuscenes.json
python scripts/fit_module.py --config configs/experiments/vggt_waymo_val.yaml --out outputs/models/vggt_waymo.json
python scripts/check_module.py --config configs/experiments/vggt_nuscenes_trainval01.yaml configs/experiments/vggt_nuscenes_trainval10.yaml
python scripts/check_module.py --config configs/experiments/vggt_waymo_val.yaml
```

The error head needs VGGT's tokens for every cached clip (about 5 s per clip on an M-series Mac;
24 GB for the 170 nuScenes scenes, 7 GB for Waymo). The training script reads them from disk a few
clips at a time: the halves' evaluation of three heads takes about 21 minutes at 9.4 GB of memory,
the shipped head 14 minutes. Each image's feature similarity with the first (`robustvggt.py`)
comes from the same tokens. With it the VGGT modules get the similarity check, so they are fitted
and checked again, now reading the tokens (each check about 3 minutes):

```bash
python scripts/cache_tokens.py --config configs/experiments/vggt_nuscenes_trainval01.yaml
python scripts/cache_tokens.py --config configs/experiments/vggt_nuscenes_trainval10.yaml
python scripts/cache_tokens.py --config configs/experiments/vggt_waymo_val.yaml
python scripts/robustvggt.py --config configs/experiments/vggt_nuscenes_trainval01.yaml
python scripts/robustvggt.py --config configs/experiments/vggt_nuscenes_trainval10.yaml
python scripts/robustvggt.py --config configs/experiments/vggt_waymo_val.yaml
python scripts/fit_module.py --config configs/experiments/vggt_nuscenes_trainval01.yaml configs/experiments/vggt_nuscenes_trainval10.yaml --out outputs/models/vggt_nuscenes.json
python scripts/fit_module.py --config configs/experiments/vggt_waymo_val.yaml --out outputs/models/vggt_waymo.json
python scripts/check_module.py --config configs/experiments/vggt_nuscenes_trainval01.yaml configs/experiments/vggt_nuscenes_trainval10.yaml
python scripts/check_module.py --config configs/experiments/vggt_waymo_val.yaml
python scripts/train_head.py --config configs/experiments/vggt_nuscenes_trainval01.yaml configs/experiments/vggt_nuscenes_trainval10.yaml --out outputs/head/vggt_nuscenes
python scripts/train_head.py --config configs/experiments/vggt_waymo_val.yaml --out outputs/head/vggt_waymo
python scripts/train_head.py --config configs/experiments/vggt_waymo_val.yaml --heads-from outputs/head/vggt_nuscenes --out outputs/head/vggt_nuscenes_to_waymo
python scripts/check_module.py --config configs/experiments/vggt_nuscenes_trainval01.yaml configs/experiments/vggt_nuscenes_trainval10.yaml --head-run outputs/head/vggt_nuscenes
```

How much LiDAR a new rig needs (about 70 minutes on a Mac: 1,010 calibrator fits), and its figure:

```bash
python scripts/train_head.py --config configs/experiments/vggt_waymo_val.yaml --heads-from outputs/head/vggt_nuscenes --budget 1 2 5 10 25 --no-predictions --out outputs/head/lidar_budget_waymo
python scripts/plot_budget.py --results outputs/head/lidar_budget_waymo/results.json
```

The learning curve trains on one of k disjoint subsets of each half's training scenes (shares 0.5,
0.25 and 0.125; subsets 0 and 1):

```bash
python scripts/train_head.py --config configs/experiments/vggt_nuscenes_trainval01.yaml configs/experiments/vggt_nuscenes_trainval10.yaml --variants tokens "pixels only" --train-share 0.5 --train-subset 0 --no-predictions --out outputs/head/learning_curve/share0.5_subset0
```

The shipped modules, and the check of the saved nuScenes module:

```bash
python scripts/train_head.py --config configs/experiments/vggt_nuscenes_trainval01.yaml configs/experiments/vggt_nuscenes_trainval10.yaml --ship --module outputs/models/vggt_nuscenes_head.json --out outputs/head/vggt_nuscenes_ship
python scripts/train_head.py --config configs/experiments/vggt_waymo_val.yaml --heads-from outputs/head/vggt_nuscenes_ship --module outputs/models/vggt_waymo_head.json --out outputs/head/vggt_nuscenes_ship_to_waymo
python scripts/check_module.py --config configs/experiments/vggt_nuscenes_trainval01.yaml configs/experiments/vggt_nuscenes_trainval10.yaml --head-run outputs/head/vggt_nuscenes_ship
```

The baselines. Trust3R trains like the error head (about 17 minutes); ReVar3R reruns VGGT 8
times per clip (about 3.5 hours for its 44 scenes); RobustVGGT's scores were written above:

```bash
python scripts/train_head.py --config configs/experiments/vggt_nuscenes_trainval01.yaml configs/experiments/vggt_nuscenes_trainval10.yaml --variants "evidential (Trust3R)" --out outputs/head/trust3r_nuscenes
python scripts/train_head.py --config configs/experiments/vggt_waymo_val.yaml --heads-from outputs/head/trust3r_nuscenes --out outputs/head/trust3r_nuscenes_to_waymo
python scripts/revar3r.py --config configs/experiments/vggt_nuscenes_trainval01.yaml --every 5
python scripts/revar3r.py --config configs/experiments/vggt_nuscenes_trainval10.yaml --every 5
python scripts/revar3r.py --config configs/experiments/vggt_waymo_val.yaml --every 5
python scripts/compare_baselines.py --config configs/experiments/vggt_nuscenes_trainval01.yaml configs/experiments/vggt_nuscenes_trainval10.yaml --predictions outputs/head/vggt_nuscenes/predictions.npz outputs/head/trust3r_nuscenes/predictions.npz --out outputs/baselines/vggt_nuscenes
python scripts/compare_baselines.py --config configs/experiments/vggt_waymo_val.yaml --predictions outputs/head/vggt_nuscenes_to_waymo/predictions.npz outputs/head/vggt_nuscenes_ship_to_waymo/predictions.npz outputs/head/trust3r_nuscenes_to_waymo/predictions.npz --out outputs/baselines/vggt_waymo
python scripts/compare_paired.py --config configs/experiments/vggt_nuscenes_trainval01.yaml configs/experiments/vggt_nuscenes_trainval10.yaml --pair outputs/head/vggt_nuscenes/predictions.npz "head (tokens) + calibrator" outputs/head/trust3r_nuscenes/predictions.npz "head (evidential (Trust3R)) + calibrator" --out outputs/baselines/vggt_nuscenes
python scripts/compare_paired.py --config configs/experiments/vggt_waymo_val.yaml --pair outputs/head/vggt_nuscenes_to_waymo/predictions.npz "head (tokens, nuScenes half 0) + calibrator refitted here" outputs/head/trust3r_nuscenes_to_waymo/predictions.npz "head (evidential (Trust3R), nuScenes half 0) + calibrator refitted here" --pair outputs/head/vggt_nuscenes_to_waymo/predictions.npz "head (tokens, nuScenes half 1) + calibrator refitted here" outputs/head/trust3r_nuscenes_to_waymo/predictions.npz "head (evidential (Trust3R), nuScenes half 1) + calibrator refitted here" --out outputs/baselines/vggt_waymo
```

Two more training runs of the head and of Trust3R (seeds 1 and 2; about 1.5 hours for all
eight), then their spread and the paired comparison of each run:

```bash
for seed in 1 2; do
  python scripts/train_head.py --config configs/experiments/vggt_nuscenes_trainval01.yaml configs/experiments/vggt_nuscenes_trainval10.yaml --variants tokens --seed $seed --out outputs/head/seeds/tokens_seed$seed
  python scripts/train_head.py --config configs/experiments/vggt_nuscenes_trainval01.yaml configs/experiments/vggt_nuscenes_trainval10.yaml --variants "evidential (Trust3R)" --seed $seed --out outputs/head/seeds/trust3r_seed$seed
  python scripts/train_head.py --config configs/experiments/vggt_waymo_val.yaml --heads-from outputs/head/seeds/tokens_seed$seed --out outputs/head/seeds/tokens_seed${seed}_to_waymo
  python scripts/train_head.py --config configs/experiments/vggt_waymo_val.yaml --heads-from outputs/head/seeds/trust3r_seed$seed --out outputs/head/seeds/trust3r_seed${seed}_to_waymo
done
python scripts/compare_seeds.py --entry "error head" "head (tokens) + calibrator" outputs/head/vggt_nuscenes outputs/head/seeds/tokens_seed1 outputs/head/seeds/tokens_seed2 --entry "Trust3R" "head (evidential (Trust3R)) + calibrator" outputs/head/trust3r_nuscenes outputs/head/seeds/trust3r_seed1 outputs/head/seeds/trust3r_seed2 --diff "error head" "Trust3R" --out outputs/baselines/vggt_nuscenes_seeds
python scripts/compare_seeds.py --entry "error head, half 0" "head (tokens, nuScenes half 0) + calibrator refitted here" outputs/head/vggt_nuscenes_to_waymo outputs/head/seeds/tokens_seed1_to_waymo outputs/head/seeds/tokens_seed2_to_waymo --entry "error head, half 1" "head (tokens, nuScenes half 1) + calibrator refitted here" outputs/head/vggt_nuscenes_to_waymo outputs/head/seeds/tokens_seed1_to_waymo outputs/head/seeds/tokens_seed2_to_waymo --entry "Trust3R, half 0" "head (evidential (Trust3R), nuScenes half 0) + calibrator refitted here" outputs/head/trust3r_nuscenes_to_waymo outputs/head/seeds/trust3r_seed1_to_waymo outputs/head/seeds/trust3r_seed2_to_waymo --entry "Trust3R, half 1" "head (evidential (Trust3R), nuScenes half 1) + calibrator refitted here" outputs/head/trust3r_nuscenes_to_waymo outputs/head/seeds/trust3r_seed1_to_waymo outputs/head/seeds/trust3r_seed2_to_waymo --diff "error head, half 0" "Trust3R, half 0" --diff "error head, half 1" "Trust3R, half 1" --out outputs/baselines/vggt_waymo_seeds
python scripts/compare_paired.py --config configs/experiments/vggt_nuscenes_trainval01.yaml configs/experiments/vggt_nuscenes_trainval10.yaml --pair outputs/head/vggt_nuscenes/predictions.npz "head (tokens) + calibrator" outputs/head/trust3r_nuscenes/predictions.npz "head (evidential (Trust3R)) + calibrator" --pair outputs/head/seeds/tokens_seed1/predictions.npz "head (tokens) + calibrator" outputs/head/seeds/trust3r_seed1/predictions.npz "head (evidential (Trust3R)) + calibrator" --pair outputs/head/seeds/tokens_seed2/predictions.npz "head (tokens) + calibrator" outputs/head/seeds/trust3r_seed2/predictions.npz "head (evidential (Trust3R)) + calibrator" --out outputs/baselines/vggt_nuscenes_seeds
python scripts/compare_paired.py --config configs/experiments/vggt_waymo_val.yaml --pair outputs/head/vggt_nuscenes_to_waymo/predictions.npz "head (tokens, nuScenes half 0) + calibrator refitted here" outputs/head/trust3r_nuscenes_to_waymo/predictions.npz "head (evidential (Trust3R), nuScenes half 0) + calibrator refitted here" --pair outputs/head/vggt_nuscenes_to_waymo/predictions.npz "head (tokens, nuScenes half 1) + calibrator refitted here" outputs/head/trust3r_nuscenes_to_waymo/predictions.npz "head (evidential (Trust3R), nuScenes half 1) + calibrator refitted here" --pair outputs/head/seeds/tokens_seed1_to_waymo/predictions.npz "head (tokens, nuScenes half 0) + calibrator refitted here" outputs/head/seeds/trust3r_seed1_to_waymo/predictions.npz "head (evidential (Trust3R), nuScenes half 0) + calibrator refitted here" --pair outputs/head/seeds/tokens_seed1_to_waymo/predictions.npz "head (tokens, nuScenes half 1) + calibrator refitted here" outputs/head/seeds/trust3r_seed1_to_waymo/predictions.npz "head (evidential (Trust3R), nuScenes half 1) + calibrator refitted here" --pair outputs/head/seeds/tokens_seed2_to_waymo/predictions.npz "head (tokens, nuScenes half 0) + calibrator refitted here" outputs/head/seeds/trust3r_seed2_to_waymo/predictions.npz "head (evidential (Trust3R), nuScenes half 0) + calibrator refitted here" --pair outputs/head/seeds/tokens_seed2_to_waymo/predictions.npz "head (tokens, nuScenes half 1) + calibrator refitted here" outputs/head/seeds/trust3r_seed2_to_waymo/predictions.npz "head (evidential (Trust3R), nuScenes half 1) + calibrator refitted here" --out outputs/baselines/vggt_waymo_seeds
```

The stress tests rerun VGGT six times per clip (68 clips in about an hour, 14 GB of memory at
most; a stopped run resumes), then draw two clips under each fault:

```bash
python scripts/stress_test.py --config configs/experiments/vggt_nuscenes_trainval01.yaml configs/experiments/vggt_nuscenes_trainval10.yaml --head-run outputs/head/vggt_nuscenes --every 5 --clips-per-scene 2 --out outputs/stress/vggt_nuscenes
python scripts/stress_test.py --config configs/experiments/vggt_nuscenes_trainval01.yaml configs/experiments/vggt_nuscenes_trainval10.yaml --head-run outputs/head/vggt_nuscenes --every 5 --clips-per-scene 2 --out outputs/stress/vggt_nuscenes --figures scene-1075_025 scene-0036_010
```

Replace `vggt` with `pi3x` for the other backbone (all but the error head, the baselines and the
stress tests). Pi3X given the true intrinsics runs the
backbone again, on all clips of 20 day and 20 night scenes, with its own configs and cache
(`cache/known_k`):

```bash
python scripts/extract_features.py --config configs/experiments/pi3x_nuscenes_trainval01_known_k.yaml --scenes scene-0001 scene-0005 scene-0010 scene-0014 scene-0019 scene-0023 scene-0028 scene-0032 scene-0036 scene-0043 scene-0047 scene-0052 scene-0056 scene-0060 scene-0065 scene-0069 scene-0074 scene-0093 scene-0098 scene-0102
python scripts/extract_features.py --config configs/experiments/pi3x_nuscenes_trainval10_known_k.yaml --scenes scene-1007 scene-1011 scene-1016 scene-1020 scene-1025 scene-1047 scene-1052 scene-1056 scene-1060 scene-1065 scene-1069 scene-1074 scene-1078 scene-1082 scene-1087 scene-1091 scene-1096 scene-1100 scene-1106 scene-1110
python scripts/run_benchmark.py --config configs/experiments/pi3x_nuscenes_trainval01_known_k.yaml
python scripts/run_benchmark.py --config configs/experiments/pi3x_nuscenes_trainval10_known_k.yaml
python scripts/known_intrinsics.py --config configs/experiments/pi3x_nuscenes_trainval01.yaml configs/experiments/pi3x_nuscenes_trainval10.yaml --known-k configs/experiments/pi3x_nuscenes_trainval01_known_k.yaml configs/experiments/pi3x_nuscenes_trainval10_known_k.yaml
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

Then run a backbone and score it exactly as for nuScenes, with a Waymo config such as
`configs/experiments/pi3x_waymo_val.yaml` (see Reproduce above).

Waymo's five cameras share one lens type (about 50° wide); there is no rear and no wide-angle
camera. Front cameras are 1920x1280 and side cameras 1920x886, so one clip mixes two image sizes (VGGT
518x350 and 518x238; Pi3X 616x406 and 616x280). The side images are centred on a white canvas of
the larger size, as VGGT's own loader does, and their ground truth is placed at the same offset
(the padding is never scored).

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

## Running the backbones

Install PyTorch and both backbones (each pinned to a tested commit), then extract one clip with
each:

```bash
uv pip install -e ".[vggt,pi3]"
python scripts/extract_features.py --config configs/experiments/vggt_nuscenes_mini.yaml --max-clips 1
python scripts/extract_features.py --config configs/experiments/pi3x_nuscenes_mini.yaml --max-clips 1
```

The first run of each downloads its weights (VGGT-1B about 5 GB, Pi3X about 4 GB). Each clip is
saved once to `cache/<backbone>/<dataset>/<scene>/<clip>.npz` with depth, native confidence,
world points, poses and intrinsics at the backbone's input resolution (on nuScenes, 518×294 for
VGGT and 672×378 for Pi3X), plus the config and git commit that produced it. Clips already cached
are skipped, so a stopped run resumes.

The two backbones report different things, so the wrappers convert them
(`drivetrust3d/backbones/`). For Pi3X, depth is the camera-frame z of its local points, the
confidence is its raw logit (its own sigmoid saturates and would tie the most confident pixels),
and the intrinsics are a pinhole fitted to the ray it predicts for each pixel.

On a 16 GB Mac, a clip of one moment × 6 cameras takes about 8 s with either backbone; 24-image
clips take 2–3 minutes, as memory runs short. `notebooks/kaggle_extract_vggt.ipynb` runs the
extraction on Kaggle's free T4.

## Running the module on a clip

The [demo](https://huggingface.co/spaces/tathyab/drivetrust3d) shows nuScenes examples and runs
your own images on a GPU, with nothing to install (`demo/space/`). The `drivetrust3d` command runs VGGT and the module on one moment of a camera rig. It needs the
VGGT install above and a module file. The nuScenes module is on the Hugging Face Hub
([tathyab/drivetrust3d](https://huggingface.co/tathyab/drivetrust3d)), and `--module hf:...`
downloads it; a module you fitted with the module's steps under Reproduce works the same from its
path. On nuScenes (mini is enough), the first command lists the scenes and the second runs one
keyframe:

```bash
cd ~/projects/DriveTrust3D
source .venv/bin/activate
drivetrust3d nuscenes --dataroot data/nuscenes --module hf:tathyab/drivetrust3d/vggt_nuscenes_head.json
drivetrust3d nuscenes --dataroot data/nuscenes --scene scene-0916 --keyframe 20 --module hf:tathyab/drivetrust3d/vggt_nuscenes_head.json
```

It uses the keyframe's calibration (focal correction, rig check) and its LiDAR (the clip's
metric scale), prints a verdict per camera and writes `trust.npz` (depth, 90% interval, flags),
`summary.json` and `trust.png` (the trust figure) to `outputs/demo/scene-0916_020/`:

```
Scale: 19.07 (from LiDAR); 0 of 6 images flagged
camera             90% interval  verdict
CAM_FRONT                 x1.56  ok
CAM_FRONT_RIGHT           x1.64  ok
...
```

The interval column is each image's median: the depth is within that factor of the truth 90% of
the time. Three of nuScenes-mini's scenes (scene-0061, scene-1077 and scene-1094) helped fit the
shipped module, and one more (scene-1100) chose its head's training epoch; the command says so
when it runs one of them, as their intervals there are optimistic.

Your own images of one moment work too, the front camera first, with a JSON file naming each
image's camera as the module knows them (for the nuScenes module, `CAM_FRONT` and so on):

```bash
drivetrust3d images front.jpg front_right.jpg back_right.jpg back.jpg back_left.jpg front_left.jpg --cameras cameras.json --module hf:tathyab/drivetrust3d/vggt_nuscenes_head.json --name mine
```

```json
{"channels": ["CAM_FRONT", "CAM_FRONT_RIGHT", "CAM_BACK_RIGHT", "CAM_BACK", "CAM_BACK_LEFT", "CAM_FRONT_LEFT"]}
```

Add `"intrinsics"` (one 3×3 matrix per image, at its own size) for the focal correction and
`"cam_to_rig"` (one 4×4 pose per image) for the rig check. Without LiDAR the module assumes its
rig's typical scale, the median over the clips it was fitted on: the depth is then relative (on
nuScenes, half the clips' scales are more than 1.25× from it), but the interval widths and the
flags hold. Give `--scale` if the metric scale is known. On a rig the module was not fitted on,
the intervals are not calibrated (point 2: one fit per rig): rescale it first.

### On another rig

`drivetrust3d rescale` adapts the module to another rig from a few of its clips with LiDAR (point
6: about 10 segments, 80 sweeps, are enough on Waymo). It runs VGGT and the module on them, fits
one factor per interval level so that each level covers its share of their LiDAR depths, and saves
the module with those factors and the rig's typical scale; the head and the image checks stay as
they are. Clips marked `"check": true` are held out, and it prints their coverage before and after:

```bash
drivetrust3d rescale --clips my_rig.json --module hf:tathyab/drivetrust3d/vggt_nuscenes_head.json --save outputs/models/my_rig.json
```

```json
{"clips": [
  {"images": ["0/front.jpg", "0/right.jpg", "0/left.jpg"], "channels": ["front", "right", "left"],
   "lidar": ["0/front.npy", "0/right.npy", "0/left.npy"]},
  {"images": ["1/front.jpg", "1/right.jpg", "1/left.jpg"], "channels": ["front", "right", "left"],
   "lidar": ["1/front.npy", "1/right.npy", "1/left.npy"], "check": true}
]}
```

Each `.npy` is one image's LiDAR depth at that moment, in metres at the image's own size (0 = no
return); paths are relative to the JSON file. Add `"intrinsics"` per clip as for `images`. Then
pass `--module outputs/models/my_rig.json` to the other commands. On a nuScenes or Waymo copy,
`--dataset` and `--dataroot` take the place of `--clips`:

```bash
drivetrust3d rescale --dataset waymo --dataroot data/waymo/v2.0.1/validation --fit 10 --check 10 --module hf:tathyab/drivetrust3d/vggt_nuscenes_head.json --save outputs/rescale/vggt_nuscenes_head_waymo10.json
```

This fits on the first 10 segments by name and checks on the next 10 (36 minutes on a Mac): the
nuScenes module's 90% intervals cover 94.7% of the held-out LiDAR as they are, and 89.0% rescaled
(their bounds × 0.73). Cameras the module never saw use its cells for all cameras pooled, so one
factor per level cannot learn that one camera of the new rig is worse than the others.

## Layout

```
configs/        one YAML per dataset and per experiment (backbone × dataset)
drivetrust3d/
  data/         dataset loaders (nuScenes, Waymo v2) and the clip sampler
  gt/           LiDAR projection (with Waymo's rolling shutter), multi-sweep densification, motion labels
  backbones/    thin frozen wrappers: VGGT, π3 and Pi3X
  cache/        backbone outputs and VGGT's patch tokens, written once per clip
  eval/         alignment, depth and uncertainty metrics, pixel and view selection, slicing, plot style
  uncertainty/  the module: one entry point (TrustModule), focal-length correction, per-rig calibrator,
                error head on backbone tokens, rig check, interval methods
  baselines/    published methods to compare against: ReVar3R's perturbation spread, RobustVGGT's
                feature score (Trust3R's evidential output is an option of the error head)
  corrupt/      stress tests: one camera image noisy, blurred, black, from another scene, or left out
  viz.py        the trust figure: each camera's image above the module's interval map
  run.py, cli.py  one clip through VGGT and the module, and the `drivetrust3d` command around it
scripts/        command-line entry points
demo/space/     the Hugging Face Space (ZeroGPU): the app and the script that makes its nuScenes examples
docs/figures/   figures shown in this README
docs/report/    the technical report (LaTeX); its nuScenes figure and the PDF are built locally, never kept here
notebooks/      Kaggle runner for GPU extraction
tests/          unit tests on a synthetic nuScenes fixture
```

Rules: every script resumes per scene, every result is a config plus a commit hash, and the
backbones never train.

## Conventions

- Quaternions are `[w, x, y, z]`; a transform `a_to_b` maps points in frame `a` to frame `b`.
- Depth is camera-frame z (along the optical axis), not the range to the point.
- Pixel centres are at integer coordinates (OpenCV convention).

## Citing

If you use the benchmark or the module, cite them with `CITATION.cff` (GitHub's "Cite this repository"), and cite
the backbones you evaluate: [VGGT](https://github.com/facebookresearch/vggt) and
[π3](https://github.com/yyfz/Pi3).

## License

Code: MIT (see `LICENSE`). The VGGT-1B and Pi3X weights are CC-BY-NC-4.0 (π3's code is
BSD-3-Clause) and are downloaded separately; nuScenes and Waymo data are under their own
research-only terms and are never included in this repository. The nuScenes module on the
Hugging Face Hub was fitted on nuScenes, so it is released under nuScenes' licence, CC BY-NC-SA
4.0 (non-commercial), and is not endorsed by Motional.
