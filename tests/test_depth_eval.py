import numpy as np
import pytest

from drivetrust3d.eval.depth import (
    ALIGNMENTS,
    depth_metrics,
    evaluate_clip,
    fit_scale,
    fit_scale_shift,
    valid_mask,
)


def test_fit_scale_shift_recovers_exact_affine():
    gt = np.linspace(2, 60, 500)
    s, t = fit_scale_shift((gt - 3.0) / 25.0, gt)
    assert s == pytest.approx(25.0) and t == pytest.approx(3.0)


def test_fit_scale_ignores_a_few_outliers():
    gt = np.linspace(2, 60, 1001)
    pred = gt / 30.0
    pred[:10] *= 50  # 1% wild outliers
    assert fit_scale(pred, gt) == pytest.approx(30.0)


def test_depth_metrics_known_values():
    gt = np.array([10.0, 10.0, 10.0, 10.0])
    pred = np.array([10.0, 12.0, 8.0, 13.0])
    m = depth_metrics(pred, gt)
    assert m["abs_rel"] == pytest.approx((0 + 0.2 + 0.2 + 0.3) / 4)
    assert m["rmse"] == pytest.approx(np.sqrt((0 + 4 + 4 + 9) / 4))
    # Ratios 1.0, 1.2, 1.25, 1.3: the test is strict, so 10/8 = 1.25 fails and only two pass.
    assert m["delta1"] == pytest.approx(0.5)


def test_valid_mask_range():
    gt = np.array([0.0, 0.5, 1.0, 1.5, 80.0, 80.5])
    assert valid_mask(gt, 1.0, 80.0).tolist() == [False, False, False, True, True, False]


def test_evaluate_clip_alignments_differ_as_expected():
    rng = np.random.default_rng(0)
    gt = np.zeros((2, 8, 8))
    gt[:, ::2, ::2] = rng.uniform(5, 50, size=(2, 4, 4))
    pred = gt / 30.0
    pred[1] = gt[1] / 20.0  # camera 1 predicted at a different scale than camera 0
    pred[gt == 0] = 1.0  # predictions exist everywhere; only LiDAR pixels count

    rows = evaluate_clip(pred, gt)
    assert [r["n_pixels"] for r in rows] == [16, 16]
    for r in rows:  # per-frame alignment absorbs each camera's own scale exactly
        assert r["frame_scale/abs_rel"] == pytest.approx(0, abs=1e-12)
        assert r["frame_scale_shift/abs_rel"] == pytest.approx(0, abs=1e-9)
    # one shared scale cannot fit both cameras, so the clip alignment shows the inconsistency
    assert rows[0]["clip_scale/scale"] == rows[1]["clip_scale/scale"]
    assert rows[0]["clip_scale/abs_rel"] + rows[1]["clip_scale/abs_rel"] > 0.1


def test_evaluate_clip_frame_without_lidar():
    gt = np.zeros((2, 4, 4))
    gt[0, :2] = 10.0
    rows = evaluate_clip(np.ones((2, 4, 4)), gt)
    assert rows[1]["n_pixels"] == 0
    assert all(np.isnan(rows[1][f"{a}/abs_rel"]) for a in ALIGNMENTS)
    assert rows[0]["clip_scale/abs_rel"] == pytest.approx(0)


def test_scale_shift_beats_scale_only_with_outliers():
    """With more freedom, the scale-and-shift fit must not lose to the median scale on AbsRel."""
    rng = np.random.default_rng(1)
    gt = np.concatenate([rng.uniform(3, 10, 900), rng.uniform(40, 80, 100)])
    pred = (gt + rng.normal(0, 0.05, gt.size) * gt) / 30.0 + 0.1  # noisy, with an offset
    pred[:20] *= 4  # 2% edge pixels where the prediction is far off
    s, t = fit_scale_shift(pred, gt)
    shifted = depth_metrics(s * pred + t, gt)["abs_rel"]
    scaled = depth_metrics(fit_scale(pred, gt) * pred, gt)["abs_rel"]
    assert shifted <= scaled
