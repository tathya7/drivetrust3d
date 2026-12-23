import numpy as np

from drivetrust3d.backbones.base import BackboneOutput
from drivetrust3d.eval.uncertainty import LEVELS, BinnedQuantiles, coverage
from drivetrust3d.uncertainty.calibrator import PixelCalibrator
from drivetrust3d.uncertainty.focal import correct_depth, focal_factor, lens_disagreement


def synthetic(n, rng):
    """Error grows with depth and falls with confidence; camera 1 is twice as bad."""
    conf = rng.uniform(0, 1, n)
    depth = rng.uniform(1, 80, n)
    camera = rng.integers(0, 2, n)
    scale = 0.05 * (1 + depth / 20) * (1.5 - conf) * (1 + camera)
    return conf, depth, camera, np.abs(rng.normal(0, scale))


def test_without_depth_or_camera_it_is_the_confidence_binning():
    rng = np.random.default_rng(0)
    conf, depth, _, err = synthetic(50_000, rng)
    cal = PixelCalibrator.fit(conf, depth, err, LEVELS, depth_edges=(), n_conf_bins=20, min_pixels=1)
    ref = BinnedQuantiles.fit(conf, err, LEVELS, 20)
    np.testing.assert_allclose(cal.bounds(conf, depth), ref.bounds(conf))


def test_calibrated_per_depth_band_where_confidence_alone_is_not():
    rng = np.random.default_rng(1)
    conf, depth, camera, err = synthetic(400_000, rng)  # cells of about 2,000 pixels
    t_conf, t_depth, t_cam, t_err = synthetic(200_000, rng)
    names = ["CAM_A", "CAM_B"]
    cal = PixelCalibrator.fit(conf, depth, err, LEVELS, camera=camera, camera_names=names, min_pixels=500)
    conf_only = BinnedQuantiles.fit(conf, err, LEVELS, 20)
    i90 = list(LEVELS).index(0.9)
    for band in ((1, 5), (40, 80)):
        m = (t_depth >= band[0]) & (t_depth < band[1])
        ours = coverage(t_err[m], cal.bounds(t_conf[m], t_depth[m], t_cam[m], names))[i90]
        theirs = coverage(t_err[m], conf_only.bounds(t_conf[m]))[i90]
        assert abs(ours - 0.9) < 0.02
        assert abs(theirs - 0.9) > 0.05


def test_sparse_cells_and_unknown_cameras_fall_back_to_coarser_cells():
    rng = np.random.default_rng(2)
    conf, depth, camera, err = synthetic(20_000, rng)
    depth[:] = 3.0  # every pixel in the first depth band
    depth[:10] = 60.0  # ten pixels far away: too few for their own cells
    names = ["CAM_A", "CAM_B"]
    cal = PixelCalibrator.fit(conf, depth, err, LEVELS, camera=camera, camera_names=names, n_conf_bins=1)
    everything = np.quantile(err, LEVELS)
    far = cal.bounds(np.array([0.5]), np.array([60.0]), np.array([0]), names)[0]
    np.testing.assert_allclose(far, everything)  # (conf, far) cell too small -> far band too -> all
    near_b = cal.bounds(np.array([0.5]), np.array([3.0]), np.array([1]), names)[0]
    np.testing.assert_allclose(near_b, np.quantile(err[(camera == 1) & (depth < 5)], LEVELS))
    # a camera of another rig gets the (confidence, depth) cell of every camera together
    other = cal.bounds(np.array([0.5]), np.array([3.0]), np.array([0]), ["FRONT"])[0]
    np.testing.assert_allclose(other, np.quantile(err[depth < 5], LEVELS))


def test_json_round_trip(tmp_path):
    rng = np.random.default_rng(3)
    conf, depth, camera, err = synthetic(10_000, rng)
    cal = PixelCalibrator.fit(conf, depth, err, LEVELS, camera=camera, camera_names=["CAM_A", "CAM_B"])
    cal.to_json(tmp_path / "cal.json")
    back = PixelCalibrator.from_json(tmp_path / "cal.json")
    np.testing.assert_array_equal(back.bounds(conf, depth, camera, ["CAM_A", "CAM_B"]),
                                  cal.bounds(conf, depth, camera, ["CAM_A", "CAM_B"]))


def test_focal_correction_rescales_each_image_by_true_over_predicted_focal():
    S, H, W = 2, 30, 60
    K_src = np.array([[200.0, 0, 99.5], [0, 200.0, 49.5], [0, 0, 1]])  # 200x100 source images
    pred_K = np.tile(np.eye(3), (S, 1, 1))
    pred_K[:, 0, 0] = [60.0, 90.0]  # true focal at the input is 60: right, then 1.5x too narrow
    out = BackboneOutput(depth=np.full((S, H, W), 10.0, np.float32), depth_conf=np.ones((S, H, W), np.float32),
                         world_points=np.zeros((S, H, W, 3), np.float32), world_points_conf=np.ones((S, H, W), np.float32),
                         cam_from_world=np.tile(np.eye(4), (S, 1, 1)), intrinsics=pred_K)
    depth, factor = correct_depth(out, [K_src, K_src], [(200, 100), (200, 100)])
    np.testing.assert_allclose(factor, [1.0, 60 / 90])
    np.testing.assert_allclose(depth[1], 10.0 * 60 / 90, rtol=1e-6)
    np.testing.assert_allclose(lens_disagreement([60, 60], [60, 90]), [0, np.log(1.5)])
    np.testing.assert_allclose(focal_factor(100, 80), 1.25)
