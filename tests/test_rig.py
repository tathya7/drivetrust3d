import numpy as np
import pytest

from drivetrust3d.uncertainty.rig import (
    nearest_rotation,
    principal_point_rotation,
    rig_rotation_errors,
    rotation_angle,
    rotation_between,
    view_rotation_errors,
)


def rot(axis, deg):
    axis = np.asarray(axis, dtype=np.float64) / np.linalg.norm(axis)
    a = np.radians(deg)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


def rig(n=6):
    """world_from_cam rotations of a ring of cameras looking out horizontally (OpenCV axes)."""
    forward = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], dtype=np.float64).T  # cam -> world, z fwd
    return np.stack([rot([0, 0, 1], 360 * i / n) @ forward for i in range(n)])


def test_rotation_angle_and_projection():
    assert rotation_angle(rot([1, 2, 3], 37.0)) == pytest.approx(37.0)
    assert rotation_angle(np.eye(3)) == pytest.approx(0.0, abs=1e-6)
    noisy = rot([0, 1, 0], 20) + 0.01 * np.random.default_rng(0).normal(size=(3, 3))
    R = nearest_rotation(noisy)
    np.testing.assert_allclose(R @ R.T, np.eye(3), atol=1e-12)
    assert np.linalg.det(R) == pytest.approx(1.0)


@pytest.mark.parametrize("b", [[0, 0, 1], [0.3, -0.2, 1.0], [0, 0, -1]])
def test_rotation_between(b):
    a = np.array([0.0, 0.0, 1.0])
    R = rotation_between(a, b)
    np.testing.assert_allclose(R @ a, np.asarray(b) / np.linalg.norm(b), atol=1e-12)
    np.testing.assert_allclose(R @ R.T, np.eye(3), atol=1e-12)


def test_a_rigid_rig_in_any_frame_has_no_error():
    true = rig()
    pred = rot([1, -2, 0.5], 73.0).T @ true  # the backbone's frame is arbitrary
    np.testing.assert_allclose(view_rotation_errors(pred, true), 0.0, atol=1e-5)


def test_misread_views_do_not_inflate_the_others():
    true = rig()
    pred = true.copy()
    pred[2] = pred[2] @ rot([0, 1, 0], 30.0)  # turned 30 degrees about its own vertical axis
    pred[4] = pred[4] @ rot([0, 1, 0], 170.0)  # facing almost the wrong way
    err = view_rotation_errors(rot([0, 0, 1], 15.0) @ pred, true)
    assert err[2] == pytest.approx(30.0, abs=1e-6)
    assert err[4] == pytest.approx(170.0, abs=1e-6)
    np.testing.assert_allclose(np.delete(err, [2, 4]), 0.0, atol=1e-6)


def test_with_no_two_views_agreeing_all_are_used():
    true = rig(3)
    pred = np.stack([true[0], true[1] @ rot([1, 0, 0], 60), true[2] @ rot([0, 1, 0], 120)])
    err = view_rotation_errors(pred, true)
    assert np.all(err > 1.0)  # no view is singled out as exact


def test_principal_point_tilt_is_not_counted_as_error():
    true = rig()
    K_true = np.array([[300.0, 0, 280.0], [0, 300.0, 120.0], [0, 0, 1]])  # off-centre
    K_pred = np.array([[300.0, 0, 259.0], [0, 300.0, 147.0], [0, 0, 1]])  # the input's centre
    tilt = principal_point_rotation(K_pred, K_true)
    # A model right about everything but the principal point sees the same pixels through a
    # camera tilted by tilt: world_from_pred = world_from_true @ tilt.
    pred_cam_to_world = np.tile(np.eye(4), (6, 1, 1))
    pred_cam_to_world[:, :3, :3] = rot([0, 0, 1], 40.0) @ true @ tilt
    true_cam_to_world = np.tile(np.eye(4), (6, 1, 1))
    true_cam_to_world[:, :3, :3] = true
    cam_from_world = np.linalg.inv(pred_cam_to_world)
    expected_tilt = np.degrees(np.arctan(np.hypot(21.0, 27.0) / 300.0))
    assert rotation_angle(tilt) == pytest.approx(expected_tilt, rel=1e-3)
    err = rig_rotation_errors(cam_from_world, true_cam_to_world, [K_pred] * 6, [K_true] * 6, [0] * 6)
    np.testing.assert_allclose(err, 0.0, atol=1e-5)


def test_moments_are_aligned_separately():
    true = np.concatenate([rig(), rot([0, 0, 1], 25.0) @ rig()])  # the rig turned between moments
    pred = np.concatenate([rig(), rig()])  # the backbone's own frame per moment differs from it
    T = lambda R: np.concatenate([np.concatenate([R, np.zeros((len(R), 3, 1))], 2),
                                  np.tile([[[0, 0, 0, 1.0]]], (len(R), 1, 1))], 1)
    K = np.array([[300.0, 0, 259.0], [0, 300.0, 147.0], [0, 0, 1]])
    err = rig_rotation_errors(np.linalg.inv(T(pred)), T(true), [K] * 12, [K] * 12, [0] * 6 + [1] * 6)
    np.testing.assert_allclose(err, 0.0, atol=1e-5)
