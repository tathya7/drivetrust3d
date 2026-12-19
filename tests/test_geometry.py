import numpy as np
import pytest

from drivetrust3d.geometry import (
    invert_transform,
    make_transform,
    quaternion_to_rotation,
    resize_intrinsics,
    rotation_to_quaternion,
    transform_points,
)


def test_quaternion_identity_and_yaw():
    np.testing.assert_allclose(quaternion_to_rotation([1, 0, 0, 0]), np.eye(3))
    half = np.deg2rad(90) / 2
    R = quaternion_to_rotation([np.cos(half), 0, 0, np.sin(half)])  # +90 deg about z
    np.testing.assert_allclose(R @ [1, 0, 0], [0, 1, 0], atol=1e-12)


@pytest.mark.parametrize("seed", range(20))
def test_quaternion_round_trip(seed):
    rng = np.random.default_rng(seed)
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    q = q if q[0] >= 0 else -q
    np.testing.assert_allclose(rotation_to_quaternion(quaternion_to_rotation(q)), q, atol=1e-9)


def test_invert_transform():
    T = make_transform([0.9, 0.1, -0.3, 0.2], [4.0, -2.0, 1.0])
    np.testing.assert_allclose(invert_transform(T) @ T, np.eye(4), atol=1e-12)
    p = np.array([[1.0, 2.0, 3.0], [-5.0, 0.0, 9.0]])
    np.testing.assert_allclose(transform_points(invert_transform(T), transform_points(T, p)), p, atol=1e-12)


def test_resize_intrinsics_matches_resampled_pixels():
    """A point's pixel under the resized K equals its full-res pixel mapped by the same resize."""
    K = np.array([[1266.4, 0, 816.3], [0, 1266.4, 491.5], [0, 0, 1]])
    src, dst = (1600, 900), (518, 294)
    K2 = resize_intrinsics(K, src, dst)
    p = np.array([3.0, -1.0, 12.0])
    uv = (K @ p)[:2] / p[2]
    uv2 = (K2 @ p)[:2] / p[2]
    expected = (uv + 0.5) * np.array(dst) / np.array(src) - 0.5
    np.testing.assert_allclose(uv2, expected)


def test_centre_crop_keeps_aspect_and_narrows_the_view():
    from drivetrust3d.geometry import centre_crop_box, crop_intrinsics

    x0, y0, w, h = centre_crop_box((1600, 900), 1.5)
    assert w % 16 == 0 and w * 900 == h * 1600  # 16:9 exactly
    assert abs(1600 / w - 1.5) < 0.02
    assert (x0, y0) == ((1600 - w) // 2, (900 - h) // 2)
    K = np.array([[1266.0, 0, 816.3], [0, 1266.0, 491.5], [0, 0, 1]])
    Kc = crop_intrinsics(K, (x0, y0, w, h))
    # A point on the optical axis lands on the same scene point in both images.
    assert Kc[0, 2] == K[0, 2] - x0 and Kc[1, 2] == K[1, 2] - y0 and Kc[0, 0] == K[0, 0]
    assert centre_crop_box((1600, 900), 1.0) == (0, 0, 1600, 900)
