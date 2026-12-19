import numpy as np
import pytest

from drivetrust3d.backbones.pi3 import PIXEL_LIMIT, fit_intrinsics, input_sizes, reference_size


def test_reference_size_follows_pi3_loader():
    assert reference_size(1600, 900) == (672, 378)  # nuScenes
    assert reference_size(1920, 1280) == (616, 406)  # Waymo front cameras
    for w, h in [(1600, 900), (1920, 1280), (1920, 886), (640, 480)]:
        W, H = reference_size(w, h)
        assert W % 14 == 0 and H % 14 == 0 and W * H <= PIXEL_LIMIT


def test_mixed_sizes_share_the_largest_images_width_and_keep_aspect():
    sizes = input_sizes([(1920, 1280), (1920, 886), (1920, 1280)])
    assert sizes == [(616, 406), (616, 280), (616, 406)]  # 886 * 616 / 1920 = 284 -> 280


def test_fit_intrinsics_recovers_a_pinhole_inside_the_content_box():
    H, W = 40, 60
    K = np.array([[50.0, 0, 29.5], [0, 48.0, 25.0], [0, 0, 1]])
    box = (0, 6, 60, 28)  # the rows above and below are padding
    v, u = np.mgrid[0:H, 0:W].astype(np.float64)
    rays = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1]], axis=-1)
    rays[:6] = rays[34:] = 7.0  # padding holds nonsense and must be ignored
    np.testing.assert_allclose(fit_intrinsics(rays, box), K, atol=1e-9)


def test_taller_side_image_is_refused():
    with pytest.raises(ValueError):
        input_sizes([(1600, 900), (900, 1600)])
