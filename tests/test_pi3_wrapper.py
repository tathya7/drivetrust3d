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


def test_preprocess_matches_pi3_loader(fake_nuscenes, tmp_path, monkeypatch):
    """Same pixels as π3's own load_images_as_tensor when a clip has one image size."""
    import shutil
    import sys
    import types

    torch = pytest.importorskip("torch")
    pytest.importorskip("pi3")
    pytest.importorskip("cv2")
    # π3's utils import plyfile for point-cloud export only; the loader does not need it.
    monkeypatch.setitem(sys.modules, "plyfile", types.SimpleNamespace(PlyData=None, PlyElement=None))
    from pi3.utils.basic import load_images_as_tensor

    from drivetrust3d.backbones.pi3 import preprocess

    paths = []
    for i, cam in enumerate(fake_nuscenes.get_sample("s0").cameras.values()):
        paths.append(tmp_path / f"{i:02d}{cam.image_path.suffix}")
        shutil.copy(cam.image_path, paths[-1])
    ours, boxes = preprocess(paths)
    theirs = load_images_as_tensor(str(tmp_path), verbose=False)
    assert ours.shape == theirs.shape
    assert torch.equal(ours, theirs)
    assert (boxes == [0, 0, ours.shape[-1], ours.shape[-2]]).all()
