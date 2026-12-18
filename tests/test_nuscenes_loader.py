import numpy as np
import pytest

from drivetrust3d.data.nuscenes import CAMERA_CHANNELS, NuScenes

from conftest import HEIGHT, LIDAR_POINTS, WIDTH


def test_scene_index(fake_nuscenes):
    assert fake_nuscenes.scene_names == ["scene-0001"]
    assert fake_nuscenes.scene_sample_tokens("scene-0001") == ["s0", "s1"]
    assert fake_nuscenes.scene_conditions("scene-0001") == {"night": True, "rain": True}
    assert fake_nuscenes.scene_location("scene-0001") == "fake-city"
    with pytest.raises(KeyError, match="Unknown scene"):
        fake_nuscenes.scene("scene-9999")


def test_sample_has_six_cameras_and_keyframe_lidar(fake_nuscenes):
    sample = fake_nuscenes.get_sample("s0")
    assert sample.scene_name == "scene-0001"
    assert tuple(sample.cameras) == CAMERA_CHANNELS
    cam = sample.cameras["CAM_FRONT"]
    assert (cam.width, cam.height) == (WIDTH, HEIGHT)
    assert cam.load_image().shape == (HEIGHT, WIDTH, 3)
    assert sample.lidar.path.name == "s0.pcd.bin"  # the keyframe, not the extra sweep
    np.testing.assert_allclose(sample.lidar.load_points(), LIDAR_POINTS[:, :3])


def test_extrinsics_are_rigid(fake_nuscenes):
    sample = fake_nuscenes.get_sample("s1")
    for cam in sample.cameras.values():
        R = cam.cam_to_global[:3, :3]
        np.testing.assert_allclose(R @ R.T, np.eye(3), atol=1e-9)
        np.testing.assert_allclose(np.linalg.det(R), 1.0, atol=1e-9)


def test_missing_dataroot_explains_download(tmp_path):
    with pytest.raises(FileNotFoundError, match="nuscenes.org"):
        NuScenes(tmp_path, "v1.0-mini")
