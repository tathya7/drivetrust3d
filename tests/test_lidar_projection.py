import numpy as np

from drivetrust3d.gt.lidar_projection import project_lidar, project_points, rasterize_depth

from conftest import FOCAL, HEIGHT, WIDTH


def test_point_ahead_lands_at_principal_point_with_ego_motion_compensated(fake_nuscenes):
    """LiDAR point 20 m ahead; car moves 1 m before the camera fires; camera is 1 m forward -> 18 m."""
    sample = fake_nuscenes.get_sample("s1")
    proj = project_lidar(sample.lidar, sample.cameras["CAM_FRONT"])
    assert list(proj.point_index) == [0]
    np.testing.assert_allclose(proj.uv, [[WIDTH / 2, HEIGHT / 2]], atol=1e-9)
    np.testing.assert_allclose(proj.depth, [18.0], atol=1e-9)
    assert proj.depth_map[HEIGHT // 2, WIDTH // 2] == np.float32(18.0)
    assert (proj.depth_map > 0).sum() == 1


def test_point_behind_lands_in_back_camera_only(fake_nuscenes):
    sample = fake_nuscenes.get_sample("s0")
    hits = {c: project_lidar(sample.lidar, cam) for c, cam in sample.cameras.items()}
    assert [c for c, p in hits.items() if 1 in p.point_index] == ["CAM_BACK"]
    np.testing.assert_allclose(hits["CAM_BACK"].depth, [20.0], atol=1e-9)
    # The point 0.5 m ahead of the LiDAR is behind or too close to every camera.
    assert not any(2 in p.point_index for p in hits.values())


def test_projection_at_resized_resolution(fake_nuscenes):
    sample = fake_nuscenes.get_sample("s0")
    proj = project_lidar(sample.lidar, sample.cameras["CAM_FRONT"], image_size=(100, 50))
    assert proj.depth_map.shape == (50, 100)
    np.testing.assert_allclose(proj.uv, [[49.75, 24.75]], atol=1e-9)  # (100 + 0.5) / 2 - 0.5


def test_project_points_filters_depth_and_bounds():
    K = np.array([[FOCAL, 0, WIDTH / 2], [0, FOCAL, HEIGHT / 2], [0, 0, 1]])
    pts = np.array([
        [0.0, 0.0, 10.0],   # centre
        [0.0, 0.0, 0.5],    # closer than min_depth
        [0.0, 0.0, -5.0],   # behind
        [50.0, 0.0, 10.0],  # right of the image (u = 600)
        [-10.04, 0.0, 10.0],  # u = -0.4 rounds to column 0: inside
    ])
    uv, depth, index = project_points(pts, K, (WIDTH, HEIGHT), min_depth=1.0)
    assert list(index) == [0, 4]
    np.testing.assert_allclose(depth, [10.0, 10.0])


def test_rasterize_keeps_nearest_return():
    uv = np.array([[3.2, 1.9], [2.8, 2.1], [0.0, 0.0]])
    depth = np.array([12.0, 7.0, 30.0])
    dm = rasterize_depth(uv, depth, (5, 4))
    assert dm[2, 3] == 7.0
    assert dm[0, 0] == 30.0
    assert (dm > 0).sum() == 2
