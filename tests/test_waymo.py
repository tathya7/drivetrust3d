import numpy as np
import pytest

from drivetrust3d.data.waymo import WAYMO_FROM_OPENCV, WaymoCamera, WaymoLidar, range_image_to_points
from drivetrust3d.gt.waymo_projection import project_waymo_lidar


def make_camera(velocity=(0.0, 0.0, 0.0), readout=4, width=100, height=50):
    """Camera looking along the vehicle's +x axis, vehicle at the world origin."""
    K = np.array([[50.0, 0, (width - 1) / 2], [0, 50.0, (height - 1) / 2], [0, 0, 1]])
    return WaymoCamera(
        channel="FRONT", camera_id=1, intrinsics=K, distortion=np.zeros(5), width=width, height=height,
        cam_to_ego=np.eye(4) @ WAYMO_FROM_OPENCV, ego_to_global=np.eye(4), timestamp=0, jpeg=b"",
        readout=readout, pose_time=0.02, trigger_time=0.0, readout_done_time=0.04, shutter=0.0,
        linear_velocity=np.asarray(velocity, dtype=np.float64), angular_velocity=np.zeros(3),
    )


def test_range_image_rows_run_from_highest_beam_and_columns_sweep_azimuth():
    h, w = 2, 8
    pts = range_image_to_points(np.full((h, w), 10.0), np.eye(4), inclinations=np.array([-0.1, 0.2]))
    np.testing.assert_allclose(np.linalg.norm(pts, axis=-1), 10.0)
    np.testing.assert_allclose(pts[0, :, 2], 10 * np.sin(0.2))  # row 0 = highest beam
    np.testing.assert_allclose(pts[1, :, 2], 10 * np.sin(-0.1))
    az = np.arctan2(pts[0, :, 1], pts[0, :, 0])
    expected = ((w - np.arange(w) - 0.5) / w * 2 - 1) * np.pi
    np.testing.assert_allclose(az, expected)  # azimuth falls from +pi to -pi across the columns


def test_pixel_pose_moves_each_return_into_the_frame_vehicle_frame():
    ri = np.full((1, 4), 5.0)
    pixel_pose = np.zeros((1, 4, 6))
    pixel_pose[..., 3] = 2.0  # vehicle was 2 m further along x when these returns were measured
    still = range_image_to_points(ri, np.eye(4), np.array([0.0]))
    moved = range_image_to_points(ri, np.eye(4), np.array([0.0]), pixel_pose, frame_pose=np.eye(4))
    np.testing.assert_allclose(moved - still, np.broadcast_to([2.0, 0, 0], still.shape), atol=1e-12)


def test_opencv_camera_axes_map_to_waymo_forward_left_up():
    cam = make_camera()
    world = np.array([[10.0, 0, 0], [10.0, 1.0, 0], [10.0, 0, 1.0]])  # ahead, ahead-left, ahead-up
    p = cam.points_in_camera(world, np.full((3, 2), [50.0, 25.0]))
    np.testing.assert_allclose(p, [[0, 0, 10], [-1, 0, 10], [0, -1, 10]], atol=1e-12)


def test_rolling_shutter_reads_right_to_left_and_moves_the_camera():
    cam = make_camera(velocity=(10.0, 0, 0))
    uv = np.array([[99.0, 0], [0.0, 0]])  # first and last column read out
    np.testing.assert_allclose(cam.pixel_times(uv), [0.0, 0.04])
    # Driving at 10 m/s towards a point 20 m ahead: 0.2 m closer by the last column than at
    # pose_time (0.02 s), 0.2 m further at the first.
    depth = cam.points_in_camera(np.array([[20.0, 0, 0], [20.0, 0, 0]]), uv)[:, 2]
    np.testing.assert_allclose(depth, [20.2, 19.8])
    assert make_camera(readout=5).pixel_times(uv) == pytest.approx([0.0, 0.0])


def test_project_waymo_lidar_uses_waymo_pixels_and_resizes_with_pixel_centres():
    cam = make_camera()
    lidar = WaymoLidar(points=np.array([[10.0, 0, 0], [30.0, 0, 0], [10.0, 0, 0]]),
                       pixel=np.array([[0, 0], [0, 1], [0, 2]]), lidar_to_global=np.eye(4), timestamp=0)
    projection = np.zeros((1, 3, 6), dtype=np.float32)
    projection[0, 0] = [1, 50, 24, 0, 0, 0]
    projection[0, 1] = [2, 10, 10, 1, 50, 24]  # second slot: same pixel, farther point
    projection[0, 2] = [3, 5, 5, 0, 0, 0]  # another camera only
    proj = project_waymo_lidar(lidar, cam, projection)
    assert sorted(proj.point_index) == [0, 1]
    assert proj.depth_map[24, 50] == pytest.approx(10.0)  # nearest return wins the pixel
    assert proj.index_map[24, 50] == 0
    half = project_waymo_lidar(lidar, cam, projection, image_size=(50, 25))
    np.testing.assert_allclose(half.uv[0], [24.75, 11.75])  # (u + 0.5) * s - 0.5
