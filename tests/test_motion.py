import numpy as np
import pytest

from drivetrust3d.gt.lidar_projection import project_lidar
from drivetrust3d.gt.motion import BACKGROUND, MOVING_OBJECT, STATIC_OBJECT, motion_labels, points_in_box
from drivetrust3d.geometry import transform_points


def test_annotations_and_velocity(fake_nuscenes):
    boxes = {b.category: b for b in fake_nuscenes.annotations("s0")}
    assert set(boxes) == {"vehicle.car", "human.pedestrian.adult"}
    assert boxes["vehicle.car"].speed == pytest.approx(10.0)
    assert np.isnan(boxes["human.pedestrian.adult"].speed)
    assert [b.category for b in fake_nuscenes.annotations("s1")] == ["vehicle.car"]


def test_points_in_box_respects_heading(fake_nuscenes):
    """The fake car faces 30 deg (the ego heading); its box is 4 m long and 2 m wide."""
    car = next(b for b in fake_nuscenes.annotations("s0") if b.category == "vehicle.car")
    yaw = np.radians(30)
    along = np.array([np.cos(yaw), np.sin(yaw), 0])
    across = np.array([-np.sin(yaw), np.cos(yaw), 0])
    pts = np.stack([car.center, car.center + 1.9 * along, car.center + 1.9 * across])
    assert points_in_box(pts, car).tolist() == [True, True, False]
    assert points_in_box(pts, car, margin=1.0).tolist() == [True, True, True]


def test_motion_labels_per_sample(fake_nuscenes):
    for token, expected in (("s0", [MOVING_OBJECT, STATIC_OBJECT, BACKGROUND]),
                            ("s1", [MOVING_OBJECT, BACKGROUND, BACKGROUND])):
        sample = fake_nuscenes.get_sample(token)
        pts = transform_points(sample.lidar.lidar_to_global, sample.lidar.load_points())
        assert motion_labels(pts, fake_nuscenes.annotations(token)).tolist() == expected


def test_index_map_points_back_to_the_lidar_point(fake_nuscenes):
    sample = fake_nuscenes.get_sample("s0")
    proj = project_lidar(sample.lidar, sample.cameras["CAM_BACK"])
    assert (proj.index_map >= 0).sum() == 1
    assert proj.index_map[proj.depth_map > 0].tolist() == [1]
