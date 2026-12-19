import numpy as np

from drivetrust3d.data.nuscenes import Box3D
from drivetrust3d.gt.accumulate import accumulate_static, fill_empty, outside_ego, static_mask, visible_from


def box(center, speed):
    return Box3D("t", "i", "vehicle.car", np.asarray(center, float), np.array([2.0, 4.0, 2.0]),
                 np.array([1.0, 0, 0, 0]), np.array([speed, 0.0, 0.0]))


def ring_sweep(ranges_by_elevation_deg, n_az=360):
    """A synthetic sweep: one beam per elevation, each hitting a surface at the given range."""
    pts, beams = [], []
    az = np.radians(np.arange(n_az) - 180 + 0.5)
    for b, (el_deg, r) in enumerate(ranges_by_elevation_deg):
        el = np.radians(el_deg)
        pts.append(np.stack([r * np.cos(el) * np.cos(az), r * np.cos(el) * np.sin(az), np.full(n_az, r * np.sin(el))], 1))
        beams.append(np.full(n_az, b))
    return np.concatenate(pts), np.concatenate(beams)


def at(r, el_deg, az_deg=0.0):
    el, az = np.radians(el_deg), np.radians(az_deg)
    return np.array([[r * np.cos(el) * np.cos(az), r * np.cos(el) * np.sin(az), r * np.sin(el)]])


def test_point_behind_a_surface_both_bounding_beams_hit_is_hidden():
    ref, beam = ring_sweep([(-2, 10.0), (0, 10.0), (2, 10.0)])  # a wall 10 m away all round
    assert not visible_from(ref, beam, at(30.0, 1.0), n_azimuth=360)[0]  # 30 m behind the wall
    assert visible_from(ref, beam, at(10.2, 1.0), n_azimuth=360)[0]  # on the wall itself


def test_point_between_a_near_and_a_far_beam_is_kept():
    # Lower beam hits nearby ground, upper beam a far building: a point at mid range between
    # them (e.g. farther ground) is not hidden, because the upper beam saw past it.
    ref, beam = ring_sweep([(-10, 8.0), (-5, 60.0)])
    assert visible_from(ref, beam, at(20.0, -7.0), n_azimuth=360)[0]


def test_directions_without_returns_hide_nothing():
    ref, beam = ring_sweep([(0, 10.0), (2, 10.0)])
    keep = np.abs(np.degrees(np.arctan2(ref[:, 1], ref[:, 0]))) > 20  # no returns straight ahead
    assert visible_from(ref[keep], beam[keep], at(50.0, 1.0), n_azimuth=360)[0]
    assert not visible_from(ref[keep], beam[keep], at(50.0, 1.0, az_deg=90), n_azimuth=360)[0]


def test_moving_and_unknown_speed_boxes_drop_points_static_boxes_keep_them():
    pts = np.array([[0.0, 0, 0], [10.0, 0, 0], [20.0, 0, 0], [30.0, 0, 0]])
    boxes = [box([0, 0, 0], 5.0), box([10, 0, 0], 0.0), box([20, 0, 0], np.nan)]
    np.testing.assert_array_equal(static_mask(pts, boxes), [False, True, False, True])


def test_ego_body_is_dropped():
    np.testing.assert_array_equal(outside_ego(np.array([[1.0, 1.0, 0], [5.0, 0, 0]])), [False, True])


def test_fill_empty_never_overwrites_the_current_sweep():
    depth_map = np.zeros((2, 3), np.float32)
    depth_map[0, 0] = 5.0
    uv = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 0.0]])
    pix, chosen = fill_empty(depth_map, uv, np.array([2.0, 9.0, 7.0]))
    assert list(pix) == [1] and list(chosen) == [2]  # pixel (0,0) kept; nearest of the two wins


def test_accumulate_static_combines_the_filters():
    ref, beam = ring_sweep([(-2, 10.0), (0, 10.0), (2, 10.0)])
    neighbour = np.concatenate([at(10.0, 1.0), at(30.0, 1.0), at(10.0, 1.0, az_deg=90), at(1.0, 0.0)])
    got = accumulate_static(ref, beam, [box(at(10.0, 1.0, az_deg=90)[0], 3.0)], np.eye(4),
                            [(neighbour, neighbour, [])], n_azimuth=360)
    np.testing.assert_allclose(got, at(10.0, 1.0))  # hidden, inside a moving box, ego body: gone
