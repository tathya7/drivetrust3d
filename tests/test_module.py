import numpy as np
import pytest

from drivetrust3d.backbones.base import BackboneOutput
from drivetrust3d.eval.uncertainty import LEVELS
from drivetrust3d.uncertainty import TrustModule, lidar_scale, view_confidence

I90 = list(LEVELS).index(0.9)
CAMERAS = [f"CAM_{i}" for i in range(6)]
F = 30.0  # true focal length at the input, pixels


def yaw(deg):
    """Rotation about the camera's y axis (down in OpenCV axes): turns the camera left or right."""
    a = np.radians(deg)
    return np.array([[np.cos(a), 0.0, np.sin(a)], [0.0, 1.0, 0.0], [-np.sin(a), 0.0, np.cos(a)]])


def pose(R, t=(0.0, 0.0, 0.0)):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, t
    return T


def ring(n=6):
    """cam_to_rig of n cameras looking out from a ring, one moment."""
    return np.stack([pose(yaw(360.0 * i / n), (np.cos(i), 0.0, np.sin(i))) for i in range(n)])


def clip(cam_to_world_pred, H=20, W=40, seed=0, focal_pred=None, conf=None):
    """A backbone output whose predicted poses are cam_to_world_pred, with a centred principal point."""
    S = len(cam_to_world_pred)
    rng = np.random.default_rng(seed)
    K = np.tile(np.array([[F, 0.0, (W - 1) / 2], [0.0, F, (H - 1) / 2], [0.0, 0.0, 1.0]]), (S, 1, 1))
    K_pred = K.copy()
    if focal_pred is not None:
        K_pred[:, 0, 0] = K_pred[:, 1, 1] = focal_pred
    out = BackboneOutput(
        depth=rng.uniform(1.0, 30.0, (S, H, W)).astype(np.float32),
        depth_conf=(rng.uniform(1.0, 20.0, (S, H, W)) if conf is None else conf).astype(np.float32),
        world_points=np.zeros((S, H, W, 3), np.float32), world_points_conf=np.ones((S, H, W), np.float32),
        cam_from_world=np.linalg.inv(cam_to_world_pred), intrinsics=K_pred)
    return out, K


def fitted(view_conf=None, seed=1):
    """A module fitted on synthetic pixels: error grows with depth and falls with confidence."""
    rng = np.random.default_rng(seed)
    n = 200_000
    conf = rng.uniform(1.0, 20.0, n)
    depth = rng.uniform(1.0, 80.0, n)
    camera = rng.integers(0, len(CAMERAS), n)
    err = np.abs(rng.normal(0, 0.05 * (1 + depth / 20) * (25 - conf) / 10))
    if view_conf is None:
        view_conf = rng.uniform(-5.0, 0.0, 500)  # every test image is more confident than these
    return TrustModule.fit("vggt", conf, depth, err, camera, CAMERAS, view_conf)


def test_depth_is_focal_corrected_and_scaled_and_bounds_come_from_the_calibrator():
    module = fitted()
    focal_pred = np.full(6, F)
    focal_pred[1] = 1.25 * F  # the backbone reads camera 1's lens as narrower than it is
    out, K = clip(ring(), focal_pred=focal_pred)
    trust = module.apply(out, K, CAMERAS, scale=2.0)

    factor = np.ones(6)
    factor[1] = 1 / 1.25
    np.testing.assert_allclose(trust.focal_factor, factor)
    depth64 = (factor * 2.0)[:, None, None] * out.depth
    np.testing.assert_array_equal(trust.depth, depth64.astype(np.float32))
    camera = np.broadcast_to(np.arange(6)[:, None, None], out.depth.shape)
    expected = module.calibrator.bounds(out.depth_conf.ravel(), depth64.ravel(), camera.ravel(), CAMERAS)[:, I90]
    np.testing.assert_array_equal(trust.bound.ravel(), expected.astype(np.float32))
    assert trust.level == 0.9
    assert np.all(trust.lower < trust.depth) and np.all(trust.depth < trust.upper)
    np.testing.assert_allclose(trust.views.lens[1], np.log(1.25))
    assert np.all(np.isnan(trust.views.rig_error)) and not trust.views.flagged.any()


def test_lower_level_gives_narrower_intervals_and_uncalibrated_levels_are_refused():
    module = fitted()
    out, K = clip(ring())
    wide = module.apply(out, K, CAMERAS, scale=1.0)
    narrow = module.apply(out, K, CAMERAS, scale=1.0, level=0.5)
    assert np.all(narrow.bound <= wide.bound)
    with pytest.raises(ValueError):
        module.apply(out, K, CAMERAS, scale=1.0, level=0.95)


def test_padding_is_left_out():
    module = fitted()
    out, K = clip(ring())
    out.content_box = np.tile([0, 0, 40, 20], (6, 1))
    out.content_box[3] = [5, 4, 30, 12]
    trust = module.apply(out, K, CAMERAS, scale=1.0)
    inside = np.zeros((20, 40), bool)
    inside[4:16, 5:35] = True
    assert np.all(np.isnan(trust.depth[3][~inside])) and np.all(np.isnan(trust.bound[3][~inside]))
    assert not np.isnan(trust.depth[3][inside]).any() and not np.isnan(trust.depth[0]).any()


def test_lidar_scale_is_the_median_ratio_to_corrected_depth():
    out, K = clip(ring(), focal_pred=np.full(6, 1.5 * F))
    lidar = np.zeros(out.depth.shape, np.float32)
    lidar[:, ::3, ::5] = (out.depth / 1.5 * 3.7)[:, ::3, ::5]  # 3.7 m per unit of corrected depth
    assert lidar_scale(out, K, lidar) == pytest.approx(3.7, rel=1e-6)


def test_a_camera_turned_off_the_rig_is_flagged():
    module = fitted()
    rig = ring()
    world_from_rig = pose(yaw(70.0), (5.0, 0.0, 2.0))  # the backbone's frame is arbitrary
    pred = world_from_rig @ rig
    pred[2, :3, :3] = pred[2, :3, :3] @ yaw(45.0)
    out, K = clip(pred)
    trust = module.apply(out, K, CAMERAS, scale=1.0, cam_to_rig=rig)
    np.testing.assert_allclose(trust.views.rig_error, [0, 0, 45, 0, 0, 0], atol=1e-4)
    assert trust.views.flagged.tolist() == [False, False, True, False, False, False]


def test_each_moment_is_aligned_on_its_own():
    """The rig moves between moments; only the cameras' places within one moment are known."""
    module = fitted()
    rig = np.concatenate([ring(), ring()])
    moved = np.concatenate([np.tile(np.eye(4), (6, 1, 1)), np.tile(pose(yaw(40.0), (3.0, 0.0, 0.0)), (6, 1, 1))])
    out, K = clip(moved @ rig)
    channels = CAMERAS + CAMERAS
    per_moment = module.apply(out, K, channels, scale=1.0, cam_to_rig=rig, steps=[0] * 6 + [1] * 6)
    np.testing.assert_allclose(per_moment.views.rig_error, 0, atol=1e-4)
    as_one = module.apply(out, K, channels, scale=1.0, cam_to_rig=rig)
    assert np.all(as_one.views.rig_error[6:] > 39)


def test_images_less_confident_than_most_calibration_images_are_flagged():
    module = fitted(view_conf=np.linspace(0.0, 10.0, 1001))  # log-confidence of calibration images
    conf = np.full((6, 20, 40), np.exp(5.0))  # rank 0.5
    conf[0] = np.exp(0.5)  # rank 0.05
    out, K = clip(ring(), conf=conf)
    trust = module.apply(out, K, CAMERAS, scale=1.0)
    np.testing.assert_allclose(trust.views.confidence, [0.5] + [5.0] * 5, rtol=1e-6)
    np.testing.assert_allclose(trust.views.confidence_rank, [0.05] + [0.5] * 5, atol=1e-6)
    assert trust.views.flagged.tolist() == [True] + [False] * 5
    assert not module.apply(out, K, CAMERAS, scale=1.0, low_confidence=0.01).views.flagged.any()


def test_save_and_load_give_the_same_trust(tmp_path):
    module = fitted()
    module.save(tmp_path / "models" / "m.json")
    back = TrustModule.load(tmp_path / "models" / "m.json")
    out, K = clip(ring())
    a, b = module.apply(out, K, CAMERAS, scale=1.3), back.apply(out, K, CAMERAS, scale=1.3)
    np.testing.assert_array_equal(a.bound, b.bound)
    np.testing.assert_array_equal(a.views.confidence_rank, b.views.confidence_rank)
    assert back.backbone == "vggt" and back.meta["images"] == 500


def test_view_confidence_is_on_each_backbones_log_scale_without_padding():
    conf = np.full((2, 20, 40), 1.0 + np.e, np.float32)
    conf[1, :2] = 1e6  # padding rows of image 1
    out, _ = clip(ring(2), conf=conf)
    out.content_box = np.array([[0, 0, 40, 20], [0, 2, 40, 18]])
    np.testing.assert_allclose(view_confidence(out, "vggt"), np.log(1.0 + np.e), rtol=1e-6)
    np.testing.assert_allclose(view_confidence(out, "pi3x"), 1.0 + np.e, rtol=1e-6)
    with pytest.raises(ValueError):
        TrustModule.fit("unknown", np.ones(10), np.ones(10), np.ones(10), np.zeros(10, int), ["A"], np.ones(3))


def with_head(seed=2):
    """A module whose calibrator reads an error head's score; patch 5 gives a 4 x 8 token grid."""
    import torch

    from drivetrust3d.uncertainty.head import ErrorHead

    torch.manual_seed(seed)
    head = ErrorHead(0, token_dim=8, hidden=16, embed=8, width=32).eval()
    rng = np.random.default_rng(seed)
    n = 200_000
    score = -rng.uniform(0.0, 1.0, n)
    depth = rng.uniform(1.0, 80.0, n)
    err = np.abs(rng.normal(0, 0.05 - score / 5))
    module = TrustModule.fit("vggt", score, depth, err, rng.integers(0, 6, n), CAMERAS, rng.uniform(-5.0, 0.0, 500),
                             head=head, head_meta={"patch": 5, "camera_names": []})
    tokens = rng.normal(size=(6, 1, 4, 8, 8)).astype(np.float16)
    return module, tokens


def test_with_a_head_the_calibrator_reads_the_heads_score_at_each_pixel():
    import torch

    from drivetrust3d.uncertainty.head import bilinear_corners

    module, tokens = with_head()
    out, K = clip(ring())
    out.content_box = np.tile([0, 0, 40, 20], (6, 1))
    out.content_box[3] = [5, 4, 30, 12]
    trust = module.apply(out, K, CAMERAS, scale=2.0, tokens=tokens)
    depth64 = 2.0 * out.depth.astype(np.float64)
    score = module.head_score(out, depth64, tokens, CAMERAS)
    camera = np.broadcast_to(np.arange(6)[:, None, None], out.depth.shape)
    inside = ~np.isnan(trust.bound)
    expected = module.calibrator.bounds(score[inside], depth64[inside], camera[inside], CAMERAS)[:, I90]
    np.testing.assert_array_equal(trust.bound[inside], expected.astype(np.float32))
    assert np.isnan(score[3, 0, 0]) and np.array_equal(np.isnan(score), ~inside)

    u, v = np.array([10.0]), np.array([7.0])  # image 3, inside its content box
    corners, weights = bilinear_corners(u, v, (4, 8), 5)
    with torch.no_grad():
        q = module.head(torch.from_numpy(tokens[3:4, 0]).float(), torch.zeros(1, dtype=torch.long),
                        torch.from_numpy(corners), torch.from_numpy(weights),
                        torch.tensor([np.log(out.depth_conf[3, 7, 10])], dtype=torch.float32),
                        torch.tensor([np.log(depth64[3, 7, 10])], dtype=torch.float32),
                        torch.tensor([[(10.5 - 5) / 30, (7.5 - 4) / 12]]), torch.zeros(1, dtype=torch.long))
    np.testing.assert_allclose(score[3, 7, 10], -q[0, I90].item(), rtol=1e-5)


def test_a_module_with_a_head_needs_the_tokens_and_saves_the_head(tmp_path):
    module, tokens = with_head()
    out, K = clip(ring())
    with pytest.raises(ValueError):
        module.apply(out, K, CAMERAS, scale=1.0)
    module.save(tmp_path / "m.json")
    assert (tmp_path / "m.head.pt").exists()
    back = TrustModule.load(tmp_path / "m.json")
    a, b = module.apply(out, K, CAMERAS, scale=1.3, tokens=tokens), back.apply(out, K, CAMERAS, scale=1.3, tokens=tokens)
    np.testing.assert_array_equal(a.bound, b.bound)


def similar_tokens(odd_one=3, S=6, seed=4):
    """(S, 1, 4, 8, 2048) tokens: every patch one shared direction plus noise, another direction in odd_one."""
    rng = np.random.default_rng(seed)
    direction = np.broadcast_to(rng.normal(size=2048), (S, 1, 4, 8, 2048)).copy()
    direction[odd_one] = rng.normal(size=2048)
    return (direction + 0.3 * rng.normal(size=(S, 1, 4, 8, 2048))).astype(np.float16)


def with_similarity(cameras=CAMERAS):
    from drivetrust3d.uncertainty.module import first_image_similarity, similarity_quantiles

    module = fitted()
    calibration = np.tile(np.linspace(0.3, 0.9, 100), len(cameras))  # every camera's calibration images
    channels = np.repeat(cameras, 100)
    calibration[::100] = np.nan  # each clip's first image is the reference and has none
    module.similarity_quantiles = similarity_quantiles(calibration, channels)
    return module, first_image_similarity


def test_an_image_unlike_the_first_is_flagged_only_with_tokens():
    module, similarity = with_similarity()
    tokens = similar_tokens()
    sim = similarity(tokens)
    assert sim[3] < 0.3 < 0.9 < sim[[1, 2, 4, 5]].min()  # below / above every calibration image
    out, K = clip(ring())
    trust = module.apply(out, K, CAMERAS, scale=1.0, tokens=tokens)
    assert np.isnan(trust.views.similarity[0]) and np.isnan(trust.views.similarity_rank[0])
    np.testing.assert_allclose(trust.views.similarity[1:], sim[1:])
    assert trust.views.similarity_rank[3] == 0.0 and (trust.views.similarity_rank[[1, 2, 4, 5]] == 1.0).all()
    assert trust.views.flagged.tolist() == [False, False, False, True, False, False]
    assert not module.apply(out, K, CAMERAS, scale=1.0, tokens=tokens, low_similarity=0.0).views.flagged.any()
    without = module.apply(out, K, CAMERAS, scale=1.0)
    assert np.isnan(without.views.similarity_rank).all() and not without.views.flagged.any()


def test_a_camera_without_calibration_images_gets_no_similarity_rank(tmp_path):
    module, _ = with_similarity(cameras=CAMERAS[:3])  # CAM_3 to CAM_5 never seen
    out, K = clip(ring())
    trust = module.apply(out, K, CAMERAS, scale=1.0, tokens=similar_tokens())
    assert np.isnan(trust.views.similarity_rank[3:]).all() and not trust.views.flagged.any()
    module.save(tmp_path / "m.json")
    back = TrustModule.load(tmp_path / "m.json")
    assert sorted(back.similarity_quantiles) == CAMERAS[:3]
    for k in back.similarity_quantiles:
        np.testing.assert_allclose(back.similarity_quantiles[k], module.similarity_quantiles[k])


def test_similarity_quantiles_skip_references_and_small_cameras():
    from drivetrust3d.uncertainty.module import MIN_SIMILARITY_IMAGES, RANKS, similarity_quantiles

    sim = np.r_[np.nan, np.linspace(0, 1, MIN_SIMILARITY_IMAGES), np.linspace(0, 1, MIN_SIMILARITY_IMAGES - 1)]
    channels = ["A"] * (MIN_SIMILARITY_IMAGES + 1) + ["B"] * (MIN_SIMILARITY_IMAGES - 1)
    q = similarity_quantiles(sim, channels)
    assert list(q) == ["A"] and len(q["A"]) == len(RANKS) and q["A"][0] == 0.0 and q["A"][-1] == 1.0


def test_a_module_saved_before_the_similarity_check_loads_without_it(tmp_path):
    import json

    module = fitted()
    module.save(tmp_path / "m.json")
    record = json.loads((tmp_path / "m.json").read_text())
    record["format"] = 2
    del record["similarity_quantiles"]
    del record["typical_scale"]
    (tmp_path / "old.json").write_text(json.dumps(record))
    old = TrustModule.load(tmp_path / "old.json")
    assert old.similarity_quantiles == {} and old.typical_scale is None


def test_the_typical_scale_is_saved(tmp_path):
    module = fitted()
    assert module.typical_scale is None
    module.typical_scale = 21.5
    module.save(tmp_path / "m.json")
    assert TrustModule.load(tmp_path / "m.json").typical_scale == 21.5
