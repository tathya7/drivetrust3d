import numpy as np
import torch

from drivetrust3d.baselines.revar3r import align_log_depth, content_mask, fuse_ranks, jitter_transform, spread


def test_a_run_that_differs_only_by_scale_per_image_has_no_spread():
    rng = np.random.default_rng(0)
    reference = rng.normal(2.0, 0.5, (3, 6, 8))
    inside = np.ones(reference.shape, dtype=bool)
    moved = reference + np.array([0.3, -0.1, 0.05])[:, None, None]
    aligned, shift = align_log_depth(moved, reference, inside)
    np.testing.assert_allclose(shift, [-0.3, 0.1, -0.05])
    np.testing.assert_allclose(spread(np.stack([reference, aligned])), 0.0, atol=1e-12)


def test_the_scale_is_fitted_on_the_content_only():
    reference = np.zeros((1, 4, 4))
    inside = content_mask(np.array([[0, 1, 4, 2]]), reference.shape)
    moved = np.full((1, 4, 4), 9.0)
    moved[inside] = 0.5
    _, shift = align_log_depth(moved, reference, inside)
    assert shift[0] == -0.5


def test_spread_is_the_root_mean_square_distance_from_the_mean():
    runs = np.array([[[[0.0]]], [[[2.0]]]])
    assert spread(runs)[0, 0, 0] == 1.0


def test_fused_ranks_are_in_0_1_and_nan_outside():
    inside = content_mask(np.array([[1, 0, 3, 2]]), (1, 2, 4))
    a = np.arange(8.0).reshape(1, 2, 4)
    out = fuse_ranks([a, a], inside)
    assert np.isnan(out[~inside]).all() and out[inside].min() == 0.0 and out[inside].max() == 1.0


def test_jitter_keeps_shape_and_range_and_is_reproducible():
    batch = torch.rand(2, 3, 5, 7)
    a = jitter_transform(np.random.default_rng(1))(batch)
    b = jitter_transform(np.random.default_rng(1))(batch)
    assert a.shape == batch.shape and float(a.min()) >= 0 and float(a.max()) <= 1
    torch.testing.assert_close(a, b)
    assert not torch.allclose(a, batch)


def test_robustvggt_scores_a_view_like_the_reference_highest():
    from drivetrust3d.baselines.robustvggt import feature_scores, min_max

    rng = np.random.default_rng(0)
    base = rng.normal(size=(1, 3, 4, 2048))
    tokens = np.concatenate([base, base + 0.1 * rng.normal(size=base.shape), rng.normal(size=base.shape)])
    raw = feature_scores(tokens)
    t = tokens[..., 1024:].reshape(3, 12, 1024)
    t = t / np.linalg.norm(t, axis=-1, keepdims=True)
    np.testing.assert_allclose(raw, [np.mean(t[i] @ t[0].T) for i in range(3)])
    assert raw[1] > raw[2] and min_max(raw)[2] == 0.0
