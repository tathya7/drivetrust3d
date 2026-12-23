import numpy as np
import pytest

from drivetrust3d.eval.selection import drop_least_trusted, drop_least_trusted_views


def test_drops_the_highest_scores_and_exactly_the_share():
    rng = np.random.default_rng(0)
    score = rng.permutation(1000).astype(float)
    keep = drop_least_trusted(score, 0.2, rng)
    assert keep.sum() == 800
    assert score[keep].max() < score[~keep].min()


def test_ties_at_the_cut_are_split_at_random():
    rng = np.random.default_rng(1)
    score = np.r_[np.full(500, 1.0), np.arange(500) + 2.0]  # half the pixels tied at the floor
    keep = drop_least_trusted(-score, 0.3, rng)  # 300 of the 500 at the floor go
    assert keep.sum() == 700
    assert np.all(keep[500:])  # every pixel above the floor is kept
    assert keep[:500].sum() == 200
    picks = {tuple(np.flatnonzero(drop_least_trusted(-score, 0.3, np.random.default_rng(s))[:500])[:5])
             for s in range(5)}
    assert len(picks) > 1  # which tied pixels survive is random


@pytest.mark.parametrize("share", [0.0, 1.0])
def test_edges(share):
    keep = drop_least_trusted(np.arange(10.0), share, np.random.default_rng(0))
    assert keep.sum() == round(10 * (1 - share))


def test_views_go_whole_until_the_share_is_reached():
    frame_id = np.repeat([0, 1, 2, 3], [100, 50, 30, 20])
    view_score = np.array([0.1, 0.9, 0.5, 0.7])  # view 1 least trusted, then 3, then 2
    rng = np.random.default_rng(0)
    keep = drop_least_trusted_views(view_score, frame_id, 0.25, rng)  # 50 px: view 1 alone
    np.testing.assert_array_equal(np.unique(frame_id[~keep]), [1])
    keep = drop_least_trusted_views(view_score, frame_id, 0.3, rng)  # view 1 not enough: add 3
    np.testing.assert_array_equal(np.unique(frame_id[~keep]), [1, 3])
    assert drop_least_trusted_views(view_score, frame_id, 0.0, rng).all()
