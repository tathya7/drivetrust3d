import numpy as np
import pytest

from drivetrust3d.eval.uncertainty import LEVELS, coverage
from drivetrust3d.uncertainty.intervals import (
    Calibrator,
    Features,
    Rescaled,
    cross_fitted,
    fitted_on_scenes,
    scene_subsets,
)

NAMES = ["CAM_A", "CAM_B"]


def features(n, rng, error_scale=1.0):
    """Error grows with depth and falls with confidence; camera 1 is worse."""
    x = object.__new__(Features)
    x.conf = rng.uniform(0, 1, n)
    x.depth = rng.uniform(1, 80, n)
    x.camera = rng.integers(0, 2, n)
    x.err = np.abs(rng.normal(0, error_scale * 0.05 * (1 + x.depth / 20) * (1.5 - x.conf) * (1 + x.camera)))
    x.camera_names = NAMES
    return x


def test_scene_subsets_are_all_of_them_when_few_and_distinct_draws_when_many():
    rng = np.random.default_rng(0)
    scenes = [f"s{i:02d}" for i in range(10)]
    assert scene_subsets(scenes, 1, 10, rng) == [(s,) for s in scenes]
    assert scene_subsets(scenes, 10, 5, rng) == [tuple(scenes)]
    assert scene_subsets(scenes, 25, 5, rng) == [tuple(scenes)]
    drawn = scene_subsets(scenes, 3, 7, rng)
    assert len(drawn) == len(set(drawn)) == 7
    assert all(len(c) == 3 and list(c) == sorted(c) and set(c) <= set(scenes) for c in drawn)


def test_rescaled_keeps_the_other_rigs_cells_and_covers_this_rigs_pixels():
    rng = np.random.default_rng(1)
    other_rig = Calibrator(features(200_000, rng))
    few, test = features(5_000, rng, error_scale=0.6), features(200_000, rng, error_scale=0.6)
    i90 = list(LEVELS).index(0.9)
    as_is = coverage(test.err, other_rig.table()[other_rig.index(test)])
    assert as_is[i90] > 0.97  # this rig's errors are smaller: the other rig's intervals over-cover
    rescaled = Rescaled(other_rig, few)
    cov = coverage(test.err, rescaled.table()[rescaled.index(test)])
    np.testing.assert_allclose(cov, LEVELS, atol=0.02)
    assert np.array_equal(rescaled.index(test), other_rig.index(test))
    assert (np.diff(rescaled.table(), axis=1) >= 0).all()


def test_fitted_on_scenes_uses_k_scenes_of_the_other_half_and_all_of_them_is_cross_fitted():
    rng = np.random.default_rng(2)
    x = features(60_000, rng)
    scene = rng.integers(0, 12, len(x.err))
    folds = (scene % 2).astype(np.int8)
    runs = list(fitted_on_scenes(Calibrator, x, scene, folds, ks=(2, 99), draws=3))
    assert [(f, k) for f, k, *_ in runs] == [(0, 2)] * 3 + [(0, 6)] + [(1, 2)] * 3 + [(1, 6)]
    for f, k, subset, used, *_ in runs:
        assert len(set(subset)) == k and (folds[used] != f).all() and set(np.unique(scene[used])) == set(subset)
    first, bound = cross_fitted("calibrator", x, folds)
    for f, k, _, _, _, rows, run_first, run_bound in runs:
        if k == 6:
            assert np.array_equal(run_first, first[folds == f]) and np.array_equal(run_bound, bound[folds == f])
            assert len(rows) == (folds == f).sum()


@pytest.mark.parametrize("k", [1, 3])
def test_fitted_on_scenes_draws_are_reproducible(k):
    rng = np.random.default_rng(4)
    x = features(20_000, rng)
    scene = rng.integers(0, 10, len(x.err))
    folds = (scene % 2).astype(np.int8)
    a = [r[2] for r in fitted_on_scenes(Calibrator, x, scene, folds, ks=(k,), draws=4, seed=7)]
    b = [r[2] for r in fitted_on_scenes(Calibrator, x, scene, folds, ks=(k,), draws=4, seed=7)]
    assert a == b
