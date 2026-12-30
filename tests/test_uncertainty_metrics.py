import itertools

import numpy as np
import pytest

from drivetrust3d.eval.uncertainty import (
    LEVELS,
    BinnedQuantiles,
    auroc,
    auroc_of_cells,
    coverage,
    interval_ece,
    log_ratio_error,
    sparsification,
    sparsification_curve,
)


def test_sparsification_curve_matches_brute_force_without_ties():
    rng = np.random.default_rng(0)
    err, unc = rng.random(200), rng.random(200)
    order = np.argsort(-unc)
    fractions = np.array([0.0, 0.1, 0.25, 0.5, 0.9])
    expected = [err[order[int(f * 200):]].mean() for f in fractions]
    np.testing.assert_allclose(sparsification_curve(err, unc, fractions), expected)


def test_tied_scores_are_treated_as_interchangeable():
    # Every score tied: removing pixels removes error pro rata, so the curve stays at the mean
    # whatever order the pixels are stored in.
    err = np.array([5.0, 0.0, 0.0, 0.0, 0.0])
    curve = sparsification_curve(err, np.zeros(5), np.array([0.0, 0.2, 0.6]))
    np.testing.assert_allclose(curve, [1.0, 1.0, 1.0])


def test_perfect_ranking_has_zero_ause_and_full_gain():
    rng = np.random.default_rng(1)
    err = rng.exponential(size=1000)
    s = sparsification(err, 3 * err + 1)  # any increasing function of error
    assert s.ause == pytest.approx(0.0, abs=1e-12)
    assert s.oracle_gain == pytest.approx(1.0)


def test_constant_score_has_zero_gain():
    err = np.random.default_rng(2).exponential(size=1000)
    s = sparsification(err, np.ones(1000))
    assert s.oracle_gain == pytest.approx(0.0, abs=1e-12)
    assert s.ause > 0


def test_auroc_matches_pair_counting_with_ties():
    score = np.array([0.1, 0.4, 0.4, 0.4, 0.8, 0.9, 0.2])
    pos = np.array([0, 1, 0, 1, 1, 0, 0], dtype=bool)
    wins = 0.0
    for i, j in itertools.product(np.flatnonzero(pos), np.flatnonzero(~pos)):
        wins += 1.0 if score[i] > score[j] else 0.5 if score[i] == score[j] else 0.0
    assert auroc(score, pos) == pytest.approx(wins / (pos.sum() * (~pos).sum()))
    assert np.isnan(auroc(score, np.ones(7, dtype=bool)))


def test_auroc_of_cells_is_auroc_of_the_cells_scores():
    rng = np.random.default_rng(3)
    cell_score = np.round(rng.uniform(0, 1, 40), 1)  # ties between cells
    cell = rng.integers(0, 40, 5_000)
    pos = rng.uniform(0, 1, 5_000) < cell_score[cell]
    assert auroc_of_cells(cell_score, cell, pos) == pytest.approx(auroc(cell_score[cell], pos), abs=1e-12)
    assert np.isnan(auroc_of_cells(cell_score, cell, np.zeros(5_000, dtype=bool)))


def test_binned_quantiles_are_calibrated_on_held_out_data_and_sharper_than_constant():
    rng = np.random.default_rng(3)

    def draw(n):
        conf = rng.uniform(1, 10, n)
        err = np.abs(rng.normal(0, 1 / conf))  # error shrinks as confidence grows
        return conf, err

    fit_conf, fit_err = draw(50_000)
    conf, err = draw(50_000)
    binned = BinnedQuantiles.fit(fit_conf, fit_err, LEVELS, n_bins=20)
    constant = BinnedQuantiles.fit(fit_conf, fit_err, LEVELS, n_bins=1)
    for model in (binned, constant):
        assert interval_ece(coverage(err, model.bounds(conf)), LEVELS) < 0.01
    # Both cover 90% overall, but only the binned intervals adapt: the constant interval is too
    # wide for confident pixels and too narrow for unconfident ones.
    i90 = list(LEVELS).index(0.9)
    assert binned.bounds(conf)[:, i90].mean() < constant.bounds(conf)[:, i90].mean()
    low = conf < 2
    assert coverage(err[low], constant.bounds(conf[low]))[i90] < 0.75
    assert coverage(err[low], binned.bounds(conf[low]))[i90] == pytest.approx(0.9, abs=0.02)


def test_binned_quantiles_keep_tied_confidence_in_one_bin():
    conf = np.concatenate([np.ones(600), np.linspace(2, 3, 400)])
    err = np.linspace(0, 1, 1000)
    model = BinnedQuantiles.fit(conf, err, LEVELS, n_bins=10)
    assert len(np.unique(model.bounds(conf[:600]), axis=0)) == 1


def test_log_ratio_error_threshold_matches_delta1():
    gt = np.array([10.0, 10.0, 10.0])
    pred = np.array([12.4, 12.6, 8.1])  # 10/8.1 = 1.23
    assert list(log_ratio_error(pred, gt) < np.log(1.25)) == [True, False, True]
