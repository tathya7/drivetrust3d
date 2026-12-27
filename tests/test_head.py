import numpy as np
import torch

from drivetrust3d.eval.uncertainty import LEVELS
from drivetrust3d.uncertainty.head import (
    ErrorHead,
    bilinear_corners,
    evidential_quantiles,
    load_head,
    nig_loss,
    pinball_loss,
    save_head,
)

P = 14


def sample(field, u, v):
    """field (h, w) read at pixels (u, v) through bilinear_corners."""
    corners, weights = bilinear_corners(u, v, field.shape, P)
    return (field.ravel()[corners] * weights).sum(1)


def test_a_pixel_at_a_patch_centre_reads_that_patch():
    corners, weights = bilinear_corners(np.array([2 * P + 6.5]), np.array([1 * P + 6.5]), (3, 5), P)
    assert weights[0].max() == 1.0 and corners[0][weights[0].argmax()] == 1 * 5 + 2


def test_bilinear_reading_reproduces_a_linear_field_between_patch_centres():
    h, w = 4, 6
    yy, xx = np.mgrid[0:h, 0:w]
    field = 3.0 * xx - 2.0 * yy  # value at patch centre (x, y)
    u = np.arange(7, (w - 1) * P + 7, 3.0)  # pixel centres between the outer patch centres
    v = np.full_like(u, 20.0)
    expected = 3.0 * ((u + 0.5) / P - 0.5) - 2.0 * ((v + 0.5) / P - 0.5)
    np.testing.assert_allclose(sample(field, u, v), expected, atol=1e-5)


def test_pixels_beyond_the_outer_centres_take_the_edge_patch():
    field = np.arange(12.0).reshape(3, 4)
    np.testing.assert_allclose(sample(field, np.array([0.0, 4 * P - 1.0]), np.array([0.0, 3 * P - 1.0])), [0.0, 11.0])


def inputs(n=500, B=2, h=3, w=4, C=8, seed=0):
    g = torch.Generator().manual_seed(seed)
    rng = np.random.default_rng(seed)
    u, v = rng.uniform(0, w * P - 1, n), rng.uniform(0, h * P - 1, n)
    corners, weights = bilinear_corners(u, v, (h, w), P)
    image = torch.from_numpy(rng.integers(0, B, n))
    return [torch.randn(B, h, w, C, generator=g), image, torch.from_numpy(corners), torch.from_numpy(weights),
            torch.randn(n, generator=g), torch.randn(n, generator=g),
            torch.from_numpy(np.stack([u / (w * P), v / (h * P)], 1).astype(np.float32)),
            torch.from_numpy(rng.integers(0, 6, n))]


def test_quantiles_are_non_decreasing_and_start_at_the_training_quantiles():
    torch.manual_seed(0)
    head = ErrorHead(6, token_dim=8)
    err = np.abs(np.random.default_rng(1).normal(0, 0.2, 10_000))
    head.start_from(err, np.random.default_rng(4).normal(size=50), np.random.default_rng(5).normal(size=50))
    q = head(*inputs()).detach().numpy()
    assert q.shape == (500, len(LEVELS)) and np.all(q >= 0) and np.all(np.diff(q, axis=1) >= 0)
    np.testing.assert_allclose(q.mean(0), np.quantile(err, LEVELS), rtol=0.1, atol=2e-3)


def test_pinball_loss_is_smallest_at_the_true_quantile():
    err = torch.from_numpy(np.random.default_rng(2).exponential(1.0, 20_000).astype(np.float32))
    level = torch.tensor([0.9])
    losses = [pinball_loss(torch.full((len(err), 1), c), err, level).item() for c in (1.5, np.log(10), 3.0)]
    assert losses[1] < losses[0] and losses[1] < losses[2]


def test_the_head_learns_an_error_that_only_the_tokens_show():
    """Error grows with token channel 0 at the pixel's patch: the token head must beat the control."""
    torch.manual_seed(0)
    x = inputs(n=4000, B=8, C=8, seed=3)
    tokens, image, corners, weights = x[:4]
    rows = tokens.reshape(-1, 8)[image[:, None] * 12 + corners]
    signal = (rows[..., 0] * weights).sum(1)
    err = torch.abs(torch.randn(4000)) * torch.exp(signal)
    final = {}
    for use_tokens in (True, False):
        torch.manual_seed(0)
        head = ErrorHead(6, use_tokens=use_tokens, token_dim=8, hidden=16, embed=8, width=32)
        head.start_from(err.numpy(), x[4].numpy(), x[5].numpy())
        opt = torch.optim.Adam(head.parameters(), lr=1e-2)
        for _ in range(300):
            loss = pinball_loss(head(*x), err, head.levels)
            opt.zero_grad()
            loss.backward()
            opt.step()
        final[use_tokens] = loss.item()
    assert final[True] < 0.85 * final[False]


def test_a_head_without_a_camera_input_ignores_the_camera():
    torch.manual_seed(0)
    head = ErrorHead(0, token_dim=8)
    x = inputs()
    other = x[:7] + [torch.zeros_like(x[7]) + 5]
    torch.testing.assert_close(head(*x), head(*other))


def test_a_saved_head_gives_the_same_quantiles(tmp_path):
    torch.manual_seed(0)
    head = ErrorHead(6, token_dim=8)
    head.start_from(np.abs(np.random.default_rng(1).normal(0, 0.2, 1000)),
                    np.random.default_rng(4).normal(size=50), np.random.default_rng(5).normal(size=50))
    save_head(tmp_path / "h.pt", head, {"variant": "tokens", "camera_names": ["A", "B"]})
    loaded, meta = load_head(tmp_path / "h.pt")
    assert meta["camera_names"] == ["A", "B"] and loaded.n_cameras == 6
    head.eval()
    torch.testing.assert_close(loaded(*inputs()), head(*inputs()))


def nig(n, seed=0):
    rng = np.random.default_rng(seed)
    return np.stack([rng.uniform(0.2, 5, n), rng.uniform(1.2, 6, n), rng.uniform(0.01, 0.5, n)], 1)


def test_the_nig_loss_is_the_predictive_student_t_negative_log_likelihood():
    """Without the evidence term, Trust3R's NIG loss is -log of the Student-t density (of the signed
    residual) that its intervals come from."""
    from scipy import stats

    params = nig(200)
    err = np.abs(np.random.default_rng(1).normal(0, 0.3, 200))
    nu, alpha, beta = params.T
    expected = -stats.t.logpdf(err, df=2 * alpha, scale=np.sqrt(beta * (1 + nu) / (nu * alpha))).mean()
    got = nig_loss(torch.from_numpy(params), torch.from_numpy(err), weight=0.0).item()
    np.testing.assert_allclose(got, expected, rtol=1e-9)


def test_evidential_quantiles_cover_their_level():
    from scipy import stats

    params = np.repeat(nig(1, seed=3), 200_000, axis=0)
    nu, alpha, beta = params[0]
    draws = np.abs(stats.t.rvs(df=2 * alpha, scale=np.sqrt(beta * (1 + nu) / (nu * alpha)), size=200_000,
                               random_state=4))
    q = evidential_quantiles(params, LEVELS)
    np.testing.assert_allclose((draws[:, None] <= q).mean(0), LEVELS, atol=0.005)


def test_an_evidential_head_gives_valid_parameters_and_its_epistemic_score():
    torch.manual_seed(0)
    head = ErrorHead(0, token_dim=8, output="evidential")
    err = np.abs(np.random.default_rng(1).normal(0, 0.2, 10_000))
    head.start_from(err, np.random.default_rng(4).normal(size=50), np.random.default_rng(5).normal(size=50))
    out = head(*inputs()).detach().numpy()
    assert out.shape == (500, 3) and np.all(out[:, [0, 2]] > 0) and np.all(out[:, 1] > 1)
    q, score = head.predictions(out)
    nu, alpha, beta = out.T
    np.testing.assert_allclose(score, beta / (nu * (alpha - 1)), rtol=1e-5)
    assert q.shape == (500, len(LEVELS)) and np.all(np.diff(q, axis=1) > 0)
    np.testing.assert_allclose(np.median(q[:, -1]), np.quantile(err, 0.9), rtol=0.5)  # starts near the errors' scale


def test_a_quantile_heads_score_is_its_90_percent_quantile():
    q = np.sort(np.random.default_rng(0).uniform(0, 1, (10, len(LEVELS))), axis=1).astype(np.float32)
    quantiles, score = ErrorHead(0, token_dim=8).predictions(q)
    assert quantiles is q and np.array_equal(score, q[:, list(np.round(LEVELS, 2)).index(0.9)])
