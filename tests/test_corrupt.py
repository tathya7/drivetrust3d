import numpy as np
import pytest

torch = pytest.importorskip("torch")

from drivetrust3d.corrupt import (  # noqa: E402
    batch_corruption,
    black_frame,
    drop_view,
    gaussian_blur,
    gaussian_noise,
    outlier_images,
)


def batch(seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.rand((4, 3, 28, 42), generator=g)


@pytest.mark.parametrize("name", ["noise", "blur", "black"])
def test_only_the_chosen_image_changes(name):
    b = batch()
    out = batch_corruption(name, 2, seed=1)(b)
    assert out.shape == b.shape
    assert torch.equal(out[[0, 1, 3]], b[[0, 1, 3]])
    assert not torch.equal(out[2], b[2])
    assert torch.equal(b, batch())  # the input batch is left alone


def test_noise_stays_in_range_and_is_seeded():
    b = batch()
    a, c = gaussian_noise(1, seed=3)(b), gaussian_noise(1, seed=3)(b)
    assert torch.equal(a, c)
    assert a.min() >= 0 and a.max() <= 1
    assert abs(float((a[1] - b[1]).std()) - 0.18) < 0.05  # clipping shrinks it a little


def test_blur_keeps_a_flat_image_flat_and_smooths():
    flat = torch.full((2, 3, 20, 30), 0.3)
    assert torch.allclose(gaussian_blur(1, sigma=2.0)(flat), flat, atol=1e-6)
    b = batch()
    out = gaussian_blur(1, sigma=2.0)(b)
    assert out[1].std() < 0.5 * b[1].std()


def test_black_frame():
    assert float(black_frame(0)(batch())[0].abs().max()) == 0.0


def test_outlier_and_drop():
    imgs = ["a", "b", "c"]
    assert outlier_images(imgs, 1, "z") == ["a", "z", "c"] and imgs == ["a", "b", "c"]
    assert drop_view(imgs, 0) == ["b", "c"]
    np.testing.assert_array_equal(drop_view(np.arange(6).reshape(3, 2), 1), [[0, 1], [4, 5]])


def test_unknown_corruption():
    with pytest.raises(ValueError):
        batch_corruption("fog", 0)
