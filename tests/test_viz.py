import numpy as np
import pytest

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")

from drivetrust3d.uncertainty.module import Trust, ViewTrust  # noqa: E402
from drivetrust3d.viz import camera_label, flag_reason, positions, trust_figure  # noqa: E402

NUSCENES = ["CAM_FRONT", "CAM_FRONT_RIGHT", "CAM_FRONT_LEFT", "CAM_BACK", "CAM_BACK_LEFT", "CAM_BACK_RIGHT"]


def fake_trust(channels, H=14, W=21):
    S = len(channels)
    rng = np.random.default_rng(0)
    depth = rng.uniform(2, 50, (S, H, W)).astype(np.float32)
    bound = rng.uniform(0.1, 1.0, (S, H, W)).astype(np.float32)
    bound[:, 0, 0] = np.nan  # padding
    views = ViewTrust(channels=list(channels), lens=np.zeros(S), rig_error=np.array([0, 2, 3, 174, 45, np.nan][:S]),
                      confidence=np.zeros(S), confidence_rank=np.array([0.5, 0.05, 0.5, 0.02, 0.5, 0.5][:S]),
                      flagged=np.array([False, True, False, True, True, False][:S]))
    return Trust(depth=depth, bound=bound, level=0.9, focal_factor=np.ones(S), scale=1.0, views=views)


def test_layout_follows_the_car():
    assert positions(NUSCENES) == [(0, 1), (0, 2), (0, 0), (1, 1), (1, 0), (1, 2)]
    assert positions(["FRONT", "FRONT_LEFT", "FRONT_RIGHT", "SIDE_LEFT", "SIDE_RIGHT"])[3:] == [(1, 0), (1, 2)]
    assert positions(["a", "b", "c", "d"]) == [(0, 0), (0, 1), (0, 2), (1, 0)]  # unknown names: in order
    assert positions(["CAM_FRONT", "CAM_FRONT"]) == [(0, 0), (0, 1)]  # repeated names: in order
    assert camera_label("CAM_BACK_LEFT") == "Back left"


def test_flag_reasons():
    views = fake_trust(NUSCENES).views
    assert flag_reason(views, 3, 30, 0.1) == "174° off the rig, low confidence"
    assert flag_reason(views, 1, 30, 0.1) == "low confidence"
    assert flag_reason(views, 4, 30, 0.1) == "45° off the rig"
    views.similarity_rank = np.array([np.nan, 0.5, 0.05, 0.5, 0.5, 0.02])
    assert flag_reason(views, 5, 30, 0.1) == "unlike the first image"
    assert flag_reason(views, 1, 30, 0.1) == "low confidence"


@pytest.mark.parametrize("channels", [NUSCENES, NUSCENES[:3] + NUSCENES[4:]])
def test_figure_draws(channels, tmp_path):
    trust = fake_trust(channels)
    S, H, W = trust.bound.shape
    images = np.random.default_rng(1).uniform(0, 1, (S, H, W, 3))
    lidar = np.zeros((S, H, W), np.float32)
    lidar[:, 5, 3:9] = trust.depth[:, 5, 3:9] * np.array([1.0, 2.0, 1.0, 1.5, 1.0, 1.0])
    fig = trust_figure(images, trust, lidar=lidar, title="t", subtitle="s")
    fig.savefig(tmp_path / "f.png", dpi=40)
    assert (tmp_path / "f.png").stat().st_size > 0
    titles = [ax.get_title(loc="left") for ax in fig.axes]
    assert any(t.startswith("Back\n⚠ flagged: 174° off the rig") for t in titles) == ("CAM_BACK" in channels)
    import matplotlib.pyplot as plt

    plt.close(fig)
