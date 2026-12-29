import json

import numpy as np
import pytest

pytest.importorskip("torch")
matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")

from drivetrust3d.backbones.base import BackboneOutput  # noqa: E402
from drivetrust3d.run import load_module, run_clip, save_result  # noqa: E402
from test_module import CAMERAS, ring, similar_tokens, with_similarity  # noqa: E402

H, W = 294, 518  # VGGT's input for 16:9 images


class FakeVGGT:
    """predict_with_tokens as VGGTBackbone's, from fixed arrays."""

    name = "vggt"

    def __init__(self, S=6, seed=0, odd_one=3):
        rng = np.random.default_rng(seed)
        K = np.tile(np.array([[400.0, 0, (W - 1) / 2], [0, 400.0, (H - 1) / 2], [0, 0, 1]]), (S, 1, 1))
        self.output = BackboneOutput(
            depth=rng.uniform(1.0, 3.0, (S, H, W)).astype(np.float32),
            depth_conf=rng.uniform(1.0, 20.0, (S, H, W)).astype(np.float32),
            world_points=np.zeros((S, H, W, 3), np.float32), world_points_conf=np.ones((S, H, W), np.float32),
            cam_from_world=np.linalg.inv(ring(S)), intrinsics=K)
        self.tokens = similar_tokens(odd_one=odd_one, S=S)
        self.calls = 0

    def predict_with_tokens(self, images):
        self.calls += 1
        assert len(images) == len(self.output)
        return self.output, self.tokens


def module_with_similarity():
    return with_similarity()[0]


def images(S=6):
    rng = np.random.default_rng(1)
    return [rng.integers(0, 255, (90, 160, 3), dtype=np.uint8) for _ in range(S)]


def test_lidar_gives_the_scale_and_the_figure_its_returns(tmp_path):
    backbone, module = FakeVGGT(), module_with_similarity()
    lidar = np.zeros((6, H, W), np.float32)
    lidar[:, 100, 50:60] = 2.0 * backbone.output.depth[:, 100, 50:60]  # true depth = 2 x prediction
    lidar[:, 120, 50:60] = 500.0  # beyond 80 m: not used for the scale
    result = run_clip(backbone, module, images(), CAMERAS, cam_to_rig=ring(), lidar=lambda out: lidar)
    assert result.scale_source == "lidar" and result.trust.scale == pytest.approx(2.0, rel=1e-5)
    assert result.lidar[:, 120].max() == 0 and result.images.shape == (6, H, W, 3)
    assert result.trust.views.flagged.tolist() == [False, False, False, True, False, False]  # the odd image
    info = save_result(result, tmp_path / "clip", title="t", extra={"scene": "s"})
    assert info["scene"] == "s" and info["scale_source"] == "lidar" and info["flagged"] == 1
    assert info["cameras"][3]["why"] == "unlike the first image" and info["cameras"][0]["similarity_rank"] is None
    saved = json.loads((tmp_path / "clip" / "summary.json").read_text())
    assert saved == json.loads(json.dumps(info))
    with np.load(tmp_path / "clip" / "trust.npz") as z:
        assert z["depth"].shape == (6, H, W) and (z["lower"] <= z["upper"]).all()
        assert list(z["channels"]) == CAMERAS
    assert (tmp_path / "clip" / "trust.png").stat().st_size > 0


def test_without_lidar_the_scale_is_given_typical_or_none():
    backbone, module = FakeVGGT(), module_with_similarity()
    assert run_clip(backbone, module, images(), CAMERAS, scale=3.0).scale_source == "given"
    assert run_clip(backbone, module, images(), CAMERAS).scale_source == "none"  # a module saved without one
    module.typical_scale = 20.0
    result = run_clip(backbone, module, images(), CAMERAS)
    assert result.scale_source == "typical" and result.trust.scale == 20.0
    assert np.isnan(result.trust.views.rig_error).all()  # no rig given
    np.testing.assert_allclose(result.trust.focal_factor, 1.0)  # no intrinsics: the backbone's focal lengths


def test_true_intrinsics_correct_the_focal_length():
    backbone, module = FakeVGGT(), module_with_similarity()
    K = np.array([[2 * 400.0 * 160 / W, 0, 79.5], [0, 2 * 400.0 * 160 / W, 44.5], [0, 0, 1]])  # twice the predicted
    result = run_clip(backbone, module, images(), CAMERAS, intrinsics=[K] * 6, scale=1.0)
    np.testing.assert_allclose(result.trust.focal_factor, 2.0, rtol=1e-3)


def test_mismatches_are_refused(tmp_path):
    backbone, module = FakeVGGT(), module_with_similarity()
    with pytest.raises(ValueError):
        run_clip(backbone, module, images(), CAMERAS[:5])
    module.backbone = "pi3x"
    with pytest.raises(ValueError):
        run_clip(backbone, module, images(), CAMERAS)
    module.backbone = "vggt"
    with pytest.raises(ValueError):
        run_clip(backbone, module, images(), CAMERAS, lidar=lambda out: np.zeros((6, H, W), np.float32))


def test_load_module_reads_a_file_and_parses_hub_names(tmp_path):
    module = module_with_similarity()
    module.save(tmp_path / "m.json")
    assert sorted(load_module(tmp_path / "m.json").similarity_quantiles) == CAMERAS
    with pytest.raises(ValueError):
        load_module("hf:user/repo")  # no file


def test_the_command_runs_on_your_own_images(tmp_path, monkeypatch):
    from PIL import Image

    from drivetrust3d import cli

    paths = []
    for i, img in enumerate(images()):
        paths.append(tmp_path / f"{i}.png")
        Image.fromarray(img).save(paths[-1])
    module = module_with_similarity()
    module.save(tmp_path / "m.json")
    (tmp_path / "cams.json").write_text(json.dumps({"channels": CAMERAS, "cam_to_rig": ring().tolist()}))
    import drivetrust3d.backbones.vggt as vggt

    monkeypatch.setattr(vggt, "VGGTBackbone", lambda device="auto": FakeVGGT())
    cli.main(["images", *map(str, paths), "--cameras", str(tmp_path / "cams.json"), "--module",
              str(tmp_path / "m.json"), "--out", str(tmp_path / "out"), "--name", "mine", "--device", "cpu"])
    info = json.loads((tmp_path / "out" / "mine" / "summary.json").read_text())
    assert info["flagged"] == 1 and info["scale_source"] == "none" and len(info["images"]) == 6
