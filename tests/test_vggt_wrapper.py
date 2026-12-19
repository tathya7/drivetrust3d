"""VGGT wrapper tests. Skipped unless the [vggt] extra (torch + vggt) is installed.

The full model run is opt-in, because it downloads 5 GB of weights:
    DRIVETRUST3D_RUN_MODEL=1 pytest tests/test_vggt_wrapper.py
"""

import os

import numpy as np
import pytest

from drivetrust3d.backbones.vggt import input_size

from conftest import HEIGHT, WIDTH


def test_input_size():
    assert input_size(1600, 900) == (518, 294)  # nuScenes
    assert input_size(1920, 1280) == (518, 350)  # Waymo front cameras
    assert input_size(1920, 886) == (518, 238)  # Waymo side cameras
    with pytest.raises(ValueError, match="crop"):
        input_size(900, 1600)


def test_preprocess_matches_vggt_loader(fake_nuscenes):
    torch = pytest.importorskip("torch")
    load_fn = pytest.importorskip("vggt.utils.load_fn")
    from drivetrust3d.backbones.vggt import preprocess

    paths = [f.image_path for f in fake_nuscenes.get_sample("s0").cameras.values()]
    ours, boxes = preprocess(paths)
    theirs = load_fn.load_and_preprocess_images([str(p) for p in paths], mode="crop")
    assert ours.shape == theirs.shape == (6, 3, *input_size(WIDTH, HEIGHT)[::-1])
    assert torch.allclose(ours, theirs, atol=1e-6)
    assert (boxes == [0, 0, *input_size(WIDTH, HEIGHT)]).all()


def test_preprocess_pads_mixed_sizes_like_vggt_loader(tmp_path):
    """Waymo's front (3:2) and side (about 2.17:1) images share one clip."""
    torch = pytest.importorskip("torch")
    load_fn = pytest.importorskip("vggt.utils.load_fn")
    from PIL import Image

    from drivetrust3d.backbones.vggt import preprocess

    rng = np.random.default_rng(0)
    paths = []
    for i, (w, h) in enumerate([(1036, 700), (1036, 476), (1036, 700)]):
        paths.append(tmp_path / f"{i}.png")
        Image.fromarray(rng.integers(0, 255, (h, w, 3), dtype=np.uint8)).save(paths[-1])
    ours, boxes = preprocess(paths)
    theirs = load_fn.load_and_preprocess_images([str(p) for p in paths], mode="crop")
    assert ours.shape == theirs.shape == (3, 3, 350, 518)
    assert torch.allclose(ours, theirs, atol=1e-6)
    np.testing.assert_array_equal(boxes, [[0, 0, 518, 350], [0, 56, 518, 238], [0, 0, 518, 350]])
    assert (ours[1, :, :56] == 1).all() and (ours[1, :, 56 + 238:] == 1).all()  # white padding


def test_to_output_shapes_and_pose_convention():
    torch = pytest.importorskip("torch")
    pytest.importorskip("vggt")
    from vggt.utils.pose_enc import extri_intri_to_pose_encoding

    from drivetrust3d.backbones.vggt import to_output

    S, H, W = 2, 28, 42
    extr = torch.zeros(1, S, 3, 4)
    extr[..., :3, :3] = torch.eye(3)
    extr[0, 1, :, 3] = torch.tensor([1.0, 0.0, 0.0])
    intr = torch.tensor([[50.0, 0, W / 2], [0, 50.0, H / 2], [0, 0, 1]]).repeat(1, S, 1, 1)
    predictions = {
        "pose_enc": extri_intri_to_pose_encoding(extr, intr, (H, W)),
        "depth": torch.rand(1, S, H, W, 1),
        "depth_conf": torch.rand(1, S, H, W),
        "world_points": torch.rand(1, S, H, W, 3),
        "world_points_conf": torch.rand(1, S, H, W),
    }
    out = to_output(predictions, (H, W))
    assert out.image_size == (W, H) and len(out) == S
    np.testing.assert_allclose(out.cam_from_world[0], np.eye(4), atol=1e-5)
    np.testing.assert_allclose(out.cam_from_world[1, :3, 3], [1, 0, 0], atol=1e-5)
    np.testing.assert_allclose(out.intrinsics[0], intr[0, 0].numpy(), atol=1e-3)


@pytest.mark.skipif(os.environ.get("DRIVETRUST3D_RUN_MODEL") != "1", reason="set DRIVETRUST3D_RUN_MODEL=1")
def test_model_runs_on_fake_clip(fake_nuscenes):
    from drivetrust3d.backbones.vggt import VGGTBackbone

    paths = [f.image_path for f in fake_nuscenes.get_sample("s0").cameras.values()]
    out = VGGTBackbone().predict(paths)
    assert len(out) == 6
    assert np.isfinite(out.depth).all() and (out.depth > 0).all()
    np.testing.assert_allclose(out.cam_from_world[0], np.eye(4), atol=1e-3)
