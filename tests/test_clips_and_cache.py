import json

import numpy as np
import pytest

from drivetrust3d.backbones.base import BackboneOutput
from drivetrust3d.cache.clip_cache import HALF_PRECISION, clip_path, git_state, load_clip, save_clip
from drivetrust3d.data.clips import CLIP_CAMERA_ORDER, make_clip, scene_clip_starts


def test_clip_is_step_major_with_front_camera_first(fake_nuscenes):
    clip = make_clip(fake_nuscenes, "scene-0001", start=0, num_steps=2)
    assert clip.clip_id == "scene-0001_000"
    assert len(clip) == 12
    assert clip.channels == list(CLIP_CAMERA_ORDER) * 2
    assert clip.steps == [0] * 6 + [1] * 6
    assert [s.token for s in clip.samples] == ["s0", "s1"]
    assert clip.frames[6].image_path.name == "s1.jpg"


def test_clip_out_of_range(fake_nuscenes):
    with pytest.raises(IndexError):
        make_clip(fake_nuscenes, "scene-0001", start=1, num_steps=2)


def test_scene_clip_starts(fake_nuscenes):
    assert scene_clip_starts(fake_nuscenes, "scene-0001", num_steps=1, stride=1, clip_stride=1) == [0, 1]
    assert scene_clip_starts(fake_nuscenes, "scene-0001", num_steps=2, stride=1, clip_stride=1) == [0]
    assert scene_clip_starts(fake_nuscenes, "scene-0001", num_steps=3, stride=1, clip_stride=1) == []


def fake_output(S=3, H=4, W=5) -> BackboneOutput:
    rng = np.random.default_rng(0)
    return BackboneOutput(
        depth=rng.random((S, H, W), dtype=np.float32),
        depth_conf=rng.random((S, H, W), dtype=np.float32),
        world_points=rng.random((S, H, W, 3), dtype=np.float32),
        world_points_conf=rng.random((S, H, W), dtype=np.float32),
        cam_from_world=np.tile(np.eye(4), (S, 1, 1)),
        intrinsics=np.tile(np.eye(3), (S, 1, 1)),
    )


def test_cache_round_trip(tmp_path):
    out = fake_output()
    path = clip_path(tmp_path, "vggt", "nuscenes", "scene-0001", "scene-0001_000")
    meta = {"clip_id": "scene-0001_000", "channels": ["CAM_FRONT"] * 3}
    save_clip(path, out, meta)
    assert path.exists() and not path.with_name(path.name + ".tmp").exists()
    loaded, loaded_meta = load_clip(path)
    assert loaded_meta == meta
    assert loaded.image_size == (5, 4)
    for name, arr in out.arrays().items():
        if name in HALF_PRECISION:  # stored as float16, returned as float32
            np.testing.assert_allclose(getattr(loaded, name), arr, rtol=1e-3, atol=1e-3)
        else:
            np.testing.assert_array_equal(getattr(loaded, name), arr)
        assert getattr(loaded, name).dtype == arr.dtype


def test_save_rejects_inconsistent_shapes(tmp_path):
    out = fake_output()
    out.depth_conf = out.depth_conf[:, :2]
    with pytest.raises(ValueError, match="depth_conf"):
        save_clip(tmp_path / "x.npz", out, {})


def test_git_state_outside_a_repo(tmp_path):
    assert git_state(tmp_path) == {"commit": None, "dirty": None}
