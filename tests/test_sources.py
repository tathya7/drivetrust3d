import numpy as np

from drivetrust3d.backbones.base import BackboneOutput
from drivetrust3d.data.sources import FrameTruth, NuScenesSource, place


def test_place_puts_a_padded_image_at_its_offset():
    depth = np.arange(6, dtype=np.float32).reshape(2, 3) + 1
    motion = np.full((2, 3), 2, dtype=np.uint8)
    t = place(FrameTruth(depth, motion), (1, 2, 3, 2), canvas_size=(5, 6))
    assert t.depth.shape == t.motion.shape == (6, 5)
    np.testing.assert_array_equal(t.depth[2:4, 1:4], depth)
    assert t.depth.sum() == depth.sum() and t.motion.sum() == motion.sum()  # padding left empty
    same = place(FrameTruth(depth, motion), (0, 0, 3, 2), canvas_size=(3, 2))
    assert same.depth is depth


def test_content_boxes_default_to_the_whole_input():
    out = BackboneOutput(*(np.zeros(s, np.float32) for s in [(2, 4, 5), (2, 4, 5), (2, 4, 5, 3), (2, 4, 5)]),
                         cam_from_world=np.zeros((2, 4, 4)), intrinsics=np.zeros((2, 3, 3)))
    np.testing.assert_array_equal(out.content_boxes(), [[0, 0, 5, 4]] * 2)
    assert "content_box" not in out.arrays()


def test_nuscenes_source_matches_the_clip_sampler(fake_nuscenes, tmp_path):
    src = NuScenesSource.__new__(NuScenesSource)
    src.nusc = fake_nuscenes
    clips = {"num_steps": 1, "stride": 1, "clip_stride": 1}
    assert src.clip_starts("scene-0001", clips) == [0, 1]
    clip = src.clip("scene-0001", 1, clips)
    assert clip.clip_id == "scene-0001_001" and clip.meta == {"sample_tokens": ["s1"]}
    assert clip.channels[0] == "CAM_FRONT" and len(clip.images) == 6
    np.testing.assert_array_equal(clip.intrinsics[0], [[100, 0, 100], [0, 100, 50], [0, 0, 1]])
    meta = {"scene": "scene-0001", "sample_tokens": ["s1"], "steps": clip.steps, "channels": clip.channels}
    W, H = 518, 294
    truth = src.ground_truth(meta, (W, H), np.tile([0, 0, W, H], (6, 1)), min_depth=1.0)
    assert len(truth) == 6 and truth[0].depth.shape == (H, W)


def test_camera_poses_give_the_true_rig_in_the_backbone_input(fake_nuscenes):
    from drivetrust3d.uncertainty.rig import rig_rotation_errors

    src = NuScenesSource.__new__(NuScenesSource)
    src.nusc = fake_nuscenes
    clip = src.clip("scene-0001", 0, {"num_steps": 1, "stride": 1, "clip_stride": 1})
    meta = {"scene": "scene-0001", "sample_tokens": ["s0"], "steps": clip.steps, "channels": clip.channels}
    boxes = np.tile([0, 10, 400, 200], (6, 1))  # 200x100 images doubled, 10 px down in the input
    poses = src.camera_poses(meta, boxes)
    cams = [fake_nuscenes.get_sample("s0").cameras[ch] for ch in clip.channels]
    for (T, K), cam in zip(poses, cams):
        np.testing.assert_allclose(T, cam.cam_to_global)
        assert K[0, 0] == 200.0 and K[0, 2] == 200.5 and K[1, 2] == 100.5 + 10  # (c + 0.5) * 2 - 0.5
    # Predicting the true rig exactly, with the same intrinsics, scores zero error.
    T = np.stack([p[0] for p in poses])
    K = [p[1] for p in poses]
    err = rig_rotation_errors(np.linalg.inv(T), T, K, K, clip.steps)
    np.testing.assert_allclose(err, 0.0, atol=1e-5)
