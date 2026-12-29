import csv

import numpy as np
import pytest

from drivetrust3d.eval.benchmark_pixels import load_benchmark_pixels, slice_panels, typical_scale


def write_run(folder, scenes, night):
    folder.mkdir()
    rows = [{"frame_id": i, "scene": s, "channel": "CAM_BACK" if i % 2 else "CAM_FRONT",
             "night": str(night), "rain": "False", "clip_scale/scale": 2.0, "clip_scale/shift": 0.0}
            for i, s in enumerate(scenes)]
    with open(folder / "frames.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    fid = np.repeat(np.arange(len(scenes), dtype=np.int32), 3)
    np.savez(folder / "pixels.npz", frame_id=fid, pred=np.full(len(fid), 5.0, np.float32),
             gt=np.linspace(5, 50, len(fid)).astype(np.float32), conf=np.ones(len(fid), np.float32),
             motion=np.zeros(len(fid), np.uint8))


def test_pooled_runs_offset_frames_and_keep_their_conditions(tmp_path):
    write_run(tmp_path / "day", ["scene-a", "scene-b"], night=False)
    write_run(tmp_path / "night", ["scene-c"], night=True)
    px = load_benchmark_pixels([tmp_path / "day", tmp_path / "night"], "clip_scale")
    assert len(px.frames) == 3 and len(px) == 9
    assert list(px.frame_id) == [0, 0, 0, 1, 1, 1, 2, 2, 2]
    assert list(px.frame_column("scene")[-3:]) == ["scene-c"] * 3
    np.testing.assert_allclose(px.aligned, 10.0)
    panels = dict(slice_panels(px))
    night = dict(panels["Night"])["night"]
    assert night.sum() == 3 and night[-3:].all()
    assert "Rain" not in panels  # no rain pixels, so no comparison to draw


def test_pooled_runs_must_not_share_scenes(tmp_path):
    write_run(tmp_path / "one", ["scene-a"], night=False)
    write_run(tmp_path / "two", ["scene-a"], night=True)
    with pytest.raises(ValueError, match="scene-a"):
        load_benchmark_pixels([tmp_path / "one", tmp_path / "two"], "clip_scale")


def test_focal_corrected_alignment_rescales_each_image_before_the_shared_scale(tmp_path):
    """Two cameras of one clip see the same depths; the second predicts them twice as far because
    it reads its lens as twice as narrow (predicted focal 2x the true one)."""
    folder = tmp_path / "run"
    folder.mkdir()
    rows = [{"frame_id": i, "clip_id": "scene-a_000", "scene": "scene-a", "channel": ch, "night": "False",
             "rain": "False", "focal_true": 100.0, "focal_pred": f, "clip_scale/scale": 1.0, "clip_scale/shift": 0.0}
            for i, (ch, f) in enumerate([("CAM_FRONT", 100.0), ("CAM_BACK", 200.0)])]
    with open(folder / "frames.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    gt = np.array([10, 20, 30, 10, 20, 30], np.float32)
    pred = np.array([5, 10, 15, 10, 20, 30], np.float32)  # half the true depth; doubled on CAM_BACK
    np.savez(folder / "pixels.npz", frame_id=np.repeat([0, 1], 3).astype(np.int32), pred=pred, gt=gt,
             conf=np.ones(6, np.float32), motion=np.zeros(6, np.uint8))
    focal = load_benchmark_pixels(folder, "clip_scale_focal")
    np.testing.assert_allclose(focal.aligned, gt, rtol=1e-6)
    np.testing.assert_allclose(focal.clip_scale, 2.0)  # the clip's scale, before each image's focal factor
    shared = load_benchmark_pixels(folder, "clip_scale")
    np.testing.assert_allclose(shared.aligned, pred)  # the stored scale, 1.0: no correction
    assert shared.clip_scale is None
    with pytest.raises(ValueError):
        typical_scale(shared)


def test_the_typical_scale_is_the_median_over_clips_not_images(tmp_path):
    folder = tmp_path / "run"
    folder.mkdir()
    clips = ["a_000"] * 4 + ["b_000", "c_000"]  # clip a has four images, b and c one each
    rows = [{"frame_id": i, "clip_id": c, "scene": c[0], "channel": "CAM_FRONT", "night": "False", "rain": "False",
             "focal_true": 100.0, "focal_pred": 100.0} for i, c in enumerate(clips)]
    with open(folder / "frames.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    scale = np.array([10.0] * 4 + [20.0, 30.0])  # LiDAR depth over predicted depth, per image
    np.savez(folder / "pixels.npz", frame_id=np.arange(6, dtype=np.int32), pred=np.ones(6, np.float32),
             gt=scale.astype(np.float32), conf=np.ones(6, np.float32), motion=np.zeros(6, np.uint8))
    assert typical_scale(load_benchmark_pixels(folder, "clip_scale_focal")) == pytest.approx(20.0)


def test_focal_corrected_alignment_needs_focal_columns(tmp_path):
    write_run(tmp_path / "old", ["scene-a"], night=False)
    with pytest.raises(ValueError, match="focal"):
        load_benchmark_pixels(tmp_path / "old", "clip_scale_focal")


def test_view_similarity_reads_robustvggts_csv_with_no_value_for_each_first_image(tmp_path):
    from drivetrust3d.eval.benchmark_pixels import view_similarity

    with open(tmp_path / "bench.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["clip_id", "step", "channel", "cosine", "score"])
        for clip_id in ("c0", "c1"):
            for k, channel in enumerate(("FRONT", "LEFT", "RIGHT")):
                w.writerow([clip_id, 0, channel, 0.9 - 0.1 * k, 0.0])
    frames = [{"clip_id": c, "step": "0", "channel": ch} for c in ("c1", "c0") for ch in ("RIGHT", "FRONT", "LEFT")]
    got = view_similarity(tmp_path, [tmp_path / "bench"], frames)
    np.testing.assert_allclose(got, [0.7, np.nan, 0.8, 0.7, np.nan, 0.8])
    with pytest.raises(FileNotFoundError):
        view_similarity(tmp_path, [tmp_path / "other"], frames)
