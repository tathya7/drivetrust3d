import csv

import numpy as np
import pytest

from drivetrust3d.eval.benchmark_pixels import load_benchmark_pixels, slice_panels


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
