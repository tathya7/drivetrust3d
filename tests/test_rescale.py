import json

import numpy as np
import pytest

from drivetrust3d.uncertainty.calibrator import PixelCalibrator, level_factors

LEVELS = np.array([0.1, 0.5, 0.9])


def calibrator(seed=0, n=20000, spread=1.0):
    rng = np.random.default_rng(seed)
    conf = rng.uniform(1, 10, n)
    depth = rng.uniform(1, 60, n)
    err = spread * np.abs(rng.normal(0, 0.05 + 0.01 * depth / conf))
    camera = rng.integers(0, 2, n)
    cal = PixelCalibrator.fit(conf, depth, err, LEVELS, camera=camera, camera_names=["A", "B"],
                              n_conf_bins=4, min_pixels=200)
    return cal, conf, depth, err, camera


def test_rescaled_scales_each_level_keeps_the_cells_and_records_the_factors():
    cal, conf, depth, *_ = calibrator()
    factors = np.array([2.0, 1.0, 1.1])
    out = cal.rescaled(factors)
    np.testing.assert_allclose(out.table(), np.maximum.accumulate(cal.table() * factors, axis=1))
    assert (np.diff(out.table(), axis=1) >= 0).all()  # level 0.1 doubled past 0.5: kept in order
    np.testing.assert_array_equal(out.index(conf, depth), cal.index(conf, depth))
    twice = PixelCalibrator.from_dict(json.loads(json.dumps(out.rescaled(factors).to_dict())))
    np.testing.assert_allclose(twice.meta["rescale_factors"], factors ** 2)
    with pytest.raises(ValueError):
        cal.rescaled([1.0, 1.0])
    with pytest.raises(ValueError):
        cal.rescaled([1.0, 0.0, 1.0])


def test_factors_fitted_on_a_rig_with_larger_errors_cover_its_levels():
    cal, *_ = calibrator(seed=0)
    _, conf, depth, err, camera = calibrator(seed=1, spread=1.6)  # another rig: errors 1.6x
    rows = cal.index(conf, depth, camera, ["A", "B"])
    assert (err <= cal.table()[rows, 2]).mean() < 0.8  # the old bounds under-cover
    factors = level_factors(err, cal.table()[rows], LEVELS)
    covered = (err[:, None] <= cal.rescaled(factors).table()[rows]).mean(axis=0)
    np.testing.assert_allclose(covered, LEVELS, atol=0.01)
    with pytest.raises(ValueError):
        level_factors(np.empty(0), np.empty((0, 3)), LEVELS)


def test_depth_at_input_moves_returns_into_the_content_box_and_keeps_the_nearest():
    from drivetrust3d.run import depth_at_input

    native = np.zeros((4, 8), np.float32)
    native[0, 0] = 5.0
    native[3, 7] = 7.0
    native[3, 6] = 9.0  # same input pixel as (3, 7) at half size: the nearer one stays
    out = depth_at_input(native, (10, 20, 4, 2), (30, 40))
    assert out.shape == (40, 30) and (out > 0).sum() == 2
    assert out[20, 10] == 5.0 and out[21, 13] == 7.0


def test_the_command_rescales_a_module_on_your_own_clips(tmp_path, monkeypatch, capsys):
    pytest.importorskip("torch")
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    from PIL import Image

    import drivetrust3d.backbones.vggt as vggt
    from drivetrust3d import cli
    from drivetrust3d.uncertainty.module import TrustModule
    from test_module import CAMERAS
    from test_run import FakeVGGT, images, module_with_similarity

    module = module_with_similarity()
    module.save(tmp_path / "m.json")
    rng = np.random.default_rng(5)
    clips = []
    for c in range(6):
        names, maps = [], []
        for i, img in enumerate(images()):
            names.append(f"c{c}_{i}.png")
            Image.fromarray(img).save(tmp_path / names[-1])
            maps.append(f"c{c}_{i}.npy")
            depth = rng.uniform(2.0, 30.0, img.shape[:2]).astype(np.float32)
            depth[rng.random(depth.shape) < 0.5] = 0  # half the pixels without a return
            np.save(tmp_path / maps[-1], depth)
        clips.append({"name": f"clip{c}", "images": names, "channels": CAMERAS, "lidar": maps, "check": c >= 4})
    (tmp_path / "rig.json").write_text(json.dumps({"clips": clips}))
    monkeypatch.setattr(vggt, "VGGTBackbone", lambda device="auto": FakeVGGT())
    cli.main(["rescale", "--clips", str(tmp_path / "rig.json"), "--module", str(tmp_path / "m.json"),
              "--save", str(tmp_path / "rig" / "new.json"), "--device", "cpu"])
    printed = capsys.readouterr().out
    out = TrustModule.load(tmp_path / "rig" / "new.json")
    r = out.meta["rescaled"]
    assert r["clips"] == 4 and r["data"].endswith("rig.json") and len(r["factors"]) == len(out.calibrator.levels) == 9
    assert out.typical_scale > 0 and out.view_quantiles.tolist() == module.view_quantiles.tolist()
    assert "fit 4: clip3" in printed and "on 2 held-out clips" in printed
    held_out = float(printed.split("cover ")[1].split("% rescaled")[0].split(", ")[1])
    assert abs(held_out - 90) < 2
