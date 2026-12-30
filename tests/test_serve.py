import base64
import io

import numpy as np
import pytest

pytest.importorskip("torch")
matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")

from drivetrust3d import serve  # noqa: E402
from test_module import CAMERAS  # noqa: E402
from test_run import FakeVGGT, images, module_with_similarity  # noqa: E402


def encoded(img: np.ndarray, fmt: str = "PNG") -> str:
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format=fmt)
    return base64.b64encode(buf.getvalue()).decode("ascii")


@pytest.fixture
def worker(monkeypatch):
    monkeypatch.setitem(serve._loaded, "pair", (FakeVGGT(), module_with_similarity()))


def job(imgs=None, cameras=CAMERAS, **extra):
    imgs = images() if imgs is None else imgs
    return {"input": {"images": [{"camera": c, "data": encoded(i)} for c, i in zip(cameras, imgs)], **extra}}


def test_a_job_returns_the_verdicts_and_the_figure(worker):
    out = serve.handle(job())
    assert "error" not in out
    s = out["summary"]
    assert s["scale_source"] == "none" and s["flagged"] == 1 and [c["camera"] for c in s["cameras"]] == CAMERAS
    assert base64.b64decode(out["figure_png"])[:8] == b"\x89PNG\r\n\x1a\n"
    assert serve.handle(job(scale=25.0))["summary"]["scale"] == 25.0


def test_bad_jobs_get_an_error_not_an_exception(worker):
    assert "error" in serve.handle({"input": {}})
    assert "error" in serve.handle(job(images() * 2, CAMERAS * 2))  # 12 images
    assert "error" in serve.handle(job(scale=-1))
    assert "error" in serve.handle(job(scale="big"))
    bad = job()
    bad["input"]["images"][2]["data"] = "not base64!"
    assert "image 3" in serve.handle(bad)["error"]
    nameless = job()
    del nameless["input"]["images"][0]["camera"]
    assert "image 1" in serve.handle(nameless)["error"]


def test_wide_images_are_shrunk_and_jpegs_read():
    wide = np.zeros((1200, 3200, 3), np.uint8)
    assert serve.decode(encoded(wide, "JPEG")).shape == (600, 1600, 3)
    assert serve.decode(encoded(wide[:90, :160])).shape == (90, 160, 3)


def test_the_cached_vggt_is_found(tmp_path):
    assert serve.vggt_checkpoint(tmp_path) == "facebook/VGGT-1B"  # nothing cached: from the Hub
    snap = tmp_path / "models--facebook--VGGT-1B" / "snapshots" / "abc123"
    snap.mkdir(parents=True)
    (snap / "model.safetensors").write_bytes(b"")
    assert serve.vggt_checkpoint(tmp_path) == str(snap)
