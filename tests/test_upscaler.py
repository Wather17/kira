from threading import Barrier, Lock
from time import sleep

import pytest
from PIL import Image

from kira.upscaler import MangaUpscaler
from kira.utils import get_image_files


@pytest.mark.parametrize("workers", [1, 2])
def test_upscale_preserves_duplicate_names_and_page_order(tmp_path, workers):
    pages = [tmp_path / name for name in ("0000_cover.png", "a/02.png", "a/10.png", "b/02.png")]
    colors = ["red", "green", "blue", "white"]
    for path, color in zip(pages, colors):
        path.parent.mkdir(exist_ok=True)
        Image.new("RGB", (4, 4), color).save(path)
    upscaler = MangaUpscaler(weights_dir=tmp_path / "weights", workers=workers, scale=1)
    upscaler.upscaler = "FALLBACK"

    outputs = upscaler.upscale_batch(pages, tmp_path / "output")

    assert outputs == get_image_files(tmp_path / "output")
    assert len(set(outputs)) == len(pages)
    assert outputs[0].name == "0000_cover.png"
    for output, source in zip(outputs, pages):
        with Image.open(output) as result, Image.open(source) as original:
            assert result.tobytes() == original.tobytes()


def test_upscale_serializes_shared_model(tmp_path, monkeypatch):
    pages = [tmp_path / name for name in ("01.png", "02.png")]
    for path in pages:
        Image.new("RGB", (4, 4), "white").save(path)

    from kira import upscaler as module

    real_read = module.cv2.imread
    reads_ready = Barrier(2)

    def read(path, flags):
        image = real_read(path, flags)
        reads_ready.wait(timeout=5)
        return image

    monkeypatch.setattr(module.cv2, "imread", read)
    active = Lock()
    overlaps = []
    calls = []

    class Model:
        def enhance(self, image, outscale):
            if not active.acquire(blocking=False):
                overlaps.append(True)
                return image, None
            try:
                calls.append(outscale)
                sleep(0.05)
                return image, None
            finally:
                active.release()

    upscaler = MangaUpscaler(weights_dir=tmp_path / "weights", workers=2, verbose=True)
    upscaler.upscaler = Model()

    upscaler.upscale_batch(pages, tmp_path / "output")
    assert overlaps == []
    assert calls == [4, 4]


def test_interrupted_weight_download_leaves_no_partial_file(tmp_path, monkeypatch):
    from kira import upscaler as module

    upscaler = MangaUpscaler(weights_dir=tmp_path / "weights")

    def interrupted_download(url, destination, reporthook):
        destination.write_bytes(b"partial")
        assert not upscaler.weights_path.exists()
        raise OSError("interrupted")

    monkeypatch.setattr(module.urllib.request, "urlretrieve", interrupted_download)
    with pytest.raises(OSError, match="interrupted"):
        upscaler.download_weights_if_needed()
    assert list(upscaler.weights_dir.iterdir()) == []


@pytest.mark.parametrize("size", [-1, 0, 6])
def test_weight_download_publishes_completed_file(tmp_path, monkeypatch, size):
    from kira import upscaler as module

    upscaler = MangaUpscaler(weights_dir=tmp_path / "weights")

    def download(url, destination, reporthook):
        assert destination != upscaler.weights_path
        assert destination.parent == upscaler.weights_dir
        destination.write_bytes(b"weight")
        reporthook(1, 8192, size)
        assert not upscaler.weights_path.exists()

    monkeypatch.setattr(module.urllib.request, "urlretrieve", download)
    assert not upscaler.weights_dir.exists()
    assert upscaler.download_weights_if_needed().read_bytes() == b"weight"
    assert list(upscaler.weights_dir.iterdir()) == [upscaler.weights_path]
    assert upscaler.download_weights_if_needed() == upscaler.weights_path


def test_empty_weight_download_is_rejected(tmp_path, monkeypatch):
    from kira import upscaler as module

    upscaler = MangaUpscaler(weights_dir=tmp_path / "weights")
    monkeypatch.setattr(module.urllib.request, "urlretrieve", lambda *args: None)
    with pytest.raises(OSError, match="empty weights"):
        upscaler.download_weights_if_needed()
    assert list(upscaler.weights_dir.iterdir()) == []


def test_unknown_model_warns_and_does_not_create_weight_directory(tmp_path, capsys):
    upscaler = MangaUpscaler(model_name="missing-model", weights_dir=tmp_path / "weights")
    assert upscaler.model_name == "RealESRGAN_x4plus_anime_6B"
    assert "Unknown model 'missing-model'" in capsys.readouterr().out
    assert not upscaler.weights_dir.exists()


@pytest.mark.parametrize("suffix", [".jpg", ".png"])
def test_upscale_reports_failed_image_write(tmp_path, monkeypatch, suffix):
    from kira import upscaler as module

    upscaler = MangaUpscaler(weights_dir=tmp_path / "weights", scale=1)
    upscaler.upscaler = "FALLBACK"
    page = tmp_path / "page.png"
    Image.new("RGB", (4, 4)).save(page)
    output = tmp_path / f"upscaled{suffix}"

    monkeypatch.setattr(module.cv2, "imwrite", lambda *args: False)
    with pytest.raises(OSError) as error:
        upscaler.upscale_image(page, output)
    assert str(output) in str(error.value)
