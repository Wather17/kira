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
