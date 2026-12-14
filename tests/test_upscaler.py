from threading import Barrier, Lock
from time import sleep
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
from PIL import Image

from kira.resources import AdaptiveResourceGovernor, GovernorConfig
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


def test_upscale_image_recovers_from_cuda_oom_by_halving_tile(tmp_path, monkeypatch):
    from kira import upscaler as module

    empty_cache = MagicMock()
    fake_torch = SimpleNamespace(
        device=lambda name: name,
        cuda=SimpleNamespace(
            is_available=lambda: True,
            empty_cache=empty_cache,
            OutOfMemoryError=type("OutOfMemoryError", (RuntimeError,), {}),
        ),
    )
    monkeypatch.setattr(module, "torch", fake_torch)

    governor = AdaptiveResourceGovernor(
        config=GovernorConfig(max_concurrency=3, cooldown_seconds=10.0)
    )
    page = tmp_path / "page.png"
    Image.new("RGB", (4, 4), "black").save(page)
    out = tmp_path / "out.png"

    seen_tiles = []

    class OomThenSuccessModel:
        def __init__(self, tile):
            self.tile = tile

        def enhance(self, image, outscale):
            seen_tiles.append(self.tile)
            if len(seen_tiles) == 1:
                raise RuntimeError("CUDA out of memory. Tried to allocate 512.00 MiB")
            # Return distinct solid green array to verify neural path (not Lanczos black)
            h, w = image.shape[:2]
            neural = np.zeros((h * outscale, w * outscale, 3), dtype=np.uint8)
            neural[:, :, 1] = 255
            return neural, None

    upscaler = MangaUpscaler(
        weights_dir=tmp_path / "weights",
        scale=2,
        tile=400,
        verbose=True,
        governor=governor,
    )
    upscaler.upscaler = OomThenSuccessModel(tile=400)

    result = upscaler.upscale_image(page, out)

    assert seen_tiles == [400, 200]
    assert upscaler.tile == 400
    assert upscaler.upscaler.tile == 400
    assert governor.current_limit == 1
    assert governor.oom_count == 1
    assert empty_cache.call_count >= 1
    with Image.open(result) as img:
        assert img.size == (8, 8)
        assert img.getpixel((0, 0)) == (0, 255, 0)


def test_upscale_image_oom_recovery_respects_min_tile_and_second_retry(tmp_path, monkeypatch):
    from kira import upscaler as module

    FakeOom = type("OutOfMemoryError", (Exception,), {})
    fake_torch = SimpleNamespace(
        device=lambda name: name,
        cuda=SimpleNamespace(
            is_available=lambda: True,
            empty_cache=MagicMock(),
            OutOfMemoryError=FakeOom,
        ),
    )
    monkeypatch.setattr(module, "torch", fake_torch)

    page = tmp_path / "page.png"
    Image.new("RGB", (4, 4), "black").save(page)
    out = tmp_path / "out.png"

    seen_tiles = []

    class TwoOomsThenSuccessModel:
        def __init__(self, tile):
            self.tile = tile

        def enhance(self, image, outscale):
            seen_tiles.append(self.tile)
            if len(seen_tiles) <= 2:
                raise FakeOom("allocator failed")
            h, w = image.shape[:2]
            neural = np.full((h * outscale, w * outscale, 3), 200, dtype=np.uint8)
            return neural, None

    upscaler = MangaUpscaler(weights_dir=tmp_path / "weights", scale=2, tile=300, verbose=True)
    upscaler.upscaler = TwoOomsThenSuccessModel(tile=300)

    result = upscaler.upscale_image(page, out)

    assert seen_tiles == [300, 150, 128]
    assert upscaler.tile == 300
    assert upscaler.upscaler.tile == 300
    with Image.open(result) as img:
        assert img.getpixel((0, 0)) == (200, 200, 200)


def test_upscale_image_falls_back_to_lanczos_after_exhausting_oom_retries(tmp_path):
    governor = AdaptiveResourceGovernor(config=GovernorConfig(max_concurrency=2))
    page = tmp_path / "page.png"
    Image.new("RGB", (4, 4), "red").save(page)
    out = tmp_path / "out.png"

    seen_tiles = []

    class AlwaysOomModel:
        def __init__(self, tile):
            self.tile = tile

        def enhance(self, image, outscale):
            seen_tiles.append(self.tile)
            raise RuntimeError("CUDA out of memory")

    upscaler = MangaUpscaler(
        weights_dir=tmp_path / "weights",
        scale=2,
        tile=400,
        verbose=True,
        governor=governor,
    )
    upscaler.upscaler = AlwaysOomModel(tile=400)

    result = upscaler.upscale_image(page, out)

    assert seen_tiles == [400, 200, 128]
    assert upscaler.tile == 400
    assert upscaler.upscaler.tile == 400
    assert governor.oom_count == 3
    with Image.open(result) as img:
        assert img.size == (8, 8)
        assert img.getpixel((0, 0)) == (255, 0, 0)


def test_upscale_image_non_oom_error_does_not_retry_or_report_oom(tmp_path):
    governor = AdaptiveResourceGovernor(config=GovernorConfig(max_concurrency=2))
    page = tmp_path / "page.png"
    Image.new("RGB", (4, 4), "blue").save(page)
    out = tmp_path / "out.png"

    calls = []

    class BrokenModel:
        tile = 400

        def enhance(self, image, outscale):
            calls.append(self.tile)
            raise RuntimeError("unexpected tensor shape")

    upscaler = MangaUpscaler(
        weights_dir=tmp_path / "weights",
        scale=1,
        tile=400,
        verbose=True,
        governor=governor,
    )
    upscaler.upscaler = BrokenModel()

    result = upscaler.upscale_image(page, out)

    assert calls == [400]
    assert governor.oom_count == 0
    assert governor.current_limit == 2
    with Image.open(result) as img:
        assert img.getpixel((0, 0)) == (0, 0, 255)


def test_create_isolated_upscaler_shares_weights_and_governor_with_independent_state(tmp_path):
    governor = AdaptiveResourceGovernor(config=GovernorConfig(max_concurrency=2))
    base = MangaUpscaler(
        model_name="RealESRGAN_x4plus_anime_6B",
        scale=4,
        tile=600,
        tile_pad=12,
        pre_pad=2,
        half=False,
        device="cpu",
        grayscale=True,
        max_dimension=2000,
        weights_dir=tmp_path / "weights",
        verbose=True,
        workers=2,
        governor=governor,
    )
    base.upscaler = object()

    isolated = base.create_isolated_upscaler()

    assert isolated is not base
    assert isolated.upscaler is None
    assert isolated._enhance_lock is not base._enhance_lock
    assert isolated.weights_dir == base.weights_dir
    assert isolated.weights_path == base.weights_path
    assert isolated.governor is governor
    assert isolated.model_name == base.model_name
    assert isolated.tile == 600
    assert isolated.tile_pad == 12
    assert isolated.pre_pad == 2
    assert isolated.grayscale is True
    assert isolated.max_dimension == 2000

    other_governor = AdaptiveResourceGovernor(config=GovernorConfig(max_concurrency=3))
    override = base.create_isolated_upscaler(governor=other_governor, tile=800)
    assert override.governor is other_governor
    assert override.tile == 800
    assert override.weights_path == base.weights_path


def test_smart_upscale_skips_model_on_high_resolution_batch(tmp_path, monkeypatch):
    page = tmp_path / "portrait.png"
    Image.new("RGB", (2000, 2800), (60, 60, 60)).save(page)
    upscaler = MangaUpscaler(grayscale=True, workers=2)
    load = MagicMock(side_effect=AssertionError("model must stay unloaded"))
    monkeypatch.setattr(upscaler, "_load_model", load)
    outputs = upscaler.upscale_batch([page] * 2, tmp_path / "output")

    load.assert_not_called()
    assert upscaler.last_batch_stats == {"ai_upscaled_pages": 0, "smart_skipped_pages": 2}
    for path in outputs:
        with Image.open(path) as result:
            assert result.mode == "L"
            assert result.size == (1714, 2400)
            assert result.getextrema() == (60, 60)


@pytest.mark.parametrize("min_dim,expected_indexes", [(2000, [1, 2]), (0, [0, 1, 2]), (None, [0, 1, 2])])
def test_smart_upscale_classifies_spread_and_can_force_upscale(tmp_path, min_dim, expected_indexes):
    sizes = [(2200, 3000), (2100, 1400), (800, 1200)]
    pages = [tmp_path / f"page_{index}.png" for index in range(len(sizes))]
    for path, size in zip(pages, sizes):
        Image.new("RGB", size, "white").save(path)

    upscaler = MangaUpscaler(smart_upscale_min_dim=min_dim, workers=2)
    model = MagicMock()
    model.enhance.side_effect = lambda image, outscale: (image, None)
    upscaler.upscaler = model
    upscaler.upscale_batch(pages, tmp_path / "output")

    processed_sizes = [call.args[0].shape[1::-1] for call in model.enhance.call_args_list]
    assert sorted(processed_sizes) == sorted(sizes[index] for index in expected_indexes)
    assert upscaler.last_batch_stats == {
        "ai_upscaled_pages": len(expected_indexes),
        "smart_skipped_pages": len(sizes) - len(expected_indexes),
    }
    upscaler.upscale_batch([], tmp_path / "output")
    assert upscaler.last_batch_stats == {"ai_upscaled_pages": 0, "smart_skipped_pages": 0}


def test_smart_upscale_validates_and_clones_threshold():
    with pytest.raises(ValueError, match="smart_upscale_min_dim"):
        MangaUpscaler(smart_upscale_min_dim=-1)
    assert MangaUpscaler(smart_upscale_min_dim=550).create_isolated_upscaler().smart_upscale_min_dim == 550


@pytest.mark.parametrize("grayscale", [False, True])
def test_auto_levels_is_opt_in_on_smart_skipped_pages(tmp_path, grayscale):
    scan = np.full((30, 40), 220, dtype=np.uint8)
    scan[:, :10] = 45
    source = tmp_path / "scan.png"
    Image.fromarray(scan).save(source)
    upscaler = MangaUpscaler(smart_upscale_min_dim=1, grayscale=grayscale)
    unchanged = upscaler.upscale_image(source, tmp_path / "unchanged.png")
    with Image.open(unchanged) as image:
        np.testing.assert_array_equal(np.asarray(image.convert("L")), scan)

    adjusted = MangaUpscaler(smart_upscale_min_dim=1, grayscale=grayscale, auto_levels=True)
    worker = adjusted.create_isolated_upscaler()
    output = worker.upscale_image(source, tmp_path / "adjusted.png")
    with Image.open(output) as image:
        assert image.mode == ("L" if grayscale else "RGB")
        assert image.convert("L").getextrema() == (0, 255)
