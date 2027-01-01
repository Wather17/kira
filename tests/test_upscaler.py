import sys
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


def test_progress_is_labeled_throttled_and_keeps_original_stream_during_suppression(
    tmp_path, monkeypatch
):
    from kira import upscaler as module
    from kira.utils import suppress_stdout_stderr

    pages = [tmp_path / "Vol_02_page_1.png", tmp_path / "Vol_02_page_2.png"]
    for page in pages:
        Image.new("RGB", (8, 8), "white").save(page)

    captured = {}

    class FakeProgress:
        def __init__(self, iterable=None, total=None, desc=None, **kwargs):
            captured.update(desc=desc, total=total, **kwargs)
            self.iterable = iterable

        def __iter__(self):
            return iter(self.iterable)

        def update(self, amount):
            captured.setdefault("updates", []).append(amount)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    monkeypatch.setattr(module, "tqdm", FakeProgress)
    upscaler = MangaUpscaler(workers=2, smart_upscale_min_dim=0)
    original_progress_stream = sys.stderr
    monkeypatch.setattr(module, "_PROGRESS_STREAM", original_progress_stream)

    def fake_upscale_page(source, destination):
        with suppress_stdout_stderr():
            captured.setdefault("suppressed_stream", sys.stderr)
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(source.read_bytes())
        return destination, False

    upscaler._upscale_page = fake_upscale_page
    outputs = upscaler.upscale_batch(pages, tmp_path / "out", label="Vol_02")

    assert [path.name for path in outputs] == [path.name for path in pages]
    assert upscaler.last_batch_stats == {"ai_upscaled_pages": 2, "smart_skipped_pages": 0}
    assert captured["desc"] == "Upscaling Vol_02 (Concurrent)"
    assert captured["mininterval"] >= 1.0
    assert captured["leave"] is False
    assert captured["file"] is original_progress_stream
    assert captured["suppressed_stream"] is not original_progress_stream
    assert captured["updates"] == [1, 1]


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


class _FakeTensor:
    """Minimal numpy-backed tensor stub for testing _TiledSpandrelRunner offline."""

    def __init__(self, array: np.ndarray, dtype=np.float32, device="cpu"):
        self.array = np.asarray(array, dtype=dtype)
        self.dtype = dtype
        self.device = device

    def unsqueeze(self, axis: int):
        return _FakeTensor(np.expand_dims(self.array, axis=axis), dtype=self.dtype, device=self.device)

    def squeeze(self, axis: int):
        return _FakeTensor(np.squeeze(self.array, axis=axis), dtype=self.dtype, device=self.device)

    def to(self, device=None, dtype=None):
        new_dtype = self.dtype if dtype is None else dtype
        new_device = self.device if device is None else str(device)
        return _FakeTensor(self.array, dtype=new_dtype, device=new_device)

    def float(self):
        return _FakeTensor(self.array, dtype=np.float32, device=self.device)

    def clamp(self, lo: float, hi: float):
        return _FakeTensor(np.clip(self.array, lo, hi), dtype=self.dtype, device=self.device)

    def cpu(self):
        return _FakeTensor(self.array, dtype=self.dtype, device="cpu")

    def numpy(self):
        return self.array.copy()


def _make_fake_torch():
    from contextlib import nullcontext

    return SimpleNamespace(
        float16=np.float16,
        float32=np.float32,
        device=lambda name: str(name),
        from_numpy=lambda arr: _FakeTensor(arr, dtype=arr.dtype),
        inference_mode=lambda: nullcontext(),
        backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: False)),
        cuda=SimpleNamespace(
            is_available=lambda: False,
            empty_cache=lambda: None,
            amp=SimpleNamespace(autocast=lambda enabled=False: nullcontext()),
            OutOfMemoryError=type("OutOfMemoryError", (RuntimeError,), {}),
        ),
    )


@pytest.mark.parametrize("scale", [2, 4])
def test_tiled_spandrel_runner_matches_full_inference_without_seams(monkeypatch, scale):
    from kira import upscaler as module

    monkeypatch.setattr(module, "torch", _make_fake_torch())

    # Deterministic pixel-repeat model sensitive to exact neighbor/border alignment.
    class FakeModel:
        def __init__(self):
            self.seen_dtypes = []
            self.eval_called = False
            self.mode = None

        def eval(self):
            self.eval_called = True
            return self

        def to(self, device):
            return self

        def half(self):
            self.mode = "fp16"
            return self

        def float(self):
            self.mode = "fp32"
            return self

        def __call__(self, x: _FakeTensor):
            self.seen_dtypes.append(x.dtype)
            arr = x.array
            # Neighbor-sensitive horizontal blur kernel would differ if tile_pad is wrong.
            out = np.repeat(np.repeat(arr, scale, axis=2), scale, axis=3)
            # Blend slightly with previous pixel along width using reflect-padded edges.
            shifted = np.pad(out, ((0, 0), (0, 0), (0, 0), (1, 0)), mode="edge")[:, :, :, :-1]
            return _FakeTensor(0.5 * out + 0.5 * shifted, dtype=x.dtype, device=x.device)

    rng = np.random.default_rng(42)
    img = rng.integers(0, 256, size=(19, 23, 3), dtype=np.uint8)

    desc_full = SimpleNamespace(model=FakeModel(), scale=scale)
    desc_tiled = SimpleNamespace(model=FakeModel(), scale=scale)

    full_runner = module._TiledSpandrelRunner(desc_full, tile=0, tile_pad=0, pre_pad=2, half=False, device="cpu")
    tiled_runner = module._TiledSpandrelRunner(desc_tiled, tile=7, tile_pad=3, pre_pad=2, half=False, device="cpu")

    full_out, _ = full_runner.enhance(img, outscale=scale)
    tiled_out, _ = tiled_runner.enhance(img, outscale=scale)

    assert full_out.shape == (19 * scale, 23 * scale, 3)
    assert full_out.dtype == np.uint8
    np.testing.assert_array_equal(tiled_out, full_out)
    assert desc_tiled.model.eval_called is True
    assert desc_tiled.model.mode == "fp32"

    # Downscale via outscale != model_scale.
    resized_out, _ = tiled_runner.enhance(img, outscale=1)
    assert resized_out.shape == (19, 23, 3)

    # CUDA + half=True activates FP16.
    desc_cuda = SimpleNamespace(model=FakeModel(), scale=scale)
    cuda_runner = module._TiledSpandrelRunner(desc_cuda, tile=10, tile_pad=2, half=True, device="cuda")
    assert cuda_runner.half is True
    assert desc_cuda.model.mode == "fp16"
    cuda_runner.enhance(img, outscale=scale)
    assert np.float16 in desc_cuda.model.seen_dtypes


def test_load_model_prefers_spandrel_and_falls_back_to_realesrgan_then_lanczos(tmp_path, monkeypatch, capsys):
    import sys
    from kira import upscaler as module

    monkeypatch.setattr(module, "torch", _make_fake_torch())
    custom_weights = tmp_path / "manga_2x.safetensors"
    custom_weights.write_bytes(b"fake-weights")

    class FakeDescriptor:
        def __init__(self):
            self.scale = 2
            self.model = SimpleNamespace(eval=lambda: None, to=lambda d: None, float=lambda: None)

    fake_spandrel = SimpleNamespace(
        ImageModelDescriptor=FakeDescriptor,
        ModelLoader=lambda: SimpleNamespace(load_from_file=lambda path: FakeDescriptor()),
    )
    monkeypatch.setitem(sys.modules, "spandrel", fake_spandrel)

    upscaler = MangaUpscaler(model_name="manga_2x", weights_path=custom_weights, device="cpu", scale=None)
    upscaler._load_model()
    assert upscaler.active_backend == "spandrel"
    assert upscaler.scale == 2
    assert isinstance(upscaler.upscaler, module._TiledSpandrelRunner)

    # When spandrel fails, _load_model falls back to legacy RealESRGANer for catalog models.
    broken_spandrel = SimpleNamespace(
        ImageModelDescriptor=FakeDescriptor,
        ModelLoader=lambda: SimpleNamespace(
            load_from_file=lambda path: (_ for _ in ()).throw(RuntimeError("unsupported arch"))
        ),
    )
    monkeypatch.setitem(sys.modules, "spandrel", broken_spandrel)
    legacy_weights = tmp_path / "weights" / "RealESRGAN_x4plus_anime_6B.pth"
    legacy_weights.parent.mkdir()
    legacy_weights.write_bytes(b"fake-realesrgan")

    legacy_sentinel = SimpleNamespace(tile=400, enhance=lambda img, outscale: (img, None))
    monkeypatch.setattr(
        MangaUpscaler,
        "_load_legacy_realesrgan",
        lambda self: (setattr(self, "upscaler", legacy_sentinel), setattr(self, "active_backend", "realesrgan")),
    )
    u_legacy = MangaUpscaler(weights_dir=legacy_weights.parent, device="cpu")
    u_legacy._load_model()
    assert u_legacy.active_backend == "realesrgan"
    assert u_legacy.upscaler is legacy_sentinel
    assert "Falling back to legacy RealESRGANer" in capsys.readouterr().out

    # When both spandrel and legacy fail, fall back to Lanczos ("FALLBACK").
    monkeypatch.setattr(
        MangaUpscaler,
        "_load_legacy_realesrgan",
        lambda self: (_ for _ in ()).throw(RuntimeError("basicsr broken")),
    )
    u_fallback = MangaUpscaler(weights_dir=legacy_weights.parent, device="cpu")
    u_fallback._load_model()
    assert u_fallback.active_backend == "fallback"
    assert u_fallback.upscaler == "FALLBACK"


def test_download_weights_validates_optional_sha256(tmp_path, monkeypatch):
    import hashlib
    from kira import upscaler as module

    payload = b"verified-model-bytes"
    valid_sha = hashlib.sha256(payload).hexdigest()
    monkeypatch.setitem(
        module.MODEL_URLS,
        "TestModel_2x",
        {"url": "https://example.invalid/model.pth", "scale": 2, "net": "anime_6b", "sha256": valid_sha},
    )

    upscaler = MangaUpscaler(model_name="TestModel_2x", weights_dir=tmp_path / "weights")
    assert upscaler.scale == 2

    # Bad download is rejected and leaves no partial file.
    monkeypatch.setattr(module.urllib.request, "urlretrieve", lambda url, dest, cb: dest.write_bytes(b"corrupt"))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        upscaler.download_weights_if_needed()
    assert list(upscaler.weights_dir.iterdir()) == []

    # Valid download succeeds and passes integrity check on reuse.
    monkeypatch.setattr(module.urllib.request, "urlretrieve", lambda url, dest, cb: dest.write_bytes(payload))
    assert upscaler.download_weights_if_needed() == upscaler.weights_path
    assert upscaler.download_weights_if_needed() == upscaler.weights_path

    # Corrupted existing file is rejected.
    upscaler.weights_path.write_bytes(b"tampered")
    with pytest.raises(ValueError, match="SHA-256 mismatch for existing weights"):
        upscaler.download_weights_if_needed()


def test_mangajanai_catalog_metadata_and_spandrel_only_loading(monkeypatch):
    from kira import upscaler as module

    entry = module.MODEL_URLS["MangaJaNai_2x_1600p"]
    assert entry["scale"] == 2
    assert entry["sha256"] == "6f5923f812dbc5d6aeed727635a21e74cacddce595afe6135cbd95078f6eee44"
    assert entry["license"] == "CC BY-NC 4.0"

    upscaler = MangaUpscaler(model_name="MangaJaNai_2x_1600p")
    calls = []
    monkeypatch.setattr(upscaler, "_load_spandrel_model", lambda: calls.append("spandrel"))
    monkeypatch.setattr(upscaler, "_load_legacy_realesrgan", lambda: calls.append("legacy"))
    monkeypatch.setattr(module, "torch", object())
    upscaler.download_weights_if_needed = lambda: None

    upscaler._load_model()

    assert calls == ["spandrel"]


def test_spandrel_runner_supports_oom_recovery_and_isolation(tmp_path, monkeypatch):
    from kira import upscaler as module

    fake_torch = _make_fake_torch()
    monkeypatch.setattr(module, "torch", fake_torch)

    custom_weights = tmp_path / "custom.safetensors"
    custom_weights.write_bytes(b"weights")
    governor = AdaptiveResourceGovernor(config=GovernorConfig(max_concurrency=2))

    base = MangaUpscaler(
        model_name="custom_2x",
        weights_path=custom_weights,
        backend="spandrel",
        scale=None,
        tile=400,
        governor=governor,
    )
    clone = base.create_isolated_upscaler()
    assert clone.backend == "spandrel"
    assert clone.weights_path == custom_weights
    assert clone._enhance_lock is not base._enhance_lock
    assert clone.governor is governor

    with pytest.raises(ValueError, match="Unsupported upscaler backend"):
        MangaUpscaler(backend="invalid")

    # Verify OOM recovery halves tile and restores both self.tile and runner.tile.
    seen_tiles = []

    class OomOnceRunner(module._TiledSpandrelRunner):
        def _forward_tile(self, tile_rgb):
            seen_tiles.append(self.tile)
            if len(seen_tiles) == 1:
                raise RuntimeError("CUDA out of memory")
            return np.full((tile_rgb.shape[0] * self.scale, tile_rgb.shape[1] * self.scale, 3), 0.5, dtype=np.float32)

    desc = SimpleNamespace(model=SimpleNamespace(), scale=2)
    base.upscaler = OomOnceRunner(desc, tile=400, tile_pad=0, half=False, device="cpu")
    base.scale = 2

    page = tmp_path / "p.png"
    Image.new("RGB", (8, 8), "black").save(page)
    out = tmp_path / "o.png"
    base.upscale_image(page, out)

    assert seen_tiles == [400, 200]
    assert base.tile == 400
    assert base.upscaler.tile == 400
    with Image.open(out) as result:
        assert result.size == (16, 16)


def test_pipeline_dynamic_scale_defaults_to_four_for_legacy_models():
    from kira.pipeline import MangaPipeline

    pipeline = MangaPipeline(model_name="RealESRGAN_x4plus_anime_6B", device="cpu")
    assert pipeline.upscaler.scale == 4
    snapshot = pipeline._resume_config_snapshot()
    assert snapshot["upscaler"]["scale"] == 4
