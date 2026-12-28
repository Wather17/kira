import tempfile
import shutil
from pathlib import Path
from unittest.mock import patch
import pytest
from PIL import Image
from kira.canvas import CanvasConfig
from kira.pipeline import MangaPipeline
from kira.utils import create_cbz_archive


@pytest.mark.parametrize("profile,output_format,enabled", [
    ("K11", "EPUB", True),
    ("K11", "AZW3", True),
    ("K11", "CBZ", False),
    ("K11", "KFX", False),
    ("KPW5", "EPUB", False),
])
def test_pipeline_canvas_default(profile, output_format, enabled):
    pipeline = MangaPipeline(kindle_profile=profile, output_format=output_format)
    assert pipeline.converter.canvas == CanvasConfig(enabled=enabled)


def test_pipeline_preserves_canvas_opt_out():
    config = CanvasConfig(enabled=False)
    assert MangaPipeline(canvas=config).converter.canvas == config


def _make_cbz(tmp_path: Path, title: str, n_pages: int) -> Path:
    manga_src = tmp_path / f"{title}_pages"
    manga_src.mkdir()
    for i in range(1, n_pages + 1):
        img = Image.new('RGB', (200, 300), color='white')
        img.save(manga_src / f"page_{i:02d}.jpg")
    cbz_input = tmp_path / f"{title}.cbz"
    create_cbz_archive(manga_src, cbz_input)
    return cbz_input


@pytest.mark.parametrize("format_requested, status", [("CBZ", "ok"), ("EPUB", "fallback")])
def test_manga_pipeline_end_to_end(format_requested, status):
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        cbz_input = _make_cbz(tmp_path, "OnePiece_Ch01", 2)

        out_dir = tmp_path / "output_drive"

        # Initialize pipeline (uses fallback upscaling / convert if torch/realesrgan weights not downloaded in test)
        pipeline = MangaPipeline(
            model_name="RealESRGAN_x4plus_anime_6B",
            scale=4,
            tile=400,
            device="cpu",
            kindle_profile="KPW5",
            output_format=format_requested
        )

        pipeline.converter.kcc_bin = None
        stats = pipeline.process_item(cbz_input, out_dir)
        assert stats['title'] == "OnePiece_Ch01"
        assert stats['pages'] == 2
        assert Path(stats['output']).exists()
        assert Path(stats['output']).suffix == '.cbz'
        assert stats['status'] == status


def test_manga_pipeline_concurrent_workers():
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        cbz_input = _make_cbz(tmp_path, "Bleach_Ch01", 4)

        out_dir = tmp_path / "output_drive"

        # Initialize pipeline with 2 concurrent workers
        pipeline = MangaPipeline(
            model_name="RealESRGAN_x4plus_anime_6B",
            scale=4,
            tile=400,
            device="cpu",
            kindle_profile="KPW5",
            output_format="CBZ",
            workers=2
        )

        stats = pipeline.process_item(cbz_input, out_dir)
        assert stats['title'] == "Bleach_Ch01"
        assert stats['pages'] == 4
        assert Path(stats['output']).exists()


def test_pipeline_work_dir_uses_safe_temp_when_no_temp_dir():
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        cbz_input = _make_cbz(tmp_path, "Naruto_Ch01", 1)
        out_dir = tmp_path / "output_colab"
        safe_dir = tmp_path / "safe_kira_temp"

        with patch("kira.pipeline.get_safe_temp_dir", return_value=safe_dir) as mock_safe:
            pipeline = MangaPipeline(
                model_name="RealESRGAN_x4plus_anime_6B",
                scale=4,
                tile=400,
                device="cpu",
                kindle_profile="KPW5",
                output_format="CBZ"
            )
            stats = pipeline.process_item(cbz_input, out_dir)
        assert stats['title'] == "Naruto_Ch01"
        mock_safe.assert_called_once_with("work")
        assert Path(stats['output']).exists()


def test_pipeline_work_dir_respects_explicit_temp_dir():
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        cbz_input = _make_cbz(tmp_path, "DeathNote_Ch01", 1)
        out_dir = tmp_path / "output_explicit"
        explicit_temp = tmp_path / "my_temp_dir"

        pipeline = MangaPipeline(
            model_name="RealESRGAN_x4plus_anime_6B",
            scale=4,
            tile=400,
            device="cpu",
            kindle_profile="KPW5",
            output_format="CBZ"
        )
        stats = pipeline.process_item(cbz_input, out_dir, temp_dir=explicit_temp)
        assert stats['title'] == "DeathNote_Ch01"
        assert Path(stats['output']).exists()


def test_pipeline_keep_extracted_isolates_consecutive_items():
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        first = _make_cbz(tmp_path, "First", 1)
        second = _make_cbz(tmp_path, "Second", 3)
        work_base = tmp_path / "preserved_work"
        out_dir = tmp_path / "output"

        pipeline = MangaPipeline(
            device="cpu",
            output_format="CBZ",
            keep_extracted=True,
        )
        converted_inputs = []

        def fake_upscale(images, output_dir):
            output_dir.mkdir(parents=True, exist_ok=True)
            result = []
            for image in images:
                target = output_dir / image.name
                shutil.copy2(image, target)
                result.append(target)
            return result

        def fake_convert(input_path, output_dir, title):
            converted_inputs.append(sorted(path.name for path in Path(input_path).iterdir()))
            output = Path(output_dir) / f"{title}.cbz"
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_bytes(b"converted")
            return output

        pipeline.upscaler.upscale_batch = fake_upscale
        pipeline.converter.convert = fake_convert

        pipeline.process_item(first, out_dir, temp_dir=work_base)
        pipeline.process_item(second, out_dir, temp_dir=work_base)

        assert len(converted_inputs) == 2
        assert len(converted_inputs[0]) == 1
        assert len(converted_inputs[1]) == 3
        assert len(list(work_base.iterdir())) == 2


def test_pipeline_records_batch_failures_while_continuing():
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        input_dir = tmp_path / "inputs"
        input_dir.mkdir()
        for name in ("good", "broken"):
            item_dir = input_dir / name
            item_dir.mkdir()
            Image.new('RGB', (10, 10), color='white').save(item_dir / "page.jpg")

        pipeline = MangaPipeline(output_format="CBZ", device="cpu")

        def fake_process(item, output_dir):
            if item.name == "broken":
                raise ValueError("invalid archive")
            return {"title": item.name}

        pipeline.process_item = fake_process
        results = pipeline.process_directory(input_dir, tmp_path / "output")

        assert results == [{"title": "good"}]
        assert pipeline.last_failures == [
            {"item": str(input_dir / "broken"), "error": "invalid archive"}
        ]


def _make_fake_pipeline(**kwargs):
    defaults = dict(device="cpu", kindle_profile="KPW5", output_format="CBZ", keep_upscaled_cbz=False, workers=1)
    defaults.update(kwargs)
    pipeline = MangaPipeline(**defaults)

    def fake_upscale(images, output_dir):
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        out = []
        for img in images:
            dst = output_dir / img.name
            shutil.copy2(img, dst)
            out.append(dst)
        return out

    pipeline.upscaler.upscale_batch = fake_upscale
    return pipeline


def _make_nested_bundle(tmp_path: Path, name: str, count: int, as_cbz: bool = True) -> Path:
    import zipfile
    bundle_dir = tmp_path / f"{name}_src"
    bundle_dir.mkdir()
    bundle_path = tmp_path / f"{name}.zip"
    with zipfile.ZipFile(bundle_path, "w") as zf:
        for ch in range(1, count + 1):
            ch_dir = bundle_dir / f"Ch_{ch:02d}"
            ch_dir.mkdir()
            img_path = ch_dir / "page_01.jpg"
            Image.new("RGB", (12, 16), color=(ch * 30, 10, 10)).save(img_path)
            if as_cbz:
                cbz_path = bundle_dir / f"Ch_{ch:02d}.cbz"
                create_cbz_archive(ch_dir, cbz_path)
                zf.write(cbz_path, f"Ch_{ch:02d}.cbz")
            else:
                zf.write(img_path, f"Ch_{ch:02d}/page_01.jpg")
    return bundle_path


def test_pipeline_validates_auto_merge_options():
    with pytest.raises(ValueError, match="auto_merge_mode"):
        MangaPipeline(auto_merge_mode="invalid")
    with pytest.raises(ValueError, match="chapters_per_volume"):
        MangaPipeline(chapters_per_volume=-1)
    with pytest.raises(ValueError, match="chapters_per_volume"):
        MangaPipeline(auto_merge_mode="chunks", chapters_per_volume=0)


def test_pipeline_official_zero_volumes_fails_explicitly(monkeypatch, tmp_path):
    from kira.providers import OnlineMangaProvider

    monkeypatch.setattr(OnlineMangaProvider, "fetch_volume_chapter_mapping", classmethod(lambda cls, t, meta=None: None))
    monkeypatch.setattr(OnlineMangaProvider, "search_manga_metadata", classmethod(lambda cls, t: None))
    monkeypatch.setattr(OnlineMangaProvider, "fetch_volume_covers", classmethod(lambda cls, t, meta=None: {}))

    bundle = _make_nested_bundle(tmp_path, "UnknownManga", 2, as_cbz=True)
    pipeline = _make_fake_pipeline(auto_merge_mode="official")

    with pytest.raises(RuntimeError, match="0 volumes"):
        pipeline.process_item(bundle, tmp_path / "out_item")

    in_dir = tmp_path / "dir_in"
    in_dir.mkdir()
    shutil.copy2(bundle, in_dir / "UnknownManga.zip")
    results = pipeline.process_directory(in_dir, tmp_path / "out_dir")
    assert results == []
    assert len(pipeline.last_failures) == 1
    assert "0 volumes" in pipeline.last_failures[0]["error"]


def test_pipeline_chunks_bundle_collects_all_volumes_in_process_directory(monkeypatch, tmp_path):
    from kira.providers import OnlineMangaProvider

    monkeypatch.setattr(OnlineMangaProvider, "search_manga_metadata", classmethod(lambda cls, t: None))
    monkeypatch.setattr(OnlineMangaProvider, "fetch_volume_covers", classmethod(lambda cls, t, meta=None: {}))

    in_dir = tmp_path / "inputs"
    in_dir.mkdir()
    bundle = _make_nested_bundle(tmp_path, "MySeries", 3, as_cbz=True)
    shutil.copy2(bundle, in_dir / "MySeries.zip")

    out_dir = tmp_path / "out"
    pipeline = _make_fake_pipeline(auto_merge_mode="chunks", chapters_per_volume=2)
    results = pipeline.process_directory(in_dir, out_dir)

    assert len(results) == 2
    assert sorted(p.name for p in out_dir.glob("*.cbz")) == ["MySeries_Vol_01.cbz", "MySeries_Vol_02.cbz"]


def test_pipeline_off_chapters_skips_volume_merger(monkeypatch, tmp_path):
    from kira.merger import VolumeMerger

    def fail_merger(*args, **kwargs):
        raise AssertionError("VolumeMerger must not be called in off_chapters mode")

    monkeypatch.setattr(VolumeMerger, "merge_all_volumes", fail_merger)

    in_dir = tmp_path / "inputs"
    in_dir.mkdir()
    bundle = _make_nested_bundle(tmp_path, "SplitSeries", 2, as_cbz=False)
    shutil.copy2(bundle, in_dir / "SplitSeries.zip")

    out_dir = tmp_path / "out"
    pipeline = _make_fake_pipeline(auto_merge_mode="off_chapters")
    results = pipeline.process_directory(in_dir, out_dir)

    assert len(results) == 2
    assert sorted(p.name for p in out_dir.glob("*.cbz")) == ["Ch_01.cbz", "Ch_02.cbz"]


@pytest.mark.parametrize("as_cbz", [True, False])
def test_pipeline_off_single_combines_bundle_without_volume_merger(monkeypatch, tmp_path, as_cbz):
    import zipfile
    from kira.merger import VolumeMerger

    def fail_merger(*args, **kwargs):
        raise AssertionError("VolumeMerger must not be called in off_single mode")

    monkeypatch.setattr(VolumeMerger, "merge_all_volumes", fail_merger)

    bundle = _make_nested_bundle(tmp_path, "SingleBook", 3, as_cbz=as_cbz)
    out_dir = tmp_path / "out"
    pipeline = _make_fake_pipeline(auto_merge_mode="off_single")
    stat = pipeline.process_item(bundle, out_dir)

    assert stat["pages"] == 3
    out_cbz = out_dir / "SingleBook.cbz"
    assert out_cbz.is_file()
    with zipfile.ZipFile(out_cbz) as zf:
        images = [n for n in zf.namelist() if n.endswith(".jpg")]
        assert len(images) == 3


def test_pipeline_directory_off_chapters_off_single_and_custom_mapping(monkeypatch, tmp_path):
    import zipfile
    from kira.merger import VolumeMerger
    from kira.providers import OnlineMangaProvider

    monkeypatch.setattr(OnlineMangaProvider, "search_manga_metadata", classmethod(lambda cls, t: None))
    monkeypatch.setattr(OnlineMangaProvider, "fetch_volume_covers", classmethod(lambda cls, t, meta=None: {}))

    chapters_dir = tmp_path / "LooseSeries"
    chapters_dir.mkdir()
    for ch in (1, 2):
        ch_folder = chapters_dir / f"Ch_{ch:02d}"
        ch_folder.mkdir()
        Image.new("RGB", (10, 12), color=(ch * 40, 0, 0)).save(ch_folder / "01.jpg")
        create_cbz_archive(ch_folder, chapters_dir / f"Ch_{ch:02d}.cbz")
        shutil.rmtree(ch_folder)

    # 1. off_chapters on directory
    out_ch = tmp_path / "out_chapters"
    p_ch = _make_fake_pipeline(auto_merge_mode="off_chapters")
    res_ch = p_ch.process_directory(chapters_dir, out_ch)
    assert len(res_ch) == 2
    assert sorted(p.name for p in out_ch.glob("*.cbz")) == ["Ch_01.cbz", "Ch_02.cbz"]

    # 2. off_single on directory
    out_single = tmp_path / "out_single"
    p_single = _make_fake_pipeline(auto_merge_mode="off_single")
    res_single = p_single.process_directory(chapters_dir, out_single)
    assert len(res_single) == 1
    assert (out_single / "LooseSeries.cbz").is_file()
    with zipfile.ZipFile(out_single / "LooseSeries.cbz") as zf:
        assert len([n for n in zf.namelist() if n.endswith(".jpg")]) == 2

    # 3. custom volume_mapping file path in official mode
    mapping_file = tmp_path / "custom_map.json"
    mapping_file.write_text('{"1": [1, 2]}', encoding="utf-8")
    out_map = tmp_path / "out_map"
    p_map = _make_fake_pipeline(auto_merge_mode="official", volume_mapping=str(mapping_file))
    res_map = p_map.process_directory(chapters_dir, out_map)
    assert len(res_map) == 1
    assert (out_map / "LooseSeries_Vol_01.cbz").is_file()


def test_pipeline_validates_parallel_and_vram_options(monkeypatch):
    from kira import pipeline as pipeline_module
    from kira.resources import GpuProfile

    with pytest.raises(ValueError, match="parallel_volumes"):
        MangaPipeline(parallel_volumes=0)
    with pytest.raises(ValueError, match="parallel_volumes"):
        MangaPipeline(parallel_volumes=True)
    with pytest.raises(ValueError, match="parallel_volumes"):
        MangaPipeline(parallel_volumes="invalid")
    with pytest.raises(ValueError, match="gpu_concurrency"):
        MangaPipeline(gpu_concurrency=0)
    with pytest.raises(ValueError, match="gpu_concurrency"):
        MangaPipeline(gpu_concurrency="bad")
    with pytest.raises(ValueError, match="VRAM watermarks"):
        MangaPipeline(vram_low_watermark=80.0, vram_high_watermark=80.0)
    with pytest.raises(ValueError, match="VRAM watermarks"):
        MangaPipeline(vram_low_watermark=85.0, vram_high_watermark=70.0)
    with pytest.raises(ValueError, match="tile"):
        MangaPipeline(tile=-1)

    l4 = GpuProfile("L4", "NVIDIA L4", 22.5, 600, 2, 2)
    monkeypatch.setattr(pipeline_module, "detect_gpu_profile", lambda: l4)
    p_l4 = MangaPipeline(tile=0, parallel_volumes="auto", gpu_concurrency="auto")
    assert p_l4.effective_parallel_volumes == 2
    assert p_l4.effective_gpu_concurrency == 2
    assert p_l4.upscaler.tile == 600

    t4 = GpuProfile("T4", "Tesla T4", 15.0, 400, 2, 1)
    monkeypatch.setattr(pipeline_module, "detect_gpu_profile", lambda: t4)
    p_t4 = MangaPipeline(tile=0, parallel_volumes="auto", gpu_concurrency="auto")
    assert p_t4.effective_parallel_volumes == 2
    assert p_t4.effective_gpu_concurrency == 1
    assert p_t4.upscaler.tile == 400


def _seed_cbz_dir(tmp_path: Path, dir_name: str, titles: list) -> Path:
    staging = tmp_path / f"{dir_name}_src"
    staging.mkdir()
    in_dir = tmp_path / dir_name
    in_dir.mkdir()
    for title in titles:
        cbz = _make_cbz(staging, title, 1)
        shutil.move(str(cbz), str(in_dir / f"{title}.cbz"))
    return in_dir


def test_pipeline_parallel_gpu_cpu_overlap_serializes_gpu_stage(tmp_path):
    import threading

    in_dir = _seed_cbz_dir(tmp_path, "inputs", ["Vol_01", "Vol_02"])
    out_dir = tmp_path / "out"

    pipeline = MangaPipeline(
        device="cpu",
        kindle_profile="KPW5",
        output_format="CBZ",
        keep_upscaled_cbz=False,
        workers=1,
        parallel_volumes=2,
        gpu_concurrency=1,
        adaptive_vram=False,
    )

    state_lock = threading.Lock()
    active_gpu = 0
    max_active_gpu = 0
    upscale_order = []
    first_in_convert = threading.Event()
    second_entered_upscale = threading.Event()

    def tracked_upscale(images, output_dir):
        nonlocal active_gpu, max_active_gpu
        with state_lock:
            active_gpu += 1
            max_active_gpu = max(max_active_gpu, active_gpu)
            upscale_index = len(upscale_order)
            upscale_order.append(upscale_index)
        try:
            if upscale_index == 1:
                # Prove Vol 2 starts GPU upscale while Vol 1 is still inside converter.convert()
                assert first_in_convert.wait(timeout=5), "Expected first volume to be inside convert()"
                second_entered_upscale.set()
            output_dir = Path(output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)
            out = []
            for image in images:
                dst = output_dir / image.name
                shutil.copy2(image, dst)
                out.append(dst)
            return out
        finally:
            with state_lock:
                active_gpu -= 1

    first_convert_claimed = False

    def tracked_convert(input_path, output_dir, title):
        nonlocal first_convert_claimed
        is_first = False
        with state_lock:
            if not first_convert_claimed:
                first_convert_claimed = True
                is_first = True
        if is_first:
            first_in_convert.set()
            assert second_entered_upscale.wait(timeout=5), "Expected second volume to enter GPU upscale during convert()"
        out_file = Path(output_dir) / f"{title}.cbz"
        return create_cbz_archive(Path(input_path), out_file)

    pipeline.upscaler.upscale_batch = tracked_upscale
    pipeline.converter.convert = tracked_convert

    results = pipeline.process_directory(in_dir, out_dir)

    assert pipeline.last_failures == []
    assert [item["title"] for item in results] == ["Vol_01", "Vol_02"]
    assert max_active_gpu == 1
    assert first_in_convert.is_set()
    assert second_entered_upscale.is_set()


def test_pipeline_multi_volume_gpu_parallel_and_vram_governor_throttling(tmp_path, monkeypatch):
    import threading
    from kira.resources import AdaptiveResourceGovernor, GovernorConfig, ResourceSnapshot
    from kira.upscaler import MangaUpscaler

    # Part 1: VRAM healthy -> 2 volumes upscale concurrently on 2 isolated upscaler instances
    in_healthy = _seed_cbz_dir(tmp_path, "inputs_healthy", ["Vol_01", "Vol_02"])

    pipeline_ok = MangaPipeline(
        device="cpu",
        kindle_profile="KPW5",
        output_format="CBZ",
        keep_upscaled_cbz=False,
        workers=1,
        parallel_volumes=2,
        gpu_concurrency=2,
        adaptive_vram=True,
    )
    pipeline_ok.resource_governor = AdaptiveResourceGovernor(
        config=GovernorConfig(max_concurrency=2, cooldown_seconds=5.0, poll_interval_seconds=0.02),
        sampler=lambda: ResourceSnapshot(vram_used_pct=40.0, vram_free_mb=14000.0, ram_used_pct=40.0, disk_free_mb=20000.0),
    )

    both_on_gpu = threading.Barrier(2)
    seen_upscaler_ids = set()
    id_lock = threading.Lock()

    def concurrent_upscale(self, images, output_dir):
        with id_lock:
            seen_upscaler_ids.add(id(self))
        both_on_gpu.wait(timeout=5)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        out = []
        for image in images:
            dst = output_dir / image.name
            shutil.copy2(image, dst)
            out.append(dst)
        return out

    monkeypatch.setattr(MangaUpscaler, "upscale_batch", concurrent_upscale)

    results_ok = pipeline_ok.process_directory(in_healthy, tmp_path / "out_healthy")
    assert [r["title"] for r in results_ok] == ["Vol_01", "Vol_02"]
    assert len(seen_upscaler_ids) == 2

    # Part 2: VRAM pressure >= high_watermark throttles to 1 slot until <= low_watermark + cooldown
    in_throttled = _seed_cbz_dir(tmp_path, "inputs_throttled", ["Vol_01", "Vol_02"])

    now = [0.0]
    snapshot = [ResourceSnapshot(vram_used_pct=88.0, vram_free_mb=1000.0, ram_used_pct=40.0, disk_free_mb=20000.0)]
    governor = AdaptiveResourceGovernor(
        config=GovernorConfig(
            max_concurrency=2,
            high_vram_pct=80.0,
            low_vram_pct=60.0,
            cooldown_seconds=5.0,
            poll_interval_seconds=0.02,
        ),
        sampler=lambda: snapshot[0],
        clock=lambda: now[0],
    )
    pipeline_throttled = MangaPipeline(
        device="cpu",
        kindle_profile="KPW5",
        output_format="CBZ",
        keep_upscaled_cbz=False,
        workers=1,
        parallel_volumes=2,
        gpu_concurrency=2,
        adaptive_vram=True,
    )
    pipeline_throttled.resource_governor = governor

    first_started = threading.Event()
    second_started = threading.Event()
    release_first = threading.Event()
    lock = threading.Lock()
    entered_count = 0

    def governed_upscale(self, images, output_dir):
        nonlocal entered_count
        with lock:
            idx = entered_count
            entered_count += 1
        if idx == 0:
            first_started.set()
            assert not second_started.wait(timeout=0.1), "Governor should block 2nd GPU slot under high VRAM"
            assert governor.current_limit == 1
            # Drop VRAM below low watermark and advance past cooldown -> wakes 2nd GPU slot while 1st still holds GPU
            snapshot[0] = ResourceSnapshot(vram_used_pct=45.0, vram_free_mb=14000.0, ram_used_pct=40.0, disk_free_mb=20000.0)
            now[0] = 6.0
            assert second_started.wait(timeout=5), "Governor should resume 2nd GPU slot after cooldown"
            release_first.wait(timeout=5)
        else:
            second_started.set()
            release_first.set()

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        out = []
        for image in images:
            dst = output_dir / image.name
            shutil.copy2(image, dst)
            out.append(dst)
        return out

    monkeypatch.setattr(MangaUpscaler, "upscale_batch", governed_upscale)

    results_throttled = pipeline_throttled.process_directory(in_throttled, tmp_path / "out_throttled")
    assert [r["title"] for r in results_throttled] == ["Vol_01", "Vol_02"]
    assert governor.current_limit == 2


def test_pipeline_parallel_preserves_order_for_directory_and_expanded_bundles(monkeypatch, tmp_path):
    import threading
    from kira.providers import OnlineMangaProvider

    monkeypatch.setattr(OnlineMangaProvider, "search_manga_metadata", classmethod(lambda cls, t: None))
    monkeypatch.setattr(OnlineMangaProvider, "fetch_volume_covers", classmethod(lambda cls, t, meta=None: {}))

    # 1. Directory where Vol_02 completes before Vol_01
    in_dir = _seed_cbz_dir(tmp_path, "dir_in", ["Vol_01", "Vol_02"])

    vol2_finished = threading.Event()
    pipeline = _make_fake_pipeline(parallel_volumes=2, gpu_concurrency=2, adaptive_vram=False)

    def reverse_speed_convert(input_path, output_dir, title):
        if title == "Vol_01":
            assert vol2_finished.wait(timeout=5)
        out = create_cbz_archive(Path(input_path), Path(output_dir) / f"{title}.cbz")
        if title == "Vol_02":
            vol2_finished.set()
        return out

    pipeline.converter.convert = reverse_speed_convert
    dir_results = pipeline.process_directory(in_dir, tmp_path / "dir_out")
    assert [r["title"] for r in dir_results] == ["Vol_01", "Vol_02"]

    # 2. Expanded bundle where Vol_02 completes before Vol_01
    bundle = _make_nested_bundle(tmp_path, "OrderedSeries", 2, as_cbz=True)
    bundle_vol2_done = threading.Event()
    p_bundle = _make_fake_pipeline(
        auto_merge_mode="chunks",
        chapters_per_volume=1,
        parallel_volumes=2,
        gpu_concurrency=2,
        adaptive_vram=False,
    )

    def reverse_bundle_convert(input_path, output_dir, title):
        if title.endswith("Vol_01"):
            assert bundle_vol2_done.wait(timeout=5)
        out = create_cbz_archive(Path(input_path), Path(output_dir) / f"{title}.cbz")
        if title.endswith("Vol_02"):
            bundle_vol2_done.set()
        return out

    p_bundle.converter.convert = reverse_bundle_convert
    p_bundle.process_item(bundle, tmp_path / "bundle_out")
    assert [r["title"] for r in p_bundle._last_item_results] == [
        "OrderedSeries_Vol_01",
        "OrderedSeries_Vol_02",
    ]


def test_pipeline_parallel_resume_and_zip_batch(tmp_path):
    import json
    import zipfile

    in_dir = _seed_cbz_dir(tmp_path, "inputs", ["Volume_01", "Volume_02", "Volume_03"])
    out_dir = tmp_path / "out"

    pipeline = _make_fake_pipeline(parallel_volumes=2, gpu_concurrency=2, adaptive_vram=False)
    upscale_calls = []
    base_fake = pipeline.upscaler.upscale_batch

    def counting_upscale(images, output_dir):
        upscale_calls.append(len(images))
        return base_fake(images, output_dir)

    pipeline.upscaler.upscale_batch = counting_upscale

    first = pipeline.process_directory(in_dir, out_dir, resume=True, zip_batch=True)
    assert pipeline.last_failures == []
    assert [r["title"] for r in first[:-1]] == ["Volume_01", "Volume_02", "Volume_03"]
    assert len(upscale_calls) == 3

    batch_zip = Path(first[-1]["output"])
    assert batch_zip.is_file()
    with zipfile.ZipFile(batch_zip) as archive:
        assert archive.namelist() == ["Volume_01.cbz", "Volume_02.cbz", "Volume_03.cbz"]

    manifest = json.loads((out_dir / ".kira" / "resume-manifest.json").read_text(encoding="utf-8"))
    assert len(manifest["items"]) == 3
    assert all(rec["status"] == "completed" for rec in manifest["items"].values())

    # Second run skips every volume and reuses validated ZIP without re-upscaling
    second = pipeline.process_directory(in_dir, out_dir, resume=True, zip_batch=True)
    assert len(upscale_calls) == 3
    assert all(item["resume_state"] == "skipped" for item in second)


def test_pipeline_parallel_records_partial_failure_without_aborting_siblings(tmp_path):
    in_dir = _seed_cbz_dir(tmp_path, "inputs", ["Vol_01", "Vol_02_bad", "Vol_03"])

    pipeline = _make_fake_pipeline(parallel_volumes=2, gpu_concurrency=2, adaptive_vram=False)
    base_fake = pipeline.upscaler.upscale_batch

    def failing_upscale(images, output_dir):
        if "Vol_02_bad" in str(output_dir):
            raise RuntimeError("corrupt volume")
        return base_fake(images, output_dir)

    pipeline.upscaler.upscale_batch = failing_upscale

    results = pipeline.process_directory(in_dir, tmp_path / "out")

    assert [r["title"] for r in results] == ["Vol_01", "Vol_03"]
    assert len(pipeline.last_failures) == 1
    assert pipeline.last_failures[0]["item"].endswith("Vol_02_bad.cbz")
    assert "corrupt volume" in pipeline.last_failures[0]["error"]


@pytest.mark.parametrize("source_kind", ["cbz", "folder", "without_metadata"])
def test_pipeline_preserves_existing_comicinfo(tmp_path, monkeypatch, source_kind):
    import zipfile

    pages = tmp_path / "book"
    pages.mkdir()
    Image.new("RGB", (8, 12), "white").save(pages / "page.png")
    comic_info = b"<ComicInfo><Title>The real title</Title></ComicInfo>"
    source = pages
    if source_kind == "cbz":
        (pages / "ComicInfo.xml").write_bytes(comic_info)
        source = create_cbz_archive(pages, tmp_path / "book.cbz")
    elif source_kind == "folder":
        (pages / "comicinfo.xml").write_bytes(comic_info)

    output = tmp_path / "output"
    pipeline = MangaPipeline(
        device="cpu", kindle_profile="KPW5", output_format="EPUB",
        workers=1, keep_upscaled_cbz=True,
    )
    pipeline.upscaler.upscaler = "FALLBACK"
    pipeline.converter.kcc_bin = None
    convert = pipeline.converter.convert

    def check_then_convert(input_path, output_dir, title):
        copied = input_path / "ComicInfo.xml"
        if source_kind == "without_metadata":
            assert not copied.exists()
        else:
            assert copied.read_bytes() == comic_info
        return convert(input_path, output_dir, title)

    monkeypatch.setattr(pipeline.converter, "convert", check_then_convert)
    stats = pipeline.process_item(source, output, temp_dir=tmp_path / "work")
    assert stats["pages"] == 1
    with zipfile.ZipFile(output / "upscaled_cbz" / "book_upscaled.cbz") as archive:
        if source_kind == "without_metadata":
            assert "ComicInfo.xml" not in archive.namelist()
        else:
            assert archive.read("ComicInfo.xml") == comic_info


@pytest.mark.parametrize("failure_stage", [None, "group", "item"])
def test_process_directory_cleans_merged_volume_workdir(tmp_path, monkeypatch, failure_stage):
    inputs = tmp_path / "chapters"
    inputs.mkdir()
    for name in ("Chapter_01.cbz", "Chapter_02.cbz"):
        (inputs / name).touch()
    temp_root = tmp_path / "temporary"
    temp_root.mkdir()
    monkeypatch.setattr("kira.pipeline.get_safe_temp_dir", lambda prefix: temp_root)
    groups = []

    def merge(input_dir, output_dir, **kwargs):
        groups.append(output_dir)
        staged = output_dir / "Book_Vol_01.cbz"
        staged.touch()
        if failure_stage == "group":
            raise RuntimeError("grouping failed")
        return [staged], {}, [], None

    def process(item, output_dir):
        assert item.exists()
        if failure_stage == "item":
            raise RuntimeError("processing failed")
        return {"output": str(output_dir / item.name), "status": "ok"}

    pipeline = MangaPipeline(device="cpu", output_format="CBZ")
    monkeypatch.setattr(pipeline, "_merge_chapters_dir", merge)
    monkeypatch.setattr(pipeline, "process_item", process)
    results = pipeline.process_directory(inputs, tmp_path / "output")

    assert len(groups) == 1
    assert not groups[0].exists()
    assert list(temp_root.iterdir()) == []
    assert bool(results) == (failure_stage is None)
    assert bool(pipeline.last_failures) == (failure_stage is not None)


def test_pipeline_supports_pdf_file_and_batch(tmp_path, monkeypatch):
    source_dir = tmp_path / "inputs"
    source_dir.mkdir()
    source = source_dir / "Volume_01.pdf"
    with Image.new("RGB", (36, 54), "blue") as first, Image.new("RGB", (36, 54), "red") as second:
        first.save(source, "PDF", save_all=True, append_images=[second])

    from kira.extractor import MangaExtractor

    renders = []
    original_extract_pdf = MangaExtractor._extract_pdf

    def count_render(extractor, path, output):
        renders.append(path)
        original_extract_pdf(extractor, path, output)

    monkeypatch.setattr(MangaExtractor, "_extract_pdf", count_render)
    pipeline = MangaPipeline(device="cpu", scale=1, output_format="CBZ")
    single = pipeline.process_item(source, tmp_path / "single")
    batch = pipeline.process_directory(source_dir, tmp_path / "batch", resume=True)

    assert len(batch) == 1
    assert renders == [source, source]
    for result in (single, batch[0]):
        assert result["pages"] == 2
        assert Path(result["output"]).is_file()
        assert Path(result["output"]).suffix == ".cbz"


def test_pipeline_records_smart_upscale_summary(tmp_path):
    source = _make_cbz(tmp_path, "Volume_01", 2)
    pipeline = MangaPipeline(device="cpu", output_format="CBZ", smart_upscale_min_dim=300)
    with patch.object(pipeline.upscaler, "_load_model") as load:
        result = pipeline.process_item(source, tmp_path / "out")
    load.assert_not_called()
    assert result["skipped_ai_pages"] == 2
    assert pipeline._resume_config_snapshot()["upscaler"]["smart_upscale_min_dim"] == 300


def test_pipeline_applies_auto_levels_and_versions_resume_configuration(tmp_path):
    import zipfile

    source = tmp_path / "scan"
    source.mkdir()
    with Image.new("L", (40, 50), 220) as image:
        image.paste(45, (0, 0, 10, 50))
        image.save(source / "001.png")

    pipeline = MangaPipeline(device="cpu", output_format="CBZ", smart_upscale_min_dim=1, auto_levels=True)
    result = pipeline.process_item(source, tmp_path / "out")
    with zipfile.ZipFile(result["output"]) as archive:
        pages = [name for name in archive.namelist() if name.endswith(".png")]
        assert len(pages) == 1
        with archive.open(pages[0]) as page, Image.open(page) as image:
            assert image.convert("L").getextrema() == (0, 255)
    assert pipeline._resume_config_snapshot()["upscaler"]["auto_levels"] is True


def test_plan_batch_audits_chapters_and_validates_resume_without_writes(tmp_path, monkeypatch):
    from kira.providers import OnlineMangaProvider

    sources = tmp_path / "inputs"
    sources.mkdir()
    for chapter in (1, 2, 4, 99):
        archive = _make_cbz(tmp_path, f"Story_Chapter_{chapter:02d}", 1)
        archive.rename(sources / archive.name)
    output = tmp_path / "output"
    mapping = {1: [1, 2, 3, 4], 2: [5, 6]}
    pipeline = MangaPipeline(device="cpu", output_format="CBZ", scale=1, volume_mapping=mapping)
    monkeypatch.setattr(OnlineMangaProvider, "search_manga_metadata", lambda title: {})
    monkeypatch.setattr(OnlineMangaProvider, "fetch_volume_covers", lambda title: {})

    with patch.object(pipeline.upscaler, "upscale_batch") as upscale, patch.object(pipeline.converter, "convert") as convert:
        plan = pipeline.plan_batch(sources, output, resume=True)
        upscale.assert_not_called()
        convert.assert_not_called()
    assert not output.exists()
    assert plan["items"][0]["action"] == "process"
    assert plan["items"][0]["mapping_source"] == "custom"
    assert plan["audits"][0]["missing_by_volume"] == {1: [3]}
    assert plan["audits"][0]["orphan_files"] == ["Story_Chapter_99.cbz"]
    results = pipeline.process_directory(sources, output, resume=True)
    assert len(results) == 1
    assert pipeline.last_merge_warnings == plan["warnings"]
    manifest = output / ".kira" / "resume-manifest.json"
    before = manifest.read_bytes()
    assert pipeline.plan_batch(sources, output, resume=True)["items"][0]["action"] == "skip (resume)"
    assert manifest.read_bytes() == before


def test_plan_batch_inspects_nested_archive_without_writing_output(tmp_path):
    import zipfile

    bundle = tmp_path / "Example.cbz"
    with zipfile.ZipFile(bundle, "w") as archive:
        for number in (1, 2):
            source = _make_cbz(tmp_path, f"Chapter_{number:02d}", 1)
            archive.write(source, source.name)
    pipeline = MangaPipeline(volume_mapping={1: [1, 2]})
    output = tmp_path / "output"
    plan = pipeline.plan_batch(bundle, output)
    assert plan["items"][0]["title"] == "Example_Vol_01"
    assert plan["items"][0]["chapters"] == ["Chapter_01.cbz", "Chapter_02.cbz"]
    assert not output.exists()


@pytest.mark.parametrize("write_report", [True, False])
def test_pipeline_writes_partial_batch_report_when_enabled(tmp_path, write_report):
    from kira.report import REPORT_FILENAME

    source = tmp_path / "inputs"
    source.mkdir()
    good = _make_cbz(tmp_path, "Volume_01", 2)
    good.rename(source / good.name)
    broken = source / "Volume_02.cbz"
    broken.write_text("invalid CBZ")
    output = tmp_path / "outputs"
    pipeline = MangaPipeline(device="cpu", scale=1, output_format="CBZ", write_report=write_report)

    assert len(pipeline.process_directory(source, output)) == 1
    assert len(pipeline.last_failures) == 1
    report = output / REPORT_FILENAME
    assert report.exists() is write_report
    assert pipeline.last_report_path == (report if write_report else None)
    if write_report:
        assert "## Falhas" in report.read_text()
        assert "Volume_02.cbz" in report.read_text()
        before = report.read_bytes()
        pipeline.plan_batch(source / good.name, output, resume=True)
        assert report.read_bytes() == before


def test_pipeline_report_stays_outside_batch_zip(tmp_path):
    import zipfile
    from kira.report import REPORT_FILENAME

    sources = tmp_path / "inputs"
    sources.mkdir()
    book = _make_cbz(tmp_path, "Volume_01", 1)
    book.rename(sources / book.name)
    output = tmp_path / "outputs"
    output.mkdir()
    previous = output / REPORT_FILENAME
    previous.write_text("previous batch")
    pipeline = MangaPipeline(device="cpu", scale=1, output_format="CBZ")
    results = pipeline.process_directory(sources, output, zip_batch=True)
    assert len(results) == 2
    with zipfile.ZipFile(results[-1]["output"]) as archive:
        assert archive.namelist() == ["Volume_01.cbz"]
    assert "Livros na saída · 1" in previous.read_text()
    assert results[-1]["title"] not in previous.read_text()


def test_pipeline_writes_a_report_when_every_input_fails(tmp_path):
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    (inputs / "broken.cbz").write_text("invalid CBZ")
    pipeline = MangaPipeline(device="cpu", output_format="CBZ")
    assert pipeline.process_directory(inputs, tmp_path / "out") == []
    assert "Livros na saída · 0" in pipeline.last_report_path.read_text()
    assert "broken.cbz" in pipeline.last_report_path.read_text()


@pytest.mark.parametrize("resume", [False, True])
def test_independent_batch_rejects_output_title_collisions(tmp_path, resume):
    source = tmp_path / "inputs"
    folder = source / "Album"
    folder.mkdir(parents=True)
    Image.new("RGB", (10, 10), "red").save(folder / "001.png")
    archive = _make_cbz(tmp_path, "Album", 1)
    archive.rename(source / archive.name)
    out = tmp_path / "out"
    pipeline = MangaPipeline(output_format="CBZ", auto_merge_mode="off_chapters")

    with patch.object(pipeline, "process_item") as process:
        with pytest.raises(RuntimeError, match="same output title.*Album, Album.cbz"):
            pipeline.plan_batch(source, out, resume=resume)
        assert not out.exists()
        with pytest.raises(RuntimeError, match="same output title.*Album, Album.cbz"):
            pipeline.process_directory(source, out, resume=resume)
        process.assert_not_called()
    assert list(out.iterdir()) == []


def test_combined_batch_can_use_inputs_with_the_same_title(tmp_path):
    source = tmp_path / "inputs"
    folder = source / "Album"
    folder.mkdir(parents=True)
    Image.new("RGB", (10, 10), "red").save(folder / "001.png")
    archive = _make_cbz(tmp_path, "Album", 1)
    archive.rename(source / archive.name)
    pipeline = MangaPipeline(
        device="cpu", output_format="CBZ", auto_merge_mode="off_single", smart_upscale_min_dim=1,
    )
    out = tmp_path / "out"
    assert len(pipeline.plan_batch(source, out)["items"]) == 1
    result, = pipeline.process_directory(source, out)
    assert result["pages"] == 2
    assert Path(result["output"]).is_file()


def test_book_titles_containing_chapter_prefix_letters_stay_independent(tmp_path):
    source = tmp_path / "inputs"
    source.mkdir()
    for title in ("Classic 01", "Classic 02"):
        book = _make_cbz(tmp_path, title, 1)
        book.rename(source / book.name)
    output = tmp_path / "output"
    pipeline = MangaPipeline(device="cpu", output_format="CBZ", smart_upscale_min_dim=1)
    with patch.object(pipeline, "_merge_chapters_dir") as merge:
        plan = pipeline.plan_batch(source, output)
        results = pipeline.process_directory(source, output)
    merge.assert_not_called()
    assert [item["title"] for item in plan["items"]] == ["Classic 01", "Classic 02"]
    assert [Path(item["output"]).name for item in results] == ["Classic 01.cbz", "Classic 02.cbz"]


def test_explicit_chapter_prefix_and_shorthand_trigger_grouping(tmp_path):
    for name in ("Story_Chapter_01", "Story_C02"):
        chapter = tmp_path / name
        chapter.mkdir()
        Image.new("RGB", (10, 10), "white").save(chapter / "001.png")
    pipeline = MangaPipeline(output_format="CBZ", volume_mapping={1: [1, 2]})
    plan = pipeline.plan_batch(tmp_path, tmp_path / "output")
    assert len(plan["items"]) == 1
    assert plan["items"][0]["chapters"] == ["Story_Chapter_01", "Story_C02"]


def _make_title_folder(root, name):
    folder = root / name
    folder.mkdir(parents=True)
    Image.new("RGB", (8, 8), "white").save(folder / "001.png")
    return folder


def test_manual_entry_selection_is_exact_and_blank_keeps_full_batch(tmp_path):
    source = tmp_path / "inputs"
    source.mkdir()
    for title in ("Alpha", "Alpha Plus", "Beta"):
        _make_title_folder(source, title)
    pipeline = MangaPipeline(device="cpu", output_format="CBZ")

    all_plan = pipeline.plan_batch(source, tmp_path / "all")
    selected_plan = pipeline.plan_batch(source, tmp_path / "one", selected_items='["Alpha"]')

    assert all_plan["selected_entries"] == ["Alpha", "Alpha Plus", "Beta"]
    assert selected_plan["selected_entries"] == ["Alpha"]
    assert [item["title"] for item in selected_plan["items"]] == ["Alpha"]


def test_manual_entry_selection_processes_disjoint_sessions_into_separate_outputs(tmp_path):
    import zipfile

    source = tmp_path / "inputs"
    source.mkdir()
    for title in ("Alpha", "Beta"):
        _make_title_folder(source, title)
    pipeline_a = MangaPipeline(device="cpu", output_format="CBZ", scale=1, smart_upscale_min_dim=1)
    pipeline_b = MangaPipeline(device="cpu", output_format="CBZ", scale=1, smart_upscale_min_dim=1)
    output_a = tmp_path / "outputs-a"
    output_b = tmp_path / "outputs-b"
    result_a = pipeline_a.process_directory(source, output_a, zip_batch=True, selected_items=["Alpha"])
    result_b = pipeline_b.process_directory(source, output_b, zip_batch=True, selected_items=["Beta"])

    assert result_a[0]["title"] == "Alpha"
    assert result_b[0]["title"] == "Beta"
    assert result_a[0]["output"] != result_b[0]["output"]
    assert Path(result_a[0]["output"]).parent == output_a
    assert Path(result_b[0]["output"]).parent == output_b
    with zipfile.ZipFile(result_a[0]["output"]) as archive:
        assert len([name for name in archive.namelist() if name.endswith(".png")]) == 1
    with zipfile.ZipFile(result_b[0]["output"]) as archive:
        assert len([name for name in archive.namelist() if name.endswith(".png")]) == 1
    with zipfile.ZipFile(result_a[-1]["output"]) as archive:
        assert archive.namelist() == ["Alpha.cbz"]
    with zipfile.ZipFile(result_b[-1]["output"]) as archive:
        assert archive.namelist() == ["Beta.cbz"]


def test_invalid_manual_selection_fails_before_output_or_processing(tmp_path):
    source = tmp_path / "inputs"
    source.mkdir()
    _make_title_folder(source, "Alpha")
    output = tmp_path / "must-not-be-created"
    pipeline = MangaPipeline(device="cpu", output_format="CBZ")

    with patch.object(pipeline, "process_item") as process:
        with pytest.raises(ValueError, match="exactly match supported direct input entries"):
            pipeline.process_directory(source, output, selected_items=["alpha"])
        process.assert_not_called()
    assert not output.exists()


def test_manual_selection_rejects_ambiguous_flat_chapter_group(tmp_path):
    source = tmp_path / "chapters"
    source.mkdir()
    for name in ("Story_Chapter_01", "Story_Chapter_02"):
        _make_title_folder(source, name)
    output = tmp_path / "must-not-be-created"
    pipeline = MangaPipeline(device="cpu", output_format="CBZ")

    with pytest.raises(ValueError, match="grouped as loose chapters"):
        pipeline.plan_batch(source, output, selected_items='["Story_Chapter_01"]')
    with pytest.raises(ValueError, match="grouped as loose chapters"):
        pipeline.process_directory(source, output, selected_items='["Story_Chapter_01"]')
    assert not output.exists()
