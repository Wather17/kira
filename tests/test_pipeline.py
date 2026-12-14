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
        return [staged], {}, []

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


def test_pipeline_supports_pdf_file_and_batch(tmp_path):
    source_dir = tmp_path / "inputs"
    source_dir.mkdir()
    source = source_dir / "Volume_01.pdf"
    with Image.new("RGB", (36, 54), "blue") as first, Image.new("RGB", (36, 54), "red") as second:
        first.save(source, "PDF", save_all=True, append_images=[second])

    pipeline = MangaPipeline(device="cpu", scale=1, output_format="CBZ")
    single = pipeline.process_item(source, tmp_path / "single")
    batch = pipeline.process_directory(source_dir, tmp_path / "batch", resume=True)

    assert len(batch) == 1
    for result in (single, batch[0]):
        assert result["pages"] == 2
        assert Path(result["output"]).is_file()
        assert Path(result["output"]).suffix == ".cbz"
