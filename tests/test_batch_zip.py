import json
from pathlib import Path
import shutil
import zipfile

import pytest
from PIL import Image

from kira.pipeline import MangaPipeline
from kira.resume import ResumeError
from kira.utils import create_cbz_archive


def _seed_batch(tmp_path: Path, count=2) -> Path:
    input_dir = tmp_path / "inputs"
    input_dir.mkdir()
    for index in range(1, count + 1):
        pages = tmp_path / f"pages_{index}"
        pages.mkdir()
        Image.new("RGB", (12, 18), (index * 20, 0, 0)).save(pages / "page_01.jpg")
        create_cbz_archive(pages, input_dir / f"Volume_{index:02d}.cbz")
    return input_dir


def _pipeline(output_format="CBZ"):
    pipeline = MangaPipeline(
        device="cpu", kindle_profile="KPW5", output_format=output_format,
        keep_upscaled_cbz=False, workers=1,
    )
    calls = {"upscale": 0}

    def fake_upscale(images, output_dir, label=None):
        calls["upscale"] += 1
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        targets = []
        for image in images:
            target = output_dir / image.name
            shutil.copy2(image, target)
            targets.append(target)
        return targets

    pipeline.upscaler.upscale_batch = fake_upscale
    return pipeline, calls


def test_zip_batch_contains_only_verified_separate_books(tmp_path):
    inputs = _seed_batch(tmp_path)
    output = tmp_path / "out"
    output.mkdir()
    (output / "Old_Book.cbz").write_bytes(b"unregistered stale file")
    pipeline, calls = _pipeline()

    result = pipeline.process_directory(inputs, output, zip_batch=True)
    archive_path = Path(result[-1]["output"])

    assert len(result) == 3
    assert calls["upscale"] == 2
    with zipfile.ZipFile(archive_path) as archive:
        assert archive.testzip() is None
        assert archive.namelist() == ["Volume_01.cbz", "Volume_02.cbz"]
        assert all(name.endswith(".cbz") for name in archive.namelist())
    state = json.loads((output / ".kira" / "resume-manifest.json").read_text())
    assert state["batch"]["archive"]["status"] == "completed"
    assert len(state["batch"]["archive"]["members"]) == 2

    repeated = pipeline.process_directory(inputs, output, zip_batch=True)
    assert calls["upscale"] == 2
    assert all(item["resume_state"] == "skipped" for item in repeated)
    assert repeated[-1]["output"] == str(archive_path)


def test_remote_zip_requires_a_fresh_completed_checkpoint_observation(tmp_path):
    inputs = _seed_batch(tmp_path, count=1)
    output = tmp_path / "out"
    pipeline, calls = _pipeline()
    pipeline.process_directory(inputs, output, resume=True)
    manifest_path = output / ".kira" / "resume-manifest.json"
    manifest = json.loads(manifest_path.read_text())
    for record in manifest["items"].values():
        record["remote_confirmation"] = [{"id": "prior-observation"}]
    manifest_path.write_text(json.dumps(manifest))

    class StaleCheckpointVerifier:
        def confirm_unit(self, output_dir, item_id, record, *, require_completed=False):
            assert require_completed is True
            raise RuntimeError("remote checkpoint is still remote_pending")

    pipeline.remote_verifier = StaleCheckpointVerifier()
    with pytest.raises(ResumeError, match="ZIP withheld"):
        pipeline.create_batch_zip(output)
    assert calls["upscale"] == 1
    assert not list(output.glob("*_batch_*.zip"))


def test_zip_write_failure_can_retry_without_reprocessing_volumes(tmp_path):
    inputs = _seed_batch(tmp_path)
    output = tmp_path / "out"
    pipeline, calls = _pipeline()

    def interrupt(stage):
        if stage == "zip_after_staging":
            raise RuntimeError("controlled ZIP interruption")

    pipeline._resume_interrupt_hook = interrupt
    with pytest.raises(RuntimeError, match="controlled ZIP interruption"):
        pipeline.process_directory(inputs, output, zip_batch=True)
    assert calls["upscale"] == 2
    assert not list(output.glob("*_batch_*.zip"))

    pipeline._resume_interrupt_hook = None
    result = pipeline.process_directory(inputs, output, zip_batch=True)
    assert calls["upscale"] == 2
    assert Path(result[-1]["output"]).is_file()
    assert all(item["resume_state"] == "skipped" for item in result[:-1])


def test_zip_publish_recovers_if_manifest_commit_is_interrupted(tmp_path):
    inputs = _seed_batch(tmp_path)
    output = tmp_path / "out"
    pipeline, calls = _pipeline()

    def interrupt(stage):
        if stage == "zip_after_publication":
            raise RuntimeError("controlled ZIP publication interruption")

    pipeline._resume_interrupt_hook = interrupt
    with pytest.raises(RuntimeError, match="controlled ZIP publication interruption"):
        pipeline.process_directory(inputs, output, zip_batch=True)
    assert calls["upscale"] == 2
    existing_zip = next(output.glob("*_batch_*.zip"))
    pipeline._resume_interrupt_hook = None

    result = pipeline.process_directory(inputs, output, zip_batch=True)
    assert result[-1]["resume_state"] == "resumed"
    assert result[-1]["output"] == str(existing_zip)
    assert calls["upscale"] == 2


def test_incompatible_cbz_fallback_blocks_epub_batch_zip(tmp_path):
    inputs = _seed_batch(tmp_path, count=1)
    output = tmp_path / "out"
    pipeline, calls = _pipeline(output_format="EPUB")
    pipeline.converter.kcc_bin = None

    with pytest.raises(ResumeError, match="fallback artifact"):
        pipeline.process_directory(inputs, output, zip_batch=True)

    manifest = json.loads((output / ".kira" / "resume-manifest.json").read_text())
    record = next(iter(manifest["items"].values()))
    assert record["status"] == "completed_fallback"
    assert record["effective_format"] == "CBZ"
    assert calls["upscale"] == 1
    assert not list(output.glob("*_batch_*.zip"))


def _make_bundle(tmp_path: Path, bundle_name: str, chapter_names: list[str]) -> Path:
    bundle_dir = tmp_path / f"src_{bundle_name}"
    bundle_dir.mkdir(parents=True, exist_ok=True)
    for idx, ch_name in enumerate(chapter_names, 1):
        ch_pages = tmp_path / f"pages_{bundle_name}_{ch_name}"
        ch_pages.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (12, 18), (idx * 25 % 255, 40, 80)).save(ch_pages / "page_01.jpg")
        create_cbz_archive(ch_pages, bundle_dir / f"{ch_name}.cbz")
    bundle_zip = tmp_path / f"{bundle_name}.zip"
    with zipfile.ZipFile(bundle_zip, "w", compression=zipfile.ZIP_STORED) as archive:
        for child in sorted(bundle_dir.glob("*.cbz")):
            archive.write(child, arcname=child.name)
    return bundle_zip


@pytest.mark.parametrize("parallel_volumes", [1, 2])
def test_zip_batch_includes_all_bundle_chapters_in_deterministic_order(tmp_path, parallel_volumes):
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    bundle_a = _make_bundle(tmp_path, "Bundle-A", ["Alpha_Ch01", "Alpha_Ch02"])
    bundle_b = _make_bundle(tmp_path, "Bundle-B", ["Beta_Ch01", "Beta_Ch02"])
    shutil.copy2(bundle_a, inputs / "Bundle-A.zip")
    shutil.copy2(bundle_b, inputs / "Bundle-B.zip")
    output = tmp_path / "out"

    pipeline, calls = _pipeline()
    pipeline.auto_merge_mode = "off_chapters"
    pipeline.effective_parallel_volumes = parallel_volumes

    plan = pipeline.plan_batch(inputs, output, resume=True)
    assert [item["title"] for item in plan["items"]] == [
        "Alpha_Ch01", "Alpha_Ch02", "Beta_Ch01", "Beta_Ch02"
    ]

    result = pipeline.process_directory(inputs, output, resume=True, zip_batch=True)
    archive_path = Path(result[-1]["output"])
    with zipfile.ZipFile(archive_path) as archive:
        assert archive.namelist() == [
            "Alpha_Ch01.cbz", "Alpha_Ch02.cbz", "Beta_Ch01.cbz", "Beta_Ch02.cbz"
        ]
    manifest = json.loads((output / ".kira" / "resume-manifest.json").read_text())
    assert len(manifest["batch"]["units"]) == 4
    assert calls["upscale"] == 4

    # Removing only the ZIP rebuilds only the ZIP without reconverting volumes.
    archive_path.unlink()
    rebuilt = pipeline.process_directory(inputs, output, resume=True, zip_batch=True)
    assert calls["upscale"] == 4
    assert Path(rebuilt[-1]["output"]).is_file()
    assert all(item["resume_state"] == "skipped" for item in rebuilt[:-1])
    assert rebuilt[-1]["resume_state"] == "processed"


def test_zip_batch_handles_grouped_bundles_in_official_mode(tmp_path, monkeypatch):
    import kira.merger as merger_mod

    inputs = tmp_path / "inputs"
    inputs.mkdir()
    shutil.copy2(_make_bundle(tmp_path, "Series-A", ["SeriesA_Ch01", "SeriesA_Ch02", "SeriesA_Ch03", "SeriesA_Ch04"]), inputs / "Series-A.zip")
    shutil.copy2(_make_bundle(tmp_path, "Series-B", ["SeriesB_Ch01", "SeriesB_Ch02"]), inputs / "Series-B.zip")
    output = tmp_path / "out"

    # Provide deterministic simulated official mappings per bundle title.
    def fake_builtin(title: str):
        if "Series-A" in (title or ""):
            return {1: [1, 2], 2: [3, 4]}
        if "Series-B" in (title or ""):
            return {1: [1, 2]}
        return None

    monkeypatch.setattr(merger_mod, "load_builtin_mapping", fake_builtin)

    pipeline, _ = _pipeline()
    pipeline.auto_merge_mode = "official"

    plan = pipeline.plan_batch(inputs, output, resume=True)
    planned_titles = [item["title"] for item in plan["items"]]
    assert planned_titles == [
        "Series-A_Vol_01",
        "Series-A_Vol_02",
        "Series-B_Vol_01",
    ]

    result = pipeline.process_directory(inputs, output, resume=True, zip_batch=True)
    archive_path = Path(result[-1]["output"])
    with zipfile.ZipFile(archive_path) as archive:
        assert archive.namelist() == [f"{title}.cbz" for title in planned_titles]


def test_zip_batch_mixed_plain_bundle_split_epub_excludes_auxiliary_and_stale(tmp_path):
    from unittest.mock import patch
    from kira.size_guard import SizeGuardResult

    inputs = tmp_path / "inputs"
    inputs.mkdir()
    plain_pages = tmp_path / "plain_pages"
    plain_pages.mkdir()
    Image.new("RGB", (12, 18), (10, 20, 30)).save(plain_pages / "page_01.jpg")
    create_cbz_archive(plain_pages, inputs / "Plain_Vol.cbz")
    shutil.copy2(_make_bundle(tmp_path, "Bundle-M", ["M_Ch01", "M_Ch02"]), inputs / "Bundle-M.zip")
    output = tmp_path / "out"
    output.mkdir()
    (output / "Stale_Book.epub").write_bytes(b"stale")
    (output / "Old_batch_000000000000.zip").write_bytes(b"old incomplete zip")

    pipeline, _ = _pipeline(output_format="EPUB")
    pipeline.auto_merge_mode = "off_chapters"
    pipeline.keep_upscaled_cbz = True

    def _write_minimal_epub(path: Path) -> None:
        with zipfile.ZipFile(path, "w") as zf:
            zf.writestr("mimetype", "application/epub+zip", compress_type=zipfile.ZIP_STORED)
            zf.writestr(
                "META-INF/container.xml",
                '<?xml version="1.0"?><container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
                '<rootfiles><rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/></rootfiles>'
                '</container>',
            )
            zf.writestr(
                "OEBPS/content.opf",
                '<?xml version="1.0"?><package version="3.0" xmlns="http://www.idpf.org/2007/opf">'
                '<manifest><item id="p1" href="p1.xhtml" media-type="application/xhtml+xml"/></manifest>'
                '<spine><itemref idref="p1"/></spine></package>',
            )
            zf.writestr("OEBPS/p1.xhtml", "<html xmlns='http://www.w3.org/1999/xhtml'><body>ok</body></html>")

    def fake_convert(input_path, output_dir, title):
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        if title == "Plain_Vol":
            part1 = out_dir / "Plain_Vol_part1.epub"
            part2 = out_dir / "Plain_Vol_part2.epub"
            _write_minimal_epub(part1)
            _write_minimal_epub(part2)
            pipeline.converter.last_fallback = False
            return part1
        epub = out_dir / f"{title}.epub"
        _write_minimal_epub(epub)
        pipeline.converter.last_fallback = False
        return epub

    def fake_size_guard(path, config):
        p = Path(path)
        if p.name == "Plain_Vol_part1.epub":
            part2 = p.with_name("Plain_Vol_part2.epub")
            return SizeGuardResult(paths=(p, part2), action="split", part_pages=(1, 1))
        return SizeGuardResult(paths=(p,), action="none")

    pipeline.converter.convert = fake_convert
    pipeline._create_worker_converter = lambda: pipeline.converter
    with patch("kira.pipeline.enforce_epub_size_limit", side_effect=fake_size_guard):
        result = pipeline.process_directory(inputs, output, resume=True, zip_batch=True)

    archive_path = Path(result[-1]["output"])
    with zipfile.ZipFile(archive_path) as archive:
        assert archive.namelist() == [
            "M_Ch01.epub",
            "M_Ch02.epub",
            "Plain_Vol_part1.epub",
            "Plain_Vol_part2.epub",
        ]
    assert (output / "Old_batch_000000000000.zip").read_bytes() == b"old incomplete zip"


def test_zip_batch_rejects_homonyms_across_bundles_in_plan_and_execution(tmp_path):
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    shutil.copy2(_make_bundle(tmp_path, "Bundle-A", ["Ch01", "Alpha_02"]), inputs / "Bundle-A.zip")
    shutil.copy2(_make_bundle(tmp_path, "Bundle-B", ["Ch01", "Beta_02"]), inputs / "Bundle-B.zip")
    output = tmp_path / "out"
    output.mkdir()
    sentinel = output / "Ch01.cbz"
    sentinel.write_bytes(b"preserve me")

    pipeline, calls = _pipeline()
    pipeline.auto_merge_mode = "off_chapters"

    with pytest.raises(ResumeError, match="homonyms"):
        pipeline.plan_batch(inputs, output, resume=True)
    with pytest.raises(ResumeError, match="homonyms"):
        pipeline.process_directory(inputs, output, resume=True, zip_batch=True)

    assert calls["upscale"] == 0
    assert sentinel.read_bytes() == b"preserve me"
    assert not list(output.glob("*_batch_*.zip"))


def test_zip_batch_refuses_to_publish_when_active_plan_changes(tmp_path):
    from kira.resume import ResumeManifest

    inputs = _seed_batch(tmp_path, count=2)
    output = tmp_path / "out"
    pipeline, _ = _pipeline()
    original_process = pipeline.process_item
    swapped = {"done": False}

    def swap_plan_once(*args, **kwargs):
        result = original_process(*args, **kwargs)
        if not swapped["done"]:
            swapped["done"] = True
            store = ResumeManifest(output)
            store.set_batch({
                "input_root": str(tmp_path / "other"),
                "output_root": str(output.resolve()),
                "config": "other-config",
                "units": [{"id": "other-unit", "label": "other"}],
                "updated": 0.0,
            })
        return result

    pipeline.process_item = swap_plan_once
    with pytest.raises(ResumeError, match="Active batch plan changed"):
        pipeline.process_directory(inputs, output, resume=True, zip_batch=True)
    assert not list(output.glob("*_batch_*.zip"))


def test_direct_bundle_process_item_still_creates_expected_batch_zip(tmp_path):
    bundle = _make_bundle(tmp_path, "Solo", ["Solo_Ch01", "Solo_Ch02"])
    output = tmp_path / "out"
    pipeline, _ = _pipeline()
    pipeline.auto_merge_mode = "off_chapters"

    pipeline.process_item(bundle, output, resume=True)
    zip_result = pipeline.create_batch_zip(output, expected_batch_id=pipeline._last_batch_id)
    with zipfile.ZipFile(zip_result["output"]) as archive:
        assert archive.namelist() == ["Solo_Ch01.cbz", "Solo_Ch02.cbz"]
