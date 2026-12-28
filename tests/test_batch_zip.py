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

    def fake_upscale(images, output_dir):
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
