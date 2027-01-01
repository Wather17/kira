import json
from pathlib import Path
import shutil
import os
import threading
import time
import zipfile

import pytest
from PIL import Image

from kira.pipeline import MangaPipeline
from kira.resume import ResumeError, ResumeManifest, validate_artifact
from kira.utils import create_cbz_archive


def _make_input(tmp_path: Path, title: str = "Sample") -> Path:
    pages = tmp_path / f"{title}_pages"
    pages.mkdir()
    Image.new("RGB", (12, 18), "white").save(pages / "page_01.jpg")
    source = tmp_path / f"{title}.cbz"
    create_cbz_archive(pages, source)
    return source


def _pipeline(*, output_format="CBZ", grayscale=False, keep_cbz=False, auto_merge_mode="official", volume_mapping=None):
    pipeline = MangaPipeline(
        device="cpu",
        kindle_profile="KPW5",
        output_format=output_format,
        grayscale=grayscale,
        keep_upscaled_cbz=keep_cbz,
        workers=1,
        auto_merge_mode=auto_merge_mode,
        volume_mapping=volume_mapping,
    )
    calls = {"upscale": 0}

    def fake_upscale(images, output_dir, label=None):
        calls["upscale"] += 1
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        paths = []
        for image in images:
            target = output_dir / image.name
            shutil.copy2(image, target)
            paths.append(target)
        return paths

    pipeline.upscaler.upscale_batch = fake_upscale
    return pipeline, calls


def test_resume_reuses_a_completed_output_without_upscaling(tmp_path):
    source = _make_input(tmp_path)
    output = tmp_path / "out"
    pipeline, calls = _pipeline()

    first = pipeline.process_item(source, output, resume=True)
    second = pipeline.process_item(source, output, resume=True)

    assert first["status"] == "ok"
    assert second["status"] == "ok"
    assert second["resume_state"] == "skipped"
    assert calls["upscale"] == 1
    assert Path(second["output"]).exists()
    manifest = json.loads((output / ".kira" / "resume-manifest.json").read_text())
    assert manifest["version"] == 1
    assert next(iter(manifest["items"].values()))["status"] == "completed"


def test_interrupted_item_restarts_as_a_whole(tmp_path):
    source = _make_input(tmp_path)
    output = tmp_path / "out"
    pipeline, calls = _pipeline()

    def interrupt(stage):
        if stage == "after_processing":
            raise RuntimeError("controlled interruption")

    pipeline._resume_interrupt_hook = interrupt
    with pytest.raises(RuntimeError, match="controlled interruption"):
        pipeline.process_item(source, output, resume=True)
    pipeline._resume_interrupt_hook = None

    result = pipeline.process_item(source, output, resume=True)
    assert result["status"] == "ok"
    assert calls["upscale"] == 2


def test_crash_after_publish_recovers_without_reprocessing(tmp_path):
    source = _make_input(tmp_path)
    output = tmp_path / "out"
    pipeline, calls = _pipeline()

    def interrupt(stage):
        if stage == "after_publication":
            raise RuntimeError("controlled interruption")

    pipeline._resume_interrupt_hook = interrupt
    with pytest.raises(RuntimeError, match="controlled interruption"):
        pipeline.process_item(source, output, resume=True)
    pipeline._resume_interrupt_hook = None

    result = pipeline.process_item(source, output, resume=True)
    assert result["status"] == "ok"
    assert result["resume_state"] == "resumed"
    assert calls["upscale"] == 1


def test_missing_completed_output_is_rebuilt(tmp_path):
    source = _make_input(tmp_path)
    output = tmp_path / "out"
    pipeline, calls = _pipeline()
    first = pipeline.process_item(source, output, resume=True)
    Path(first["output"]).unlink()

    second = pipeline.process_item(source, output, resume=True)

    assert second["resume_state"] == "processed"
    assert Path(second["output"]).exists()
    assert calls["upscale"] == 2


def test_config_change_preserves_existing_output_and_fails_closed(tmp_path):
    source = _make_input(tmp_path)
    output = tmp_path / "out"
    first, _ = _pipeline()
    created = first.process_item(source, output, resume=True)
    original = Path(created["output"]).read_bytes()

    changed, calls = _pipeline(grayscale=True)
    with pytest.raises(ResumeError, match="configuration changed"):
        changed.process_item(source, output, resume=True)
    assert Path(created["output"]).read_bytes() == original
    assert calls["upscale"] == 0


def test_unknown_valid_output_is_never_overwritten(tmp_path):
    source = _make_input(tmp_path)
    output = tmp_path / "out"
    output.mkdir()
    target = output / "Sample.cbz"
    images = tmp_path / "existing_pages"
    images.mkdir()
    Image.new("RGB", (6, 6), "black").save(images / "old.jpg")
    create_cbz_archive(images, target)
    original = target.read_bytes()
    pipeline, _ = _pipeline()

    with pytest.raises(ResumeError, match="already exists"):
        pipeline.process_item(source, output, resume=True)
    assert target.read_bytes() == original
    validate_artifact(target)


def test_process_directory_records_and_skips_each_batch_item(tmp_path):
    input_dir = tmp_path / "inputs"
    input_dir.mkdir()
    for title in ("Volume_01", "Volume_02"):
        pages = tmp_path / f"{title}_pages"
        pages.mkdir()
        Image.new("RGB", (12, 18), "white").save(pages / "page_01.jpg")
        create_cbz_archive(pages, input_dir / f"{title}.cbz")
    output = tmp_path / "out"
    pipeline, calls = _pipeline()

    first = pipeline.process_directory(input_dir, output, resume=True)
    second = pipeline.process_directory(input_dir, output, resume=True)

    assert len(first) == len(second) == 2
    assert all(result["resume_state"] == "skipped" for result in second)
    assert calls["upscale"] == 2
    manifest = json.loads((output / ".kira" / "resume-manifest.json").read_text())
    assert len(manifest["batch"]["units"]) == 2
    assert len(manifest["items"]) == 2


def test_malformed_manifest_fails_before_processing(tmp_path):
    source = _make_input(tmp_path)
    output = tmp_path / "out"
    state = output / ".kira"
    state.mkdir(parents=True)
    (state / "resume-manifest.json").write_text("{truncated", encoding="utf-8")
    pipeline, calls = _pipeline()

    with pytest.raises(ResumeError, match="unreadable"):
        pipeline.process_item(source, output, resume=True)
    assert calls["upscale"] == 0


def test_corrupted_completed_output_is_preserved_and_rejected(tmp_path):
    source = _make_input(tmp_path)
    output = tmp_path / "out"
    pipeline, calls = _pipeline()
    result = pipeline.process_item(source, output, resume=True)
    target = Path(result["output"])
    target.write_bytes(b"partial output")

    with pytest.raises(ResumeError, match="invalid or changed"):
        pipeline.process_item(source, output, resume=True)
    assert target.read_bytes() == b"partial output"
    assert calls["upscale"] == 1


def test_epub_fallback_is_recorded_as_cbz_not_epub(tmp_path):
    source = _make_input(tmp_path)
    output = tmp_path / "out"
    pipeline, _ = _pipeline(output_format="EPUB")
    pipeline.converter.kcc_bin = None

    result = pipeline.process_item(source, output, resume=True)
    record = next(iter(json.loads((output / ".kira" / "resume-manifest.json").read_text())["items"].values()))

    assert result["status"] == "fallback"
    assert Path(result["output"]).suffix == ".cbz"
    assert record["requested_format"] == "EPUB"
    assert record["effective_format"] == "CBZ"
    assert record["fallback"] is True
    assert record["status"] == "completed_fallback"


def test_validator_rejects_a_cbz_with_wrong_page_count(tmp_path):
    images = tmp_path / "pages"
    images.mkdir()
    Image.new("RGB", (6, 6), "white").save(images / "one.jpg")
    archive = create_cbz_archive(images, tmp_path / "one.cbz")

    with pytest.raises(ResumeError, match="page count mismatch"):
        validate_artifact(archive, expected_pages=2)


def test_validator_accepts_a_minimal_valid_epub(tmp_path):
    epub = tmp_path / "valid.epub"
    with zipfile.ZipFile(epub, "w") as archive:
        archive.writestr("mimetype", "application/epub+zip", compress_type=zipfile.ZIP_STORED)
        archive.writestr(
            "META-INF/container.xml",
            '<container><rootfiles><rootfile full-path="OEBPS/book.opf"/></rootfiles></container>',
        )
        archive.writestr(
            "OEBPS/book.opf",
            '<package><manifest><item id="page" href="page.xhtml"/></manifest>'
            '<spine><itemref idref="page"/></spine></package>',
        )
        archive.writestr("OEBPS/page.xhtml", "<html><body>page</body></html>")

    assert validate_artifact(epub)["format"] == "EPUB"


def test_validator_rejects_epub_with_missing_spine_resource(tmp_path):
    epub = tmp_path / "missing.epub"
    with zipfile.ZipFile(epub, "w") as archive:
        archive.writestr("mimetype", "application/epub+zip", compress_type=zipfile.ZIP_STORED)
        archive.writestr(
            "META-INF/container.xml",
            '<container><rootfiles><rootfile full-path="OEBPS/book.opf"/></rootfiles></container>',
        )
        archive.writestr(
            "OEBPS/book.opf",
            '<package><manifest><item id="page" href="missing.xhtml"/></manifest>'
            '<spine><itemref idref="page"/></spine></package>',
        )

    with pytest.raises(ResumeError, match="manifest resource is missing"):
        validate_artifact(epub)


def test_unknown_manifest_version_fails_closed(tmp_path):
    state = tmp_path / ".kira"
    state.mkdir()
    (state / "resume-manifest.json").write_text(json.dumps({"version": 99, "items": {}}))

    with pytest.raises(ResumeError, match="Unsupported resume manifest version"):
        ResumeManifest(tmp_path)


def test_nested_chapter_bundle_checkpoints_each_volume(monkeypatch, tmp_path):
    source_root = tmp_path / "bundle_contents"
    source_root.mkdir()
    for chapter in (1, 2):
        pages = source_root / f"chapter_{chapter}"
        pages.mkdir()
        Image.new("RGB", (8, 8), (chapter * 20, 0, 0)).save(pages / "page.jpg")
        create_cbz_archive(pages, source_root / f"Chapter_{chapter:02d}.cbz")
    bundle = tmp_path / "Bundle.cbz"
    with zipfile.ZipFile(bundle, "w") as archive:
        for chapter in (1, 2):
            archive.write(source_root / f"Chapter_{chapter:02d}.cbz", f"Chapter_{chapter:02d}.cbz")

    observed_mappings = []

    def merge_volumes(self, _chapters, output_dir, mapping=None):
        observed_mappings.append(mapping)
        self.last_mapping = {1: [1], 2: [2]}
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        result = []
        for volume in (1, 2):
            pages = tmp_path / f"volume_{volume}_pages"
            pages.mkdir(exist_ok=True)
            Image.new("RGB", (8, 8), (volume * 20, 0, 0)).save(pages / "page.jpg")
            result.append(create_cbz_archive(pages, output_dir / f"Series_Vol_{volume:02d}.cbz"))
            self.last_plan.append({
                "volume": volume, "output": f"Series_Vol_{volume:02d}", "chapters": [f"Chapter_{volume:02d}.cbz"]
            })
        return result

    monkeypatch.setattr("kira.merger.VolumeMerger.merge_all_volumes", merge_volumes)
    output = tmp_path / "out"
    pipeline, calls = _pipeline()
    pipeline.process_item(bundle, output, resume=True)
    pipeline.process_item(bundle, output, resume=True)

    manifest = json.loads((output / ".kira" / "resume-manifest.json").read_text())
    assert len(manifest["items"]) == 2
    assert calls["upscale"] == 2
    assert all(record["status"] == "completed" for record in manifest["items"].values())
    assert manifest["batch"]["grouping_mapping"] == {"1": [1], "2": [2]}
    assert observed_mappings == [None, {"1": [1], "2": [2]}]


def test_manifest_lock_blocks_a_second_process(tmp_path):
    manifest = ResumeManifest(tmp_path)
    manifest.lock_path.write_text('{"host":"other"}', encoding="utf-8")

    with pytest.raises(ResumeError, match="Another Kira process owns"):
        with manifest.locked():
            pass


def test_manifest_lock_recovers_after_heartbeat_expiry(tmp_path):
    from kira.resume import _LOCK_STALE_SECONDS

    manifest = ResumeManifest(tmp_path)
    manifest.lock_path.write_text('{"host":"lost-runtime"}', encoding="utf-8")
    stale_time = time.time() - _LOCK_STALE_SECONDS - 1
    os.utime(manifest.lock_path, (stale_time, stale_time))

    with manifest.locked():
        assert manifest.lock_path.exists()
    assert not manifest.lock_path.exists()
    assert list(manifest.state_dir.glob("resume.stale-*.lock"))


def test_manifest_locked_serializes_concurrent_threads_without_resume_error(tmp_path):
    import threading

    worker_count = 4
    start_barrier = threading.Barrier(worker_count)
    errors = []

    def writer(idx: int) -> None:
        try:
            start_barrier.wait(timeout=5)
            store = ResumeManifest(tmp_path)
            with store.locked():
                store.save_item(
                    f"item-{idx}",
                    {"label": f"Volume_{idx:02d}", "status": "completed", "artifacts": []},
                )
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=writer, args=(i,)) for i in range(worker_count)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=5)

    assert errors == []
    manifest = ResumeManifest(tmp_path)
    assert not manifest.lock_path.exists()
    assert sorted(manifest.data["items"].keys()) == [f"item-{i}" for i in range(worker_count)]


def test_process_unit_runs_processing_stage_outside_manifest_lock(tmp_path):
    import threading

    output = tmp_path / "out"
    output.mkdir()
    both_processing = threading.Barrier(2)
    errors = []

    def run_unit(idx: int) -> None:
        try:
            source = _make_input(tmp_path, f"ParallelUnit_{idx:02d}")
            store = ResumeManifest(output)
            stage_dir = store.state_dir / "staging" / f"u{idx}"

            def fake_process(staging: Path) -> dict:
                both_processing.wait(timeout=5)
                target = staging / f"ParallelUnit_{idx:02d}.cbz"
                shutil.copy2(source, target)
                return {
                    "title": f"ParallelUnit_{idx:02d}",
                    "input": str(source),
                    "output": str(target),
                    "pages": 1,
                    "time_seconds": 0.1,
                    "size_mb": 0.01,
                    "status": "ok",
                    "requested_format": "CBZ",
                }

            store.process_unit(
                item_id=store.unit_id(f"unit-{idx}"),
                label=f"ParallelUnit_{idx:02d}",
                source_fingerprint={"sha256": f"hash-{idx}"},
                config_fingerprint="cfg-hash",
                stage_dir=stage_dir,
                process=fake_process,
            )
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=run_unit, args=(i,)) for i in (1, 2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)

    assert errors == []
    manifest = json.loads((output / ".kira" / "resume-manifest.json").read_text(encoding="utf-8"))
    assert len(manifest["items"]) == 2
    assert all(rec["status"] == "completed" for rec in manifest["items"].values())


@pytest.mark.parametrize("second_config", ["initial-config", "different-config"])
def test_concurrent_execution_preserves_the_first_completed_checkpoint(tmp_path, second_config):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    output = tmp_path / "out"
    manifest = ResumeManifest(output)
    label = "concurrent volume"
    unit_id = manifest.unit_id(label)
    fingerprint = {"source": "same-book"}
    red_started, blue_started = Event(), Event()
    red_ready, blue_ready = Event(), Event()

    def run(color, config, started, ready):
        def convert(stage):
            started.set()
            assert ready.wait(timeout=10)
            images = stage / "images"
            images.mkdir()
            Image.new("RGB", (8, 8), color).save(images / "001.png")
            artifact = create_cbz_archive(images, stage / "book.cbz")
            return {"title": color, "output": str(artifact), "pages": 1, "requested_format": "CBZ"}

        return ResumeManifest(output).process_unit(
            item_id=unit_id, label=label, source_fingerprint=fingerprint, config_fingerprint=config,
            stage_dir=tmp_path / color, process=convert,
        )

    with ThreadPoolExecutor(max_workers=2) as executor:
        red = executor.submit(run, "red", "initial-config", red_started, red_ready)
        blue = None
        try:
            assert red_started.wait(timeout=10)
            blue = executor.submit(run, "blue", second_config, blue_started, blue_ready)
            assert blue_started.wait(timeout=10)
            red_ready.set()
            result = red.result(timeout=10)
            assert result["resume_state"] == "processed"
            checkpoint = ResumeManifest(output).get_item(unit_id)
            assert checkpoint["status"] == "completed"
            published = Path(result["output"]).read_bytes()
        finally:
            red_ready.set()
            blue_ready.set()
        if second_config == "initial-config":
            reused = blue.result(timeout=10)
            assert reused["resume_state"] == "skipped"
            assert reused["title"] == "red"
        else:
            with pytest.raises(ResumeError, match="Input or configuration changed"):
                blue.result(timeout=10)

    reloaded = ResumeManifest(output)
    assert reloaded.get_item(unit_id) == checkpoint
    assert reloaded.can_skip(label, fingerprint, "initial-config")
    assert Path(result["output"]).read_bytes() == published


def test_remote_confirmation_is_required_before_success_and_retried_without_reprocessing(tmp_path):
    source = _make_input(tmp_path, "Remote")
    output = tmp_path / "drive-output"
    pipeline, calls = _pipeline()

    class Verifier:
        def __init__(self):
            self.attempts = 0

        def confirm_unit(self, output_dir, item_id, record, *, require_completed=False):
            assert not (Path(output_dir) / ".kira" / "resume.lock").exists()
            self.attempts += 1
            if self.attempts == 1:
                raise RuntimeError("simulated remote timeout")
            if require_completed:
                assert record["status"] == "completed"
                remote_snapshot = json.loads(
                    (Path(output_dir) / ".kira" / "resume-manifest.json").read_text()
                )
                assert remote_snapshot["items"][item_id]["status"] == "completed"
            return [{"id": "drive-file-id", "path": "Remote.cbz", "sha256": "synthetic"}]

    verifier = Verifier()
    pipeline.remote_verifier = verifier
    with pytest.raises(RuntimeError, match="not confirmed"):
        pipeline.process_item(source, output, resume=True)

    first_manifest = json.loads((output / ".kira" / "resume-manifest.json").read_text())
    item_id = next(iter(first_manifest["items"]))
    assert first_manifest["items"][item_id]["status"] == "remote_pending"
    assert "remote_confirmation" not in first_manifest["items"][item_id]
    assert calls["upscale"] == 1

    result = pipeline.process_item(source, output, resume=True)

    final_manifest = json.loads((output / ".kira" / "resume-manifest.json").read_text())
    record = final_manifest["items"][item_id]
    assert result["resume_state"] == "skipped"
    assert calls["upscale"] == 1
    assert verifier.attempts == 4
    assert record["status"] == "completed"
    assert record["remote_confirmation"][0]["id"] == "drive-file-id"
    assert "remote_error" not in record


def test_remote_completed_checkpoint_lag_fails_but_retry_skips_conversion(tmp_path):
    source = _make_input(tmp_path, "RemoteLag")
    output = tmp_path / "drive-output"
    pipeline, calls = _pipeline()

    class Verifier:
        def __init__(self):
            self.completed_reads = 0

        def confirm_unit(self, output_dir, item_id, record, *, require_completed=False):
            assert not (Path(output_dir) / ".kira" / "resume.lock").exists()
            if require_completed:
                self.completed_reads += 1
                if self.completed_reads == 1:
                    raise RuntimeError("remote manifest still exposes remote_pending")
                assert record["status"] == "completed"
            return [{"id": "drive-file-id", "path": "RemoteLag.cbz", "sha256": "synthetic"}]

    verifier = Verifier()
    pipeline.remote_verifier = verifier
    with pytest.raises(RuntimeError, match="not confirmed"):
        pipeline.process_item(source, output, resume=True)
    manifest = json.loads((output / ".kira" / "resume-manifest.json").read_text())
    item_id = next(iter(manifest["items"]))
    assert manifest["items"][item_id]["status"] == "completed"
    assert manifest["items"][item_id]["remote_error"]
    assert calls["upscale"] == 1
    result = pipeline.process_item(source, output, resume=True)
    manifest = json.loads((output / ".kira" / "resume-manifest.json").read_text())
    assert result["resume_state"] == "skipped"
    assert manifest["items"][item_id]["status"] == "completed"
    assert "remote_error" not in manifest["items"][item_id]
    assert verifier.completed_reads == 2
    assert calls["upscale"] == 1


def test_two_parallel_conversions_can_confirm_remote_checkpoints_concurrently(tmp_path):
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    source_a = tmp_path / "source-a"
    source_b = tmp_path / "source-b"
    source_a.mkdir()
    source_b.mkdir()
    shutil.copy2(_make_input(source_a, "VolumeA"), inputs / "VolumeA.cbz")
    shutil.copy2(_make_input(source_b, "VolumeB"), inputs / "VolumeB.cbz")
    output = tmp_path / "out"
    pipeline, calls = _pipeline()
    pipeline.effective_parallel_volumes = 2
    barrier = threading.Barrier(2)

    class ConcurrentVerifier:
        def confirm_unit(self, output_dir, item_id, record, *, require_completed=False):
            assert not (Path(output_dir) / ".kira" / "resume.lock").exists()
            if require_completed:
                assert record["status"] == "completed"
                barrier.wait(timeout=5)
            return [{"id": f"drive-{item_id}", "path": "artifact", "sha256": "synthetic"}]

    pipeline.remote_verifier = ConcurrentVerifier()
    results = pipeline.process_directory(inputs, output, resume=True)

    assert len(results) == 2
    assert calls["upscale"] == 2
    manifest = json.loads((output / ".kira" / "resume-manifest.json").read_text())
    assert all(record["status"] == "completed" for record in manifest["items"].values())


def test_interruption_after_local_completed_reconciles_without_reconversion(tmp_path):
    source = _make_input(tmp_path, "InterruptedCheckpoint")
    output = tmp_path / "out"
    pipeline, calls = _pipeline()

    class Verifier:
        def __init__(self):
            self.final_reads = 0

        def confirm_unit(self, output_dir, item_id, record, *, require_completed=False):
            if require_completed:
                self.final_reads += 1
                assert record["status"] == "completed"
            return [{"id": "remote-object", "path": "artifact", "sha256": "synthetic"}]

    verifier = Verifier()
    pipeline.remote_verifier = verifier

    def interrupt(stage):
        if stage == "after_local_completed":
            raise RuntimeError("simulated runtime loss")

    pipeline._resume_interrupt_hook = interrupt
    with pytest.raises(RuntimeError, match="simulated runtime loss"):
        pipeline.process_item(source, output, resume=True)
    manifest = json.loads((output / ".kira" / "resume-manifest.json").read_text())
    item_id = next(iter(manifest["items"]))
    assert manifest["items"][item_id]["status"] == "completed"
    assert calls["upscale"] == 1

    pipeline._resume_interrupt_hook = None
    result = pipeline.process_item(source, output, resume=True)
    assert result["resume_state"] == "skipped"
    assert verifier.final_reads == 1
    assert calls["upscale"] == 1


def _seed_chapters_dir(tmp_path: Path, count: int = 2, name: str = "MySeries") -> Path:
    chapters = tmp_path / name
    chapters.mkdir(parents=True, exist_ok=True)
    for idx in range(1, count + 1):
        ch_pages = tmp_path / f"src_{name}_ch{idx}"
        ch_pages.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (12, 18), (idx * 30 % 255, 50, 90)).save(ch_pages / "page_01.jpg")
        create_cbz_archive(ch_pages, chapters / f"{name}_Ch{idx:02d}.cbz")
    return chapters


def _stub_offline_providers(monkeypatch):
    from kira.providers import OnlineMangaProvider

    monkeypatch.setattr(OnlineMangaProvider, "search_manga_metadata", classmethod(lambda cls, t: None))
    monkeypatch.setattr(OnlineMangaProvider, "fetch_volume_covers", classmethod(lambda cls, t: {}))
    monkeypatch.setattr(OnlineMangaProvider, "download_image", classmethod(lambda cls, u, p: False))


def test_edited_explicit_mapping_file_updates_plan_and_preserves_conflicting_output(tmp_path, monkeypatch):
    _stub_offline_providers(monkeypatch)
    chapters = _seed_chapters_dir(tmp_path, count=2, name="DemoSeries")
    output = tmp_path / "out"
    mapping_file = tmp_path / "plan.json"
    mapping_file.write_text(json.dumps({"1": [1], "2": [2]}), encoding="utf-8")

    pipeline, calls = _pipeline(auto_merge_mode="official", volume_mapping=mapping_file)
    first = pipeline.process_directory(chapters, output, resume=True)
    assert len(first) == 2
    assert calls["upscale"] == 2
    vol1_path = Path(first[0]["output"])
    vol1_bytes = vol1_path.read_bytes()

    # Whitespace/key-order-only edit preserves checkpoints and skips cleanly.
    mapping_file.write_text('{\n  "2": [2],\n  "1": [1]\n}\n', encoding="utf-8")
    p_same, calls_same = _pipeline(auto_merge_mode="official", volume_mapping=mapping_file)
    same_plan = p_same.plan_batch(chapters, output, resume=True)
    assert [item["action"] for item in same_plan["items"]] == ["skip (resume)", "skip (resume)"]
    res_same = p_same.process_directory(chapters, output, resume=True)
    assert all(item["resume_state"] == "skipped" for item in res_same)
    assert calls_same["upscale"] == 0

    # Changing logical plan (Vol 1 absorbs Ch 2) must be honored in dry-run and execution.
    mapping_file.write_text(json.dumps({"1": [1, 2]}), encoding="utf-8")
    p_edit, _ = _pipeline(auto_merge_mode="official", volume_mapping=mapping_file)
    edited_plan = p_edit.plan_batch(chapters, output, resume=True)
    assert len(edited_plan["items"]) == 1
    assert edited_plan["items"][0]["chapters"] == ["DemoSeries_Ch01.cbz", "DemoSeries_Ch02.cbz"]
    assert edited_plan["items"][0]["action"] == "process"

    p_edit.process_directory(chapters, output, resume=True)
    assert p_edit.last_failures
    assert "Input or configuration changed" in p_edit.last_failures[0]["error"]
    assert "preserving it" in p_edit.last_failures[0]["error"]
    assert vol1_path.read_bytes() == vol1_bytes
    manifest = json.loads((output / ".kira" / "resume-manifest.json").read_text())
    assert len(manifest["batch"]["units"]) == 1


def test_partial_mapping_edit_reuses_unchanged_volume_and_conflicts_changed_volume(tmp_path, monkeypatch):
    _stub_offline_providers(monkeypatch)
    chapters = _seed_chapters_dir(tmp_path, count=3, name="TriSeries")
    output = tmp_path / "out"
    mapping_file = tmp_path / "plan.json"
    mapping_file.write_text(json.dumps({"1": [1], "2": [2], "3": [3]}), encoding="utf-8")

    pipeline, _ = _pipeline(auto_merge_mode="official", volume_mapping=mapping_file)
    first = pipeline.process_directory(chapters, output, resume=True)
    assert len(first) == 3
    vol2_path = Path(first[1]["output"])
    vol2_bytes = vol2_path.read_bytes()

    # Keep Vol 1 identical, merge Ch 3 into Vol 2.
    mapping_file.write_text(json.dumps({"1": [1], "2": [2, 3]}), encoding="utf-8")
    p2, calls2 = _pipeline(auto_merge_mode="official", volume_mapping=mapping_file)
    plan = p2.plan_batch(chapters, output, resume=True)
    assert [item["action"] for item in plan["items"]] == ["skip (resume)", "process"]

    results = p2.process_directory(chapters, output, resume=True)
    assert len(results) == 1
    assert results[0]["resume_state"] == "skipped"
    assert calls2["upscale"] == 0
    assert p2.last_failures
    assert vol2_path.read_bytes() == vol2_bytes


def test_invalid_or_missing_explicit_mapping_errors_even_with_saved_manifest(tmp_path, monkeypatch):
    _stub_offline_providers(monkeypatch)
    chapters = _seed_chapters_dir(tmp_path, count=2, name="ErrSeries")
    output = tmp_path / "out"
    mapping_file = tmp_path / "plan.yaml"
    mapping_file.write_text("1: [1]\n2: [2]\n", encoding="utf-8")

    pipeline, _ = _pipeline(auto_merge_mode="official", volume_mapping=mapping_file)
    assert len(pipeline.process_directory(chapters, output, resume=True)) == 2

    # Corrupt YAML fails in both dry-run and execution.
    mapping_file.write_text("- not-a-dict\n", encoding="utf-8")
    p_bad, _ = _pipeline(auto_merge_mode="official", volume_mapping=mapping_file)
    with pytest.raises(ValueError, match="Invalid volume mapping format"):
        p_bad.plan_batch(chapters, output, resume=True)
    p_bad.process_directory(chapters, output, resume=True)
    assert p_bad.last_failures
    assert "Invalid volume mapping format" in p_bad.last_failures[0]["error"]

    # Missing file fails in both dry-run and execution.
    mapping_file.unlink()
    p_missing, _ = _pipeline(auto_merge_mode="official", volume_mapping=mapping_file)
    with pytest.raises(FileNotFoundError):
        p_missing.plan_batch(chapters, output, resume=True)
    p_missing.process_directory(chapters, output, resume=True)
    assert p_missing.last_failures
    assert "Mapping file not found" in p_missing.last_failures[0]["error"]


def test_explicit_mapping_is_not_reused_as_automatic_mapping_on_later_resume(tmp_path, monkeypatch):
    _stub_offline_providers(monkeypatch)
    chapters = _seed_chapters_dir(tmp_path, count=2, name="AutoCheck")
    output = tmp_path / "out"
    mapping_file = tmp_path / "plan.json"
    mapping_file.write_text(json.dumps({"1": [1], "2": [2]}), encoding="utf-8")

    p_explicit, _ = _pipeline(auto_merge_mode="official", volume_mapping=mapping_file)
    assert len(p_explicit.process_directory(chapters, output, resume=True)) == 2

    manifest = json.loads((output / ".kira" / "resume-manifest.json").read_text())
    p_auto, _ = _pipeline(auto_merge_mode="official", volume_mapping=None)
    saved, _ = p_auto._saved_auto_mapping(
        manifest["batch"], chapters, manifest["batch"]["source_signature"]
    )
    assert saved is None

    # Whereas an automatic batch's saved mapping IS reused for the same source & signature.
    manifest["batch"]["config_snapshot"]["auto_merge"]["volume_mapping"] = None
    saved_auto, _ = p_auto._saved_auto_mapping(
        manifest["batch"], chapters, manifest["batch"]["source_signature"]
    )
    assert saved_auto == {"1": [1], "2": [2]}
