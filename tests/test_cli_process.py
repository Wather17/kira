from pathlib import Path
from unittest.mock import MagicMock, patch

from click.testing import CliRunner
import pytest

from kira.cli import cli


@pytest.mark.parametrize("flags,enabled", [
    ([], None),
    (["--canvas"], True),
    (["--no-canvas"], False),
])
def test_process_passes_canvas_mode_and_custom_top_margin(tmp_path, flags, enabled):
    input_file = tmp_path / "manga.cbz"
    input_file.touch()
    with patch("kira.cli.MangaPipeline") as pipeline, patch("kira.cli._print_summary"):
        result = CliRunner().invoke(cli, [
            "process", "-i", str(input_file), "-o", str(tmp_path / "out"),
            "--canvas-top", "4", *flags,
        ])
    assert result.exit_code == 0, result.output
    canvas = pipeline.call_args.kwargs["canvas"]
    assert canvas.enabled is enabled
    assert (canvas.top_margin_pct, canvas.bottom_margin_pct) == (4.0, 2.0)
    assert (canvas.left_margin_pct, canvas.right_margin_pct) == (3.0, 3.0)


def test_process_missing_input_returns_nonzero(tmp_path: Path):
    runner = CliRunner()
    result = runner.invoke(
        cli,
        ["process", "-i", str(tmp_path / "missing.cbz"), "-o", str(tmp_path / "output")],
    )

    assert result.exit_code != 0
    assert "not found" in result.output.lower()


def test_model_option_is_available_to_process_and_colab_run():
    runner = CliRunner()
    for command in ("process", "colab-run"):
        result = runner.invoke(cli, [command, "--help"])
        assert result.exit_code == 0, result.output
        assert "MangaJaNai_2x_1600p" in result.output

    for command in ("process", "colab-run"):
        invalid = runner.invoke(cli, [
            command, "-i", "input.cbz", "-o", "output", "-m", "not-a-model",
        ])
        assert invalid.exit_code != 0
        assert "invalid value" in invalid.output.lower()


def test_process_batch_failure_returns_nonzero_and_names_failed_item(tmp_path: Path):
    input_dir = tmp_path / "inputs"
    input_dir.mkdir()
    output_dir = tmp_path / "outputs"
    fake_pipeline = MagicMock()
    fake_pipeline.process_directory.return_value = []
    fake_pipeline.last_failures = [
        {"item": str(input_dir / "broken.cbz"), "error": "invalid archive"}
    ]

    with patch("kira.cli.MangaPipeline", return_value=fake_pipeline):
        result = CliRunner().invoke(
            cli,
            ["process", "-i", str(input_dir), "-o", str(output_dir)],
        )

    assert result.exit_code != 0
    assert "broken.cbz" in result.output
    assert "1 item(s) failed" in result.output


def test_process_resume_flag_is_passed_to_pipeline(tmp_path: Path):
    input_file = tmp_path / "manga.cbz"
    input_file.touch()
    with patch("kira.cli.MangaPipeline") as pipeline, patch("kira.cli._print_summary"):
        pipeline.return_value.process_item.return_value = {
            "title": "manga", "pages": 1, "time_seconds": 1, "size_mb": 1,
            "output": str(tmp_path / "out" / "manga.cbz"), "status": "ok",
        }
        result = CliRunner().invoke(cli, [
            "process", "-i", str(input_file), "-o", str(tmp_path / "out"), "--resume",
        ])

    assert result.exit_code == 0, result.output
    assert pipeline.return_value.process_item.call_args.kwargs["resume"] is True


def test_confirm_drive_enables_resume_and_injects_remote_verifier(tmp_path: Path):
    input_file = tmp_path / "manga.cbz"
    input_file.touch()
    with patch("kira.cli.MangaPipeline") as pipeline, patch("kira.cli._print_summary"), \
            patch("kira.drive_confirmation.GoogleDriveVerifier") as verifier:
        pipeline.return_value.process_item.return_value = {"title": "manga"}
        result = CliRunner().invoke(cli, [
            "process", "-i", str(input_file), "-o", str(tmp_path / "out"), "--confirm-drive",
        ])

    assert result.exit_code == 0, result.output
    assert pipeline.call_args.kwargs["remote_verifier"] is verifier.return_value
    verifier.return_value.prepare.assert_called_once_with()
    assert pipeline.return_value.process_item.call_args.kwargs["resume"] is True


def test_process_passes_explicit_drive_credentials_path(tmp_path: Path):
    input_file = tmp_path / "manga.cbz"
    input_file.touch()
    credentials_file = tmp_path / "adc.json"
    credentials_file.write_text("synthetic credentials")
    with patch("kira.cli.MangaPipeline") as pipeline, patch("kira.cli._print_summary"), \
            patch("kira.drive_confirmation.GoogleDriveVerifier") as verifier:
        pipeline.return_value.process_item.return_value = {"title": "manga"}
        result = CliRunner().invoke(cli, [
            "process", "-i", str(input_file), "-o", str(tmp_path / "out"),
            "--confirm-drive", "--drive-credentials", str(credentials_file),
                "--drive-folder-id", "folder-123",
        ])

    assert result.exit_code == 0, result.output
    verifier.assert_called_once_with(credentials_path=credentials_file, drive_folder_id="folder-123")


def test_process_resume_conflict_is_a_click_error(tmp_path: Path):
    from kira.resume import ResumeError

    input_file = tmp_path / "manga.cbz"
    input_file.touch()
    with patch("kira.cli.MangaPipeline") as pipeline:
        pipeline.return_value.process_item.side_effect = ResumeError("existing output conflict")
        result = CliRunner().invoke(cli, [
            "process", "-i", str(input_file), "-o", str(tmp_path / "out"), "--resume",
        ])

    assert result.exit_code != 0
    assert "existing output conflict" in result.output
    assert "Traceback" not in result.output


def test_process_zip_batch_implies_resume_and_publishes_archive_after_item(tmp_path: Path):
    input_file = tmp_path / "manga.cbz"
    input_file.touch()
    with patch("kira.cli.MangaPipeline") as pipeline, patch("kira.cli._print_summary"):
        pipeline.return_value.process_item.return_value = {"title": "manga"}
        pipeline.return_value.create_batch_zip.return_value = {"title": "batch"}
        result = CliRunner().invoke(cli, [
            "process", "-i", str(input_file), "-o", str(tmp_path / "out"), "--zip-batch",
        ])

    assert result.exit_code == 0, result.output
    assert pipeline.return_value.process_item.call_args.kwargs["resume"] is True
    pipeline.return_value.create_batch_zip.assert_called_once_with(tmp_path / "out")


def test_process_directory_passes_zip_batch_to_pipeline(tmp_path: Path):
    input_dir = tmp_path / "inputs"
    input_dir.mkdir()
    fake_pipeline = MagicMock()
    fake_pipeline.process_directory.return_value = []
    fake_pipeline.last_failures = []

    with patch("kira.cli.MangaPipeline", return_value=fake_pipeline), patch("kira.cli._print_summary"):
        result = CliRunner().invoke(cli, [
            "process", "-i", str(input_dir), "-o", str(tmp_path / "out"), "--zip-batch",
        ])

    assert result.exit_code == 0, result.output
    assert fake_pipeline.process_directory.call_args.kwargs == {"resume": False, "zip_batch": True}


def test_process_passes_auto_merge_options_and_validates(tmp_path: Path):
    input_file = tmp_path / "manga.cbz"
    input_file.touch()
    mapping_file = tmp_path / "map.json"
    mapping_file.write_text('{"1": [1, 2]}', encoding="utf-8")

    runner = CliRunner()
    bad = runner.invoke(cli, [
        "process", "-i", str(input_file), "-o", str(tmp_path / "out"),
        "--auto-merge-mode", "chunks", "--chapters-per-volume", "0",
    ])
    assert bad.exit_code != 0
    assert "chapters-per-volume" in bad.output

    bad_neg = runner.invoke(cli, [
        "process", "-i", str(input_file), "-o", str(tmp_path / "out"),
        "--chapters-per-volume", "-2",
    ])
    assert bad_neg.exit_code != 0

    with patch("kira.cli.MangaPipeline") as pipeline, patch("kira.cli._print_summary"):
        ok = runner.invoke(cli, [
            "process", "-i", str(input_file), "-o", str(tmp_path / "out"),
            "--auto-merge-mode", "chunks",
            "--chapters-per-volume", "5",
            "--volume-mapping", str(mapping_file),
            "--allow-estimated-fallback",
        ])
    assert ok.exit_code == 0, ok.output
    kwargs = pipeline.call_args.kwargs
    assert kwargs["auto_merge_mode"] == "chunks"
    assert kwargs["chapters_per_volume"] == 5
    assert kwargs["volume_mapping"] == str(mapping_file)
    assert kwargs["allow_estimated_fallback"] is True


def test_colab_run_validates_and_forwards_auto_merge_options():
    runner = CliRunner()
    bad = runner.invoke(cli, [
        "colab-run", "-i", "Manga", "-o", "Out",
        "--auto-merge-mode", "chunks", "--chapters-per-volume", "0",
    ])
    assert bad.exit_code != 0
    assert "chapters-per-volume" in bad.output

    with patch("kira.colab_runner.run_pipeline_on_colab", return_value=True) as mock_run:
        ok = runner.invoke(cli, [
            "colab-run", "-i", "Manga", "-o", "Out",
            "--auto-merge-mode", "off_single",
            "--chapters-per-volume", "8",
            "--volume-mapping", "MyDrive/map.json",
            "--allow-estimated-fallback",
            "--confirm-drive", "--drive-credentials", "/content/.secrets/adc.json",
            "--drive-folder-id", "folder-123",
        ])
    assert ok.exit_code == 0, ok.output
    kwargs = mock_run.call_args.kwargs
    assert kwargs["auto_merge_mode"] == "off_single"
    assert kwargs["chapters_per_volume"] == 8
    assert kwargs["volume_mapping"] == "MyDrive/map.json"
    assert kwargs["allow_estimated_fallback"] is True
    assert kwargs["confirm_drive"] is True
    assert kwargs["drive_credentials"] == "/content/.secrets/adc.json"
    assert kwargs["drive_folder_id"] == "folder-123"


def test_colab_run_defaults_to_l4_and_accepts_t4_and_a100():
    runner = CliRunner()
    with patch("kira.colab_runner.run_pipeline_on_colab", return_value=True) as mock_run:
        res_default = runner.invoke(cli, ["colab-run", "-i", "Manga", "-o", "Out"])
    assert res_default.exit_code == 0, res_default.output
    assert mock_run.call_args.kwargs["gpu"] == "L4"

    for gpu in ("T4", "A100"):
        with patch("kira.colab_runner.run_pipeline_on_colab", return_value=True) as mock_run:
            res = runner.invoke(cli, ["colab-run", "-i", "Manga", "-o", "Out", "--gpu", gpu])
        assert res.exit_code == 0, res.output
        assert mock_run.call_args.kwargs["gpu"] == gpu


def test_process_validates_and_forwards_parallel_and_vram_options(tmp_path: Path):
    input_file = tmp_path / "manga.cbz"
    input_file.touch()
    runner = CliRunner()

    for bad_args in (
        ["--parallel-volumes", "0"],
        ["--gpu-concurrency", "invalid"],
        ["--vram-low-watermark", "85", "--vram-high-watermark", "80"],
    ):
        res = runner.invoke(cli, ["process", "-i", str(input_file), "-o", str(tmp_path / "out"), *bad_args])
        assert res.exit_code != 0
        assert "Traceback" not in res.output

    with patch("kira.cli.MangaPipeline") as pipeline, patch("kira.cli._print_summary"):
        ok = runner.invoke(cli, [
            "process", "-i", str(input_file), "-o", str(tmp_path / "out"),
            "--parallel-volumes", "2",
            "--gpu-concurrency", "1",
            "--no-adaptive-vram",
            "--vram-high-watermark", "85",
            "--vram-low-watermark", "55",
        ])
    assert ok.exit_code == 0, ok.output
    kwargs = pipeline.call_args.kwargs
    assert kwargs["parallel_volumes"] == 2
    assert kwargs["gpu_concurrency"] == 1
    assert kwargs["adaptive_vram"] is False
    assert kwargs["vram_high_watermark"] == 85.0
    assert kwargs["vram_low_watermark"] == 55.0


def test_colab_run_validates_and_forwards_parallel_and_vram_options():
    runner = CliRunner()

    for bad_args in (
        ["--parallel-volumes", "0"],
        ["--gpu-concurrency", "nope"],
        ["--vram-low-watermark", "80", "--vram-high-watermark", "80"],
    ):
        with patch("kira.colab_runner.run_pipeline_on_colab") as mock_run:
            res = runner.invoke(cli, ["colab-run", "-i", "Manga", "-o", "Out", *bad_args])
        assert res.exit_code != 0
        mock_run.assert_not_called()

    with patch("kira.colab_runner.run_pipeline_on_colab", return_value=True) as mock_run:
        res_default = runner.invoke(cli, ["colab-run", "-i", "Manga", "-o", "Out"])
    assert res_default.exit_code == 0, res_default.output
    assert mock_run.call_args.kwargs["parallel_volumes"] == "auto"
    assert mock_run.call_args.kwargs["gpu_concurrency"] == "auto"
    assert mock_run.call_args.kwargs["adaptive_vram"] is True

    with patch("kira.colab_runner.run_pipeline_on_colab", return_value=True) as mock_run:
        ok = runner.invoke(cli, [
            "colab-run", "-i", "Manga", "-o", "Out",
            "--parallel-volumes", "3",
            "--gpu-concurrency", "2",
            "--no-adaptive-vram",
            "--vram-high-watermark", "82",
            "--vram-low-watermark", "58",
        ])
    assert ok.exit_code == 0, ok.output
    kwargs = mock_run.call_args.kwargs
    assert kwargs["parallel_volumes"] == 3
    assert kwargs["gpu_concurrency"] == 2
    assert kwargs["adaptive_vram"] is False
    assert kwargs["vram_high_watermark"] == 82.0
    assert kwargs["vram_low_watermark"] == 58.0


def test_cli_forwards_smart_upscale_threshold(tmp_path):
    source = tmp_path / "input.cbz"
    source.touch()
    commands = (
        (["process", "-i", str(source), "-o", str(tmp_path / "out")], "kira.cli.MangaPipeline"),
        (["colab-run", "-i", "Manga", "-o", "Out"], "kira.colab_runner.run_pipeline_on_colab"),
    )
    for command, target in commands:
        with patch(target) as handler, patch("kira.cli._print_summary"):
            result = CliRunner().invoke(cli, [*command, "--smart-upscale-min-dim", "0"])
            assert result.exit_code == 0, result.output
            assert handler.call_args.kwargs["smart_upscale_min_dim"] == 0
            result = CliRunner().invoke(cli, [*command, "--smart-upscale-min-dim", "-1"])
            assert result.exit_code == 2
            assert "Invalid value" in result.output


def test_cli_passes_auto_levels(tmp_path):
    source = tmp_path / "input.cbz"
    source.touch()
    commands = (
        (["process", "-i", str(source), "-o", str(tmp_path / "out")], "kira.cli.MangaPipeline"),
        (["colab-run", "-i", "Manga", "-o", "Out"], "kira.colab_runner.run_pipeline_on_colab"),
    )
    for command, target in commands:
        with patch(target) as handler, patch("kira.cli._print_summary"):
            for flags, enabled in (([], False), (["--auto-levels"], True), (["--no-auto-levels"], False)):
                result = CliRunner().invoke(cli, [*command, *flags])
                assert result.exit_code == 0, result.output
                assert handler.call_args.kwargs["auto_levels"] is enabled


def test_dry_run_prints_plan_and_skips_conversion(tmp_path):
    source = tmp_path / "input"
    source.mkdir()
    output = tmp_path / "out"
    with patch("kira.cli.MangaPipeline") as pipeline:
        instance = pipeline.return_value
        instance.plan_batch.return_value = {
            "items": [{"title": "Volume 01", "mapping_source": "wikipedia", "action": "skip (resume)"}],
            "warnings": ["Missing chapters in volume 01: 3"],
        }
        result = CliRunner().invoke(cli, [
            "process", "-i", str(source), "-o", str(output), "--dry-run", "--strict-chapters", "--resume",
        ])
        assert result.exit_code == 0, result.output
        assert "wikipedia" in result.output and "Missing chapters" in result.output
        instance.plan_batch.assert_called_once_with(source, output, resume=True)
        instance.process_directory.assert_not_called()
        instance.process_item.assert_not_called()
        assert pipeline.call_args.kwargs["strict_chapters"] is True


def test_colab_run_forwards_chapter_audit_flags():
    with patch("kira.colab_runner.run_pipeline_on_colab", return_value=True) as run:
        result = CliRunner().invoke(cli, ["colab-run", "-i", "Manga", "-o", "Out", "--dry-run", "--strict-chapters"])
    assert result.exit_code == 0, result.output
    assert run.call_args.kwargs["dry_run"] and run.call_args.kwargs["strict_chapters"]


def test_merge_volumes_forwards_strict_chapters(tmp_path):
    source = tmp_path / "input"
    source.mkdir()
    with patch("kira.merger.VolumeMerger") as merger:
        merger.return_value.merge_all_volumes.side_effect = ValueError("Orphan chapter files: Chapter_999.cbz")
        result = CliRunner().invoke(cli, ["merge-volumes", "-i", str(source), "-o", str(tmp_path / "out"), "--strict-chapters"])
    assert result.exit_code == 1
    assert "Orphan chapter files" in result.output
    assert merger.return_value.merge_all_volumes.call_args.kwargs["strict_chapters"] is True


def test_cli_passes_and_validates_epub_size_limit(tmp_path):
    source = tmp_path / "input.cbz"
    source.touch()
    commands = (
        (["process", "-i", str(source), "-o", str(tmp_path / "out")], "kira.cli.MangaPipeline"),
        (["colab-run", "-i", "Manga", "-o", "Out"], "kira.colab_runner.run_pipeline_on_colab"),
    )
    for command, target in commands:
        with patch(target) as handler, patch("kira.cli._print_summary"):
            result = CliRunner().invoke(cli, [*command, "--size-guard-mode", "compress", "--max-epub-mb", "175.5"])
            assert result.exit_code == 0, result.output
            assert handler.call_args.kwargs["size_guard_mode"] == "compress"
            assert handler.call_args.kwargs["max_epub_mb"] == 175.5
            result = CliRunner().invoke(cli, [*command, "--max-epub-mb", "nan"])
            assert result.exit_code == 1
            assert "finite number" in result.output


@pytest.mark.parametrize("flags,expected", [([], True), (["--no-report"], False)])
def test_cli_forwards_batch_report_option(tmp_path, flags, expected):
    source = tmp_path / "inputs"
    source.mkdir()
    with patch("kira.cli.MangaPipeline") as pipeline, patch("kira.cli._print_summary"):
        pipeline.return_value.last_failures = []
        result = CliRunner().invoke(cli, ["process", "-i", str(source), "-o", str(tmp_path / "out"), *flags])
    assert result.exit_code == 0, result.output
    assert pipeline.call_args.kwargs["write_report"] is expected

    with patch("kira.colab_runner.run_pipeline_on_colab", return_value=True) as run:
        result = CliRunner().invoke(cli, ["colab-run", "-i", "Manga", "-o", "Out", *flags])
    assert result.exit_code == 0, result.output
    assert run.call_args.kwargs["write_report"] is expected
