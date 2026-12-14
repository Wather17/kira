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
