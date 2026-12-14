from pathlib import Path
import subprocess
import sys
from inspect import signature
from unittest.mock import MagicMock, patch
import pytest
from kira.colab_runner import _build_remote_script_code, is_colab_cli_available, run_pipeline_on_colab


def test_remote_script_defaults_to_epub_and_preserves_explicit_format():
    default = signature(run_pipeline_on_colab).parameters["output_format"].default
    assert default == "EPUB"
    script = _build_remote_script_code("manga", "output", "model", "K11", default, 600, 2)
    assert "output_format = \"EPUB\"" in script
    assert "'-f', output_format" in script

    explicit = _build_remote_script_code("manga", "output", "model", "K11", "MOBI", 600, 2)
    assert "output_format = \"MOBI\"" in explicit


@pytest.mark.parametrize("enabled,flag", [(None, None), (True, "--canvas"), (False, "--no-canvas")])
def test_remote_script_passes_canvas_mode_and_margins(enabled, flag):
    script = _build_remote_script_code(
        "manga", "output", "model", "K11", "EPUB", 600, 2,
        canvas_enabled=enabled, canvas_top=4.0,
    )
    with patch("os.path.exists", return_value=True), patch("os.path.ismount", return_value=True), patch("subprocess.run") as run:
        run.return_value.returncode = 0
        exec(script, {})
    update, install_tools, install, process = [call.args[0] for call in run.call_args_list]
    assert update == ["apt-get", "update", "-qq"]
    assert install_tools == ["apt-get", "install", "-y", "-qq", "p7zip-full", "unrar"]
    assert install[:4] == [sys.executable, "-m", "pip", "install"]
    assert all(call.kwargs == {"check": True} for call in run.call_args_list[:3])
    assert any("kira-manga[kcc]" in arg for arg in install)
    canvas_flags = [arg for arg in process if arg in {"--canvas", "--no-canvas"}]
    assert canvas_flags == ([] if flag is None else [flag])
    if enabled is not False:
        assert process[process.index("--canvas-top") + 1] == "4.0"

def test_is_colab_cli_available():
    with patch("shutil.which", return_value="/usr/bin/colab"):
        assert is_colab_cli_available() is True

    with patch("shutil.which", return_value=None):
        assert is_colab_cli_available() is False


def test_remote_script_uses_argv_not_shell():
    script = _build_remote_script_code(
        input_path="MyDrive/Manga",
        output_dir="Kindle_Out",
        model="RealESRGAN_x4plus_anime_6B",
        profile="K11",
        output_format="EPUB",
        tile=600,
        workers=2,
    )
    assert "subprocess.run(" in script
    assert "command = [" in script
    assert "'kira', 'process'" in script
    assert "os.system('kira process" not in script
    assert "resolve_remote_path" in script


def test_remote_script_preserves_hostile_paths_literally():
    hostile = 'Manga; rm -rf /; `id` "quoted" \\backslash'
    script = _build_remote_script_code(
        input_path=hostile,
        output_dir="Kindle_Out",
        model="RealESRGAN_x4plus_anime_6B",
        profile="K11",
        output_format="EPUB",
        tile=600,
        workers=2,
    )
    # Paths are embedded as JSON literals: safe Python representation, decoded at runtime
    import json
    assert json.dumps(hostile) in script
    assert "os.system('kira process" not in script
    # The literal value survives an eval cycle as the remote interpreter sees it
    assert eval(json.dumps(hostile)) == hostile


def test_remote_script_passes_resume_flag_only_when_enabled():
    script = _build_remote_script_code(
        input_path="Manga_Inputs", output_dir="Kindle_Outputs",
        model="RealESRGAN_x4plus_anime_6B", profile="K11", output_format="EPUB",
        tile=600, workers=2, resume=True,
    )
    assert "resume = True" in script
    assert "command.append('--resume')" in script


def test_remote_script_forwards_remote_drive_confirmation():
    script = _build_remote_script_code(
        input_path="Manga_Inputs", output_dir="Kindle_Outputs",
        model="RealESRGAN_x4plus_anime_6B", profile="K11", output_format="EPUB",
        tile=600, workers=2, confirm_drive=True,
        drive_credentials="/content/.secrets/kira-test-adc.json",
        drive_folder_id="drive-folder-123",
    )
    assert "confirm_drive = True" in script
    assert "command.append('--confirm-drive')" in script
    assert "drive_credentials = '/content/.secrets/kira-test-adc.json'" in script
    assert "command.extend(['--drive-credentials', drive_credentials])" in script
    assert "drive_folder_id = 'drive-folder-123'" in script
    assert "command.extend(['--drive-folder-id', drive_folder_id])" in script


def test_remote_script_passes_zip_batch_flag_only_when_enabled():
    script = _build_remote_script_code(
        input_path="Manga_Inputs", output_dir="Kindle_Outputs",
        model="RealESRGAN_x4plus_anime_6B", profile="K11", output_format="EPUB",
        tile=600, workers=2, zip_batch=True,
    )
    assert "zip_batch = True" in script
    assert "command.append('--zip-batch')" in script


def test_remote_script_forwards_auto_merge_controls():
    script = _build_remote_script_code(
        input_path="MyDrive/Manga_Inputs",
        output_dir="MyDrive/Kindle_Outputs",
        model="RealESRGAN_x4plus_anime_6B",
        profile="K11",
        output_format="EPUB",
        tile=600,
        workers=2,
        auto_merge_mode="chunks",
        volume_mapping="MyDrive/mappings/custom.json",
        chapters_per_volume=10,
        allow_estimated_fallback=True,
    )
    with patch("os.path.exists", return_value=True), patch("os.path.ismount", return_value=True), patch("subprocess.run") as run:
        run.return_value.returncode = 0
        exec(script, {})
    process = run.call_args.args[0]
    assert process[process.index("--auto-merge-mode") + 1] == "chunks"
    assert process[process.index("--chapters-per-volume") + 1] == "10"
    assert process[process.index("--volume-mapping") + 1] == "/content/drive/MyDrive/mappings/custom.json"
    assert "--allow-estimated-fallback" in process


def test_remote_script_forwards_parallel_and_vram_controls():
    script = _build_remote_script_code(
        input_path="MyDrive/Manga_Inputs",
        output_dir="MyDrive/Kindle_Outputs",
        model="RealESRGAN_x4plus_anime_6B",
        profile="K11",
        output_format="EPUB",
        tile=600,
        workers=2,
        parallel_volumes=3,
        gpu_concurrency=2,
        adaptive_vram=False,
        vram_high_watermark=85.0,
        vram_low_watermark=55.0,
    )
    with patch("os.path.exists", return_value=True), patch("os.path.ismount", return_value=True), patch("subprocess.run") as run:
        run.return_value.returncode = 0
        exec(script, {})
    process = run.call_args.args[0]
    assert process[process.index("--parallel-volumes") + 1] == "3"
    assert process[process.index("--gpu-concurrency") + 1] == "2"
    assert "--no-adaptive-vram" in process
    assert process[process.index("--vram-high-watermark") + 1] == "85.0"
    assert process[process.index("--vram-low-watermark") + 1] == "55.0"

    with pytest.raises(ValueError, match="parallel_volumes"):
        _build_remote_script_code(
            "Manga", "Out", "RealESRGAN_x4plus_anime_6B", "K11", "EPUB", 600, 2,
            parallel_volumes=0,
        )
    with pytest.raises(ValueError, match="VRAM watermarks"):
        run_pipeline_on_colab(
            "Manga", "Out", vram_low_watermark=85.0, vram_high_watermark=80.0,
        )


def test_remote_script_resolves_mydrive_variants():
    script = _build_remote_script_code(
        input_path="MyDrive/Manga",
        output_dir="Kindle_Out",
        model="RealESRGAN_x4plus_anime_6B",
        profile="K11",
        output_format="EPUB",
        tile=600,
        workers=2,
    )
    assert "colab_drive_root = Path('/content/drive/MyDrive')" in script
    assert "startswith('MyDrive/')" in script
    assert "startswith('drive/MyDrive/')" in script
    assert "s.startswith(drive_prefix)" in script


def test_run_pipeline_on_colab_uses_home_bin_fallback():
    import subprocess as sp

    mock_subprocess_run = MagicMock()
    mock_subprocess_run.returncode = 0
    mock_subprocess_run.stdout = "OK"

    mock_popen = MagicMock()
    mock_popen.stdout.readline.side_effect = ["Starting processing...\n", "Completed!\n", ""]
    mock_popen.returncode = 0

    captured_cmds = []
    fake_run = MagicMock(return_value=mock_subprocess_run)

    def record_run(cmd, **kwargs):
        captured_cmds.append(cmd)
        return fake_run(cmd, **kwargs)

    with patch("shutil.which", return_value=None), \
         patch("os.path.exists", return_value=True), patch("os.path.ismount", return_value=True), \
         patch.object(sp, "run", side_effect=record_run), \
         patch("pathlib.Path.home", return_value=Path("/usr/otheruser")), \
         patch("subprocess.Popen", return_value=mock_popen):

        res = run_pipeline_on_colab(
            input_path="Manga_Inputs",
            output_dir="Kindle_Outputs",
            gpu="T4",
            session_name="test-kira-gpu",
            auto_stop=True
        )
        assert res is True
        new_cmds = [c for c in captured_cmds if "new" in c]
        assert new_cmds[0][0] == str(Path("/usr/otheruser/.local/bin/colab"))
        assert "/home/henrique" not in str(new_cmds[0][0])

def test_run_pipeline_on_colab_defaults_to_l4_gpu():
    assert signature(run_pipeline_on_colab).parameters["gpu"].default == "L4"

    mock_subprocess_run = MagicMock()
    mock_subprocess_run.returncode = 0
    mock_subprocess_run.stdout = "OK"

    mock_popen = MagicMock()
    mock_popen.stdout.readline.side_effect = ["Completed!\n", ""]
    mock_popen.returncode = 0

    captured_cmds = []

    def record_run(cmd, **kwargs):
        captured_cmds.append(cmd)
        return mock_subprocess_run

    with patch("shutil.which", return_value="/usr/bin/colab"), \
         patch("os.path.exists", return_value=True), patch("os.path.ismount", return_value=True), \
         patch("subprocess.run", side_effect=record_run), \
         patch("subprocess.Popen", return_value=mock_popen):
        res = run_pipeline_on_colab(
            input_path="Manga_Inputs",
            output_dir="Kindle_Outputs",
        )

    assert res is True
    new_cmds = [c for c in captured_cmds if "new" in c]
    assert new_cmds and new_cmds[0][new_cmds[0].index("--gpu") + 1] == "L4"


def test_run_pipeline_on_colab_success():
    mock_subprocess_run = MagicMock()
    mock_subprocess_run.returncode = 0
    mock_subprocess_run.stdout = "OK"

    mock_popen = MagicMock()
    mock_popen.stdout.readline.side_effect = ["Starting processing...\n", "Completed!\n", ""]
    mock_popen.returncode = 0

    with patch("shutil.which", return_value="/usr/bin/colab"), \
         patch("os.path.exists", return_value=True), patch("os.path.ismount", return_value=True), \
         patch("subprocess.run", return_value=mock_subprocess_run), \
         patch("subprocess.Popen", return_value=mock_popen):

        res = run_pipeline_on_colab(
            input_path="Manga_Inputs",
            output_dir="Kindle_Outputs",
            gpu="T4",
            session_name="test-kira-gpu",
            auto_stop=True
        )
        assert res is True


@pytest.mark.parametrize("failure_index", [0, 1, 2])
def test_remote_script_aborts_on_bootstrap_failure(monkeypatch, failure_index):
    script = _build_remote_script_code("manga", "output", "model", "K11", "EPUB", 600, 2)
    assert "os.system(" not in script
    calls = []

    def fail_step(cmd, **kwargs):
        calls.append(cmd)
        assert kwargs == {"check": True}
        if len(calls) == failure_index + 1:
            raise subprocess.CalledProcessError(5, cmd)
        return subprocess.CompletedProcess(cmd, 0)

    with patch("os.path.exists", return_value=True), patch("os.path.ismount", return_value=True):
        monkeypatch.setattr(subprocess, "run", fail_step)
        with pytest.raises(subprocess.CalledProcessError, match="exit status 5"):
            exec(script, {})
    assert len(calls) == failure_index + 1


def test_remote_script_forwards_smart_upscale_threshold():
    script = _build_remote_script_code(
        "Manga", "Out", "RealESRGAN_x4plus_anime_6B", "K11", "EPUB", 600, 2,
        smart_upscale_min_dim=0,
    )
    with patch("os.path.exists", return_value=True), patch("os.path.ismount", return_value=True), patch("subprocess.run") as run:
        run.return_value.returncode = 0
        exec(script, {})
    command = run.call_args.args[0]
    assert command[command.index("--smart-upscale-min-dim") + 1] == "0"
    with pytest.raises(ValueError, match="smart_upscale_min_dim"):
        run_pipeline_on_colab("Manga", "Out", smart_upscale_min_dim=-1)


@pytest.mark.parametrize("enabled", [False, True])
def test_remote_script_passes_auto_levels(enabled):
    script = _build_remote_script_code(
        "Manga", "Out", "RealESRGAN_x4plus_anime_6B", "K11", "EPUB", 600, 2,
        auto_levels=enabled,
    )
    with patch("os.path.exists", return_value=True), patch("os.path.ismount", return_value=True), patch("subprocess.run") as run:
        run.return_value.returncode = 0
        exec(script, {})
    assert ("--auto-levels" in run.call_args.args[0]) is enabled


def test_colab_script_passes_dry_run_and_strict_chapters():
    script = _build_remote_script_code(
        "Manga", "Out", "RealESRGAN_x4plus_anime_6B", "K11", "EPUB", 600, 2,
        dry_run=True, strict_chapters=True,
    )
    with patch("os.path.exists", return_value=True), patch("os.path.ismount", return_value=True), patch("subprocess.run") as run:
        run.return_value.returncode = 0
        exec(script, {})
    command = run.call_args.args[0]
    assert "--dry-run" in command and "--strict-chapters" in command


def test_colab_script_passes_epub_size_limit_and_mode():
    script = _build_remote_script_code(
        "Manga", "Out", "RealESRGAN_x4plus_anime_6B", "K11", "EPUB", 600, 2,
        size_guard_mode="warn", max_epub_mb=196.5,
    )
    with patch("os.path.exists", return_value=True), patch("os.path.ismount", return_value=True), patch("subprocess.run") as run:
        run.return_value.returncode = 0
        exec(script, {})
    command = run.call_args.args[0]
    assert command[command.index("--size-guard-mode") + 1] == "warn"
    assert command[command.index("--max-epub-mb") + 1] == "196.5"
    with pytest.raises(ValueError, match="size_guard_mode"):
        run_pipeline_on_colab("Manga", "Out", size_guard_mode="invalid")


@pytest.mark.parametrize("enabled,flag", [(False, "--no-report"), (True, "--report")])
def test_colab_script_forwards_write_report(enabled, flag):
    script = _build_remote_script_code(
        "Manga", "Out", "RealESRGAN_x4plus_anime_6B", "K11", "EPUB", 600, 2,
        write_report=enabled,
    )
    with patch("os.path.exists", return_value=True), patch("os.path.ismount", return_value=True), patch("subprocess.run") as run:
        run.return_value.returncode = 0
        exec(script, {})
    assert flag in run.call_args.args[0]


@pytest.mark.parametrize("processing_status", [0, 2])
def test_remote_stop_failure_is_reported_even_when_processing_succeeded(processing_status, capsys):
    import subprocess

    with patch("shutil.which", return_value="/local/colab"), patch("os.path.exists", return_value=True), patch("os.path.ismount", return_value=True), \
         patch("subprocess.run") as run, patch("subprocess.Popen") as popen:
        run.side_effect = [
            subprocess.CompletedProcess([], 0, "", ""),
            subprocess.CompletedProcess([], 1, "", "shutdown refused"),
        ]
        popen.return_value.stdout.readline.return_value = ""
        popen.return_value.returncode = processing_status
        result = run_pipeline_on_colab("Manga", "Out")

    assert result is False
    output = capsys.readouterr().out
    assert "shutdown refused" in output
    assert ("Remote processing exited with code 2" in output) is (processing_status != 0)
    assert "Remote processing complete" not in output


def test_remote_without_auto_stop_uses_processing_result():
    import subprocess

    with patch("shutil.which", return_value="/local/colab"), patch("os.path.exists", return_value=True), patch("os.path.ismount", return_value=True), \
         patch("subprocess.run", return_value=subprocess.CompletedProcess([], 0, "", "")) as run, \
         patch("subprocess.Popen") as popen:
        popen.return_value.stdout.readline.return_value = ""
        popen.return_value.returncode = 0
        assert run_pipeline_on_colab("Manga", "Out", auto_stop=False) is True

    assert [call.args[0][1] for call in run.call_args_list] == ["new"]


def test_remote_script_fails_closed_when_drive_mount_fails():
    script = _build_remote_script_code("input.cbz", "MyDrive/output", "model", "K11", "CBZ", 400, 1)
    with patch("os.path.exists", return_value=False), patch("os.path.ismount", return_value=False), patch("subprocess.run") as run:
        with pytest.raises(RuntimeError, match="mount failed"):
            exec(script, {})
    assert run.call_args_list == []


def test_remote_script_stops_when_drive_mount_raises():
    script = _build_remote_script_code("input.cbz", "output", "model", "K11", "CBZ", 400, 1)
    drive = type("Drive", (), {"mount": staticmethod(MagicMock(side_effect=RuntimeError("mount failed")))})
    with patch("os.path.exists", return_value=False), patch.dict("sys.modules", {"google": type("Google", (), {})(), "google.colab": type("Colab", (), {"drive": drive})()}), patch("subprocess.run") as run:
        with pytest.raises(RuntimeError, match="mount failed"):
            exec(script, {})
    assert run.call_args_list == []
