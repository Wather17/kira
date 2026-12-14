import os
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Optional, Union

from rich.console import Console

from kira.canvas import DEFAULT_CANVAS
from kira.pipeline import parse_concurrency_option
from kira.resources import GovernorConfig
from kira.size_guard import DEFAULT_MAX_EPUB_MB, SizeGuardConfig
from kira.upscaler import DEFAULT_SMART_UPSCALE_MIN_DIM, normalize_smart_upscale_min_dim

console = Console()

COLAB_SYSTEM_COMMANDS = (
    ("apt-get", "update", "-qq"),
    ("apt-get", "install", "-y", "-qq", "p7zip-full", "unrar"),
)


def is_colab_cli_available() -> bool:
    """Check if the google-colab-cli (`colab`) executable is available in PATH."""
    return shutil.which("colab") is not None


def _build_remote_script_code(
    input_path: str,
    output_dir: str,
    model: str,
    profile: str,
    output_format: str,
    tile: int,
    workers: int,
    cropping: int = 0,
    preserve_margin: int = 0,
    canvas_enabled: Optional[bool] = None,
    canvas_top: float = DEFAULT_CANVAS.top_margin_pct,
    canvas_bottom: float = DEFAULT_CANVAS.bottom_margin_pct,
    canvas_left: float = DEFAULT_CANVAS.left_margin_pct,
    canvas_right: float = DEFAULT_CANVAS.right_margin_pct,
    auto_merge_mode: str = "official",
    volume_mapping: Optional[str] = None,
    chapters_per_volume: int = 0,
    allow_estimated_fallback: bool = False,
    resume: bool = False,
    confirm_drive: bool = False,
    drive_credentials: Optional[str] = None,
    drive_folder_id: Optional[str] = None,
    zip_batch: bool = False,
    parallel_volumes: Union[int, str] = "auto",
    gpu_concurrency: Union[int, str] = "auto",
    adaptive_vram: bool = True,
    vram_high_watermark: float = 80.0,
    vram_low_watermark: float = 60.0,
    smart_upscale_min_dim: Optional[int] = DEFAULT_SMART_UPSCALE_MIN_DIM,
    auto_levels: bool = False,
    dry_run: bool = False,
    strict_chapters: bool = False,
    size_guard_mode: str = "auto",
    max_epub_mb: float = DEFAULT_MAX_EPUB_MB,
    write_report: bool = True,
) -> str:
    """Build the remote Python script that runs the Kira pipeline via argv (no shell)."""
    SizeGuardConfig(mode=size_guard_mode, max_epub_mb=max_epub_mb)
    smart_upscale_min_dim = normalize_smart_upscale_min_dim(smart_upscale_min_dim)
    parsed_parallel = parse_concurrency_option(parallel_volumes, "parallel_volumes")
    parsed_gpu_concurrency = parse_concurrency_option(gpu_concurrency, "gpu_concurrency")
    GovernorConfig(
        enabled=bool(adaptive_vram),
        max_concurrency=1,
        high_vram_pct=float(vram_high_watermark),
        low_vram_pct=float(vram_low_watermark),
    )
    package_extras = "kcc,drive" if confirm_drive else "kcc"
    return f"""
import os, sys, subprocess
from pathlib import Path

def resolve_remote_path(path_str):
    p = Path(path_str).expanduser()
    colab_drive_root = Path('/content/drive/MyDrive')
    s = str(p)
    drive_prefix = str(colab_drive_root) + os.sep
    if s == str(colab_drive_root) or s.startswith(drive_prefix):
        return p
    elif s.startswith('MyDrive/'):
        return colab_drive_root / s[len('MyDrive/'):]
    elif s in ('MyDrive', 'drive/MyDrive'):
        return colab_drive_root
    elif s.startswith('drive/MyDrive/'):
        return colab_drive_root / s[len('drive/MyDrive/'):]
    elif not p.is_absolute():
        return colab_drive_root / p
    return p.resolve()

# Mount Google Drive if not already mounted
if not os.path.exists('/content/drive/MyDrive'):
    print('[Remote Colab Worker] Mounting Google Drive...')
    try:
        from google.colab import drive
        drive.mount('/content/drive')
    except Exception as e:
        raise RuntimeError(f'Google Drive mount failed; refusing to write to a local fallback: {{e}}') from e

if not os.path.ismount('/content/drive'):
    raise RuntimeError('Google Drive is not mounted at /content/drive; refusing to process into a local fallback.')

print('[Remote Colab Worker] Installing system packages & latest Kira...')
for system_command in {COLAB_SYSTEM_COMMANDS!r}:
    subprocess.run(list(system_command), check=True)
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q',
                'kira-manga[{package_extras}] @ git+https://github.com/Wather17/kira.git'], check=True)

input_path = {json.dumps(input_path)}
output_dir = {json.dumps(output_dir)}
model = {json.dumps(model)}
profile = {json.dumps(profile)}
output_format = {json.dumps(output_format)}
tile = {json.dumps(tile)}
workers = {json.dumps(workers)}
smart_upscale_min_dim = {smart_upscale_min_dim}
auto_levels = {bool(auto_levels)!r}
dry_run = {bool(dry_run)!r}
strict_chapters = {bool(strict_chapters)!r}
size_guard_mode = {size_guard_mode!r}
max_epub_mb = {float(max_epub_mb)!r}
write_report = {bool(write_report)!r}
cropping = {json.dumps(cropping)}
preserve_margin = {json.dumps(preserve_margin)}
canvas_enabled = {canvas_enabled!r}
canvas_top = {json.dumps(canvas_top)}
canvas_bottom = {json.dumps(canvas_bottom)}
canvas_left = {json.dumps(canvas_left)}
canvas_right = {json.dumps(canvas_right)}
auto_merge_mode = {auto_merge_mode!r}
volume_mapping = {volume_mapping!r}
chapters_per_volume = {chapters_per_volume!r}
allow_estimated_fallback = {allow_estimated_fallback!r}
resume = {resume!r}
confirm_drive = {confirm_drive!r}
drive_credentials = {drive_credentials!r}
drive_folder_id = {drive_folder_id!r}
zip_batch = {zip_batch!r}
parallel_volumes = {json.dumps(str(parsed_parallel))}
gpu_concurrency = {json.dumps(str(parsed_gpu_concurrency))}
adaptive_vram = {bool(adaptive_vram)!r}
vram_high_watermark = {json.dumps(float(vram_high_watermark))}
vram_low_watermark = {json.dumps(float(vram_low_watermark))}

input_resolved = resolve_remote_path(input_path)
output_resolved = resolve_remote_path(output_dir)

print('[Remote Colab Worker] Running Kira Manga Pipeline (High-Performance GPU mode)...')
print(f"[Remote Colab Worker] Input: {{input_resolved}} -> Output: {{output_resolved}}")
try:
    command = [
        'kira', 'process',
        '-i', str(input_resolved),
        '-o', str(output_resolved),
        '-m', model,
        '-p', profile,
        '-f', output_format,
        '--tile', str(tile),
        '--workers', str(workers),
        '--smart-upscale-min-dim', str(smart_upscale_min_dim),
        '--size-guard-mode', size_guard_mode,
        '--max-epub-mb', str(max_epub_mb),
        '--report' if write_report else '--no-report',
        '--cropping', str(cropping),
        '--preserve-margin', str(preserve_margin),
        '--auto-merge-mode', str(auto_merge_mode),
        '--chapters-per-volume', str(chapters_per_volume),
        '--parallel-volumes', str(parallel_volumes),
        '--gpu-concurrency', str(gpu_concurrency),
        '--adaptive-vram' if adaptive_vram else '--no-adaptive-vram',
        '--vram-high-watermark', str(vram_high_watermark),
        '--vram-low-watermark', str(vram_low_watermark),
    ]
    if volume_mapping:
        command.extend(['--volume-mapping', str(resolve_remote_path(volume_mapping))])
    if allow_estimated_fallback:
        command.append('--allow-estimated-fallback')
    if canvas_enabled is not None:
        command.append('--canvas' if canvas_enabled else '--no-canvas')
    if canvas_enabled is not False:
        command.extend([
            '--canvas-top', str(canvas_top),
            '--canvas-bottom', str(canvas_bottom),
            '--canvas-left', str(canvas_left),
            '--canvas-right', str(canvas_right),
        ])
    if auto_levels:
        command.append('--auto-levels')
    if strict_chapters:
        command.append('--strict-chapters')
    if dry_run:
        command.append('--dry-run')
    if resume:
        command.append('--resume')
    if confirm_drive:
        command.append('--confirm-drive')
    if drive_credentials:
        command.extend(['--drive-credentials', drive_credentials])
    if drive_folder_id:
        command.extend(['--drive-folder-id', drive_folder_id])
    if zip_batch:
        command.append('--zip-batch')
    res = subprocess.run(
        command,
        text=True,
    )
except Exception as e:
    print(f'[Remote Colab Worker] Failed to execute Kira pipeline: {{e}}')
    sys.exit(1)
if res.returncode != 0:
    sys.exit(1)
"""


def run_pipeline_on_colab(
    input_path: str,
    output_dir: str,
    gpu: str = "L4",
    model: str = "RealESRGAN_x4plus_anime_6B",
    profile: str = "K11",
    output_format: str = "EPUB",
    session_name: str = "kira-remote",
    tile: int = 600,
    workers: int = 2,
    cropping: int = 0,
    preserve_margin: int = 0,
    canvas_enabled: Optional[bool] = None,
    canvas_top: float = DEFAULT_CANVAS.top_margin_pct,
    canvas_bottom: float = DEFAULT_CANVAS.bottom_margin_pct,
    canvas_left: float = DEFAULT_CANVAS.left_margin_pct,
    canvas_right: float = DEFAULT_CANVAS.right_margin_pct,
    auto_stop: bool = True,
    auto_merge_mode: str = "official",
    volume_mapping: Optional[str] = None,
    chapters_per_volume: int = 0,
    allow_estimated_fallback: bool = False,
    resume: bool = False,
    confirm_drive: bool = False,
    drive_credentials: Optional[str] = None,
    drive_folder_id: Optional[str] = None,
    zip_batch: bool = False,
    parallel_volumes: Union[int, str] = "auto",
    gpu_concurrency: Union[int, str] = "auto",
    adaptive_vram: bool = True,
    vram_high_watermark: float = 80.0,
    vram_low_watermark: float = 60.0,
    smart_upscale_min_dim: Optional[int] = DEFAULT_SMART_UPSCALE_MIN_DIM,
    auto_levels: bool = False,
    dry_run: bool = False,
    strict_chapters: bool = False,
    size_guard_mode: str = "auto",
    max_epub_mb: float = DEFAULT_MAX_EPUB_MB,
    write_report: bool = True,
) -> bool:
    """
    Provision a remote Google Colab GPU instance, execute the Kira pipeline,
    and release the GPU compute upon completion.
    """
    SizeGuardConfig(mode=size_guard_mode, max_epub_mb=max_epub_mb)
    smart_upscale_min_dim = normalize_smart_upscale_min_dim(smart_upscale_min_dim)
    parsed_parallel = parse_concurrency_option(parallel_volumes, "parallel_volumes")
    parsed_gpu_concurrency = parse_concurrency_option(gpu_concurrency, "gpu_concurrency")
    GovernorConfig(
        enabled=bool(adaptive_vram),
        max_concurrency=1,
        high_vram_pct=float(vram_high_watermark),
        low_vram_pct=float(vram_low_watermark),
    )
    # Path.home() fallback supports `pip install --user` layouts without `~/.local/bin` in PATH
    colab_bin = shutil.which("colab") or str(Path.home() / ".local/bin/colab")
    if not os.path.exists(colab_bin) and not is_colab_cli_available():
        console.print("[bold red]Error:[/bold red] Google Colab CLI (`colab`) is not installed.")
        console.print("Run `pip install google-colab-cli` or check PATH.")
        return False

    console.print(f"[bold cyan][Kira Remote][/bold cyan] Initializing Colab GPU Session: [yellow]{session_name}[/yellow] (GPU: [green]{gpu}[/green], Workers: [magenta]{workers}[/magenta], Tile: [cyan]{tile}[/cyan])...")

    # Step 1: Provision / Connect GPU session
    cmd_new = [colab_bin, "new", "-s", session_name, "--gpu", gpu]
    try:
        res_new = subprocess.run(cmd_new, capture_output=True, text=True)
        if res_new.returncode != 0:
            console.print(f"[bold yellow][Kira Remote Notice][/bold yellow] Session setup response: {res_new.stdout.strip() or res_new.stderr.strip()}")
    except Exception as e:
        console.print(f"[bold red]Failed to launch Colab session:[/bold red] {e}")
        return False

    stopped = True
    try:
        # Step 2: Run pipeline remotely on GPU VM
        console.print(f"[bold cyan][Kira Remote][/bold cyan] Executing Kira Pipeline for '{input_path}' -> '{output_dir}'...")

        import tempfile
        script_code = _build_remote_script_code(
            input_path=input_path,
            output_dir=output_dir,
            model=model,
            profile=profile,
            output_format=output_format,
            tile=tile,
            workers=workers,
            smart_upscale_min_dim=smart_upscale_min_dim,
            auto_levels=auto_levels,
            dry_run=dry_run,
            strict_chapters=strict_chapters,
            size_guard_mode=size_guard_mode,
            max_epub_mb=max_epub_mb,
            write_report=write_report,
            cropping=cropping,
            preserve_margin=preserve_margin,
            canvas_enabled=canvas_enabled,
            canvas_top=canvas_top,
            canvas_bottom=canvas_bottom,
            canvas_left=canvas_left,
            canvas_right=canvas_right,
            auto_merge_mode=auto_merge_mode,
            volume_mapping=volume_mapping,
            chapters_per_volume=chapters_per_volume,
            allow_estimated_fallback=allow_estimated_fallback,
            resume=resume or confirm_drive,
            confirm_drive=confirm_drive,
            drive_credentials=drive_credentials,
            drive_folder_id=drive_folder_id,
            zip_batch=zip_batch,
            parallel_volumes=parsed_parallel,
            gpu_concurrency=parsed_gpu_concurrency,
            adaptive_vram=adaptive_vram,
            vram_high_watermark=vram_high_watermark,
            vram_low_watermark=vram_low_watermark,
        )

        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
            f.write(script_code)
            temp_script_path = f.name

        try:
            cmd_exec = [colab_bin, "exec", "-s", session_name, "-f", temp_script_path, "--timeout", "86400"]
            proc = subprocess.Popen(cmd_exec, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)

            if proc.stdout:
                for line in iter(proc.stdout.readline, ""):
                    print(line, end="")
            proc.wait()

            processed = proc.returncode == 0
            if not processed:
                console.print(f"[bold red]✗ Remote processing exited with code {proc.returncode}[/bold red]")
        finally:
            if os.path.exists(temp_script_path):
                os.remove(temp_script_path)
    finally:
        if auto_stop:
            console.print(f"[bold cyan][Kira Remote][/bold cyan] Stopping GPU session '{session_name}' to release compute...")
            try:
                response = subprocess.run(
                    [colab_bin, "stop", "-s", session_name], capture_output=True, text=True,
                )
                stopped = response.returncode == 0
                if not stopped:
                    detail = response.stderr.strip() or response.stdout.strip() or f"exit code {response.returncode}"
            except OSError as exc:
                stopped = False
                detail = str(exc)
            if not stopped:
                console.print(f"Failed to stop GPU session '{session_name}': {detail}", style="bold red", markup=False)

    if processed and stopped:
        console.print(f"[bold green]✓ Kira Remote processing complete for '{session_name}'![/bold green]")
    return processed and stopped
