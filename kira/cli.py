import sys
from typing import Optional
from pathlib import Path

import click
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from kira.canvas import DEFAULT_CANVAS, CanvasConfig, CanvasError
from kira.pipeline import MangaPipeline, VALID_AUTO_MERGE_MODES, parse_concurrency_option
from kira.resources import GovernorConfig
from kira.converter import KINDLE_PROFILES, PROFILE_ALIASES, KindleConverter
from kira.size_guard import DEFAULT_MAX_EPUB_MB, SIZE_GUARD_MODES, SizeGuardConfig
from kira.upscaler import DEFAULT_SMART_UPSCALE_MIN_DIM, MODEL_URLS, MangaUpscaler
from kira.utils import is_colab, resolve_google_drive_path

PROFILE_CHOICES = list(KINDLE_PROFILES.keys()) + list(PROFILE_ALIASES.keys())

console = Console()


def _create_batch_zip(pipeline: MangaPipeline, output_dir: Path):
    try:
        expected_batch_id = getattr(pipeline, "_last_batch_id", None)
        if isinstance(expected_batch_id, str) and expected_batch_id:
            return pipeline.create_batch_zip(output_dir, expected_batch_id=expected_batch_id)
        return pipeline.create_batch_zip(output_dir)
    except (OSError, RuntimeError) as exc:
        raise click.ClickException(str(exc)) from exc


@click.group()
@click.version_option(version="0.1.0", prog_name="kira")
def cli():
    """Kira - Manga Upscaling & Kindle Adaptation Pipeline."""
    pass


@cli.command(name="process")
@click.option("-i", "--input", "input_path", required=True, type=str, help="Input CBZ/ZIP file or folder containing manga archives.")
@click.option("-o", "--output", "output_dir", required=True, type=str, help="Output directory for processed Kindle files.")
@click.option("-m", "--model", default="RealESRGAN_x4plus_anime_6B", type=click.Choice(list(MODEL_URLS.keys())), help="Real-ESRGAN model to use.")
@click.option("-p", "--profile", default="K11", type=click.Choice(PROFILE_CHOICES), help="Target Kindle model profile.")

@click.option("-f", "--format", "output_format", default="EPUB", type=click.Choice(["EPUB", "CBZ", "KFX", "AZW3", "MOBI"]), help="Output format (EPUB recommended for Send to Kindle).")

@click.option("--gamma", default=1.0, type=float, help="Gamma correction factor for e-ink contrast.")
@click.option("--grayscale/--color", default=False, help="Convert images to grayscale mode for e-ink.")
@click.option("--cropping", default=0, type=click.IntRange(0, 2), help="KCC cropping mode (0: disabled, 1: margins, 2: margins + page number).")
@click.option("--preserve-margin", default=0, type=click.IntRange(0, 99), help="KCC margin preservation percentage.")
@click.option("--canvas/--no-canvas", "canvas_enabled", default=None, help="Use the fixed canvas (automatic for K11 EPUB).")
@click.option("--canvas-top", default=DEFAULT_CANVAS.top_margin_pct, type=float, help="Canvas top safety margin percentage.", show_default=True)
@click.option("--canvas-bottom", default=DEFAULT_CANVAS.bottom_margin_pct, type=float, help="Canvas bottom safety margin percentage.", show_default=True)
@click.option("--canvas-left", default=DEFAULT_CANVAS.left_margin_pct, type=float, help="Canvas left safety margin percentage.", show_default=True)
@click.option("--canvas-right", default=DEFAULT_CANVAS.right_margin_pct, type=float, help="Canvas right safety margin percentage.", show_default=True)
@click.option("--tile", default=400, type=int, help="Tile size for Real-ESRGAN GPU upscaling (prevents OOM).")
@click.option("--device", default=None, type=str, help="Device to run upscaling on (cuda, cpu, mps).")
@click.option("--max-dim", default=2400, type=int, help="Maximum image dimension limit (pixels).")
@click.option("--keep-cbz/--no-cbz", default=True, help="Save upscaled CBZ archive alongside Kindle file.")
@click.option("--auto-merge-mode", default="official", show_default=True, type=click.Choice(list(VALID_AUTO_MERGE_MODES)), help="Chapter-to-volume grouping mode: official, chunks, off_chapters, or off_single.")
@click.option("--volume-mapping", default=None, type=str, help="Path to custom JSON/YAML chapter-to-volume mapping file.")
@click.option("--chapters-per-volume", default=0, show_default=True, type=int, help="Chapters per volume for chunks mode (or fallback in official mode).")
@click.option("--allow-estimated-fallback/--no-estimated-fallback", default=False, show_default=True, help="Allow metadata-based chapters-per-volume estimation when official division is unavailable.")
@click.option("--resume/--no-resume", default=False, show_default=True, help="Persist item/volume progress in OUTPUT/.kira and safely resume a batch.")
@click.option("--confirm-drive/--no-confirm-drive", default=False, show_default=True, help="Require independent Google Drive verification before accepting each completed volume (implies --resume).")
@click.option("--drive-credentials", type=click.Path(exists=True, dir_okay=False, readable=True, path_type=Path), default=None, help="Explicit Google ADC credentials file for --confirm-drive; not copied by colab-run.")
@click.option("--drive-folder-id", type=str, default=None, help="Drive folder ID corresponding to the first mounted MyDrive folder; required for service-account credentials with a folder shared to that account.")
@click.option("--zip-batch/--no-zip-batch", default=False, show_default=True, help="After every volume validates, package the independent books in one ZIP. Implies --resume.")
@click.option("--parallel-volumes", default="1", show_default=True, type=str, help="Number of volumes to process concurrently ('auto' detects GPU profile, or integer >= 1).")
@click.option("--gpu-concurrency", default="auto", show_default=True, type=str, help="Max volumes running GPU upscaling concurrently ('auto' uses GPU profile, or integer >= 1).")
@click.option("--adaptive-vram/--no-adaptive-vram", default=True, show_default=True, help="Enable adaptive VRAM/RAM/disk governor to throttle concurrency under pressure.")
@click.option("--vram-high-watermark", default=80.0, show_default=True, type=float, help="VRAM usage percentage threshold to throttle GPU concurrency.")
@click.option("--vram-low-watermark", default=60.0, show_default=True, type=float, help="VRAM usage percentage threshold to resume GPU concurrency after cooldown.")
@click.option("-w", "--workers", default=2, type=int, help="Number of concurrent worker threads for page upscaling (default: 2).")
@click.option("-v", "--verbose", is_flag=True, default=False, help="Show verbose output (including Real-ESRGAN tile logs).")
@click.option("--smart-upscale-min-dim", type=click.IntRange(min=0),
              default=DEFAULT_SMART_UPSCALE_MIN_DIM, show_default=True,
              help="Skip AI on high-resolution pages. 0 forces upscale on all pages.")
@click.option("--auto-levels/--no-auto-levels", default=False, show_default=True,
              help="Clean washed-out scans with automatic black and white levels.")
@click.option("--strict-chapters", is_flag=True, help="Abort on missing or orphan chapters.")
@click.option("--dry-run", is_flag=True, help="Show the processing plan without writing outputs.")
@click.option("--size-guard-mode", default="auto", type=click.Choice(SIZE_GUARD_MODES), show_default=True,
              help="Policy for EPUB files over the upload budget.")
@click.option("--max-epub-mb", default=DEFAULT_MAX_EPUB_MB, type=float, show_default=True,
              help="EPUB size budget in decimal MB. Use 0 or less to disable.")
@click.option("--report/--no-report", "write_report", default=True, show_default=True,
              help="Write batch_report.md after processing a batch directory.")
def process(
    input_path: str,
    output_dir: str,
    model: str,
    profile: str,
    output_format: str,
    gamma: float,
    grayscale: bool,
    cropping: int,
    preserve_margin: int,
    canvas_enabled: Optional[bool],
    canvas_top: float,
    canvas_bottom: float,
    canvas_left: float,
    canvas_right: float,
    tile: int,
    device: str,
    max_dim: int,
    keep_cbz: bool,
    auto_merge_mode: str,
    volume_mapping: Optional[str],
    chapters_per_volume: int,
    allow_estimated_fallback: bool,
    resume: bool,
    confirm_drive: bool,
    drive_credentials: Optional[Path],
    drive_folder_id: Optional[str],
    zip_batch: bool,
    parallel_volumes: str,
    gpu_concurrency: str,
    adaptive_vram: bool,
    vram_high_watermark: float,
    vram_low_watermark: float,
    workers: int,
    smart_upscale_min_dim: int,
    auto_levels: bool,
    strict_chapters: bool,
    dry_run: bool,
    size_guard_mode: str,
    max_epub_mb: float,
    write_report: bool,
    verbose: bool
):
    """Run full pipeline: extract -> Real-ESRGAN upscale -> Kindle adaptation (KCC)."""
    console.print(Panel.fit("[bold magenta]Kira Manga Processing Pipeline[/bold magenta]", border_style="cyan"))

    inp = resolve_google_drive_path(input_path)
    out = resolve_google_drive_path(output_dir)

    if chapters_per_volume < 0:
        raise click.ClickException("--chapters-per-volume must be >= 0.")
    if auto_merge_mode == "chunks" and chapters_per_volume <= 0:
        raise click.ClickException("--chapters-per-volume must be > 0 when --auto-merge-mode chunks is selected.")

    try:
        canvas = CanvasConfig(
            enabled=canvas_enabled,
            top_margin_pct=canvas_top,
            bottom_margin_pct=canvas_bottom,
            left_margin_pct=canvas_left,
            right_margin_pct=canvas_right,
        )
    except CanvasError as exc:
        raise click.ClickException(str(exc)) from exc
    if canvas_enabled and profile != "K11":
        raise click.ClickException("--canvas currently supports only the K11 profile")
    if canvas_enabled and output_format.upper() not in {"EPUB", "AZW3", "MOBI"}:
        raise click.ClickException("--canvas currently requires --format EPUB")

    try:
        SizeGuardConfig(mode=size_guard_mode, max_epub_mb=max_epub_mb)
        parsed_parallel_volumes = parse_concurrency_option(parallel_volumes, "--parallel-volumes")
        parsed_gpu_concurrency = parse_concurrency_option(gpu_concurrency, "--gpu-concurrency")
        GovernorConfig(
            enabled=adaptive_vram,
            max_concurrency=1,
            high_vram_pct=vram_high_watermark,
            low_vram_pct=vram_low_watermark,
        )
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc

    try:
        remote_verifier = None
        if confirm_drive:
            from kira.drive_confirmation import GoogleDriveVerifier
            remote_verifier = GoogleDriveVerifier(
                credentials_path=drive_credentials, drive_folder_id=drive_folder_id
            )
            if not dry_run:
                if drive_credentials is None:
                    console.print(
                        "[yellow]Drive API authorization is separate from drive.mount. "
                        "In Colab, review the Google consent prompt; the helper may request Drive access broader than read-only. "
                        "Cancel if that scope is not acceptable.[/yellow]"
                    )
                try:
                    remote_verifier.prepare()
                except Exception as exc:
                    raise click.ClickException(str(exc)) from exc
        pipeline = MangaPipeline(
            model_name=model,
            tile=tile,
            device=device,
            grayscale=grayscale,
            max_dimension=max_dim,
            kindle_profile=profile,
            output_format=output_format,
            gamma=gamma,
            cropping=cropping,
            preserve_margin=preserve_margin,
            canvas=canvas,
            auto_merge_mode=auto_merge_mode,
            strict_chapters=strict_chapters,
            size_guard_mode=size_guard_mode,
            max_epub_mb=max_epub_mb,
            write_report=write_report,
            volume_mapping=volume_mapping,
            chapters_per_volume=chapters_per_volume,
            allow_estimated_fallback=allow_estimated_fallback,
            keep_upscaled_cbz=keep_cbz,
            verbose=verbose,
            workers=workers,
            smart_upscale_min_dim=smart_upscale_min_dim,
            auto_levels=auto_levels,
            parallel_volumes=parsed_parallel_volumes,
            gpu_concurrency=parsed_gpu_concurrency,
            adaptive_vram=adaptive_vram,
            vram_high_watermark=vram_high_watermark,
            vram_low_watermark=vram_low_watermark,
            remote_verifier=remote_verifier,
        )
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc

    if dry_run:
        try:
            plan = pipeline.plan_batch(inp, out, resume=resume or zip_batch or confirm_drive)
        except (OSError, RuntimeError, ValueError) as exc:
            raise click.ClickException(str(exc)) from exc
        _print_batch_plan(plan)
        return

    if inp.is_file():
        try:
            stats = pipeline.process_item(inp, out, resume=resume or zip_batch or confirm_drive)
        except Exception as exc:
            from kira.resume import ResumeError
            if isinstance(exc, (ResumeError, RuntimeError, ValueError)):
                raise click.ClickException(str(exc)) from exc
            raise
        item_results = getattr(pipeline, "_last_item_results", None)
        summary = list(item_results) if isinstance(item_results, list) and item_results else [stats]
        if zip_batch:
            summary.append(_create_batch_zip(pipeline, out))
        _print_summary(summary)
    elif inp.is_dir():
        from kira.utils import get_image_files
        direct_images = get_image_files(inp, recursive=False)
        if direct_images:
            # Single manga folder containing images directly
            try:
                stats = pipeline.process_item(inp, out, resume=resume or zip_batch or confirm_drive)
            except Exception as exc:
                from kira.resume import ResumeError
                if isinstance(exc, (ResumeError, RuntimeError, ValueError)):
                    raise click.ClickException(str(exc)) from exc
                raise
            item_results = getattr(pipeline, "_last_item_results", None)
            summary = list(item_results) if isinstance(item_results, list) and item_results else [stats]
            if zip_batch:
                summary.append(_create_batch_zip(pipeline, out))
            _print_summary(summary)
        else:
            # Directory containing subdirectories or archives
            try:
                results = pipeline.process_directory(inp, out, resume=resume or confirm_drive, zip_batch=zip_batch)
            except (OSError, RuntimeError) as exc:
                raise click.ClickException(str(exc)) from exc
            _print_summary(results)
            report = getattr(pipeline, "last_report_path", None)
            if isinstance(report, Path):
                console.print(f"Batch report: {report}", markup=False)
            failures = getattr(pipeline, "last_failures", [])
            if failures:
                details = "; ".join(
                    f"{Path(failure['item']).name}: {failure['error']}"
                    for failure in failures
                )
                raise click.ClickException(
                    f"{len(failures)} item(s) failed during batch processing: {details}"
                )
    else:
        raise click.ClickException(f"Input path '{input_path}' not found.")



@cli.command(name="info")
def info():
    """Show system environment status, GPU details, and dependency status."""
    import shutil


    table = Table(title="Kira Environment Status", border_style="cyan")
    table.add_column("Component", style="bold yellow")
    table.add_column("Status / Details", style="green")


    # Colab check
    table.add_row("Environment", "Google Colab" if is_colab() else "Local System")

    # Python version
    table.add_row("Python Version", f"{sys.version.split()[0]}")

    # PyTorch & GPU
    try:
        import torch
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            gpu_info = f"CUDA Available: {gpu_name} ({vram_gb:.2f} GB VRAM)"
        else:
            gpu_info = "CPU Only (PyTorch installed, no CUDA GPU detected)"
    except ImportError:
        gpu_info = "Not installed (PyTorch is optional for CPU fallback)"

    table.add_row("PyTorch GPU", gpu_info)

    # Real-ESRGAN check
    try:
        import realesrgan
        table.add_row("Real-ESRGAN", "Installed (PyPI package)")
    except ImportError:
        table.add_row("Real-ESRGAN", "PyTorch Fallback mode (realesrgan package not installed)")

    # KCC Binary check
    kcc_converter = KindleConverter()
    if kcc_converter.kcc_bin:
        table.add_row("KCC Converter", f"Found ({kcc_converter.kcc_bin})")
    else:
        table.add_row("KCC Converter", "Not found (CBZ Fallback mode will be used)")

    # 7z check
    seven_z = shutil.which('7z') or shutil.which('unrar')
    table.add_row("RAR Extractor (7z/unrar)", f"Found ({seven_z})" if seven_z else "Not found")

    console.print(table)


@cli.command(name="merge-volumes")
@click.option("-i", "--input", "input_dir", required=True, type=str, help="Input directory containing chapter archives, PDFs or image folders.")
@click.option("-o", "--output", "output_dir", required=True, type=str, help="Output directory to save merged Volume CBZ files.")
@click.option("-t", "--title", default=None, type=str, help="Manga title (optional - auto-detected if not provided).")
@click.option("-m", "--mapping", default=None, type=str, help="Path to custom YAML/JSON chapter mapping file.")
@click.option("--mode", default="official", show_default=True, type=click.Choice(["official", "chunks"]), help="Volume grouping mode: official division or fixed chapter chunks.")
@click.option("--chapters-per-volume", default=0, show_default=True, type=int, help="Chapters per volume in chunks mode (or fallback when official division is unavailable).")
@click.option("--allow-estimated-fallback/--no-estimated-fallback", default=False, show_default=True, help="Allow metadata-based chapters-per-volume estimation when official division is unavailable.")
@click.option("--strict-chapters", is_flag=True, help="Abort on missing or orphan chapters.")
def merge_volumes(
    input_dir: str,
    output_dir: str,
    title: Optional[str],
    mapping: Optional[str],
    mode: str,
    chapters_per_volume: int,
    allow_estimated_fallback: bool,
    strict_chapters: bool,
):

    """Merge individual chapter CBZ files or folders into official Volume archives."""
    from kira.merger import VolumeMerger
    console.print(Panel.fit("[bold green]Kira Manga Volume Merger[/bold green]", border_style="green"))

    if chapters_per_volume < 0:
        raise click.ClickException("--chapters-per-volume must be >= 0.")
    if mode == "chunks" and chapters_per_volume <= 0:
        raise click.ClickException("--chapters-per-volume must be > 0 when --mode chunks is used.")
    if mode == "chunks" and mapping is not None:
        raise click.ClickException("--mapping cannot be combined with --mode chunks.")

    inp = resolve_google_drive_path(input_dir)
    out = resolve_google_drive_path(output_dir)

    merger = VolumeMerger(manga_title=title)
    try:
        merged_files = merger.merge_all_volumes(
            inp,
            out,
            mapping=mapping,
            mode=mode,
            chapters_per_volume=chapters_per_volume,
            allow_estimated_fallback=allow_estimated_fallback,
            strict_chapters=strict_chapters,
        )
    except (ValueError, FileNotFoundError) as exc:
        raise click.ClickException(str(exc)) from exc

    if not merged_files:
        raise click.ClickException(
            "No volumes were created. No reliable official mapping was found; "
            "pass --mapping, use --mode chunks --chapters-per-volume N, or --allow-estimated-fallback."
        )

    console.print(f"\n[bold green]Successfully created {len(merged_files)} Volume CBZ files in {out}[/bold green]")


@cli.command(name="audit")
@click.option("-i", "--input", "source_path", type=click.Path(exists=True, path_type=Path), help="Original CBZ/image folder or image file.")
@click.option("--upscaled", type=click.Path(exists=True, path_type=Path), help="Optional post-upscale CBZ/image folder.")
@click.option("--epub", required=True, type=click.Path(exists=True, dir_okay=False, path_type=Path), help="Final Kira EPUB to inspect.")
@click.option("-p", "--profile", default="K11", show_default=True, type=click.Choice(["K11"]), help="Kindle preview profile.")
@click.option("-o", "--report", "output_dir", required=True, type=click.Path(file_okay=False, path_type=Path), help="Directory for report and previews.")
@click.option("--preview/--no-preview", default=True, help="Render an approximate browser preview when a supported browser is installed.")
@click.option("--baseline", type=click.Path(exists=True, dir_okay=False, path_type=Path), help="Previous report.json used to identify regressions.")
def audit(source_path: Optional[Path], upscaled: Optional[Path], epub: Path, profile: str, output_dir: Path, preview: bool, baseline: Optional[Path]):
    """Audit an EPUB offline and write reproducible per-page evidence."""
    import zipfile
    from kira.visual_audit import AuditError, audit_epub
    try:
        report = audit_epub(epub, output_dir, source_path, upscaled, profile, preview, baseline)
    except (AuditError, OSError, zipfile.BadZipFile) as exc:
        raise click.ClickException(str(exc)) from exc
    counts = {state: sum(page["status"] == state for page in report["pages"]) for state in ("pass", "suspect", "not_compared", "fail")}
    console.print(f"Audit report: {output_dir / 'report.json'}")
    console.print(f"Pages: {report['page_count']} | pass: {counts['pass']} | suspect: {counts['suspect']} | not compared: {counts['not_compared']} | fail: {counts['fail']}")
    if report["preview"]["status"] == "inconclusive":
        console.print(f"Preview inconclusive: {report['preview']['reason']}")


@cli.command(name="colab-run")
@click.option("-i", "--input", "input_path", required=True, type=str, help="Input folder/file in Google Drive (e.g. Manga_Inputs).")
@click.option("-o", "--output", "output_dir", required=True, type=str, help="Output folder in Google Drive (e.g. Kindle_Outputs).")
@click.option("--gpu", default="L4", show_default=True, type=click.Choice(["T4", "L4", "A100"]), help="Google Colab GPU accelerator type (L4 default; pass --gpu T4 for free tier).")
@click.option("-m", "--model", default="RealESRGAN_x4plus_anime_6B", type=click.Choice(list(MODEL_URLS.keys())), help="Real-ESRGAN model to use.")
@click.option("-p", "--profile", default="K11", type=click.Choice(PROFILE_CHOICES), help="Target Kindle profile.")

@click.option("-f", "--format", "output_format", default="EPUB", type=click.Choice(["EPUB", "CBZ", "KFX", "AZW3", "MOBI"]), help="Output format.")
@click.option("--cropping", default=0, type=click.IntRange(0, 2), help="KCC cropping mode.")
@click.option("--preserve-margin", default=0, type=click.IntRange(0, 99), help="KCC margin preservation percentage.")
@click.option("--canvas/--no-canvas", "canvas_enabled", default=None, help="Use the fixed canvas (automatic for K11 EPUB).")
@click.option("--canvas-top", default=DEFAULT_CANVAS.top_margin_pct, type=float, help="Canvas top safety margin percentage.", show_default=True)
@click.option("--canvas-bottom", default=DEFAULT_CANVAS.bottom_margin_pct, type=float, help="Canvas bottom safety margin percentage.", show_default=True)
@click.option("--canvas-left", default=DEFAULT_CANVAS.left_margin_pct, type=float, help="Canvas left safety margin percentage.", show_default=True)
@click.option("--canvas-right", default=DEFAULT_CANVAS.right_margin_pct, type=float, help="Canvas right safety margin percentage.", show_default=True)
@click.option("--tile", default=600, type=int, help="Tile size for GPU upscaling (default: 600 for Colab GPU).")
@click.option("-w", "--workers", default=2, type=int, help="Number of concurrent worker threads (default: 2 for Colab GPU).")
@click.option("--session-name", default="kira-remote", type=str, help="Colab session name.")
@click.option("--auto-stop/--no-stop", default=True, help="Automatically release GPU session after processing finishes.")
@click.option("--auto-merge-mode", default="official", show_default=True, type=click.Choice(list(VALID_AUTO_MERGE_MODES)), help="Chapter-to-volume grouping mode: official, chunks, off_chapters, or off_single.")
@click.option("--volume-mapping", default=None, type=str, help="Path in Google Drive/remote to custom JSON/YAML chapter-to-volume mapping file.")
@click.option("--chapters-per-volume", default=0, show_default=True, type=int, help="Chapters per volume for chunks mode (or fallback in official mode).")
@click.option("--allow-estimated-fallback/--no-estimated-fallback", default=False, show_default=True, help="Allow metadata-based chapters-per-volume estimation when official division is unavailable.")
@click.option("--resume/--no-resume", default=False, show_default=True, help="Persist item/volume progress in OUTPUT/.kira and safely resume a batch.")
@click.option("--confirm-drive/--no-confirm-drive", default=False, show_default=True, help="Require independent Drive verification for completed volumes.")
@click.option("--drive-credentials", type=str, default=None, help="Explicit ADC credentials file already present in the remote Colab runtime; the file is not transferred.")
@click.option("--drive-folder-id", type=str, default=None, help="ID of the folder shared with the remote service account and matching the first mounted MyDrive folder.")
@click.option("--zip-batch/--no-zip-batch", default=False, show_default=True, help="After every volume validates, package the independent books in one ZIP. Implies --resume.")
@click.option("--parallel-volumes", default="auto", show_default=True, type=str, help="Number of volumes to process concurrently on Colab ('auto' detects GPU profile, or integer >= 1).")
@click.option("--gpu-concurrency", default="auto", show_default=True, type=str, help="Max volumes running GPU upscaling concurrently ('auto' uses GPU profile, or integer >= 1).")
@click.option("--adaptive-vram/--no-adaptive-vram", default=True, show_default=True, help="Enable adaptive VRAM/RAM/disk governor on Colab.")
@click.option("--vram-high-watermark", default=80.0, show_default=True, type=float, help="VRAM usage percentage threshold to throttle GPU concurrency.")
@click.option("--vram-low-watermark", default=60.0, show_default=True, type=float, help="VRAM usage percentage threshold to resume GPU concurrency after cooldown.")
@click.option("--smart-upscale-min-dim", type=click.IntRange(min=0),
              default=DEFAULT_SMART_UPSCALE_MIN_DIM, show_default=True,
              help="Skip AI on high-resolution pages. 0 forces upscale on all pages.")
@click.option("--auto-levels/--no-auto-levels", default=False, show_default=True,
              help="Clean washed-out scans with automatic black and white levels.")
@click.option("--strict-chapters", is_flag=True, help="Abort on missing or orphan chapters.")
@click.option("--dry-run", is_flag=True, help="Show the processing plan without writing outputs.")
@click.option("--size-guard-mode", default="auto", type=click.Choice(SIZE_GUARD_MODES), show_default=True,
              help="Policy for EPUB files over the upload budget.")
@click.option("--max-epub-mb", default=DEFAULT_MAX_EPUB_MB, type=float, show_default=True,
              help="EPUB size budget in decimal MB. Use 0 or less to disable.")
@click.option("--report/--no-report", "write_report", default=True, show_default=True,
              help="Write batch_report.md after processing a batch directory.")
def colab_run(
    input_path: str,
    output_dir: str,
    gpu: str,
    model: str,
    profile: str,
    output_format: str,
    cropping: int,
    preserve_margin: int,
    canvas_enabled: Optional[bool],
    canvas_top: float,
    canvas_bottom: float,
    canvas_left: float,
    canvas_right: float,
    tile: int,
    workers: int,
    smart_upscale_min_dim: int,
    auto_levels: bool,
    strict_chapters: bool,
    dry_run: bool,
    size_guard_mode: str,
    max_epub_mb: float,
    write_report: bool,
    session_name: str,
    auto_stop: bool,
    auto_merge_mode: str,
    volume_mapping: Optional[str],
    chapters_per_volume: int,
    allow_estimated_fallback: bool,
    resume: bool,
    confirm_drive: bool,
    drive_credentials: Optional[str],
    drive_folder_id: Optional[str],
    zip_batch: bool,
    parallel_volumes: str,
    gpu_concurrency: str,
    adaptive_vram: bool,
    vram_high_watermark: float,
    vram_low_watermark: float,
):
    """Provision a remote Google Colab GPU instance and run the pipeline headlessly."""
    from kira.colab_runner import run_pipeline_on_colab
    if chapters_per_volume < 0:
        raise click.ClickException("--chapters-per-volume must be >= 0.")
    if auto_merge_mode == "chunks" and chapters_per_volume <= 0:
        raise click.ClickException("--chapters-per-volume must be > 0 when --auto-merge-mode chunks is selected.")
    try:
        SizeGuardConfig(mode=size_guard_mode, max_epub_mb=max_epub_mb)
        parsed_parallel_volumes = parse_concurrency_option(parallel_volumes, "--parallel-volumes")
        parsed_gpu_concurrency = parse_concurrency_option(gpu_concurrency, "--gpu-concurrency")
        GovernorConfig(
            enabled=adaptive_vram,
            max_concurrency=1,
            high_vram_pct=vram_high_watermark,
            low_vram_pct=vram_low_watermark,
        )
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc
    try:
        CanvasConfig(
            enabled=canvas_enabled,
            top_margin_pct=canvas_top,
            bottom_margin_pct=canvas_bottom,
            left_margin_pct=canvas_left,
            right_margin_pct=canvas_right,
        )
    except CanvasError as exc:
        raise click.ClickException(str(exc)) from exc
    if canvas_enabled and profile != "K11":
        raise click.ClickException("--canvas currently supports only the K11 profile")
    if canvas_enabled and output_format.upper() not in {"EPUB", "AZW3", "MOBI"}:
        raise click.ClickException("--canvas currently requires --format EPUB")
    success = run_pipeline_on_colab(
        input_path=input_path,
        output_dir=output_dir,
        gpu=gpu,
        model=model,
        profile=profile,
        output_format=output_format,
        tile=tile,
        workers=workers,
        smart_upscale_min_dim=smart_upscale_min_dim,
        auto_levels=auto_levels,
        cropping=cropping,
        preserve_margin=preserve_margin,
        canvas_enabled=canvas_enabled,
        canvas_top=canvas_top,
        canvas_bottom=canvas_bottom,
        canvas_left=canvas_left,
        canvas_right=canvas_right,
        session_name=session_name,
        auto_stop=auto_stop,
        auto_merge_mode=auto_merge_mode,
        strict_chapters=strict_chapters,
        dry_run=dry_run,
        size_guard_mode=size_guard_mode,
        max_epub_mb=max_epub_mb,
        write_report=write_report,
        volume_mapping=volume_mapping,
        chapters_per_volume=chapters_per_volume,
        allow_estimated_fallback=allow_estimated_fallback,
        resume=resume or confirm_drive,
        confirm_drive=confirm_drive,
        drive_credentials=drive_credentials,
        drive_folder_id=drive_folder_id,
        zip_batch=zip_batch,
        parallel_volumes=parsed_parallel_volumes,
        gpu_concurrency=parsed_gpu_concurrency,
        adaptive_vram=adaptive_vram,
        vram_high_watermark=vram_high_watermark,
        vram_low_watermark=vram_low_watermark,
    )
    if not success:
        sys.exit(1)


@cli.command(name="colab-setup")
def colab_setup():
    """Install required dependencies inside a Google Colab notebook environment."""
    import re
    import shutil
    import subprocess

    from kira.colab_runner import COLAB_SYSTEM_COMMANDS

    console.print("[bold cyan]Installing Kira dependencies for Google Colab...[/bold cyan]")

    kcc_source = "git+https://github.com/ciromattia/kcc.git"
    packages = [
        "torch>=2.0.0", "torchvision>=0.15.0",
        "basicsr @ git+https://github.com/Disty0/BasicSR.git@23c1fb6f5c559ef5ce7ad657f2fa56e41b121754",
        "realesrgan>=0.3.0", "natsort>=8.0.0", "tqdm>=4.64.0", "Pillow>=9.0.0",
        "opencv-python>=4.5.0", "rich>=12.0.0", "click>=8.0.0", "PyYAML>=6.0",
        "rarfile>=4.0", "pypdfium2>=4.0", "requests>=2.28.0", "jedi>=0.16", kcc_source,
    ]
    pip_cmd = [sys.executable, "-m", "pip", "install", "-q", *packages]

    for command in (pip_cmd, *COLAB_SYSTEM_COMMANDS):
        try:
            subprocess.run(list(command), check=True)
        except (OSError, subprocess.CalledProcessError) as exc:
            step = "pip install" if command is pip_cmd else f"apt-get {command[1]}"
            console.print(f"[bold red]Error:[/bold red] {step} failed: {exc}")
            raise SystemExit(1) from exc

    kcc_bin = shutil.which("kcc-c2e") or shutil.which("kcc")
    if not kcc_bin:
        console.print(f"[bold red]Error:[/bold red] KCC binary (kcc-c2e) not found after installation. Re-run `pip install {kcc_source}` and check PATH.")
        raise SystemExit(1)

    try:
        version_res = subprocess.run([kcc_bin, "--help"], capture_output=True, text=True, timeout=60, check=True)
    except (OSError, subprocess.SubprocessError) as exc:
        detail = getattr(exc, "stderr", None) or getattr(exc, "stdout", None) or str(exc)
        console.print(f"[bold red]Error:[/bold red] KCC help check failed: {detail}")
        raise SystemExit(1) from exc

    version_text = "\n".join((version_res.stdout, version_res.stderr)).strip()
    version_line = version_text.splitlines()[:1]
    console.print(f"[bold green]KCC detected: {version_line[0] if version_line else kcc_bin}[/bold green]")

    ver_match = re.search(r"\bv(\d+)(?:\.(\d+))?", version_text)
    if ver_match and int(ver_match.group(1)) < 10:
        console.print(f"[bold yellow]Warning:[/bold yellow] KCC major version {ver_match.group(1)} is below the supported threshold (>= 10). Reinstall with `pip install -U {kcc_source}`.")
        raise SystemExit(1)
    console.print("[bold green]Colab setup complete![/bold green]")


def _print_batch_plan(plan):
    table = Table(title="Kira Dry Run")
    table.add_column("Item / Volume")
    table.add_column("Mapping")
    table.add_column("Action")
    for item in plan["items"]:
        table.add_row(Text(item["title"]), item["mapping_source"], item["action"])
    console.print(table)
    for warning in plan["warnings"]:
        console.print(f"Warning: {warning}", markup=False)


def _print_summary(stats_list):
    if not stats_list:
        return
    table = Table(title="Kira Processing Summary", border_style="magenta")
    table.add_column("Title", style="bold white")
    table.add_column("Pages", style="cyan", justify="right")
    table.add_column("Time (s)", style="yellow", justify="right")
    table.add_column("Size (MB)", style="green", justify="right")
    table.add_column("Output File", style="dim")
    table.add_column("Status", style="magenta")

    for item in stats_list:
        status = item.get('status', 'ok')
        resume_state = item.get('resume_state')
        if status == 'fallback':
            status_label = "FALLBACK CBZ" + (" (SKIPPED)" if resume_state == "skipped" else "")
        else:
            status_label = {"skipped": "SKIPPED", "resumed": "RESUMED"}.get(resume_state, "OK")
        if item.get("size_warning"):
            status_label += " (SIZE WARNING)"
        for output in item.get("output_parts") or [item]:
            table.add_row(
                str(item['title']),
                str(output['pages']),
                f"{item['time_seconds']:.1f}",
                f"{output['size_mb']:.2f}",
                Path(str(output['output'])).name,
                status_label,
            )
    console.print("\n")
    console.print(table)


@cli.command(name="inspect-pages")
@click.option("-i", "--input", "input_path", required=True, type=click.Path(exists=True, path_type=Path), help="Input directory, CBZ/ZIP/CBR/RAR/PDF archive, or EPUB (read-only).")
@click.option("-o", "--output", "output_dir", required=True, type=click.Path(path_type=Path), help="Directory where report.json and review.html will be saved.")
@click.option("--min-repeats", default=2, show_default=True, type=click.IntRange(min=2), help="Minimum occurrences to report a repeated full/half-page cluster.")
@click.option("--min-footer-repeats", default=3, show_default=True, type=click.IntRange(min=2), help="Minimum occurrences to report a repeated bottom-20% footer cluster.")
@click.option("--hamming-threshold", default=6, show_default=True, type=click.IntRange(min=0), help="Maximum dHash Hamming distance for full/half-page clustering.")
def inspect_pages_cmd(
    input_path: Path,
    output_dir: Path,
    min_repeats: int,
    min_footer_repeats: int,
    hamming_threshold: int,
):
    """Inspect manga pages locally (CPU, read-only) for credits, QR codes, and blank pages."""
    from kira.page_inspector import inspect_pages, write_review_report

    try:
        report, thumbs = inspect_pages(
            input_path,
            min_repeats=min_repeats,
            min_footer_repeats=min_footer_repeats,
            hamming_threshold=hamming_threshold,
        )
        report_path, html_path = write_review_report(report, thumbs, output_dir)
    except (OSError, ValueError, RuntimeError) as exc:
        raise click.ClickException(str(exc)) from exc

    summary = report["summary"]
    table = Table(title="Kira Page Inspection Summary", border_style="cyan")
    table.add_column("Metric", style="bold white")
    table.add_column("Value", style="green", justify="right")
    table.add_row("Pages analyzed", str(report["page_count"]))
    table.add_row("Clusters found", str(summary["clusters"]))
    table.add_row("Suspect pages", str(summary["suspect_pages"]))
    table.add_row("Protected matches", str(summary["protected_matches"]))
    console.print(table)
    console.print(f"Report JSON: {report_path}", markup=False)
    console.print(f"Review HTML: {html_path}", markup=False)


@cli.command(name="apply-page-filter")
@click.option("-i", "--input", "input_path", required=True, type=click.Path(exists=True, path_type=Path), help="Original input directory, archive, or EPUB (never modified).")
@click.option("--report", "report_path", required=True, type=click.Path(exists=True, dir_okay=False, path_type=Path), help="Reviewed report.json produced by `kira inspect-pages`.")
@click.option("-o", "--output", "output_path", required=True, type=click.Path(path_type=Path), help="Output clean .cbz file path or destination directory (must differ from input).")
def apply_page_filter_cmd(input_path: Path, report_path: Path, output_path: Path):
    """Create a clean CBZ copy removing only pages marked approved_for_removal: true."""
    from kira.page_inspector import apply_page_filter

    try:
        summary = apply_page_filter(input_path, report_path, output_path)
    except (OSError, ValueError, RuntimeError) as exc:
        raise click.ClickException(str(exc)) from exc

    table = Table(title="Kira Page Filter Summary", border_style="green")
    table.add_column("Metric", style="bold white")
    table.add_column("Value", style="cyan", justify="right")
    table.add_row("Total pages", str(summary["total_pages"]))
    table.add_row("Kept pages", str(summary["kept_pages"]))
    table.add_row("Removed pages", str(summary["removed_pages"]))
    table.add_row("ComicInfo.xml preserved", "yes" if summary["preserved_comicinfo"] else "no")
    console.print(table)
    if summary["removed"]:
        console.print("Removed pages:")
        for item in summary["removed"]:
            console.print(f" - #{item['index']}: {item['name']}", markup=False)
    console.print(f"Clean CBZ: {summary['output']}", markup=False)


if __name__ == "__main__":
    cli()
