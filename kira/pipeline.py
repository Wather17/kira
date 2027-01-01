from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
import inspect
import os
import queue
import re
import shutil
import tempfile
import threading
import time
import hashlib
import importlib.metadata
import json
import zipfile
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple, Union


from kira.canvas import CanvasConfig
from kira.converter import KindleConverter
from kira.extractor import MangaExtractor
from kira.report import write_batch_report
from kira.resources import (
    AdaptiveResourceGovernor,
    GovernorConfig,
    GpuProfile,
    detect_gpu_profile,
)
from kira.size_guard import BYTES_PER_MB, DEFAULT_MAX_EPUB_MB, SizeGuardConfig, enforce_epub_size_limit
from kira.upscaler import DEFAULT_SMART_UPSCALE_MIN_DIM, MangaUpscaler
from kira.utils import (
    SUPPORTED_ARCHIVE_EXTS,
    get_image_files,
    get_safe_temp_dir,
    is_colab,
    natural_sort_filenames,
    resolve_google_drive_path,
)

VALID_AUTO_MERGE_MODES = ("official", "chunks", "off_chapters", "off_single")


def parse_concurrency_option(value: Union[int, str], option_name: str) -> Union[int, str]:
    """Validate and normalize a concurrency setting ('auto' or integer >= 1)."""
    if isinstance(value, bool):
        raise ValueError(f"{option_name} must be 'auto' or an integer >= 1, got {value!r}.")
    if isinstance(value, int):
        if value < 1:
            raise ValueError(f"{option_name} must be 'auto' or an integer >= 1, got {value!r}.")
        return value
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized == "auto":
            return "auto"
        try:
            parsed = int(normalized)
        except ValueError as exc:
            raise ValueError(
                f"{option_name} must be 'auto' or an integer >= 1, got {value!r}."
            ) from exc
        if parsed < 1:
            raise ValueError(f"{option_name} must be 'auto' or an integer >= 1, got {value!r}.")
        return parsed
    raise ValueError(f"{option_name} must be 'auto' or an integer >= 1, got {value!r}.")


class _UpscalerPool:
    """Thread-safe lazy pool of isolated MangaUpscaler instances for concurrent GPU slots."""

    def __init__(self, upscaler_getter: Callable[[], MangaUpscaler], max_size: int) -> None:
        self._upscaler_getter = upscaler_getter
        self._max_size = max(1, int(max_size))
        self._queue: "queue.Queue[MangaUpscaler]" = queue.Queue(maxsize=self._max_size)
        self._lock = threading.Lock()
        self._created = 0
        self._bound_base_id: Optional[int] = None

    def _reset_if_base_replaced(self, base: MangaUpscaler) -> None:
        base_id = id(base)
        if self._bound_base_id != base_id:
            while not self._queue.empty():
                try:
                    self._queue.get_nowait()
                except queue.Empty:
                    break
            self._created = 0
            self._bound_base_id = base_id

    @contextmanager
    def acquire(
        self, governor: Optional[AdaptiveResourceGovernor] = None
    ) -> Iterator[MangaUpscaler]:
        base = self._upscaler_getter()
        with self._lock:
            self._reset_if_base_replaced(base)

        instance: Optional[MangaUpscaler] = None
        try:
            instance = self._queue.get_nowait()
        except queue.Empty:
            with self._lock:
                self._reset_if_base_replaced(base)
                if self._created == 0:
                    self._created = 1
                    instance = base
                elif self._created < self._max_size:
                    created = base.create_isolated_upscaler(governor=governor)
                    # Preserve direct instance-level monkeypatches used by offline tests.
                    if (
                        "upscale_batch" in base.__dict__
                        and "upscale_batch" not in created.__dict__
                    ):
                        created.upscale_batch = base.__dict__["upscale_batch"]
                    self._created += 1
                    instance = created

        if instance is None:
            instance = self._queue.get()

        if governor is not None:
            instance.governor = governor
        try:
            yield instance
        finally:
            self._queue.put(instance)


class MangaPipeline:
    """End-to-end processing pipeline for upscaling manga with Real-ESRGAN and converting for Kindle e-readers."""

    def __init__(
        self,
        # Upscaler params
        model_name: str = 'RealESRGAN_x4plus_anime_6B',
        scale: Optional[int] = None,
        tile: int = 400,
        half: Optional[bool] = None,
        device: Optional[str] = None,
        grayscale: bool = False,
        max_dimension: Optional[int] = 2400,
        weights_path: Optional[Union[str, Path]] = None,
        # Kindle Converter params
        kindle_profile: str = 'K11',
        output_format: str = 'EPUB',
        manga_style: bool = True,

        gamma: float = 1.0,
        hq: bool = True,
        cropping: int = 0,
        preserve_margin: int = 0,
        canvas: Optional[CanvasConfig] = None,
        # Auto-merge options
        auto_merge_mode: str = "official",
        volume_mapping: Optional[Union[str, Path, Dict[int, List[int]]]] = None,
        chapters_per_volume: int = 0,
        allow_estimated_fallback: bool = False,
        # Pipeline options
        keep_extracted: bool = False,
        keep_upscaled_cbz: bool = True,
        verbose: bool = False,
        workers: int = 2,
        # Parallel volume execution & adaptive resource governor
        parallel_volumes: Union[int, str] = 1,
        gpu_concurrency: Union[int, str] = "auto",
        adaptive_vram: bool = True,
        vram_high_watermark: float = 80.0,
        vram_low_watermark: float = 60.0,
        smart_upscale_min_dim: Optional[int] = DEFAULT_SMART_UPSCALE_MIN_DIM,
        auto_levels: bool = False,
        strict_chapters: bool = False,
        size_guard_mode: str = "auto",
        max_epub_mb: float = DEFAULT_MAX_EPUB_MB,
        write_report: bool = True,
        remote_verifier: Optional[Any] = None,
    ):
        if auto_merge_mode not in VALID_AUTO_MERGE_MODES:
            raise ValueError(
                f"Invalid auto_merge_mode {auto_merge_mode!r}. Expected one of {VALID_AUTO_MERGE_MODES}."
            )
        if isinstance(chapters_per_volume, bool) or not isinstance(chapters_per_volume, int) or chapters_per_volume < 0:
            raise ValueError(f"chapters_per_volume must be a non-negative integer, got {chapters_per_volume!r}.")
        if auto_merge_mode == "chunks" and chapters_per_volume <= 0:
            raise ValueError("chapters_per_volume must be > 0 when auto_merge_mode='chunks'.")
        if isinstance(tile, bool) or not isinstance(tile, int) or tile < 0:
            raise ValueError(f"tile must be a non-negative integer, got {tile!r}.")

        normalized_parallel = parse_concurrency_option(parallel_volumes, "parallel_volumes")
        normalized_gpu_concurrency = parse_concurrency_option(gpu_concurrency, "gpu_concurrency")

        self.gpu_profile: GpuProfile = detect_gpu_profile()
        resolved_parallel = (
            max(1, self.gpu_profile.recommended_parallel_volumes)
            if normalized_parallel == "auto"
            else int(normalized_parallel)
        )
        resolved_gpu_slots = (
            max(1, min(resolved_parallel, self.gpu_profile.recommended_gpu_slots))
            if normalized_gpu_concurrency == "auto"
            else max(1, min(resolved_parallel, int(normalized_gpu_concurrency)))
        )
        resolved_tile = self.gpu_profile.recommended_tile if tile == 0 else tile

        self.parallel_volumes = normalized_parallel
        self.gpu_concurrency = normalized_gpu_concurrency
        self.effective_parallel_volumes = resolved_parallel
        self.effective_gpu_concurrency = resolved_gpu_slots
        self.adaptive_vram = bool(adaptive_vram)
        self.vram_high_watermark = float(vram_high_watermark)
        self.vram_low_watermark = float(vram_low_watermark)

        self.governor_config = GovernorConfig(
            enabled=self.adaptive_vram,
            max_concurrency=self.effective_gpu_concurrency,
            high_vram_pct=self.vram_high_watermark,
            low_vram_pct=self.vram_low_watermark,
        )
        self.resource_governor = AdaptiveResourceGovernor(config=self.governor_config)

        self.upscaler = MangaUpscaler(
            model_name=model_name,
            scale=scale,
            tile=resolved_tile,
            half=half,
            device=device,
            grayscale=grayscale,
            auto_levels=auto_levels,
            max_dimension=max_dimension,
            weights_path=weights_path,
            verbose=verbose,
            workers=workers,
            governor=self.resource_governor,
            smart_upscale_min_dim=smart_upscale_min_dim,
        )
        self._upscaler_pool = _UpscalerPool(
            upscaler_getter=lambda: self.upscaler,
            max_size=self.effective_gpu_concurrency,
        )

        self.converter = KindleConverter(
            profile=kindle_profile,
            output_format=output_format,
            manga_style=manga_style,
            gamma=gamma,
            hq=hq,
            cropping=cropping,
            preserve_margin=preserve_margin,
            canvas=canvas if canvas is not None else CanvasConfig(enabled=None),
        )

        self.auto_merge_mode = auto_merge_mode
        self.strict_chapters = strict_chapters
        self.write_report = write_report
        self.remote_verifier = remote_verifier
        self.last_report_path: Optional[Path] = None
        self.size_guard = SizeGuardConfig(mode=size_guard_mode, max_epub_mb=max_epub_mb)
        self.volume_mapping = volume_mapping
        self.chapters_per_volume = chapters_per_volume
        self.allow_estimated_fallback = bool(allow_estimated_fallback)
        self.keep_extracted = keep_extracted
        self.keep_upscaled_cbz = keep_upscaled_cbz
        self._state_lock = threading.Lock()
        self._thread_item_results = threading.local()
        self._parallel_context = threading.local()
        self.last_failures: List[Dict[str, str]] = []
        self.last_merge_warnings: List[str] = []
        self._last_item_results: List[Dict[str, Union[str, Path, int, float]]] = []
        self._last_batch_id: Optional[str] = None
        # Tests may inject a deterministic interruption at a durable boundary.
        self._resume_interrupt_hook = None

    def _record_item_results(
        self, items: List[Dict[str, Union[str, Path, int, float]]]
    ) -> None:
        copied = list(items)
        self._thread_item_results.items = copied
        with self._state_lock:
            self._last_item_results = copied

    def _create_worker_converter(self) -> KindleConverter:
        """Create an isolated KindleConverter per worker so last_fallback never races."""
        base = self.converter
        worker = KindleConverter(
            profile=base.profile,
            output_format=base.output_format,
            manga_style=base.manga_style,
            gamma=base.gamma,
            hq=base.hq,
            stretch=base.stretch,
            upscale=base.upscale,
            webtoon=base.webtoon,
            color=base.color,
            cropping=base.cropping,
            preserve_margin=base.preserve_margin,
            canvas=base.canvas,
        )
        worker.kcc_bin = base.kcc_bin
        if "convert" in base.__dict__:
            worker.convert = base.__dict__["convert"]
        return worker

    def _can_parallelize(self, count: int) -> bool:
        return (
            self.effective_parallel_volumes > 1
            and count > 1
            and not getattr(self._parallel_context, "in_worker", False)
        )

    def _run_parallel_tasks(
        self,
        tasks: List[Callable[[], Any]],
        *,
        item_labels: List[str],
        record_failures: bool,
    ) -> List[Any]:
        """Run volume tasks sequentially or via ThreadPoolExecutor preserving original order."""
        if not tasks:
            return []

        if not self._can_parallelize(len(tasks)):
            results: List[Any] = []
            for idx, task in enumerate(tasks):
                try:
                    results.append(task())
                except Exception as exc:
                    if not record_failures:
                        raise
                    print(f"[Kira Pipeline Error] Failed to process '{Path(item_labels[idx]).name}': {exc}")
                    with self._state_lock:
                        self.last_failures.append({"item": item_labels[idx], "error": str(exc)})
            return results

        max_workers = min(self.effective_parallel_volumes, len(tasks))
        ordered_results: List[Any] = [None] * len(tasks)
        completed_mask: List[bool] = [False] * len(tasks)
        failures_by_idx: Dict[int, Dict[str, str]] = {}
        first_exception: Optional[Tuple[int, BaseException]] = None

        def _invoke(task_fn: Callable[[], Any]) -> Any:
            prev = getattr(self._parallel_context, "in_worker", False)
            self._parallel_context.in_worker = True
            try:
                return task_fn()
            finally:
                self._parallel_context.in_worker = prev

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {
                executor.submit(_invoke, task): idx
                for idx, task in enumerate(tasks)
            }
            for future in as_completed(futures):
                idx = futures[future]
                try:
                    ordered_results[idx] = future.result()
                    completed_mask[idx] = True
                except Exception as exc:
                    if record_failures:
                        print(f"[Kira Pipeline Error] Failed to process '{Path(item_labels[idx]).name}': {exc}")
                        failures_by_idx[idx] = {"item": item_labels[idx], "error": str(exc)}
                    elif first_exception is None or idx < first_exception[0]:
                        first_exception = (idx, exc)

        if failures_by_idx:
            with self._state_lock:
                for idx in sorted(failures_by_idx):
                    self.last_failures.append(failures_by_idx[idx])

        if first_exception is not None:
            raise first_exception[1]

        return [ordered_results[idx] for idx in range(len(tasks)) if completed_mask[idx]]

    def _process_single_volume(
        self,
        input_path: Path,
        out_dir: Path,
        extracted_path: Path,
        raw_images: List[Path],
        upscaled_dir: Path,
        start_time: float,
        *,
        use_pool: bool,
    ) -> Dict[str, Union[str, Path, int, float]]:
        """Execute Stage 2 (governed GPU upscale) and Stage 3 (CPU CBZ/KCC/Canvas) for one volume."""
        page_count = len(raw_images)
        print(f"[Kira Pipeline] Extracted {page_count} pages.")

        # 2. Upscale (releases GPU slot + isolated model immediately on exit for GPUxCPU overlap)
        if use_pool:
            governor = self.resource_governor
            with governor.slot():
                with self._upscaler_pool.acquire(governor=governor) as worker_upscaler:
                    worker_upscaler.upscale_batch(raw_images, upscaled_dir, label=input_path.stem)
                    skipped_ai_pages = worker_upscaler.last_batch_stats["smart_skipped_pages"]
        else:
            self.upscaler.upscale_batch(raw_images, upscaled_dir, label=input_path.stem)
            skipped_ai_pages = self.upscaler.last_batch_stats["smart_skipped_pages"]

        # 3. CPU/Disk stage: ComicInfo preservation, optional upscaled CBZ, KCC/Canvas conversion
        comic_info = extracted_path / "ComicInfo.xml"
        if not comic_info.is_file():
            comic_info = min(
                (path for path in extracted_path.iterdir()
                 if path.name.casefold() == "comicinfo.xml" and path.is_file()),
                default=None,
            )
        if comic_info is not None:
            shutil.copy2(comic_info, upscaled_dir / "ComicInfo.xml")

        if self.keep_upscaled_cbz and self.converter.output_format != 'CBZ':
            upscaled_cbz_dir = out_dir / "upscaled_cbz"
            upscaled_cbz_dir.mkdir(parents=True, exist_ok=True)
            from kira.utils import create_cbz_archive
            create_cbz_archive(upscaled_dir, upscaled_cbz_dir / f"{input_path.stem}_upscaled.cbz")

        worker_converter = self._create_worker_converter() if use_pool else self.converter
        kindle_output_file = worker_converter.convert(
            input_path=upscaled_dir,
            output_dir=out_dir,
            title=input_path.stem
        )
        used_fallback = getattr(worker_converter, 'last_fallback', False)
        if used_fallback:
            print("[Kira Pipeline Warning] KCC conversion failed or unavailable; output is a plain CBZ (not Kindle-adapted).")

        guard = enforce_epub_size_limit(kindle_output_file, self.size_guard)
        output_bytes = sum(path.stat().st_size for path in guard.paths if path.is_file())
        file_size_mb = output_bytes / (1024 * 1024)
        elapsed = time.time() - start_time

        stats = {
            'title': input_path.stem,
            'input': str(input_path),
            'output': str(guard.paths[0]),
            'pages': page_count,
            'skipped_ai_pages': skipped_ai_pages,
            'time_seconds': round(elapsed, 2),
            'size_mb': round(file_size_mb, 2),
            'size_bytes': output_bytes,
            'size_guard_action': guard.action,
            'size_warning': guard.warning,
            'status': 'fallback' if used_fallback else 'ok'
        }
        if guard.action == "split":
            parts = []
            for path, pages in zip(guard.paths, guard.part_pages):
                size = path.stat().st_size
                parts.append({
                    "output": str(path), "pages": pages,
                    "size_bytes": size, "size_mb": round(size / BYTES_PER_MB, 2),
                })
            stats["output_parts"] = parts
        filenames = ", ".join(path.name for path in guard.paths)
        print(f"[Kira Pipeline] Completed '{input_path.stem}' in {elapsed:.1f}s -> {filenames} ({file_size_mb:.2f} MB)")
        return stats

    def _resume_config_snapshot(self) -> dict:
        canvas = self.converter.canvas
        try:
            package_version = importlib.metadata.version("kira-manga")
        except importlib.metadata.PackageNotFoundError:
            package_version = "unknown"
        try:
            kcc_version = importlib.metadata.version("kindlecomicconverter")
        except importlib.metadata.PackageNotFoundError:
            kcc_version = None
        config = {
            "kira_version": package_version,
            "kcc_version": kcc_version,
            "kcc_binary": self.converter.kcc_bin,
            "upscaler": {
                "model": self.upscaler.model_name,
                "scale": self.upscaler.scale,
                "tile": self.upscaler.tile,
                "half": self.upscaler.half,
                "device": self.upscaler.device_str,
                "grayscale": self.upscaler.grayscale,
                "max_dimension": self.upscaler.max_dimension,
            },
            "converter": {
                "profile": self.converter.profile,
                "format": self.converter.output_format,
                "manga_style": self.converter.manga_style,
                "gamma": self.converter.gamma,
                "hq": self.converter.hq,
                "cropping": self.converter.cropping,
                "preserve_margin": self.converter.preserve_margin,
                "canvas": {
                    "enabled": canvas.enabled,
                    "top": canvas.top_margin_pct,
                    "bottom": canvas.bottom_margin_pct,
                    "left": canvas.left_margin_pct,
                    "right": canvas.right_margin_pct,
                },
            },
            "keep_upscaled_cbz": self.keep_upscaled_cbz,
            "auto_merge": {
                "mode": self.auto_merge_mode,
                "chapters_per_volume": self.chapters_per_volume,
                "allow_estimated_fallback": self.allow_estimated_fallback,
                "volume_mapping": (
                    self.volume_mapping
                    if isinstance(self.volume_mapping, dict)
                    else (str(self._resolved_volume_mapping()) if self.volume_mapping is not None else None)
                ),
            },
        }
        if self.upscaler.smart_upscale_min_dim:
            config["upscaler"]["smart_upscale_min_dim"] = self.upscaler.smart_upscale_min_dim
        if self.upscaler.auto_levels:
            config["upscaler"]["auto_levels"] = True
        if self.converter.output_format == "EPUB" and self.size_guard.mode != "off" and self.size_guard.max_epub_mb > 0:
            config["converter"]["size_guard"] = {
                "mode": self.size_guard.mode, "max_epub_mb": self.size_guard.max_epub_mb,
            }
        return config

    def _resolved_volume_mapping(self) -> Optional[Union[Path, Dict[int, List[int]]]]:
        if self.volume_mapping is None:
            return None
        if isinstance(self.volume_mapping, dict):
            return self.volume_mapping
        return resolve_google_drive_path(str(self.volume_mapping))

    @staticmethod
    def _derive_bundle_title(input_path: Path) -> Optional[str]:
        stem = re.sub(r"\[.*?\]|\(.*?\)", "", input_path.stem)
        stem = re.sub(r"[_\.]+", " ", stem).strip()
        generic = {"chapters", "chapter", "capitulos", "input", "inputs", "manga", "mangas", "raw", "temp", "cbz", "zip"}
        if len(stem) > 1 and stem.lower() not in generic and not stem.isdigit():
            return stem
        return None

    def _saved_auto_mapping(
        self,
        previous_batch: Optional[dict],
        input_root: Path,
        source_signature: Optional[dict],
    ) -> Tuple[Optional[Any], Optional[str]]:
        """Return a saved grouping mapping only for automatic official-mode resumes."""
        if self.auto_merge_mode != "official" or self.volume_mapping is not None:
            return None, None
        if not isinstance(previous_batch, dict):
            return None, None
        prev_auto_merge = (previous_batch.get("config_snapshot") or {}).get("auto_merge") or {}
        if prev_auto_merge.get("volume_mapping") is not None:
            return None, None
        resolved_root = str(input_root.resolve())
        if (
            previous_batch.get("input_root") == resolved_root
            and previous_batch.get("source_signature") == source_signature
            and previous_batch.get("grouping_mapping")
        ):
            return previous_batch["grouping_mapping"], previous_batch.get("grouping_mapping_source")
        prev_bundle = (previous_batch.get("bundle_mappings") or {}).get(resolved_root)
        if (
            isinstance(prev_bundle, dict)
            and prev_bundle.get("source_signature") == source_signature
            and prev_bundle.get("grouping_mapping")
        ):
            return prev_bundle["grouping_mapping"], prev_bundle.get("grouping_mapping_source")
        return None, None

    def _merge_chapters_dir(
        self,
        chapters_dir: Path,
        merged_vols_dir: Path,
        *,
        mapping_override: Optional[Any] = None,
        mapping_source_override: Optional[str] = None,
        manga_title: Optional[str] = None,
    ) -> Tuple[List[Path], Optional[Dict[int, List[int]]], List[Dict[str, Any]], Optional[str]]:
        from kira.merger import VolumeMerger

        merger = VolumeMerger(manga_title=manga_title)
        mapping = self._resolved_volume_mapping() if self.volume_mapping is not None else mapping_override
        try:
            sig_params = inspect.signature(merger.merge_all_volumes).parameters
        except (TypeError, ValueError):
            sig_params = {}
        kwargs: Dict[str, Any] = {"mapping": mapping}
        if "mode" in sig_params:
            kwargs["mode"] = self.auto_merge_mode
        if "chapters_per_volume" in sig_params:
            kwargs["chapters_per_volume"] = self.chapters_per_volume
        if "allow_estimated_fallback" in sig_params:
            kwargs["allow_estimated_fallback"] = self.allow_estimated_fallback

        if "strict_chapters" in sig_params:
            kwargs["strict_chapters"] = self.strict_chapters
        try:
            volume_files = merger.merge_all_volumes(chapters_dir, merged_vols_dir, **kwargs)
        finally:
            with self._state_lock:
                self.last_merge_warnings.extend(merger.last_warnings)
        if not volume_files:
            display_title = merger.manga_title or manga_title or chapters_dir.name
            raise RuntimeError(
                f"Auto-merge failed for '{display_title}': 0 volumes were produced in "
                f"auto_merge_mode='{self.auto_merge_mode}'. Configure --volume-mapping, "
                "--chapters-per-volume, --allow-estimated-fallback, or --auto-merge-mode "
                "(chunks / off_chapters / off_single)."
            )
        return volume_files, merger.last_mapping, merger.last_plan, mapping_source_override or merger.last_mapping_source

    @staticmethod
    def _combine_chapter_items_to_dir(chapter_items: List[Path], target_dir: Path) -> List[Path]:
        target_dir.mkdir(parents=True, exist_ok=True)
        extract_root = target_dir.parent / "_combined_extract"
        page_idx = 1
        try:
            for item_idx, item in enumerate(natural_sort_filenames(chapter_items)):
                if item.is_dir():
                    imgs = get_image_files(item, recursive=True)
                else:
                    sub_extractor = MangaExtractor(temp_dir=extract_root / f"item_{item_idx:04d}")
                    _, imgs = sub_extractor.extract(item)
                for img in imgs:
                    ext = img.suffix.lower() or ".jpg"
                    shutil.copy2(img, target_dir / f"page_{page_idx:05d}{ext}")
                    page_idx += 1
        finally:
            if extract_root.exists():
                shutil.rmtree(extract_root, ignore_errors=True)
        combined = natural_sort_filenames(get_image_files(target_dir, recursive=False))
        if not combined:
            raise RuntimeError("No page images found while combining chapters for off_single mode.")
        return combined

    def _resume_config_fingerprint(self) -> str:
        encoded = json.dumps(
            self._resume_config_snapshot(), sort_keys=True, separators=(",", ":"), ensure_ascii=False
        )
        return hashlib.sha256(encoded.encode("utf-8")).hexdigest()

    def process_item(
        self,
        input_item: Union[str, Path],
        output_dir: Union[str, Path],
        temp_dir: Optional[Union[str, Path]] = None,
        resume: bool = False,
        _resume_source: Optional[Union[str, Path]] = None,
        _resume_key: Optional[str] = None,
        _resume_identity: Optional[dict] = None,
        _allow_bundle_expansion: bool = True,
        _set_batch: bool = True,
    ) -> Dict[str, Union[str, Path, int, float]]:
        """
        Process a single manga archive or image directory.

        Steps:
            1. Extract pages (CBZ, ZIP, CBR, RAR, PDF, or directory)
            2. Upscale images with Real-ESRGAN
            3. Convert upscaled images to Kindle format (EPUB/MOBI/AZW3) via KCC
        """
        input_path = resolve_google_drive_path(str(input_item))
        out_dir = resolve_google_drive_path(str(output_dir))
        out_dir.mkdir(parents=True, exist_ok=True)
        if _allow_bundle_expansion:
            self._record_item_results([])
        if _set_batch:
            self._last_batch_id = None

        if resume:
            from kira.resume import ResumeManifest, input_fingerprint

            source_path = resolve_google_drive_path(str(_resume_source or input_path))
            label = _resume_key or str(input_path)
            fingerprint = _resume_identity or input_fingerprint(
                source_path, extra=input_path if source_path != input_path else None
            )
            store = ResumeManifest(out_dir)

            # Chapter bundles are expanded to volume- or chapter-level checkpoint units
            # unless off_single combines the entire bundle into one output book.
            if (
                _allow_bundle_expansion
                and self.auto_merge_mode != "off_single"
                and input_path.is_file()
                and input_path.suffix.lower() in SUPPORTED_ARCHIVE_EXTS
                and input_path.suffix.lower() != ".pdf"
            ):
                previous_batch = store.data.get("batch") or {}
                source_signature = input_fingerprint(input_path)
                saved_mapping, saved_mapping_source = self._saved_auto_mapping(
                    previous_batch, input_path, source_signature
                )
                probe_root = Path(tempfile.mkdtemp(prefix="resume_bundle_", dir=str(get_safe_temp_dir("work"))))
                try:
                    probe_extractor = MangaExtractor(temp_dir=probe_root / "extracted")
                    extracted_path, _raw_images = probe_extractor.extract(input_path)
                    nested_items = natural_sort_filenames([
                        child for child in extracted_path.iterdir()
                        if (child.is_file() and child.suffix.lower() in SUPPORTED_ARCHIVE_EXTS)
                        or (child.is_dir() and get_image_files(child, recursive=False))
                    ])
                    if not get_image_files(extracted_path, recursive=False) and len(nested_items) >= 2:
                        if self.auto_merge_mode == "off_chapters":
                            chapter_units = []
                            for chapter_item in nested_items:
                                ch_label = f"{input_path.resolve()}::{chapter_item.stem}"
                                ch_identity = {
                                    "source": source_signature,
                                    "chapter": chapter_item.name,
                                }
                                chapter_units.append({
                                    "id": store.unit_id(ch_label),
                                    "label": ch_label,
                                    "input": ch_identity,
                                })
                            self._validate_unique_batch_units(chapter_units)
                            if _set_batch:
                                self._last_batch_id = store.set_batch({
                                    "input_root": str(input_path.resolve()),
                                    "output_root": str(out_dir.resolve()),
                                    "config": self._resume_config_fingerprint(),
                                    "config_snapshot": self._resume_config_snapshot(),
                                    "source_signature": source_signature,
                                    "units": chapter_units,
                                    "updated": time.time(),
                                })
                            chapter_tasks = [
                                (lambda ch=chapter_item: self.process_item(
                                    ch,
                                    out_dir,
                                    temp_dir=temp_dir,
                                    resume=True,
                                    _resume_key=f"{input_path.resolve()}::{ch.stem}",
                                    _resume_identity={
                                        "source": source_signature,
                                        "chapter": ch.name,
                                    },
                                    _allow_bundle_expansion=False,
                                    _set_batch=False,
                                ))
                                for chapter_item in nested_items
                            ]
                            results = self._run_parallel_tasks(
                                chapter_tasks,
                                item_labels=[str(ch) for ch in nested_items],
                                record_failures=False,
                            )
                            self._record_item_results(results)
                            return results[-1]

                        bundle_title = self._derive_bundle_title(input_path)
                        volume_files, last_mapping, last_plan, mapping_source = self._merge_chapters_dir(
                            extracted_path,
                            probe_root / "merged_volumes",
                            mapping_override=saved_mapping,
                            mapping_source_override=saved_mapping_source,
                            manga_title=bundle_title,
                        )
                        plan_by_output = {plan["output"]: plan for plan in last_plan}
                        volume_units = []
                        for volume_file in volume_files:
                            vol_label = f"{input_path.resolve()}::{volume_file.stem}"
                            vp = plan_by_output.get(volume_file.stem, {})
                            volume_units.append({
                                "id": store.unit_id(vol_label),
                                "label": vol_label,
                                "input": {
                                    "source": source_signature,
                                    "volume": vp,
                                },
                                "volume_plan": vp,
                            })
                        self._validate_unique_batch_units(volume_units)
                        if _set_batch:
                            self._last_batch_id = store.set_batch({
                                "input_root": str(input_path.resolve()),
                                "output_root": str(out_dir.resolve()),
                                "config": self._resume_config_fingerprint(),
                                "config_snapshot": self._resume_config_snapshot(),
                                "source_signature": source_signature,
                                "grouping_mapping": last_mapping,
                                "grouping_mapping_source": mapping_source,
                                "grouping_plan": last_plan,
                                "units": volume_units,
                                "updated": time.time(),
                            })
                        volume_tasks = [
                            (lambda vf=volume_file, vp=plan_by_output.get(volume_file.stem, {}): self.process_item(
                                vf,
                                out_dir,
                                temp_dir=temp_dir,
                                resume=True,
                                _resume_key=f"{input_path.resolve()}::{vf.stem}",
                                _resume_identity={
                                    "source": source_signature,
                                    "volume": vp,
                                },
                                _allow_bundle_expansion=False,
                                _set_batch=False,
                            ))
                            for volume_file in volume_files
                        ]
                        results = self._run_parallel_tasks(
                            volume_tasks,
                            item_labels=[str(vf) for vf in volume_files],
                            record_failures=False,
                        )
                        self._record_item_results(results)
                        return results[-1]
                finally:
                    shutil.rmtree(probe_root, ignore_errors=True)

            if _set_batch and _resume_key is None and _resume_source is None:
                self._last_batch_id = store.set_batch({
                    "input_root": str(input_path.resolve()),
                    "output_root": str(out_dir.resolve()),
                    "config": self._resume_config_fingerprint(),
                    "config_snapshot": self._resume_config_snapshot(),
                    "source_signature": input_fingerprint(source_path),
                    "units": [{"id": store.unit_id(label), "label": label, "input": fingerprint}],
                    "updated": time.time(),
                })

            item_id = store.unit_id(label)
            stage_parent = store.state_dir / "staging"
            stage_parent.mkdir(parents=True, exist_ok=True)
            stage_dir = Path(tempfile.mkdtemp(prefix=f"{item_id[:12]}-", dir=str(stage_parent)))
            try:
                def run_staged(staging_output: Path):
                    result = self.process_item(
                        input_path,
                        staging_output,
                        temp_dir=temp_dir,
                        _allow_bundle_expansion=False,
                    )
                    result["requested_format"] = self.converter.output_format
                    return result

                stat = store.process_unit(
                    item_id=item_id,
                    label=label,
                    source_fingerprint=fingerprint,
                    config_fingerprint=self._resume_config_fingerprint(),
                    config_snapshot=self._resume_config_snapshot(),
                    stage_dir=stage_dir,
                    process=run_staged,
                    interrupt_hook=self._resume_interrupt_hook,
                    require_remote_confirmation=self.remote_verifier is not None,
                )
                if self.remote_verifier is not None:
                    current = store.get_item(item_id)
                    if current:
                        try:
                            evidence = self.remote_verifier.confirm_unit(out_dir, item_id, current)
                            if not current.get("remote_confirmation"):
                                with store.locked():
                                    prepared = store.get_item(item_id)
                                    if prepared is None or prepared.get("input") != fingerprint:
                                        raise RuntimeError(f"Drive checkpoint identity changed during confirmation: {label}")
                                    prepared["remote_confirmation"] = evidence
                                    store.save_item(item_id, prepared)
                            self.remote_verifier.confirm_unit(
                                out_dir, item_id, store.get_item(item_id)
                            )
                            with store.locked():
                                confirmed = store.get_item(item_id)
                                if confirmed is None or confirmed.get("input") != fingerprint:
                                    raise RuntimeError(f"Drive checkpoint identity changed during confirmation: {label}")
                                confirmed.pop("remote_error", None)
                                confirmed["status"] = (
                                    "completed_fallback" if confirmed.get("fallback") else "completed"
                                )
                                store.save_item(item_id, confirmed)
                            if self._resume_interrupt_hook:
                                self._resume_interrupt_hook("after_local_completed")
                            # The remote manifest must expose the final completed status too;
                            # the earlier remote_pending checkpoint only proves artifacts.
                            self.remote_verifier.confirm_unit(
                                out_dir, item_id, store.get_item(item_id), require_completed=True
                            )
                        except Exception as exc:
                            with store.locked():
                                pending = store.get_item(item_id)
                                if pending and pending.get("status") in {"completed", "completed_fallback", "remote_pending"}:
                                    pending["remote_error"] = str(exc)
                                    store.save_item(item_id, pending)
                            raise RuntimeError(
                                f"Drive has not confirmed volume {label}; checkpoint remains pending: {exc}"
                            ) from exc
                        if self._resume_interrupt_hook:
                            self._resume_interrupt_hook("after_completed")
                if _allow_bundle_expansion:
                    self._record_item_results([stat])
                return stat
            finally:
                shutil.rmtree(stage_dir, ignore_errors=True)

        start_time = time.time()

        print(f"\n[Kira Pipeline] Starting processing for: {input_path.name}")

        work_base = Path(temp_dir) if temp_dir else get_safe_temp_dir("work")
        work_base.mkdir(parents=True, exist_ok=True)
        safe_stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", input_path.stem).strip("._") or "item"
        work_dir = Path(
            tempfile.mkdtemp(prefix=f"{safe_stem[:60]}_", dir=str(work_base))
        )
        use_pool = self.effective_parallel_volumes > 1
        extracted_dir = work_dir / "extracted"
        upscaled_dir = work_dir / (f"{safe_stem[:60]}_upscaled" if use_pool else "upscaled")

        extractor = MangaExtractor(temp_dir=extracted_dir)

        try:
            # 1. Extract
            extracted_path, raw_images = extractor.extract(input_path)

            # Check if extracted archive was a bundle containing multiple chapters
            nested_items = natural_sort_filenames([
                f for f in extracted_path.iterdir()
                if (f.is_file() and f.suffix.lower() in SUPPORTED_ARCHIVE_EXTS) or
                   (f.is_dir() and get_image_files(f, recursive=False))
            ])
            has_direct_images = bool(get_image_files(extracted_path, recursive=False))

            if _allow_bundle_expansion and not has_direct_images and len(nested_items) >= 2:
                if self.auto_merge_mode == "off_chapters":
                    print(f"[Kira Pipeline] '{input_path.name}' is a chapter bundle ({len(nested_items)} chapters). Processing each chapter individually (off_chapters)...")
                    def _run_ch(idx: int, item: Path):
                        print(f"\n[Kira Pipeline] Processing Chapter [{idx}/{len(nested_items)}]: {item.name}")
                        return self.process_item(
                            item,
                            out_dir,
                            temp_dir=temp_dir,
                            _allow_bundle_expansion=False,
                        )

                    expanded_stats = self._run_parallel_tasks(
                        [
                            (lambda i=ch_idx, ch=ch_item: _run_ch(i, ch))
                            for ch_idx, ch_item in enumerate(nested_items, 1)
                        ],
                        item_labels=[str(ch) for ch in nested_items],
                        record_failures=False,
                    )
                    self._record_item_results(expanded_stats)
                    return expanded_stats[-1]

                if self.auto_merge_mode == "off_single":
                    print(f"[Kira Pipeline] '{input_path.name}' is a chapter bundle ({len(nested_items)} chapters). Combining into a single book (off_single)...")
                    raw_images = self._combine_chapter_items_to_dir(nested_items, work_dir / "combined_pages")
                else:
                    print(f"[Kira Pipeline] '{input_path.name}' is a chapter bundle ({len(nested_items)} chapters). Grouping volumes (mode={self.auto_merge_mode})...")
                    bundle_title = self._derive_bundle_title(input_path)
                    merged_vols_dir = work_dir / "merged_volumes"
                    volume_files, _, _, _ = self._merge_chapters_dir(
                        extracted_path,
                        merged_vols_dir,
                        manga_title=bundle_title,
                    )
                    def _run_vol(idx: int, vol: Path):
                        print(f"\n[Kira Pipeline] Processing Grouped Volume [{idx}/{len(volume_files)}]: {vol.name}")
                        return self.process_item(
                            vol,
                            out_dir,
                            temp_dir=temp_dir,
                            _allow_bundle_expansion=False,
                        )

                    expanded_stats = self._run_parallel_tasks(
                        [
                            (lambda i=vol_idx, vf=vol_file: _run_vol(i, vf))
                            for vol_idx, vol_file in enumerate(volume_files, 1)
                        ],
                        item_labels=[str(vf) for vf in volume_files],
                        record_failures=False,
                    )
                    self._record_item_results(expanded_stats)
                    return expanded_stats[-1]

            stats = self._process_single_volume(
                input_path=input_path,
                out_dir=out_dir,
                extracted_path=extracted_path,
                raw_images=raw_images,
                upscaled_dir=upscaled_dir,
                start_time=start_time,
                use_pool=use_pool,
            )

            if _allow_bundle_expansion:
                self._record_item_results([stats])
            return stats

        finally:
            # Clean up temporary work directory
            if not self.keep_extracted and work_dir.exists():
                shutil.rmtree(work_dir, ignore_errors=True)

    @staticmethod
    def _directory_items(root: Path) -> List[Path]:
        return natural_sort_filenames([
            entry for entry in root.iterdir()
            if (entry.is_file() and entry.suffix.lower() in SUPPORTED_ARCHIVE_EXTS)
            or (entry.is_dir() and get_image_files(entry, recursive=False))
        ])

    @staticmethod
    def _validate_distinct_titles(items: List[Path]) -> None:
        names_by_title: Dict[str, List[str]] = {}
        for item in items:
            names_by_title.setdefault(item.stem, []).append(item.name)
        collisions = [
            ", ".join(names) for names in names_by_title.values() if len(names) > 1
        ]
        if collisions:
            raise RuntimeError(
                "Independent inputs share the same output title. Rename one input in each group: "
                + " / ".join(collisions)
            )

    @staticmethod
    def _validate_unique_batch_units(units: List[dict]) -> None:
        from kira.resume import ResumeError

        seen_ids: set[str] = set()
        seen_labels: set[str] = set()
        stems: Dict[str, List[str]] = {}
        for unit in units:
            item_id = unit.get("id")
            label = str(unit.get("label") or item_id or "")
            if not item_id or item_id in seen_ids:
                raise ResumeError(f"Batch plan contains duplicate unit id: {label}")
            if label in seen_labels:
                raise ResumeError(f"Batch plan contains duplicate unit label: {label}")
            seen_ids.add(item_id)
            seen_labels.add(label)
            stem = label.split("::", 1)[-1] if "::" in label else Path(label).stem
            stems.setdefault(stem, []).append(label)
        homonyms = [", ".join(labels) for labels in stems.values() if len(labels) > 1]
        if homonyms:
            raise ResumeError(
                "Batch plan contains colliding output titles (homonyms); rename inputs before processing: "
                + " / ".join(homonyms)
            )

    def _group_directory_items(self, items: List[Path]) -> bool:
        from kira.merger import has_chapter_prefix

        return len(items) >= 2 and (
            self.auto_merge_mode in ("chunks", "off_single")
            or any(has_chapter_prefix(item.name) for item in items)
        )

    def plan_batch(
        self,
        input_dir: Union[str, Path],
        output_dir: Union[str, Path],
        resume: bool = False,
    ) -> Dict[str, Any]:
        """Preview inputs, volume grouping, audit, and completed checkpoints."""
        from kira.merger import VolumeMerger
        from kira.resume import ResumeManifest, input_fingerprint

        root = resolve_google_drive_path(str(input_dir))
        output = resolve_google_drive_path(str(output_dir))
        if not root.exists():
            raise FileNotFoundError(f"Input path not found: {root}")

        store = ResumeManifest(output, create=False) if resume else None
        config = self._resume_config_fingerprint() if resume else None
        previous = (store.data.get("batch") or {}) if store else {}
        plan = {"input": str(root), "output": str(output), "items": [], "warnings": [], "audits": []}

        def signature(path):
            return input_fingerprint(path) if resume else None

        def add_unit(title, label, source, identity, **details):
            skip = store is not None and store.can_skip(label, identity, config)
            plan["items"].append({
                "title": title, "input": str(source), **details,
                "action": "skip (resume)" if skip else "process",
            })

        def add_volumes(directory, original, original_signature, manga_title=None):
            merger = VolumeMerger(manga_title=manga_title)
            mapping = self._resolved_volume_mapping()
            mapping_source = None
            if mapping is None:
                saved_mapping, saved_source = self._saved_auto_mapping(
                    previous, original, original_signature
                )
                if saved_mapping:
                    mapping = saved_mapping
                    mapping_source = saved_source
            volumes = merger.plan_volumes(
                directory, mapping=mapping, mode=self.auto_merge_mode,
                chapters_per_volume=self.chapters_per_volume,
                allow_estimated_fallback=self.allow_estimated_fallback, strict_chapters=self.strict_chapters,
            )
            if not volumes:
                warning = "\n".join(merger.last_warnings)
                raise RuntimeError(f"No volumes planned for '{original.name}' in {self.auto_merge_mode} mode. {warning}".strip())
            plan["warnings"].extend(merger.last_warnings)
            plan["audits"].append({
                "input": str(original),
                "missing_by_volume": merger.last_audit["missing_by_volume"],
                "orphan_files": [path.relative_to(directory.resolve()).as_posix() for path in merger.last_audit["orphan_files"]],
            })
            for volume in volumes:
                title = volume["output"]
                add_unit(
                    title, f"{original.resolve()}::{title}", original,
                    {"source": original_signature, "volume": volume},
                    mapping_source=mapping_source or merger.last_mapping_source, volume=volume["volume"], chapters=volume["chapters"],
                )

        def add_input(path, identity, label):
            if path.is_file() and path.suffix.lower() not in SUPPORTED_ARCHIVE_EXTS:
                raise ValueError(f"Unsupported archive format: {path.suffix.lower()}")
            if path.is_file() and path.suffix.lower() != ".pdf" and self.auto_merge_mode != "off_single":
                with tempfile.TemporaryDirectory(prefix="kira-plan-") as scratch:
                    archive_root, _ = MangaExtractor(scratch).extract(path)
                    nested = self._directory_items(archive_root)
                    if len(nested) >= 2 and not get_image_files(archive_root, recursive=False):
                        if self.auto_merge_mode != "off_chapters":
                            add_volumes(archive_root, path, identity, self._derive_bundle_title(path))
                        else:
                            for chapter in nested:
                                add_unit(
                                    chapter.stem, f"{path.resolve()}::{chapter.stem}", path,
                                    {"source": identity, "chapter": chapter.name},
                                    mapping_source="off_chapters", chapters=[chapter.name],
                                )
                        return
            source = "off_single" if self.auto_merge_mode == "off_single" else "off_chapters"
            add_unit(path.stem, label, path, identity, mapping_source=source)

        if root.is_file() or get_image_files(root, recursive=False):
            add_input(root, signature(root), str(root.resolve()))
        else:
            items = self._directory_items(root)
            group = self._group_directory_items(items)
            if self.auto_merge_mode == "off_single" and items:
                title = (
                    (re.sub(r"[^A-Za-z0-9_.-]+", "_", root.name).strip("._") or "Combined")
                    if group else items[0].stem
                )
                add_unit(
                    title, f"{root.resolve()}::{title}", root, signature(root),
                    mapping_source="off_single", chapters=[item.name for item in items],
                )
            elif group and self.auto_merge_mode != "off_chapters":
                add_volumes(root, root, signature(root))
            else:
                self._validate_distinct_titles(items)
                for item in items:
                    add_input(item, signature(item), str(item.resolve()))
        titles: Dict[str, List[str]] = {}
        for entry in plan["items"]:
            titles.setdefault(entry["title"], []).append(f"{entry['input']}::{entry['title']}")
        homonyms = [", ".join(refs) for refs in titles.values() if len(refs) > 1]
        if homonyms:
            from kira.resume import ResumeError

            raise ResumeError(
                "Batch plan contains colliding output titles (homonyms); rename inputs before processing: "
                + " / ".join(homonyms)
            )
        return plan

    def process_directory(
        self,
        input_dir: Union[str, Path],
        output_dir: Union[str, Path],
        resume: bool = False,
        zip_batch: bool = False,
    ) -> List[Dict[str, Union[str, Path, int, float]]]:
        """
        Process all manga archives or image folders inside an input directory.
        """
        batch_started = time.monotonic()
        self.last_report_path = None
        resume = resume or zip_batch
        in_path = resolve_google_drive_path(str(input_dir))
        out_path = resolve_google_drive_path(str(output_dir))
        out_path.mkdir(parents=True, exist_ok=True)
        self.last_failures = []
        self.last_merge_warnings = []

        if not in_path.exists():
            raise FileNotFoundError(f"Input directory not found: {in_path}")

        items_to_process = self._directory_items(in_path)

        if not items_to_process:
            print(f"[Kira Pipeline Warning] No manga archives or image folders found in {in_path}")
            return []

        group_items = self._group_directory_items(items_to_process)
        if not group_items or self.auto_merge_mode == "off_chapters":
            self._validate_distinct_titles(items_to_process)

        store = None
        source_signature = None
        saved_mapping = None
        saved_mapping_source = None
        if resume:
            from kira.resume import ResumeManifest, input_fingerprint
            store = ResumeManifest(out_path)
            source_signature = input_fingerprint(in_path)
            previous_batch = store.data.get("batch") or {}
            saved_mapping, saved_mapping_source = self._saved_auto_mapping(
                previous_batch, in_path, source_signature
            )

        # Check if the folder contains loose chapters that should be merged/combined
        grouped_chapters = False
        grouping_mapping = None
        grouping_mapping_source = None
        grouping_plan = []
        temp_dirs_to_clean: List[Path] = []
        results: List[Dict[str, Any]] = []

        try:
            if group_items:
                if self.auto_merge_mode == "off_chapters":
                    print(f"\n[Kira Pipeline] Detected {len(items_to_process)} chapter items in {in_path}; auto-merge disabled (off_chapters).")
                elif self.auto_merge_mode == "off_single":
                    print(f"\n[Kira Pipeline] Combining {len(items_to_process)} items in {in_path} into a single book (off_single)...")
                    safe_dir_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", in_path.name).strip("._") or "Combined"
                    combined_root = Path(tempfile.mkdtemp(prefix="combined_dir_", dir=str(get_safe_temp_dir("work"))))
                    temp_dirs_to_clean.append(combined_root)
                    combined_dir = combined_root / safe_dir_name
                    self._combine_chapter_items_to_dir(items_to_process, combined_dir)
                    items_to_process = [combined_dir]
                else:
                    print(f"\n[Kira Pipeline] Detected {len(items_to_process)} chapter files in {in_path}. Grouping volumes (mode={self.auto_merge_mode})...")
                    merged_vols_dir = Path(tempfile.mkdtemp(prefix="auto_merged_", dir=str(get_safe_temp_dir("auto_merged_vols"))))
                    temp_dirs_to_clean.append(merged_vols_dir)
                    try:
                        volume_files, grouping_mapping, grouping_plan, grouping_mapping_source = self._merge_chapters_dir(
                            in_path,
                            merged_vols_dir,
                            mapping_override=saved_mapping,
                            mapping_source_override=saved_mapping_source,
                        )
                    except Exception as exc:
                        print(f"[Kira Pipeline Error] {exc}")
                        self.last_failures.append({"item": str(in_path), "error": str(exc)})
                        return []
                    items_to_process = volume_files
                    grouped_chapters = True

            execution_entries: List[Dict[str, Any]] = []
            expected_batch_id: Optional[str] = None
            if resume:
                from kira.resume import ResumeError

                units = []
                plan_by_output = {plan["output"]: plan for plan in grouping_plan}
                bundle_mappings: Dict[str, Any] = {}
                for item in items_to_process:
                    if grouped_chapters or self.auto_merge_mode == "off_single":
                        label = f"{in_path.resolve()}::{item.stem}"
                        vp = plan_by_output.get(item.stem, {})
                        identity = (
                            {"source": source_signature, "volume": vp}
                            if grouped_chapters
                            else source_signature
                        )
                        unit = {"id": store.unit_id(label), "label": label, "input": identity}
                        if grouped_chapters:
                            unit["volume_plan"] = vp
                        units.append(unit)
                        execution_entries.append({
                            "item_path": item,
                            "label": label,
                            "identity": identity,
                        })
                        continue

                    if (
                        self.auto_merge_mode != "off_single"
                        and item.is_file()
                        and item.suffix.lower() in SUPPORTED_ARCHIVE_EXTS
                        and item.suffix.lower() != ".pdf"
                    ):
                        item_sig = input_fingerprint(item)
                        probe_root = Path(
                            tempfile.mkdtemp(prefix="resume_bundle_", dir=str(get_safe_temp_dir("work")))
                        )
                        keep_probe = False
                        try:
                            probe_extractor = MangaExtractor(temp_dir=probe_root / "extracted")
                            extracted_path, _raw_images = probe_extractor.extract(item)
                            nested_items = self._directory_items(extracted_path)
                            if not get_image_files(extracted_path, recursive=False) and len(nested_items) >= 2:
                                keep_probe = True
                                temp_dirs_to_clean.append(probe_root)
                                if self.auto_merge_mode == "off_chapters":
                                    for ch in nested_items:
                                        ch_label = f"{item.resolve()}::{ch.stem}"
                                        ch_identity = {"source": item_sig, "chapter": ch.name}
                                        units.append({
                                            "id": store.unit_id(ch_label),
                                            "label": ch_label,
                                            "input": ch_identity,
                                        })
                                        execution_entries.append({
                                            "item_path": ch,
                                            "label": ch_label,
                                            "identity": ch_identity,
                                        })
                                else:
                                    b_saved_mapping, b_saved_source = self._saved_auto_mapping(
                                        previous_batch, item, item_sig
                                    )
                                    volume_files, b_mapping, b_plan, b_source = self._merge_chapters_dir(
                                        extracted_path,
                                        probe_root / "merged_volumes",
                                        mapping_override=b_saved_mapping,
                                        mapping_source_override=b_saved_source,
                                        manga_title=self._derive_bundle_title(item),
                                    )
                                    bundle_mappings[str(item.resolve())] = {
                                        "source_signature": item_sig,
                                        "grouping_mapping": b_mapping,
                                        "grouping_mapping_source": b_source,
                                        "grouping_plan": b_plan,
                                    }
                                    b_plan_by_output = {plan["output"]: plan for plan in b_plan}
                                    for vf in volume_files:
                                        vp = b_plan_by_output.get(vf.stem, {})
                                        vf_label = f"{item.resolve()}::{vf.stem}"
                                        vf_identity = {"source": item_sig, "volume": vp}
                                        units.append({
                                            "id": store.unit_id(vf_label),
                                            "label": vf_label,
                                            "input": vf_identity,
                                            "volume_plan": vp,
                                        })
                                        execution_entries.append({
                                            "item_path": vf,
                                            "label": vf_label,
                                            "identity": vf_identity,
                                        })
                                continue
                        except ResumeError:
                            raise
                        except Exception as exc:
                            print(f"[Kira Pipeline Error] {exc}")
                            self.last_failures.append({"item": str(item), "error": str(exc)})
                            return []
                        finally:
                            if not keep_probe:
                                shutil.rmtree(probe_root, ignore_errors=True)
                    else:
                        item_sig = input_fingerprint(item)

                    label = str(item.resolve())
                    units.append({"id": store.unit_id(label), "label": label, "input": item_sig})
                    execution_entries.append({
                        "item_path": item,
                        "label": label,
                        "identity": item_sig,
                    })

                self._validate_unique_batch_units(units)
                batch_snapshot = {
                    "input_root": str(in_path.resolve()),
                    "output_root": str(out_path.resolve()),
                    "config": self._resume_config_fingerprint(),
                    "config_snapshot": self._resume_config_snapshot(),
                    "source_signature": source_signature,
                    "grouping_mapping": grouping_mapping,
                    "grouping_mapping_source": grouping_mapping_source,
                    "grouping_plan": grouping_plan,
                    "units": units,
                    "updated": time.time(),
                }
                if bundle_mappings:
                    batch_snapshot["bundle_mappings"] = bundle_mappings
            else:
                store = None
                batch_snapshot = None
                for item in items_to_process:
                    execution_entries.append({"item_path": item, "label": str(item), "identity": None})

            print(f"\n==================================================")
            print(f" Kira Manga Pipeline - Batch Processing ({len(execution_entries)} items)")
            print(f" Input:    {in_path}")
            print(f" Output:   {out_path}")
            print(f" Device:   {self.upscaler.device_str} ({self.gpu_profile.tier}) | Model: {self.upscaler.model_name}")
            print(f" Target:   Kindle ({self.converter.profile}) -> {self.converter.output_format}")
            print(
                f" Parallel: {self.effective_parallel_volumes} vol(s) | "
                f"GPU slots: {self.effective_gpu_concurrency} | "
                f"Adaptive VRAM: {'on' if self.adaptive_vram else 'off'}"
            )
            print(f"==================================================\n")

            if store is not None:
                expected_batch_id = store.set_batch(batch_snapshot)
                self._last_batch_id = expected_batch_id

            is_parallel_batch = self._can_parallelize(len(execution_entries))
            total_items = len(execution_entries)

            def _make_item_task(item_idx: int, entry: Dict[str, Any]):
                item_path = entry["item_path"]

                def _run_item():
                    print(f"\n--- Processing Item [{item_idx}/{total_items}]: {item_path.name} ---")
                    self._thread_item_results.items = None
                    if not is_parallel_batch:
                        self._last_item_results = []
                    if resume:
                        stat = self.process_item(
                            item_path,
                            out_path,
                            resume=True,
                            _resume_key=entry["label"],
                            _resume_identity=entry["identity"],
                            _allow_bundle_expansion=False,
                            _set_batch=False,
                        )
                    else:
                        stat = self.process_item(item_path, out_path)
                    expanded = getattr(self._thread_item_results, "items", None)
                    if expanded:
                        return list(expanded)
                    if not is_parallel_batch and self._last_item_results:
                        return list(self._last_item_results)
                    return [stat] if stat else []
                return _run_item

            item_tasks = [
                _make_item_task(idx, entry)
                for idx, entry in enumerate(execution_entries, 1)
            ]
            per_item_results = self._run_parallel_tasks(
                item_tasks,
                item_labels=[str(entry["item_path"]) for entry in execution_entries],
                record_failures=True,
            )
            for chunk in per_item_results:
                results.extend(chunk)
            if zip_batch and not self.last_failures:
                try:
                    results.append(self.create_batch_zip(out_path, expected_batch_id=expected_batch_id))
                except (OSError, RuntimeError) as exc:
                    self.last_failures.append({"item": "Batch ZIP", "error": str(exc)})
                    raise

            return results
        finally:
            for temp_path in temp_dirs_to_clean:
                shutil.rmtree(temp_path, ignore_errors=True)
            if self.write_report and (results or self.last_failures):
                try:
                    self.last_report_path = write_batch_report(
                        out_path, results, self.last_failures,
                        {
                            "model": self.upscaler.model_name,
                            "profile": self.converter.profile,
                            "format": self.converter.output_format,
                            "canvas": self.converter.canvas.enabled,
                            "auto_merge_mode": self.auto_merge_mode,
                            "device": self.upscaler.device_str,
                            "gpu": self.gpu_profile.gpu_name,
                            "elapsed_seconds": time.monotonic() - batch_started,
                        },
                        warnings=self.last_merge_warnings,
                    )
                except OSError as exc:
                    print(f"[Kira Pipeline Warning] Failed to write the batch report: {exc}")

    @staticmethod
    def _validate_batch_zip(path: Path, expected_members: Optional[List[str]] = None) -> List[str]:
        from kira.resume import ResumeError

        if not path.is_file() or path.stat().st_size == 0:
            raise ResumeError(f"Batch ZIP is missing or empty: {path}")
        try:
            with zipfile.ZipFile(path) as archive:
                bad_member = archive.testzip()
                if bad_member:
                    raise ResumeError(f"Batch ZIP has a corrupt member {bad_member!r}: {path}")
                members = [name for name in archive.namelist() if not name.endswith("/")]
                if not members:
                    raise ResumeError(f"Batch ZIP contains no books: {path}")
                if any(Path(name).name != name or name in {"", ".", ".."} or "/" in name or "\\" in name for name in members):
                    raise ResumeError(f"Batch ZIP contains an unsafe member name: {path}")
                if len(set(members)) != len(members):
                    raise ResumeError(f"Batch ZIP contains duplicate member names: {path}")
                if expected_members is not None and members != expected_members:
                    raise ResumeError(f"Batch ZIP members do not match the current batch: {path}")
                return members
        except zipfile.BadZipFile as exc:
            raise ResumeError(f"Batch ZIP is invalid: {path}: {exc}") from exc

    def create_batch_zip(
        self,
        output_dir: Union[str, Path],
        *,
        expected_batch_id: Optional[str] = None,
    ) -> Dict[str, Union[str, Path, int, float]]:
        """Package only verified final artifacts from a fully completed batch."""
        from datetime import datetime, timezone
        from kira.resume import ResumeError, ResumeManifest, _sha256_file, validate_artifact

        started = time.time()
        out_dir = resolve_google_drive_path(str(output_dir))
        store = ResumeManifest(out_dir)
        remotely_checked = {}
        if self.remote_verifier is not None:
            # Snapshot under the manifest lock, then perform network I/O without
            # holding it so other volumes can continue to checkpoint.
            with store.locked():
                snapshot_batch = store.data.get("batch") or {}
                if expected_batch_id is not None and snapshot_batch.get("id") != expected_batch_id:
                    raise ResumeError(
                        "Active batch plan changed before ZIP creation; refusing to package another execution's batch"
                    )
                snapshot_units = list(snapshot_batch.get("units") or [])
                snapshot_records = {
                    unit.get("id"): store.get_item(unit.get("id")) for unit in snapshot_units
                }
            for unit in snapshot_units:
                item_id = unit.get("id")
                record = snapshot_records.get(item_id)
                label = unit.get("label", item_id)
                if (
                    not record
                    or record.get("status") != "completed"
                    or not record.get("remote_confirmation")
                ):
                    raise ResumeError(f"Batch volume lacks a remotely completed Drive checkpoint: {label}")
                try:
                    self.remote_verifier.confirm_unit(
                        out_dir, item_id, record, require_completed=True
                    )
                except Exception as exc:
                    raise ResumeError(
                        f"Batch volume checkpoint is not remotely confirmed; ZIP withheld: {label}: {exc}"
                    ) from exc
                remotely_checked[item_id] = json.dumps(
                    {key: record.get(key) for key in (
                        "status", "input", "config", "artifacts", "remote_confirmation"
                    )},
                    sort_keys=True,
                )
        with store.locked():
            batch = store.data.get("batch")
            if not isinstance(batch, dict) or not batch.get("id"):
                raise ResumeError("No resumable batch plan exists; run with --resume or --zip-batch")
            if expected_batch_id is not None and batch.get("id") != expected_batch_id:
                raise ResumeError(
                    "Active batch plan changed before ZIP creation; refusing to package another execution's batch"
                )
            units = batch.get("units")
            if not isinstance(units, list) or not units:
                raise ResumeError("Current batch has no planned volume artifacts")
            self._validate_unique_batch_units(units)
            expected_config = batch.get("config")

            artifacts = []
            for unit in units:
                item_id = unit.get("id")
                record = store.data["items"].get(item_id)
                if record and record.get("status") == "completed_fallback":
                    raise ResumeError(f"Batch contains a fallback artifact; requested-format book is unavailable: {unit.get('label', item_id)}")
                if not record or record.get("status") != "completed":
                    raise ResumeError(f"Batch is incomplete or contains an incompatible fallback: {unit.get('label', item_id)}")
                if record.get("fallback") or record.get("effective_format") != record.get("requested_format"):
                    raise ResumeError(f"Batch contains a fallback artifact, not the requested book format: {unit.get('label', item_id)}")
                if expected_config is not None and record.get("config") != expected_config:
                    raise ResumeError(f"Batch volume config differs from active batch plan: {unit.get('label', item_id)}")
                if "input" in unit and unit["input"] is not None and record.get("input") != unit["input"]:
                    raise ResumeError(f"Batch volume input identity differs from active batch plan: {unit.get('label', item_id)}")
                if self.remote_verifier is not None and not record.get("remote_confirmation"):
                    raise ResumeError(f"Batch volume lacks remote Drive confirmation: {unit.get('label', item_id)}")
                if self.remote_verifier is not None:
                    signature = json.dumps(
                        {key: record.get(key) for key in (
                            "status", "input", "config", "artifacts", "remote_confirmation"
                        )},
                        sort_keys=True,
                    )
                    if remotely_checked.get(item_id) != signature:
                        raise ResumeError(
                            f"Batch volume changed after remote Drive confirmation; ZIP withheld: {unit.get('label', item_id)}"
                        )
                primary = [artifact for artifact in record.get("artifacts", []) if artifact.get("kind") == "primary"]
                predicted_parts = (record.get("result") or {}).get("output_parts") or []
                expected_count = len(predicted_parts) or 1
                if len(primary) != expected_count or (
                    predicted_parts and [item["path"] for item in primary] != [part["output"] for part in predicted_parts]
                ):
                    raise ResumeError(f"Batch item has an incomplete or ambiguous set of primary artifacts: {unit.get('label', item_id)}")
                for artifact in primary:
                    path = Path(artifact["path"])
                    actual = validate_artifact(path, artifact.get("pages"))
                    if actual["sha256"] != artifact["sha256"] or actual["size"] != artifact["size"]:
                        raise ResumeError(f"Batch artifact changed after completion; preserving it: {path}")
                    member = path.name
                    if member in {"", ".", ".."} or "/" in member or "\\" in member:
                        raise ResumeError(f"Unsafe batch artifact name: {member!r}")
                    artifacts.append({**artifact, "member": member, "unit_id": item_id})

            members = [artifact["member"] for artifact in artifacts]
            if len(set(members)) != len(members):
                raise ResumeError("Batch contains duplicate book filenames; ZIP was not created")

            batch_id = batch["id"]
            title = Path(batch.get("input_root") or "Kira").name or "Kira"
            archive_path = out_dir / f"{title}_batch_{batch_id[:12]}.zip"
            previous = batch.get("archive") or {}
            if previous.get("batch_id") == batch_id:
                if previous.get("status") == "completed" and Path(previous.get("path", "")).exists():
                    try:
                        valid_members = self._validate_batch_zip(archive_path, members)
                        if _sha256_file(archive_path) != previous.get("sha256"):
                            raise RuntimeError("archive hash mismatch")
                        return {
                            "title": archive_path.stem,
                            "pages": sum(int(item.get("pages") or 0) for item in artifacts),
                            "time_seconds": round(time.time() - started, 2),
                            "size_mb": round(archive_path.stat().st_size / (1024 * 1024), 2),
                            "output": str(archive_path),
                            "status": "ok",
                            "resume_state": "skipped",
                        }
                    except (RuntimeError, OSError) as exc:
                        raise ResumeError(f"Existing batch ZIP is invalid or changed; preserving it: {exc}") from exc
                if previous.get("status") == "publishing" and archive_path.exists():
                    try:
                        self._validate_batch_zip(archive_path, members)
                        if _sha256_file(archive_path) != previous.get("sha256"):
                            raise RuntimeError("archive hash mismatch")
                        previous["status"] = "completed"
                        previous["updated"] = datetime.now(timezone.utc).isoformat()
                        store.save_batch_archive(previous)
                        return {
                            "title": archive_path.stem,
                            "pages": sum(int(item.get("pages") or 0) for item in artifacts),
                            "time_seconds": round(time.time() - started, 2),
                            "size_mb": round(archive_path.stat().st_size / (1024 * 1024), 2),
                            "output": str(archive_path),
                            "status": "ok",
                            "resume_state": "resumed",
                        }
                    except (RuntimeError, OSError) as exc:
                        raise ResumeError(f"Interrupted batch ZIP publication is ambiguous; preserving it: {exc}") from exc
            if archive_path.exists():
                raise ResumeError(f"Batch ZIP already exists without a matching verified manifest; preserving it: {archive_path}")

            stage_parent = store.state_dir / "staging"
            stage_parent.mkdir(parents=True, exist_ok=True)
            for stale in stage_parent.glob(f"batchzip-{batch_id[:12]}-*"):
                shutil.rmtree(stale, ignore_errors=True)
            stage_dir = Path(tempfile.mkdtemp(prefix=f"batchzip-{batch_id[:12]}-", dir=str(stage_parent)))
            staged_zip = stage_dir / archive_path.name
            try:
                with zipfile.ZipFile(staged_zip, "w", compression=zipfile.ZIP_DEFLATED) as archive:
                    for artifact in artifacts:
                        archive.write(artifact["path"], arcname=artifact["member"])
                self._validate_batch_zip(staged_zip, members)
                archive_record = {
                    "batch_id": batch_id,
                    "status": "publishing",
                    "path": str(archive_path),
                    "size": staged_zip.stat().st_size,
                    "sha256": _sha256_file(staged_zip),
                    "members": [
                        {"unit_id": item["unit_id"], "path": item["path"], "member": item["member"], "sha256": item["sha256"]}
                        for item in artifacts
                    ],
                    "updated": datetime.now(timezone.utc).isoformat(),
                }
                batch["archive"] = archive_record
                store.data["batch"] = batch
                store._write()
                if self._resume_interrupt_hook:
                    self._resume_interrupt_hook("zip_after_staging")
                archive_path.parent.mkdir(parents=True, exist_ok=True)
                try:
                    with staged_zip.open("rb") as source, archive_path.open("xb") as target:
                        shutil.copyfileobj(source, target, length=1024 * 1024)
                        target.flush()
                        os.fsync(target.fileno())
                except FileExistsError as exc:
                    raise ResumeError(f"Batch ZIP appeared concurrently; preserving it: {archive_path}") from exc
                self._validate_batch_zip(archive_path, members)
                if _sha256_file(archive_path) != archive_record["sha256"]:
                    raise ResumeError(f"Published batch ZIP failed verification; preserving it: {archive_path}")
                if self._resume_interrupt_hook:
                    self._resume_interrupt_hook("zip_after_publication")
                archive_record["status"] = "completed"
                archive_record["updated"] = datetime.now(timezone.utc).isoformat()
                store.save_batch_archive(archive_record)
            finally:
                shutil.rmtree(stage_dir, ignore_errors=True)

            return {
                "title": archive_path.stem,
                "pages": sum(int(item.get("pages") or 0) for item in artifacts),
                "time_seconds": round(time.time() - started, 2),
                "size_mb": round(archive_path.stat().st_size / (1024 * 1024), 2),
                "output": str(archive_path),
                "status": "ok",
                "resume_state": "processed",
            }
