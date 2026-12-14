import inspect
import os
import re
import shutil
import tempfile
import time
import hashlib
import importlib.metadata
import json
import zipfile
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union


from kira.canvas import CanvasConfig
from kira.converter import KindleConverter
from kira.extractor import MangaExtractor
from kira.upscaler import MangaUpscaler
from kira.utils import (
    SUPPORTED_ARCHIVE_EXTS,
    get_image_files,
    get_safe_temp_dir,
    is_colab,
    natural_sort_filenames,
    resolve_google_drive_path,
)

VALID_AUTO_MERGE_MODES = ("official", "chunks", "off_chapters", "off_single")


class MangaPipeline:
    """End-to-end processing pipeline for upscaling manga with Real-ESRGAN and converting for Kindle e-readers."""

    def __init__(
        self,
        # Upscaler params
        model_name: str = 'RealESRGAN_x4plus_anime_6B',
        scale: int = 4,
        tile: int = 400,
        half: Optional[bool] = None,
        device: Optional[str] = None,
        grayscale: bool = False,
        max_dimension: Optional[int] = 2400,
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
    ):
        if auto_merge_mode not in VALID_AUTO_MERGE_MODES:
            raise ValueError(
                f"Invalid auto_merge_mode {auto_merge_mode!r}. Expected one of {VALID_AUTO_MERGE_MODES}."
            )
        if isinstance(chapters_per_volume, bool) or not isinstance(chapters_per_volume, int) or chapters_per_volume < 0:
            raise ValueError(f"chapters_per_volume must be a non-negative integer, got {chapters_per_volume!r}.")
        if auto_merge_mode == "chunks" and chapters_per_volume <= 0:
            raise ValueError("chapters_per_volume must be > 0 when auto_merge_mode='chunks'.")

        self.upscaler = MangaUpscaler(
            model_name=model_name,
            scale=scale,
            tile=tile,
            half=half,
            device=device,
            grayscale=grayscale,
            max_dimension=max_dimension,
            verbose=verbose,
            workers=workers,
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
        self.volume_mapping = volume_mapping
        self.chapters_per_volume = chapters_per_volume
        self.allow_estimated_fallback = bool(allow_estimated_fallback)
        self.keep_extracted = keep_extracted
        self.keep_upscaled_cbz = keep_upscaled_cbz
        self.last_failures: List[Dict[str, str]] = []
        self._last_item_results: List[Dict[str, Union[str, Path, int, float]]] = []
        # Tests may inject a deterministic interruption at a durable boundary.
        self._resume_interrupt_hook = None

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

    def _merge_chapters_dir(
        self,
        chapters_dir: Path,
        merged_vols_dir: Path,
        *,
        mapping_override: Optional[Any] = None,
        manga_title: Optional[str] = None,
    ) -> Tuple[List[Path], Optional[Dict[int, List[int]]], List[Dict[str, Any]]]:
        from kira.merger import VolumeMerger

        merger = VolumeMerger(manga_title=manga_title)
        mapping = mapping_override if mapping_override is not None else self._resolved_volume_mapping()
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

        volume_files = merger.merge_all_volumes(chapters_dir, merged_vols_dir, **kwargs)
        if not volume_files:
            display_title = merger.manga_title or manga_title or chapters_dir.name
            raise RuntimeError(
                f"Auto-merge failed for '{display_title}': 0 volumes were produced in "
                f"auto_merge_mode='{self.auto_merge_mode}'. Configure --volume-mapping, "
                "--chapters-per-volume, --allow-estimated-fallback, or --auto-merge-mode "
                "(chunks / off_chapters / off_single)."
            )
        return volume_files, merger.last_mapping, merger.last_plan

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
    ) -> Dict[str, Union[str, Path, int, float]]:
        """
        Process a single manga archive or image directory.

        Steps:
            1. Extract pages (CBZ, ZIP, CBR, RAR, or directory)
            2. Upscale images with Real-ESRGAN
            3. Convert upscaled images to Kindle format (EPUB/MOBI/AZW3) via KCC
        """
        input_path = resolve_google_drive_path(str(input_item))
        out_dir = resolve_google_drive_path(str(output_dir))
        out_dir.mkdir(parents=True, exist_ok=True)
        if _allow_bundle_expansion:
            self._last_item_results = []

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
            ):
                previous_batch = store.data.get("batch") or {}
                source_signature = input_fingerprint(input_path)
                saved_mapping = None
                if (
                    previous_batch.get("input_root") == str(input_path.resolve())
                    and previous_batch.get("source_signature") == source_signature
                ):
                    saved_mapping = previous_batch.get("grouping_mapping")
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
                                chapter_units.append({
                                    "id": store.unit_id(ch_label),
                                    "label": ch_label,
                                })
                            store.set_batch({
                                "input_root": str(input_path.resolve()),
                                "output_root": str(out_dir.resolve()),
                                "config": self._resume_config_fingerprint(),
                                "config_snapshot": self._resume_config_snapshot(),
                                "source_signature": source_signature,
                                "units": chapter_units,
                                "updated": time.time(),
                            })
                            results = []
                            for chapter_item in nested_items:
                                results.append(self.process_item(
                                    chapter_item,
                                    out_dir,
                                    temp_dir=temp_dir,
                                    resume=True,
                                    _resume_key=f"{input_path.resolve()}::{chapter_item.stem}",
                                    _resume_identity={
                                        "source": source_signature,
                                        "chapter": chapter_item.name,
                                    },
                                    _allow_bundle_expansion=False,
                                ))
                            self._last_item_results = results
                            return results[-1]

                        bundle_title = self._derive_bundle_title(input_path)
                        volume_files, last_mapping, last_plan = self._merge_chapters_dir(
                            extracted_path,
                            probe_root / "merged_volumes",
                            mapping_override=saved_mapping,
                            manga_title=bundle_title,
                        )
                        plan_by_output = {plan["output"]: plan for plan in last_plan}
                        volume_units = []
                        for volume_file in volume_files:
                            vol_label = f"{input_path.resolve()}::{volume_file.stem}"
                            volume_units.append({
                                "id": store.unit_id(vol_label),
                                "label": vol_label,
                                "volume_plan": plan_by_output.get(volume_file.stem, {}),
                            })
                        store.set_batch({
                            "input_root": str(input_path.resolve()),
                            "output_root": str(out_dir.resolve()),
                            "config": self._resume_config_fingerprint(),
                            "config_snapshot": self._resume_config_snapshot(),
                            "source_signature": source_signature,
                            "grouping_mapping": last_mapping,
                            "grouping_plan": last_plan,
                            "units": volume_units,
                            "updated": time.time(),
                        })
                        results = []
                        for volume_file in volume_files:
                            volume_plan = plan_by_output.get(volume_file.stem, {})
                            results.append(self.process_item(
                                volume_file,
                                out_dir,
                                temp_dir=temp_dir,
                                resume=True,
                                _resume_key=f"{input_path.resolve()}::{volume_file.stem}",
                                _resume_identity={
                                    "source": source_signature,
                                    "volume": volume_plan,
                                },
                                _allow_bundle_expansion=False,
                            ))
                        self._last_item_results = results
                        return results[-1]
                finally:
                    shutil.rmtree(probe_root, ignore_errors=True)

            if _resume_key is None and _resume_source is None:
                store.set_batch({
                    "input_root": str(input_path.resolve()),
                    "output_root": str(out_dir.resolve()),
                    "config": self._resume_config_fingerprint(),
                    "config_snapshot": self._resume_config_snapshot(),
                    "source_signature": input_fingerprint(source_path),
                    "units": [{"id": store.unit_id(label), "label": label}],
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
                )
                if _allow_bundle_expansion:
                    self._last_item_results = [stat]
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
        extracted_dir = work_dir / "extracted"
        upscaled_dir = work_dir / "upscaled"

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
                    expanded_stats = []
                    for ch_idx, ch_item in enumerate(nested_items, 1):
                        print(f"\n[Kira Pipeline] Processing Chapter [{ch_idx}/{len(nested_items)}]: {ch_item.name}")
                        expanded_stats.append(self.process_item(
                            ch_item,
                            out_dir,
                            temp_dir=temp_dir,
                            _allow_bundle_expansion=False,
                        ))
                    self._last_item_results = expanded_stats
                    return expanded_stats[-1]

                if self.auto_merge_mode == "off_single":
                    print(f"[Kira Pipeline] '{input_path.name}' is a chapter bundle ({len(nested_items)} chapters). Combining into a single book (off_single)...")
                    raw_images = self._combine_chapter_items_to_dir(nested_items, work_dir / "combined_pages")
                else:
                    print(f"[Kira Pipeline] '{input_path.name}' is a chapter bundle ({len(nested_items)} chapters). Grouping volumes (mode={self.auto_merge_mode})...")
                    bundle_title = self._derive_bundle_title(input_path)
                    merged_vols_dir = work_dir / "merged_volumes"
                    volume_files, _, _ = self._merge_chapters_dir(
                        extracted_path,
                        merged_vols_dir,
                        manga_title=bundle_title,
                    )
                    expanded_stats = []
                    for vol_idx, vol_file in enumerate(volume_files, 1):
                        print(f"\n[Kira Pipeline] Processing Grouped Volume [{vol_idx}/{len(volume_files)}]: {vol_file.name}")
                        expanded_stats.append(self.process_item(
                            vol_file,
                            out_dir,
                            temp_dir=temp_dir,
                            _allow_bundle_expansion=False,
                        ))
                    self._last_item_results = expanded_stats
                    return expanded_stats[-1]

            page_count = len(raw_images)
            print(f"[Kira Pipeline] Extracted {page_count} pages.")

            # 2. Upscale
            self.upscaler.upscale_batch(raw_images, upscaled_dir)
            comic_info = extracted_path / "ComicInfo.xml"
            if not comic_info.is_file():
                comic_info = min(
                    (path for path in extracted_path.iterdir()
                     if path.name.casefold() == "comicinfo.xml" and path.is_file()),
                    default=None,
                )
            if comic_info is not None:
                shutil.copy2(comic_info, upscaled_dir / "ComicInfo.xml")

            # Option to output upscaled CBZ alongside Kindle file
            if self.keep_upscaled_cbz and self.converter.output_format != 'CBZ':
                upscaled_cbz_dir = out_dir / "upscaled_cbz"
                upscaled_cbz_dir.mkdir(parents=True, exist_ok=True)
                from kira.utils import create_cbz_archive
                create_cbz_archive(upscaled_dir, upscaled_cbz_dir / f"{input_path.stem}_upscaled.cbz")

            # 3. Kindle Convert
            kindle_output_file = self.converter.convert(
                input_path=upscaled_dir,
                output_dir=out_dir,
                title=input_path.stem
            )
            used_fallback = getattr(self.converter, 'last_fallback', False)
            if used_fallback:
                print("[Kira Pipeline Warning] KCC conversion failed or unavailable; output is a plain CBZ (not Kindle-adapted).")

            elapsed = time.time() - start_time
            file_size_mb = kindle_output_file.stat().st_size / (1024 * 1024) if kindle_output_file.exists() and kindle_output_file.is_file() else 0.0

            stats = {
                'title': input_path.stem,
                'input': str(input_path),
                'output': str(kindle_output_file),
                'pages': page_count,
                'time_seconds': round(elapsed, 2),
                'size_mb': round(file_size_mb, 2),
                'status': 'fallback' if used_fallback else 'ok'
            }

            if _allow_bundle_expansion:
                self._last_item_results = [stats]
            print(f"[Kira Pipeline] Completed '{input_path.stem}' in {elapsed:.1f}s -> {kindle_output_file.name} ({file_size_mb:.2f} MB)")
            return stats

        finally:
            # Clean up temporary work directory
            if not self.keep_extracted and work_dir.exists():
                shutil.rmtree(work_dir, ignore_errors=True)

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
        resume = resume or zip_batch
        in_path = resolve_google_drive_path(str(input_dir))
        out_path = resolve_google_drive_path(str(output_dir))
        out_path.mkdir(parents=True, exist_ok=True)
        self.last_failures = []

        if not in_path.exists():
            raise FileNotFoundError(f"Input directory not found: {in_path}")

        # Scan for supported archives or subdirectories
        items_to_process = []
        for entry in in_path.iterdir():
            if entry.is_file() and entry.suffix.lower() in SUPPORTED_ARCHIVE_EXTS:
                items_to_process.append(entry)
            elif entry.is_dir() and get_image_files(entry, recursive=False):
                items_to_process.append(entry)

        items_to_process = natural_sort_filenames(items_to_process)

        if not items_to_process:
            print(f"[Kira Pipeline Warning] No manga archives or image folders found in {in_path}")
            return []

        store = None
        source_signature = None
        saved_mapping = None
        if resume:
            from kira.resume import ResumeManifest, input_fingerprint
            store = ResumeManifest(out_path)
            source_signature = input_fingerprint(in_path)
            previous_batch = store.data.get("batch") or {}
            if (
                previous_batch.get("input_root") == str(in_path.resolve())
                and previous_batch.get("source_signature") == source_signature
            ):
                saved_mapping = previous_batch.get("grouping_mapping")

        # Check if the folder contains loose chapters that should be merged/combined
        is_chapters = any(re.search(r"(?:ch|chapter|cap|c)[\s_\-\.]*\d+", item.name, re.IGNORECASE) for item in items_to_process)
        grouped_chapters = False
        grouping_mapping = None
        grouping_plan = []
        temp_dirs_to_clean: List[Path] = []

        try:
            if len(items_to_process) >= 2 and (is_chapters or self.auto_merge_mode in ("chunks", "off_single")):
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
                        volume_files, grouping_mapping, grouping_plan = self._merge_chapters_dir(
                            in_path,
                            merged_vols_dir,
                            mapping_override=saved_mapping,
                        )
                    except Exception as exc:
                        print(f"[Kira Pipeline Error] {exc}")
                        self.last_failures.append({"item": str(in_path), "error": str(exc)})
                        return []
                    items_to_process = volume_files
                    grouped_chapters = True

            if resume:
                units = []
                plan_by_output = {plan["output"]: plan for plan in grouping_plan}
                for item in items_to_process:
                    if grouped_chapters or self.auto_merge_mode == "off_single":
                        label = f"{in_path.resolve()}::{item.stem}"
                    else:
                        label = str(item.resolve())
                    unit = {"id": store.unit_id(label), "label": label}
                    if grouped_chapters:
                        unit["volume_plan"] = plan_by_output.get(item.stem, {})
                    units.append(unit)
                batch_snapshot = {
                    "input_root": str(in_path.resolve()),
                    "output_root": str(out_path.resolve()),
                    "config": self._resume_config_fingerprint(),
                    "config_snapshot": self._resume_config_snapshot(),
                    "source_signature": source_signature,
                    "grouping_mapping": grouping_mapping,
                    "grouping_plan": grouping_plan,
                    "units": units,
                    "updated": time.time(),
                }
            else:
                store = None
                batch_snapshot = None

            print(f"\n==================================================")
            print(f" Kira Manga Pipeline - Batch Processing ({len(items_to_process)} items)")
            print(f" Input:  {in_path}")
            print(f" Output: {out_path}")
            print(f" Device: {self.upscaler.device_str} | Model: {self.upscaler.model_name}")
            print(f" Target: Kindle ({self.converter.profile}) -> {self.converter.output_format}")
            print(f"==================================================\n")

            results = []
            run_lock = store.locked() if store is not None else nullcontext()
            with run_lock:
                if store is not None:
                    store.set_batch(batch_snapshot)
                for idx, item in enumerate(items_to_process, 1):
                    print(f"\n--- Processing Item [{idx}/{len(items_to_process)}]: {item.name} ---")
                    try:
                        self._last_item_results = []
                        if resume:
                            is_virtual = grouped_chapters or self.auto_merge_mode == "off_single"
                            stat = self.process_item(
                                item,
                                out_path,
                                resume=True,
                                _resume_key=(f"{in_path.resolve()}::{item.stem}" if is_virtual else str(item.resolve())),
                                _resume_identity=(
                                    {"source": source_signature, "volume": plan_by_output.get(item.stem, {})}
                                    if grouped_chapters else (source_signature if self.auto_merge_mode == "off_single" else None)
                                ),
                            )
                        else:
                            stat = self.process_item(item, out_path)
                        if self._last_item_results:
                            results.extend(self._last_item_results)
                        elif stat:
                            results.append(stat)
                    except Exception as e:
                        print(f"[Kira Pipeline Error] Failed to process '{item.name}': {e}")
                        self.last_failures.append({"item": str(item), "error": str(e)})
                if zip_batch and not self.last_failures:
                    results.append(self.create_batch_zip(out_path))

            return results
        finally:
            for temp_path in temp_dirs_to_clean:
                shutil.rmtree(temp_path, ignore_errors=True)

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

    def create_batch_zip(self, output_dir: Union[str, Path]) -> Dict[str, Union[str, Path, int, float]]:
        """Package only verified final artifacts from a fully completed batch."""
        from datetime import datetime, timezone
        from kira.resume import ResumeError, ResumeManifest, _sha256_file, validate_artifact

        started = time.time()
        out_dir = resolve_google_drive_path(str(output_dir))
        store = ResumeManifest(out_dir)
        with store.locked():
            batch = store.data.get("batch")
            if not isinstance(batch, dict) or not batch.get("id"):
                raise ResumeError("No resumable batch plan exists; run with --resume or --zip-batch")
            units = batch.get("units")
            if not isinstance(units, list) or not units:
                raise ResumeError("Current batch has no planned volume artifacts")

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
                primary = [artifact for artifact in record.get("artifacts", []) if artifact.get("kind") == "primary"]
                if len(primary) != 1:
                    raise ResumeError(f"Batch item has no unique primary artifact: {unit.get('label', item_id)}")
                artifact = primary[0]
                path = Path(artifact["path"])
                actual = validate_artifact(path, artifact.get("pages"))
                if actual["sha256"] != artifact["sha256"] or actual["size"] != artifact["size"]:
                    raise ResumeError(f"Batch artifact changed after completion; preserving it: {path}")
                member = path.name
                if Path(member).name != member or member in {"", ".", ".."} or "/" in member or "\\" in member:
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
