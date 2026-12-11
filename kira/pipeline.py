import os
import re
import shutil
import tempfile
import time
import hashlib
import importlib.metadata
import json
from contextlib import nullcontext
from pathlib import Path
from typing import Dict, List, Optional, Union


from kira.canvas import CanvasConfig
from kira.converter import KindleConverter
from kira.extractor import MangaExtractor
from kira.upscaler import MangaUpscaler
from kira.utils import (
    SUPPORTED_ARCHIVE_EXTS,
    get_image_files,
    get_safe_temp_dir,
    is_colab,
    resolve_google_drive_path,
)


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
        # Pipeline options
        keep_extracted: bool = False,
        keep_upscaled_cbz: bool = True,
        verbose: bool = False,
        workers: int = 2,
    ):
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

        self.keep_extracted = keep_extracted
        self.keep_upscaled_cbz = keep_upscaled_cbz
        self.last_failures: List[Dict[str, str]] = []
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
        }
        return config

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

        if resume:
            from kira.resume import ResumeManifest, input_fingerprint

            source_path = resolve_google_drive_path(str(_resume_source or input_path))
            label = _resume_key or str(input_path)
            fingerprint = _resume_identity or input_fingerprint(
                source_path, extra=input_path if source_path != input_path else None
            )
            store = ResumeManifest(out_dir)

            # Chapter bundles are expanded to volume-level checkpoint units. Their
            # intermediate CBZs are regenerated after a runtime loss and are not
            # treated as durable page checkpoints.
            if input_path.is_file() and input_path.suffix.lower() in SUPPORTED_ARCHIVE_EXTS:
                from kira.merger import VolumeMerger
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
                    nested_items = [
                        child for child in extracted_path.iterdir()
                        if (child.is_file() and child.suffix.lower() in SUPPORTED_ARCHIVE_EXTS)
                        or (child.is_dir() and get_image_files(child, recursive=False))
                    ]
                    if not get_image_files(extracted_path, recursive=False) and len(nested_items) >= 2:
                        merger = VolumeMerger()
                        volume_files = merger.merge_all_volumes(
                            extracted_path, probe_root / "merged_volumes", mapping=saved_mapping
                        )
                        if volume_files:
                            plan_by_output = {plan["output"]: plan for plan in merger.last_plan}
                            volume_units = []
                            for volume_file in volume_files:
                                label = f"{input_path.resolve()}::{volume_file.stem}"
                                volume_units.append({
                                    "id": store.unit_id(label),
                                    "label": label,
                                    "volume_plan": plan_by_output.get(volume_file.stem, {}),
                                })
                            store.set_batch({
                                "input_root": str(input_path.resolve()),
                                "output_root": str(out_dir.resolve()),
                                "config": self._resume_config_fingerprint(),
                                "config_snapshot": self._resume_config_snapshot(),
                                "source_signature": source_signature,
                                "grouping_mapping": merger.last_mapping,
                                "grouping_plan": merger.last_plan,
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
                                ))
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
                    result = self.process_item(input_path, staging_output, temp_dir=temp_dir)
                    result["requested_format"] = self.converter.output_format
                    return result

                return store.process_unit(
                    item_id=item_id,
                    label=label,
                    source_fingerprint=fingerprint,
                    config_fingerprint=self._resume_config_fingerprint(),
                    config_snapshot=self._resume_config_snapshot(),
                    stage_dir=stage_dir,
                    process=run_staged,
                    interrupt_hook=self._resume_interrupt_hook,
                )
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
            nested_items = [
                f for f in extracted_path.iterdir()
                if (f.is_file() and f.suffix.lower() in SUPPORTED_ARCHIVE_EXTS) or
                   (f.is_dir() and get_image_files(f, recursive=False))
            ]
            has_direct_images = bool(get_image_files(extracted_path, recursive=False))

            if not has_direct_images and len(nested_items) >= 2:
                print(f"[Kira Pipeline] '{input_path.name}' is a chapter bundle ({len(nested_items)} chapters). Auto-merging into official volumes...")
                from kira.merger import VolumeMerger
                merger = VolumeMerger()
                merged_vols_dir = work_dir / "merged_volumes"
                volume_files = merger.merge_all_volumes(extracted_path, merged_vols_dir)
                last_stat = {}
                for vol_idx, vol_file in enumerate(volume_files, 1):
                    print(f"\n[Kira Pipeline] Processing Auto-Merged Volume [{vol_idx}/{len(volume_files)}]: {vol_file.name}")
                    last_stat = self.process_item(vol_file, out_dir)
                return last_stat

            page_count = len(raw_images)
            print(f"[Kira Pipeline] Extracted {page_count} pages.")

            # 2. Upscale
            upscaled_images = self.upscaler.upscale_batch(raw_images, upscaled_dir)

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
    ) -> List[Dict[str, Union[str, Path, int, float]]]:
        """
        Process all manga archives or image folders inside an input directory.
        """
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

        from kira.utils import natural_sort_filenames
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

        # Check if the folder contains loose chapters that should be merged into volumes first
        is_chapters = any(re.search(r"(?:ch|chapter|cap|c)[\s_\-\.]*\d+", item.name, re.IGNORECASE) for item in items_to_process)
        grouped_chapters = False
        grouping_mapping = None
        grouping_plan = []
        if is_chapters and len(items_to_process) >= 2:
            print(f"\n[Kira Pipeline] Detected {len(items_to_process)} chapter files in {in_path}. Auto-merging into official volumes with covers & metadata...")
            from kira.merger import VolumeMerger
            merger = VolumeMerger()
            merged_vols_dir = get_safe_temp_dir("auto_merged_vols")
            volume_files = merger.merge_all_volumes(in_path, merged_vols_dir, mapping=saved_mapping)
            if volume_files:
                items_to_process = volume_files
                grouped_chapters = True
                grouping_mapping = merger.last_mapping
                grouping_plan = merger.last_plan

        if resume:
            from kira.resume import ResumeManifest
            units = []
            plan_by_output = {plan["output"]: plan for plan in grouping_plan}
            for item in items_to_process:
                label = f"{in_path.resolve()}::{item.stem}" if grouped_chapters else str(item.resolve())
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
                    if resume:
                        stat = self.process_item(
                            item,
                            out_path,
                            resume=True,
                            _resume_key=(f"{in_path.resolve()}::{item.stem}" if grouped_chapters else str(item.resolve())),
                            _resume_identity=(
                                {"source": source_signature, "volume": plan_by_output.get(item.stem, {})}
                                if grouped_chapters else None
                            ),
                        )
                    else:
                        stat = self.process_item(item, out_path)
                    if stat:
                        results.append(stat)
                except Exception as e:
                    print(f"[Kira Pipeline Error] Failed to process '{item.name}': {e}")
                    self.last_failures.append({"item": str(item), "error": str(e)})

        return results
