#!/usr/bin/env python3
"""Run a small, reproducible Kira model comparison on a Colab GPU.

The input CBZ and every generated image/model weight stay in the runtime. Only
the JSON summary is intended to be copied into the benchmark report.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import time
import urllib.request
import zipfile
from pathlib import Path

import cv2
import numpy as np
import spandrel
import torch
from PIL import Image

from kira.upscaler import MODEL_URLS, MangaUpscaler


MODEL_ARCHIVE_URL = (
    "https://github.com/the-database/MangaJaNai/releases/download/1.0.0/"
    "MangaJaNai_V1_ModelsOnly.zip"
)
MANGA_MODELS = {
    "MangaJaNai_2x_1600p": {
        "filename": "2x_MangaJaNai_1600p_V1_ESRGAN_90k.pth",
        "scale": 2,
        "sha256": "6f5923f812dbc5d6aeed727635a21e74cacddce595afe6135cbd95078f6eee44",
        "license": "CC BY-NC 4.0",
    },
    "MangaJaNai_4x_1600p": {
        "filename": "4x_MangaJaNai_1600p_V1_ESRGAN_70k.pth",
        "scale": 4,
        "sha256": "c126ec8d4b7434d8f6a43d24bec1f56d343104ab8a86b5e01d5d25be6b5244c0",
        "license": "CC BY-NC 4.0",
    },
}
SAMPLES = (
    ("bw_detail", "015.jpg"),
    ("small_text", "012.jpg"),
    ("bw_spread", "006.jpg"),
    ("color_page", "005.jpg"),
    ("color_cover_spread", "003.jpg"),
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prepare_samples(archive_path: Path, work_dir: Path) -> list[dict[str, str]]:
    samples_dir = work_dir / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)
    samples: list[dict[str, str]] = []
    with zipfile.ZipFile(archive_path) as archive:
        members = set(archive.namelist())
        for label, member in SAMPLES:
            if member not in members:
                raise ValueError(f"Required sample page is missing from CBZ: {member}")
            output = samples_dir / f"{label}.jpg"
            output.write_bytes(archive.read(member))
            samples.append({"label": label, "path": str(output), "source": member})

        # The provided chapter contains no source page below 1000 px wide. This
        # controlled proxy makes a low-resolution/JPEG case without claiming it
        # is an authentic old scan.
        source = Image.open(samples_dir / "bw_detail.jpg").convert("RGB")
        source.thumbnail((880, 880), Image.Resampling.LANCZOS)
        low_res = samples_dir / "low_resolution_jpeg_proxy.jpg"
        source.save(low_res, "JPEG", quality=55, optimize=True)
        samples.append(
            {
                "label": "low_resolution_jpeg_proxy",
                "path": str(low_res),
                "source": "derived from 015.jpg; resized to 880px max side, JPEG q55",
            }
        )
    return samples


def extract_manga_weights(work_dir: Path) -> dict[str, Path]:
    archive_path = work_dir / "MangaJaNai_V1_ModelsOnly.zip"
    if not archive_path.exists():
        print(f"Downloading model archive: {MODEL_ARCHIVE_URL}")
        urllib.request.urlretrieve(MODEL_ARCHIVE_URL, archive_path)

    weights_dir = work_dir / "weights"
    weights_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    with zipfile.ZipFile(archive_path) as archive:
        for name, metadata in MANGA_MODELS.items():
            filename = metadata["filename"]
            members = [item for item in archive.namelist() if Path(item).name == filename]
            if len(members) != 1:
                raise ValueError(f"Expected one {filename} in official model archive; got {members}")
            path = weights_dir / filename
            if not path.exists():
                path.write_bytes(archive.read(members[0]))
            actual = sha256_file(path)
            if actual != metadata["sha256"]:
                raise ValueError(f"SHA-256 mismatch for {filename}: {actual}")
            paths[name] = path
    return paths


def model_specs(work_dir: Path) -> list[dict[str, object]]:
    custom_paths = extract_manga_weights(work_dir)
    specs: list[dict[str, object]] = []
    for name in ("RealESRGAN_x4plus_anime_6B", "RealESRGAN_x4plus"):
        entry = MODEL_URLS[name]
        runner = MangaUpscaler(
            model_name=name,
            tile=400,
            half=True,
            grayscale=False,
            max_dimension=2400,
            workers=1,
            smart_upscale_min_dim=0,
        )
        path = runner.download_weights_if_needed()
        specs.append(
            {
                "name": name,
                "scale": int(entry["scale"]),
                "weights_path": path,
                "sha256": sha256_file(path),
                "url": entry["url"],
                "license": "BSD-3-Clause (upstream repository)",
                "runner": runner,
            }
        )
    for name, metadata in MANGA_MODELS.items():
        runner = MangaUpscaler(
            model_name=name,
            scale=int(metadata["scale"]),
            weights_path=custom_paths[name],
            tile=400,
            half=True,
            grayscale=False,
            max_dimension=2400,
            workers=1,
            smart_upscale_min_dim=0,
        )
        specs.append(
            {
                "name": name,
                "scale": int(metadata["scale"]),
                "weights_path": custom_paths[name],
                "sha256": metadata["sha256"],
                "url": MODEL_ARCHIVE_URL,
                "license": metadata["license"],
                "runner": runner,
            }
        )
    return specs


def benchmark(archive_path: Path, output_dir: Path) -> dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    samples = prepare_samples(archive_path, output_dir)
    specs = model_specs(output_dir)
    results: list[dict[str, object]] = []

    for spec in specs:
        runner = spec["runner"]
        assert isinstance(runner, MangaUpscaler)
        print(f"\nLoading {spec['name']} ({spec['scale']}x), tile=400, half=True")
        runner._load_model()
        if runner.active_backend == "fallback":
            raise RuntimeError(f"{spec['name']} loaded only the Lanczos fallback")

        # Exclude model loading and one warm-up page from inference timing.
        warmup = Path(samples[0]["path"])
        runner._upscale_page(warmup, output_dir / "warmup" / f"{spec['name']}.png")
        torch.cuda.synchronize()

        for grayscale in (False, True):
            runner.grayscale = grayscale
            run_dir = output_dir / "outputs" / str(spec["name"]) / (
                "grayscale" if grayscale else "color"
            )
            free_before, total_memory = torch.cuda.mem_get_info()
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            started = time.perf_counter()
            outputs = runner.upscale_batch(
                [Path(sample["path"]) for sample in samples], run_dir
            )
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - started
            free_after, _ = torch.cuda.mem_get_info()
            if runner.active_backend == "fallback" or len(outputs) != len(samples):
                raise RuntimeError(f"Invalid benchmark result for {spec['name']}")
            results.append(
                {
                    "model": spec["name"],
                    "scale": spec["scale"],
                    "grayscale": grayscale,
                    "pages": len(outputs),
                    "seconds_total": round(elapsed, 3),
                    "seconds_per_page": round(elapsed / len(outputs), 3),
                    "projection_200_pages_seconds": round(elapsed / len(outputs) * 200, 1),
                    "peak_vram_allocated_mib": round(
                        torch.cuda.max_memory_allocated() / 1024**2, 1
                    ),
                    "peak_vram_reserved_mib": round(
                        torch.cuda.max_memory_reserved() / 1024**2, 1
                    ),
                    "free_vram_before_mib": round(free_before / 1024**2, 1),
                    "free_vram_after_mib": round(free_after / 1024**2, 1),
                    "gpu_total_memory_mib": round(total_memory / 1024**2, 1),
                    "active_backend": runner.active_backend,
                }
            )

    report = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "spandrel": getattr(spandrel, "__version__", "unknown"),
        "gpu": torch.cuda.get_device_name(0),
        "gpu_total_memory_mib": round(
            torch.cuda.get_device_properties(0).total_memory / 1024**2, 1
        ),
        "tile": 400,
        "half": True,
        "max_dimension": 2400,
        "samples": samples,
        "models": [
            {
                key: str(value) if isinstance(value, Path) else value
                for key, value in spec.items()
                if key != "runner"
            }
            for spec in specs
        ],
        "runs": results,
        "note": (
            "The low-resolution/JPEG sample is a synthetic proxy derived from a local "
            "page; it is not an authentic old scan. Review output images before drawing "
            "visual-quality conclusions."
        ),
    }
    report_path = output_dir / "benchmark_results.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved results: {report_path}")
    print(json.dumps(results, indent=2))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_cbz", type=Path)
    parser.add_argument("--output", type=Path, default=Path("/content/kira-benchmark"))
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable; select a Colab T4 GPU runtime first.")
    benchmark(args.input_cbz, args.output)


if __name__ == "__main__":
    main()
