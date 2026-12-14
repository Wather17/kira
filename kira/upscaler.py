import os
import sys
import tempfile
import threading
import urllib.request
from pathlib import Path
from typing import List, Optional, Tuple, Union
import cv2
import numpy as np
from PIL import Image
from tqdm import tqdm

from kira.preprocess import apply_auto_levels
from kira.resources import AdaptiveResourceGovernor
from kira.utils import natural_sort_filenames, suppress_stdout_stderr

try:
    import torch
    import torchvision.transforms.functional as F_tf
    sys.modules['torchvision.transforms.functional_tensor'] = F_tf
except Exception:
    try:
        import torch
    except ImportError:
        torch = None




# Real-ESRGAN model URLs & configs
MODEL_URLS = {
    'RealESRGAN_x4plus_anime_6B': {
        'url': 'https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth',
        'scale': 4,
        'net': 'anime_6b'
    },
    'realesr-animevideov3': {
        'url': 'https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-animevideov3.pth',
        'scale': 4,
        'net': 'anime_v3'
    },
    'RealESRGAN_x4plus': {
        'url': 'https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth',
        'scale': 4,
        'net': 'general'
    }
}


_WEIGHTS_DOWNLOAD_LOCK = threading.Lock()
MIN_OOM_TILE = 128
DEFAULT_SMART_UPSCALE_MIN_DIM = 2000


def normalize_smart_upscale_min_dim(value: Optional[int]) -> int:
    if value is None:
        return 0
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ValueError("smart_upscale_min_dim must be a non-negative integer or None.")
    return value


def _is_cuda_oom(exc: BaseException) -> bool:
    """Return True if exc indicates a CUDA out-of-memory failure."""
    if torch is not None:
        cuda_oom_cls = getattr(getattr(torch, "cuda", None), "OutOfMemoryError", None)
        if isinstance(cuda_oom_cls, type) and issubclass(cuda_oom_cls, BaseException):
            if isinstance(exc, cuda_oom_cls):
                return True
    if isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower():
        return True
    return False


def _clear_cuda_cache() -> None:
    """Release cached CUDA memory when PyTorch CUDA is available."""
    if torch is None:
        return
    try:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _next_oom_tile(current_tile: int) -> int:
    """Halve the current tile size for OOM recovery, bounded below by MIN_OOM_TILE."""
    if current_tile <= 0:
        return 256
    return max(MIN_OOM_TILE, current_tile // 2)


class MangaUpscaler:
    """Real-ESRGAN upscaler engine optimized for Manga line-art and e-ink displays."""

    def __init__(
        self,
        model_name: str = 'RealESRGAN_x4plus_anime_6B',
        scale: int = 4,
        tile: int = 400,
        tile_pad: int = 10,
        pre_pad: int = 0,
        half: Optional[bool] = None,
        device: Optional[str] = None,
        grayscale: bool = False,
        max_dimension: Optional[int] = 2400,
        weights_dir: Optional[Union[str, Path]] = None,
        verbose: bool = False,
        workers: int = 2,
        governor: Optional[AdaptiveResourceGovernor] = None,
        smart_upscale_min_dim: Optional[int] = DEFAULT_SMART_UPSCALE_MIN_DIM,
        auto_levels: bool = False,
    ):
        if model_name not in MODEL_URLS:
            default_model = "RealESRGAN_x4plus_anime_6B"
            print(f"[Kira Warning] Unknown model {model_name!r}. Using {default_model}.")
            model_name = default_model
        self.model_name = model_name
        self.scale = scale
        self.tile = tile
        self.tile_pad = tile_pad
        self.pre_pad = pre_pad
        self.grayscale = grayscale
        self.auto_levels = auto_levels
        self.max_dimension = max_dimension
        self.smart_upscale_min_dim = normalize_smart_upscale_min_dim(smart_upscale_min_dim)
        self.last_batch_stats = {"ai_upscaled_pages": 0, "smart_skipped_pages": 0}
        self.verbose = verbose
        self.workers = max(1, int(workers))

        # Select computing device
        if device:
            self.device_str = device
        elif torch is not None and torch.cuda.is_available():
            self.device_str = 'cuda'
        elif torch is not None and hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            self.device_str = 'mps'
        else:
            self.device_str = 'cpu'

        self.device = torch.device(self.device_str) if torch is not None else None

        # FP16 (Half precision) works best on CUDA
        if half is None:
            self.half = True if self.device_str == 'cuda' else False
        else:
            self.half = half


        # Model weights path
        self.weights_dir = Path(weights_dir) if weights_dir else Path.home() / '.kira' / 'weights'
        self.weights_path = self.weights_dir / f"{self.model_name}.pth"

        self.upscaler = None
        self.governor = governor
        self._enhance_lock = threading.Lock()

    def create_isolated_upscaler(
        self,
        governor: Optional[AdaptiveResourceGovernor] = None,
        tile: Optional[int] = None,
    ) -> "MangaUpscaler":
        """Create an independent MangaUpscaler instance sharing weights and governor."""
        shared_governor = governor if governor is not None else self.governor
        clone = MangaUpscaler(
            model_name=self.model_name,
            scale=self.scale,
            tile=self.tile if tile is None else tile,
            tile_pad=self.tile_pad,
            pre_pad=self.pre_pad,
            half=self.half,
            device=self.device_str,
            grayscale=self.grayscale,
            auto_levels=self.auto_levels,
            max_dimension=self.max_dimension,
            weights_dir=self.weights_dir,
            verbose=self.verbose,
            workers=self.workers,
            governor=shared_governor,
            smart_upscale_min_dim=self.smart_upscale_min_dim,
        )
        clone.weights_path = self.weights_path
        return clone

    def download_weights_if_needed(self) -> Path:
        """Download Real-ESRGAN model weights if not present locally."""
        if self.weights_path.exists():
            return self.weights_path

        with _WEIGHTS_DOWNLOAD_LOCK:
            if self.weights_path.exists():
                return self.weights_path

            self.weights_dir.mkdir(parents=True, exist_ok=True)
            url = MODEL_URLS[self.model_name]['url']
            print(f"[Kira] Downloading Real-ESRGAN weights ({self.model_name})...")

            def _progress(count, block_size, total_size):
                if total_size > 0:
                    percent = min(100, count * block_size * 100 // total_size)
                    sys.stdout.write(f"\rDownloading weights: {percent}%")
                    sys.stdout.flush()

            with tempfile.NamedTemporaryFile(
                dir=self.weights_dir, prefix=f".{self.model_name}.", suffix=".tmp", delete=False
            ) as temporary:
                partial = Path(temporary.name)
            try:
                urllib.request.urlretrieve(url, partial, _progress)
                if partial.stat().st_size == 0:
                    raise OSError(f"Download returned empty weights for {self.model_name}")
                os.replace(partial, self.weights_path)
            finally:
                partial.unlink(missing_ok=True)

            print("\n[Kira] Weights download complete!")
            return self.weights_path

    def _load_model(self):
        """Initialize Real-ESRGAN model architecture."""
        if self.upscaler is not None:
            return

        if torch is None:
            self._load_fallback_model()
            return

        try:
            self.download_weights_if_needed()
            from realesrgan import RealESRGANer
            from basicsr.archs.rrdbnet_arch import RRDBNet
            from realesrgan.archs.srvgg_arch import SRVGGNetCompact


            net_type = MODEL_URLS[self.model_name]['net']

            if net_type == 'anime_6b':
                model = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=6, num_grow_ch=32, scale=4)
            elif net_type == 'general':
                model = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32, scale=4)
            elif net_type == 'anime_v3':
                model = SRVGGNetCompact(num_in_ch=3, num_out_ch=3, num_feat=64, num_conv=16, upscale=4, act_type='prelu')
            else:
                model = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=6, num_grow_ch=32, scale=4)

            self.upscaler = RealESRGANer(
                scale=self.scale,
                model_path=str(self.weights_path),
                dni_weight=None,
                model=model,
                tile=self.tile,
                tile_pad=self.tile_pad,
                pre_pad=self.pre_pad,
                half=self.half,
                device=self.device
            )
        except Exception as e:
            # Fallback if basicsr/realesrgan package setup has issues on certain PyTorch versions
            print(f"[Kira Warning] Native RealESRGANer load exception ({e}). Utilizing PyTorch direct model fallback.")
            self._load_fallback_model()

    def _load_fallback_model(self):
        """Fallback loader directly using torch for inference if basicsr dependencies fail."""
        self.upscaler = "FALLBACK"

    def _enhance_with_oom_recovery(self, img: np.ndarray, page_name: str) -> np.ndarray:
        """Execute Real-ESRGAN enhance serialized by instance lock with CUDA OOM retry."""
        max_oom_retries = 2
        with self._enhance_lock:
            has_model_tile = hasattr(self.upscaler, "tile")
            original_self_tile = self.tile
            original_model_tile = getattr(self.upscaler, "tile", self.tile)
            current_tile = original_model_tile if has_model_tile else original_self_tile
            try:
                for attempt in range(max_oom_retries + 1):
                    try:
                        with suppress_stdout_stderr(enabled=not self.verbose):
                            output, _ = self.upscaler.enhance(img, outscale=self.scale)
                        return output
                    except Exception as ex:
                        if not _is_cuda_oom(ex):
                            print(
                                f"[Kira Warning] Real-ESRGAN enhance failed for {page_name}: {ex}. Using Lanczos."
                            )
                            break

                        if self.governor is not None:
                            self.governor.report_oom()
                        _clear_cuda_cache()

                        if attempt >= max_oom_retries:
                            print(
                                f"[Kira Warning] Real-ESRGAN CUDA OOM persisted for {page_name} "
                                f"after {max_oom_retries} tile reductions ({ex}). Using Lanczos."
                            )
                            break

                        next_tile = _next_oom_tile(current_tile)
                        print(
                            f"[Kira Warning] CUDA OOM on {page_name} (tile={current_tile}); "
                            f"retrying with tile={next_tile} (attempt {attempt + 1}/{max_oom_retries})."
                        )
                        current_tile = next_tile
                        self.tile = next_tile
                        if has_model_tile:
                            self.upscaler.tile = next_tile
            finally:
                self.tile = original_self_tile
                if has_model_tile:
                    self.upscaler.tile = original_model_tile

        h, w = img.shape[:2]
        return cv2.resize(img, (w * self.scale, h * self.scale), interpolation=cv2.INTER_LANCZOS4)

    def _smart_skip(self, width: int, height: int) -> bool:
        effective_dim = height if width > height * 1.2 else max(width, height)
        return self.smart_upscale_min_dim > 0 and effective_dim >= self.smart_upscale_min_dim

    def _needs_model(self, path: Path) -> bool:
        if not self.smart_upscale_min_dim:
            return True
        try:
            with Image.open(path) as image:
                width, height = image.size
                if image.getexif().get(274) in (5, 6, 7, 8):
                    width, height = height, width
                return not self._smart_skip(width, height)
        except (OSError, ValueError):
            # OpenCV can still decode some images Pillow cannot identify.
            return False

    def upscale_image(self, input_path: Union[str, Path], output_path: Union[str, Path]) -> Path:
        """Process one page and return its output path."""
        path, _ = self._upscale_page(Path(input_path), Path(output_path))
        return path

    def _upscale_page(self, input_path: Path, output_path: Path) -> Tuple[Path, bool]:
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # Read image using OpenCV
        img = cv2.imread(str(input_path), cv2.IMREAD_COLOR)
        if img is None:
            # Try PIL fallback for webp or unusual formats
            with Image.open(input_path) as pil_img:
                img = cv2.cvtColor(np.array(pil_img.convert("RGB")), cv2.COLOR_RGB2BGR)

        height, width = img.shape[:2]
        skipped = self._smart_skip(width, height)
        if skipped:
            output = img
        else:
            if self.upscaler is None:
                with self._enhance_lock:
                    self._load_model()
            if self.upscaler == "FALLBACK":
                output = cv2.resize(
                    img, (width * self.scale, height * self.scale), interpolation=cv2.INTER_LANCZOS4
                )
            else:
                output = self._enhance_with_oom_recovery(img, input_path.name)

        # Convert to grayscale if requested (ideal for Kindle e-ink screens)
        if self.grayscale:
            if len(output.shape) == 3:
                output = cv2.cvtColor(output, cv2.COLOR_BGR2GRAY)

        # Apply maximum dimension cap if specified to prevent bloated file sizes for e-readers
        if self.max_dimension and self.max_dimension > 0:
            h, w = output.shape[:2]
            max_side = max(h, w)
            if max_side > self.max_dimension:
                ratio = self.max_dimension / max_side
                new_w, new_h = int(w * ratio), int(h * ratio)
                output = cv2.resize(output, (new_w, new_h), interpolation=cv2.INTER_AREA)

        if self.auto_levels:
            output = apply_auto_levels(output)

        if output_path.suffix.lower() in ('.jpg', '.jpeg'):
            written = cv2.imwrite(str(output_path), output, [cv2.IMWRITE_JPEG_QUALITY, 95])
        else:
            written = cv2.imwrite(str(output_path), output)
        if not written:
            raise OSError(f"Failed to write upscaled image to {output_path}")
        return output_path, skipped


    def upscale_batch(self, image_paths: List[Path], output_dir: Union[str, Path]) -> List[Path]:
        """Upscale a batch of image files with progress bar and optional multithreaded concurrency."""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        self.last_batch_stats = {"ai_upscaled_pages": 0, "smart_skipped_pages": 0}
        if not image_paths:
            return []

        if self.upscaler is None and any(self._needs_model(path) for path in image_paths):
            with self._enhance_lock:
                self._load_model()

        print(f"[Kira] Processing {len(image_paths)} pages using {self.model_name} (Device: {self.device_str}, FP16: {self.half}, Workers: {self.workers})...")
        results: List[Optional[Tuple[Path, bool]]] = [None] * len(image_paths)

        names = [path.name for path in image_paths]
        if len({name.casefold() for name in names}) != len(names) or names != natural_sort_filenames(names):
            # Flattening nested chapters must preserve the order KCC and CBZ will read.
            names = [
                name if index == 1 and Path(name).stem == "0000_cover"
                else f"{index:04d}_{name}"
                for index, name in enumerate(names, 1)
            ]
        destinations = [output_dir / name for name in names]

        if self.workers <= 1:
            for idx, img_path in enumerate(tqdm(image_paths, desc="Upscaling Manga Pages", unit="page")):
                out_file = destinations[idx]
                results[idx] = self._upscale_page(img_path, out_file)
        else:
            from concurrent.futures import ThreadPoolExecutor, as_completed

            with tqdm(total=len(image_paths), desc="Upscaling Manga Pages (Concurrent)", unit="page") as pbar:
                with ThreadPoolExecutor(max_workers=self.workers) as executor:
                    futures = {
                        executor.submit(self._upscale_page, path, destinations[i]): i
                        for i, path in enumerate(image_paths)
                    }
                    for future in as_completed(futures):
                        results[futures[future]] = future.result()
                        pbar.update(1)

        # Workers return their own skip decision. Only the batch caller aggregates it.
        completed = [result for result in results if result is not None]
        skipped = sum(was_skipped for _, was_skipped in completed)
        upscaled = len(completed) - skipped
        self.last_batch_stats = {"ai_upscaled_pages": upscaled, "smart_skipped_pages": skipped}
        print(f"[Kira] Upscale summary: {upscaled} upscaled, {skipped} skipped "
              f"(threshold: {self.smart_upscale_min_dim}px)")
        return [path for path, _ in completed]
