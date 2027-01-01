import hashlib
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
from tqdm.auto import tqdm

from kira.preprocess import apply_auto_levels
from kira.resources import AdaptiveResourceGovernor
from kira.utils import natural_sort_filenames, suppress_stdout_stderr

# Keep a stable handle for tqdm: suppress_stdout_stderr temporarily replaces
# sys.stderr globally, including while another volume is creating its bar.
_PROGRESS_STREAM = sys.stderr

try:
    import torch
    import torchvision.transforms.functional as F_tf
    sys.modules['torchvision.transforms.functional_tensor'] = F_tf
except Exception:
    try:
        import torch
    except ImportError:
        torch = None




# Model URLs & configs. MangaJaNai is loaded only through spandrel.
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
    },
    'MangaJaNai_2x_1600p': {
        'url': 'https://github.com/hgmzhn/manga-translator-ui/releases/download/v1.9.5/2x_MangaJaNai_1600p_V1_ESRGAN_90k.pth',
        'scale': 2,
        'net': 'spandrel_only',
        'sha256': '6f5923f812dbc5d6aeed727635a21e74cacddce595afe6135cbd95078f6eee44',
        'license': 'CC BY-NC 4.0',
        'license_url': 'https://github.com/the-database/MangaJaNai/blob/main/LICENSE',
        'description': 'P&B digital; 2x; non-commercial use only',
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


_VALID_BACKENDS = ("auto", "spandrel", "realesrgan")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class _TiledSpandrelRunner:
    """Tiled inference adapter around a spandrel ImageModelDescriptor.

    Exposes `.tile` and `.enhance(img, outscale=...) -> (bgr_uint8, None)` so it
    integrates directly with MangaUpscaler's lock and CUDA OOM recovery logic.
    """

    def __init__(
        self,
        descriptor,
        *,
        tile: int = 400,
        tile_pad: int = 10,
        pre_pad: int = 0,
        half: bool = False,
        device=None,
    ):
        self.descriptor = descriptor
        self.model = descriptor.model
        self.scale = int(getattr(descriptor, "scale", 4) or 4)
        self.tile = int(tile)
        self.tile_pad = max(0, int(tile_pad))
        self.pre_pad = max(0, int(pre_pad))
        self.device = device
        device_str = str(device) if device is not None else "cpu"
        self.half = bool(half and device_str.startswith("cuda"))

        if hasattr(self.model, "eval") and callable(self.model.eval):
            self.model.eval()
        if device is not None and hasattr(self.model, "to") and callable(self.model.to):
            self.model = self.model.to(device)
        if self.half and hasattr(self.model, "half") and callable(self.model.half):
            self.model = self.model.half()
        elif not self.half and hasattr(self.model, "float") and callable(self.model.float):
            self.model = self.model.float()

    def _forward_tile(self, tile_rgb: np.ndarray) -> np.ndarray:
        if torch is None:
            raise RuntimeError("PyTorch is required for spandrel inference.")
        tensor = torch.from_numpy(np.ascontiguousarray(tile_rgb.transpose(2, 0, 1))).unsqueeze(0)
        dtype = torch.float16 if self.half else torch.float32
        tensor = tensor.to(device=self.device, dtype=dtype)
        with torch.inference_mode():
            if self.half and str(self.device).startswith("cuda"):
                autocast = getattr(getattr(torch, "cuda", None), "amp", None)
                if autocast is not None and hasattr(autocast, "autocast"):
                    with autocast.autocast(enabled=False):
                        out_tensor = self.model(tensor)
                else:
                    out_tensor = self.model(tensor)
            else:
                out_tensor = self.model(tensor)
        out = out_tensor.squeeze(0).float().clamp(0.0, 1.0).cpu().numpy()
        return np.transpose(out, (1, 2, 0))

    def enhance(self, img: np.ndarray, outscale: Optional[float] = None) -> Tuple[np.ndarray, None]:
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        orig_h, orig_w = img.shape[:2]
        img_rgb = img[..., ::-1].astype(np.float32) / 255.0

        pad_applied = 0
        if self.pre_pad > 0:
            pad_mode = "reflect" if min(orig_h, orig_w) > self.pre_pad else "edge"
            img_rgb = np.pad(
                img_rgb,
                ((self.pre_pad, self.pre_pad), (self.pre_pad, self.pre_pad), (0, 0)),
                mode=pad_mode,
            )
            pad_applied = self.pre_pad

        h, w = img_rgb.shape[:2]
        model_scale = self.scale

        if self.tile <= 0 or (w <= self.tile and h <= self.tile):
            out_rgb = self._forward_tile(img_rgb)
        else:
            out_rgb = np.empty((h * model_scale, w * model_scale, 3), dtype=np.float32)
            for y in range(0, h, self.tile):
                y_end = min(y + self.tile, h)
                pad_y0 = max(0, y - self.tile_pad)
                pad_y1 = min(h, y_end + self.tile_pad)
                for x in range(0, w, self.tile):
                    x_end = min(x + self.tile, w)
                    pad_x0 = max(0, x - self.tile_pad)
                    pad_x1 = min(w, x_end + self.tile_pad)

                    tile_out = self._forward_tile(img_rgb[pad_y0:pad_y1, pad_x0:pad_x1])

                    crop_y0 = (y - pad_y0) * model_scale
                    crop_y1 = crop_y0 + (y_end - y) * model_scale
                    crop_x0 = (x - pad_x0) * model_scale
                    crop_x1 = crop_x0 + (x_end - x) * model_scale

                    out_rgb[
                        y * model_scale : y_end * model_scale,
                        x * model_scale : x_end * model_scale,
                    ] = tile_out[crop_y0:crop_y1, crop_x0:crop_x1]

        if pad_applied > 0:
            crop = pad_applied * model_scale
            out_rgb = out_rgb[crop : out_rgb.shape[0] - crop, crop : out_rgb.shape[1] - crop]

        out_u8 = np.clip(np.rint(out_rgb * 255.0), 0, 255).astype(np.uint8)
        output_bgr = np.ascontiguousarray(out_u8[..., ::-1])

        if outscale is not None and float(outscale) != float(model_scale):
            target_w = max(1, int(round(orig_w * float(outscale))))
            target_h = max(1, int(round(orig_h * float(outscale))))
            interp = cv2.INTER_AREA if float(outscale) < float(model_scale) else cv2.INTER_LANCZOS4
            output_bgr = cv2.resize(output_bgr, (target_w, target_h), interpolation=interp)

        return output_bgr, None


class MangaUpscaler:
    """Pluggable manga upscaler (spandrel primary, Real-ESRGAN fallback, Lanczos last resort)."""

    def __init__(
        self,
        model_name: str = 'RealESRGAN_x4plus_anime_6B',
        scale: Optional[int] = None,
        tile: int = 400,
        tile_pad: int = 10,
        pre_pad: int = 0,
        half: Optional[bool] = None,
        device: Optional[str] = None,
        grayscale: bool = False,
        max_dimension: Optional[int] = 2400,
        weights_dir: Optional[Union[str, Path]] = None,
        weights_path: Optional[Union[str, Path]] = None,
        backend: str = "auto",
        verbose: bool = False,
        workers: int = 2,
        governor: Optional[AdaptiveResourceGovernor] = None,
        smart_upscale_min_dim: Optional[int] = DEFAULT_SMART_UPSCALE_MIN_DIM,
        auto_levels: bool = False,
    ):
        if backend not in _VALID_BACKENDS:
            raise ValueError(f"Unsupported upscaler backend {backend!r}. Expected one of {_VALID_BACKENDS}.")
        if weights_path is None and model_name not in MODEL_URLS:
            default_model = "RealESRGAN_x4plus_anime_6B"
            print(f"[Kira Warning] Unknown model {model_name!r}. Using {default_model}.")
            model_name = default_model
        self.model_name = model_name
        self._explicit_scale = scale is not None
        if scale is not None:
            self.scale = int(scale)
        elif model_name in MODEL_URLS:
            self.scale = int(MODEL_URLS[model_name].get("scale", 4))
        else:
            self.scale = 4
        self.backend = backend
        self.active_backend: Optional[str] = None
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
        self._custom_weights_path = Path(weights_path) if weights_path is not None else None
        if self._custom_weights_path is not None:
            self.weights_dir = Path(weights_dir) if weights_dir else self._custom_weights_path.parent
            self.weights_path = self._custom_weights_path
        else:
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
            scale=self.scale if self._explicit_scale else None,
            tile=self.tile if tile is None else tile,
            tile_pad=self.tile_pad,
            pre_pad=self.pre_pad,
            half=self.half,
            device=self.device_str,
            grayscale=self.grayscale,
            auto_levels=self.auto_levels,
            max_dimension=self.max_dimension,
            weights_dir=self.weights_dir,
            weights_path=self._custom_weights_path,
            backend=self.backend,
            verbose=self.verbose,
            workers=self.workers,
            governor=shared_governor,
            smart_upscale_min_dim=self.smart_upscale_min_dim,
        )
        clone.scale = self.scale
        clone.weights_path = self.weights_path
        return clone

    def download_weights_if_needed(self) -> Path:
        """Download model weights if not present locally and validate optional SHA-256."""
        if self._custom_weights_path is not None:
            if not self.weights_path.exists():
                raise FileNotFoundError(f"Custom model weights not found: {self.weights_path}")
            return self.weights_path

        expected_sha256 = None
        model_entry = MODEL_URLS.get(self.model_name)
        if model_entry:
            raw_sha = model_entry.get("sha256")
            if isinstance(raw_sha, str) and raw_sha.strip():
                expected_sha256 = raw_sha.strip().lower()

        if self.weights_path.exists():
            if expected_sha256:
                actual_sha256 = _sha256_file(self.weights_path)
                if actual_sha256 != expected_sha256:
                    raise ValueError(
                        f"SHA-256 mismatch for existing weights {self.weights_path}: "
                        f"expected {expected_sha256}, got {actual_sha256}"
                    )
            return self.weights_path

        with _WEIGHTS_DOWNLOAD_LOCK:
            if self.weights_path.exists():
                if expected_sha256:
                    actual_sha256 = _sha256_file(self.weights_path)
                    if actual_sha256 != expected_sha256:
                        raise ValueError(
                            f"SHA-256 mismatch for existing weights {self.weights_path}: "
                            f"expected {expected_sha256}, got {actual_sha256}"
                        )
                return self.weights_path

            self.weights_dir.mkdir(parents=True, exist_ok=True)
            url = MODEL_URLS[self.model_name]['url']
            print(f"[Kira] Downloading model weights ({self.model_name})...")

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
                if expected_sha256:
                    actual_sha256 = _sha256_file(partial)
                    if actual_sha256 != expected_sha256:
                        raise ValueError(
                            f"SHA-256 mismatch for downloaded weights ({self.model_name}): "
                            f"expected {expected_sha256}, got {actual_sha256}"
                        )
                os.replace(partial, self.weights_path)
            finally:
                partial.unlink(missing_ok=True)

            print("\n[Kira] Weights download complete!")
            return self.weights_path

    def _load_spandrel_model(self) -> None:
        import spandrel

        descriptor = spandrel.ModelLoader().load_from_file(str(self.weights_path))
        image_desc_cls = getattr(spandrel, "ImageModelDescriptor", None)
        if image_desc_cls is not None and not isinstance(descriptor, image_desc_cls):
            raise TypeError(
                f"Loaded model from {self.weights_path} is not an ImageModelDescriptor: {type(descriptor).__name__}"
            )
        runner = _TiledSpandrelRunner(
            descriptor,
            tile=self.tile,
            tile_pad=self.tile_pad,
            pre_pad=self.pre_pad,
            half=self.half,
            device=self.device,
        )
        if not self._explicit_scale:
            self.scale = runner.scale
        self.upscaler = runner
        self.active_backend = "spandrel"

    def _load_legacy_realesrgan(self) -> None:
        from realesrgan import RealESRGANer
        from basicsr.archs.rrdbnet_arch import RRDBNet
        from realesrgan.archs.srvgg_arch import SRVGGNetCompact

        model_entry = MODEL_URLS[self.model_name]
        net_type = model_entry['net']
        native_scale = int(model_entry.get('scale', 4))

        if net_type == 'anime_6b':
            model = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=6, num_grow_ch=32, scale=native_scale)
        elif net_type == 'general':
            model = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32, scale=native_scale)
        elif net_type == 'anime_v3':
            model = SRVGGNetCompact(num_in_ch=3, num_out_ch=3, num_feat=64, num_conv=16, upscale=native_scale, act_type='prelu')
        else:
            model = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=6, num_grow_ch=32, scale=native_scale)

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
        self.active_backend = "realesrgan"

    def _load_model(self):
        """Initialize upscaler model (spandrel primary, legacy RealESRGANer fallback, Lanczos last resort)."""
        if self.upscaler is not None:
            return

        if torch is None:
            self._load_fallback_model()
            return

        try:
            self.download_weights_if_needed()
        except Exception as e:
            print(f"[Kira Warning] Failed to obtain model weights ({e}). Using Lanczos fallback.")
            self._load_fallback_model()
            return

        if self.backend in ("auto", "spandrel"):
            try:
                self._load_spandrel_model()
                return
            except Exception as e:
                print(
                    f"[Kira Warning] spandrel backend unavailable or failed ({e}). "
                    "Falling back to legacy RealESRGANer."
                )

        model_entry = MODEL_URLS.get(self.model_name, {})
        legacy_nets = {"anime_6b", "anime_v3", "general"}
        if (
            self.backend in ("auto", "realesrgan")
            and self.model_name in MODEL_URLS
            and model_entry.get("net") in legacy_nets
        ):
            try:
                self._load_legacy_realesrgan()
                return
            except Exception as e:
                print(
                    f"[Kira Warning] Native RealESRGANer load exception ({e}). "
                    "Utilizing Lanczos fallback."
                )

        self._load_fallback_model()

    def _load_fallback_model(self):
        """Fallback loader using Lanczos resize if neural backends fail."""
        self.upscaler = "FALLBACK"
        self.active_backend = "fallback"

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


    def upscale_batch(
        self,
        image_paths: List[Path],
        output_dir: Union[str, Path],
        label: Optional[str] = None,
    ) -> List[Path]:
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
        description = f"Upscaling {label}" if label else "Upscaling Manga Pages"
        progress_options = {
            "unit": "page",
            "mininterval": 2.0,
            "leave": False,
            "file": _PROGRESS_STREAM,
        }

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
            for idx, img_path in enumerate(tqdm(image_paths, desc=description, **progress_options)):
                out_file = destinations[idx]
                results[idx] = self._upscale_page(img_path, out_file)
        else:
            from concurrent.futures import ThreadPoolExecutor, as_completed

            concurrent_description = f"{description} (Concurrent)"
            with tqdm(
                total=len(image_paths),
                desc=concurrent_description,
                **progress_options,
            ) as pbar:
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
