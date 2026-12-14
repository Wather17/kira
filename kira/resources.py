"""Adaptive resource monitoring, GPU tier auto-detection, and concurrency governor."""

from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
import shutil
import threading
import time
from typing import Callable, Iterator, List, Optional, Tuple, Union

try:
    import torch
except ImportError:
    torch = None


BYTES_PER_MB = 1024 * 1024
BYTES_PER_GB = 1024 * 1024 * 1024

_MEMINFO_PATH = Path("/proc/meminfo")


@dataclass(frozen=True)
class ResourceSnapshot:
    """Point-in-time snapshot of GPU VRAM, system RAM, and disk availability."""

    vram_used_pct: Optional[float] = None
    vram_free_mb: Optional[float] = None
    vram_total_mb: Optional[float] = None
    ram_used_pct: Optional[float] = None
    ram_free_mb: Optional[float] = None
    disk_free_mb: Optional[float] = None
    gpu_name: Optional[str] = None
    gpu_tier: str = "CPU"


@dataclass(frozen=True)
class GpuProfile:
    """Detected hardware profile and recommended concurrency/tiling presets."""

    tier: str
    gpu_name: Optional[str]
    vram_total_gb: float
    recommended_tile: int
    recommended_parallel_volumes: int
    recommended_gpu_slots: int


def _classify_gpu_tier(vram_gb: float) -> Tuple[str, int, int, int]:
    """Map total CUDA VRAM (in GiB) to (tier, tile, parallel_volumes, gpu_slots)."""
    if vram_gb >= 38.0:
        return ("A100", 800, 3, 2)
    if vram_gb >= 20.0:
        return ("L4", 600, 2, 2)
    if vram_gb >= 12.0:
        return ("T4", 400, 2, 1)
    return ("LOW_VRAM_GPU", 300, 1, 1)


def detect_gpu_profile(device_index: int = 0) -> GpuProfile:
    """Detect the active CUDA GPU tier and return recommended runtime presets."""
    cpu_profile = GpuProfile(
        tier="CPU",
        gpu_name=None,
        vram_total_gb=0.0,
        recommended_tile=400,
        recommended_parallel_volumes=1,
        recommended_gpu_slots=1,
    )
    if torch is None:
        return cpu_profile

    try:
        if not torch.cuda.is_available():
            return cpu_profile
        gpu_name = str(torch.cuda.get_device_name(device_index))
        props = torch.cuda.get_device_properties(device_index)
        total_memory = float(getattr(props, "total_memory", 0))
    except Exception:
        return cpu_profile

    vram_gb = total_memory / BYTES_PER_GB
    tier, tile, parallel_volumes, gpu_slots = _classify_gpu_tier(vram_gb)
    return GpuProfile(
        tier=tier,
        gpu_name=gpu_name,
        vram_total_gb=vram_gb,
        recommended_tile=tile,
        recommended_parallel_volumes=parallel_volumes,
        recommended_gpu_slots=gpu_slots,
    )


def _read_linux_ram_info(
    meminfo_path: Optional[Path] = None,
) -> Tuple[Optional[float], Optional[float]]:
    """Read (ram_used_pct, ram_free_mb) from /proc/meminfo without external packages."""
    path = meminfo_path if meminfo_path is not None else _MEMINFO_PATH
    try:
        content = path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return (None, None)

    values_kb = {}
    for line in content.splitlines():
        if ":" not in line:
            continue
        key, rest = line.split(":", 1)
        parts = rest.strip().split()
        if not parts:
            continue
        try:
            values_kb[key.strip()] = float(parts[0])
        except ValueError:
            continue

    total_kb = values_kb.get("MemTotal")
    if not total_kb or total_kb <= 0:
        return (None, None)

    avail_kb = values_kb.get("MemAvailable")
    if avail_kb is None:
        fallback_keys = ("MemFree", "Buffers", "Cached")
        if any(k in values_kb for k in fallback_keys):
            avail_kb = sum(values_kb.get(k, 0.0) for k in fallback_keys)
        else:
            return (None, None)

    avail_kb = max(0.0, min(total_kb, avail_kb))
    ram_free_mb = avail_kb / 1024.0
    ram_used_pct = ((total_kb - avail_kb) / total_kb) * 100.0
    return (ram_used_pct, ram_free_mb)


def _sample_disk_free_mb(disk_path: Optional[Union[str, Path]] = None) -> Optional[float]:
    """Return free disk space in MiB for disk_path (or its nearest existing parent)."""
    probe = Path(disk_path) if disk_path is not None else Path.cwd()
    try:
        while not probe.exists() and probe.parent != probe:
            probe = probe.parent
        usage = shutil.disk_usage(probe)
        return usage.free / BYTES_PER_MB
    except OSError:
        return None


def empty_cuda_cache() -> None:
    """Release cached CUDA allocations if PyTorch CUDA is available."""
    if torch is None:
        return
    try:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def sample_system_resources(
    disk_path: Optional[Union[str, Path]] = None,
) -> ResourceSnapshot:
    """Sample current CUDA VRAM, Linux RAM, and disk space without extra dependencies."""
    profile = detect_gpu_profile()

    vram_used_pct: Optional[float] = None
    vram_free_mb: Optional[float] = None
    vram_total_mb: Optional[float] = None

    if profile.tier != "CPU" and torch is not None:
        try:
            free_bytes, total_bytes = torch.cuda.mem_get_info()
            free_bytes = float(free_bytes)
            total_bytes = float(total_bytes)
            if total_bytes > 0:
                vram_free_mb = max(0.0, free_bytes / BYTES_PER_MB)
                vram_total_mb = total_bytes / BYTES_PER_MB
                used_pct = ((total_bytes - free_bytes) / total_bytes) * 100.0
                vram_used_pct = max(0.0, min(100.0, used_pct))
        except Exception:
            pass

    ram_used_pct, ram_free_mb = _read_linux_ram_info()
    disk_free_mb = _sample_disk_free_mb(disk_path)

    return ResourceSnapshot(
        vram_used_pct=vram_used_pct,
        vram_free_mb=vram_free_mb,
        vram_total_mb=vram_total_mb,
        ram_used_pct=ram_used_pct,
        ram_free_mb=ram_free_mb,
        disk_free_mb=disk_free_mb,
        gpu_name=profile.gpu_name,
        gpu_tier=profile.tier,
    )


@dataclass
class GovernorConfig:
    """Configuration for AdaptiveResourceGovernor hysteresis and safety thresholds."""

    enabled: bool = True
    max_concurrency: int = 2
    high_vram_pct: float = 80.0
    low_vram_pct: float = 60.0
    min_free_vram_mb: int = 2048
    high_ram_pct: float = 85.0
    low_ram_pct: float = 70.0
    min_free_disk_mb: int = 2048
    cooldown_seconds: float = 10.0
    poll_interval_seconds: float = 0.5

    def __post_init__(self) -> None:
        if isinstance(self.max_concurrency, bool) or int(self.max_concurrency) < 1:
            raise ValueError("max_concurrency must be an integer >= 1.")
        self.max_concurrency = int(self.max_concurrency)

        if not (0.0 < self.low_vram_pct < self.high_vram_pct < 100.0):
            raise ValueError(
                "VRAM watermarks must satisfy 0 < low_vram_pct < high_vram_pct < 100."
            )
        if not (0.0 < self.low_ram_pct < self.high_ram_pct < 100.0):
            raise ValueError(
                "RAM watermarks must satisfy 0 < low_ram_pct < high_ram_pct < 100."
            )
        if self.min_free_vram_mb < 0:
            raise ValueError("min_free_vram_mb must be >= 0.")
        if self.min_free_disk_mb < 0:
            raise ValueError("min_free_disk_mb must be >= 0.")
        if self.cooldown_seconds < 0:
            raise ValueError("cooldown_seconds must be >= 0.")
        if self.poll_interval_seconds <= 0:
            raise ValueError("poll_interval_seconds must be > 0.")


class AdaptiveResourceGovernor:
    """Dynamically regulates concurrent GPU/volume slots using VRAM/RAM/disk hysteresis."""

    def __init__(
        self,
        config: Optional[GovernorConfig] = None,
        sampler: Optional[Callable[[], ResourceSnapshot]] = None,
        clock: Optional[Callable[[], float]] = None,
        disk_path: Optional[Union[str, Path]] = None,
    ) -> None:
        self.config = config if config is not None else GovernorConfig()
        self._sampler: Callable[[], ResourceSnapshot] = (
            sampler
            if sampler is not None
            else (lambda: sample_system_resources(disk_path=disk_path))
        )
        self._clock: Callable[[], float] = clock if clock is not None else time.monotonic

        self._cond = threading.Condition()
        self._current_limit: int = self.config.max_concurrency
        self._active: int = 0
        self._last_throttle_time: Optional[float] = None
        self._oom_count: int = 0
        self._throttle_count: int = 0
        self._last_snapshot: Optional[ResourceSnapshot] = None

    @property
    def current_limit(self) -> int:
        with self._cond:
            return self._current_limit

    @property
    def active_slots(self) -> int:
        with self._cond:
            return self._active

    @property
    def oom_count(self) -> int:
        with self._cond:
            return self._oom_count

    @property
    def throttle_count(self) -> int:
        with self._cond:
            return self._throttle_count

    @property
    def last_snapshot(self) -> Optional[ResourceSnapshot]:
        with self._cond:
            return self._last_snapshot

    def _pressure_reasons(self, snapshot: ResourceSnapshot) -> List[str]:
        cfg = self.config
        reasons: List[str] = []
        if snapshot.vram_used_pct is not None and snapshot.vram_used_pct >= cfg.high_vram_pct:
            reasons.append(f"VRAM {snapshot.vram_used_pct:.1f}% >= {cfg.high_vram_pct:.1f}%")
        if snapshot.vram_free_mb is not None and snapshot.vram_free_mb < cfg.min_free_vram_mb:
            reasons.append(f"free VRAM {snapshot.vram_free_mb:.0f} MB < {cfg.min_free_vram_mb} MB")
        if snapshot.ram_used_pct is not None and snapshot.ram_used_pct >= cfg.high_ram_pct:
            reasons.append(f"RAM {snapshot.ram_used_pct:.1f}% >= {cfg.high_ram_pct:.1f}%")
        if snapshot.disk_free_mb is not None and snapshot.disk_free_mb < cfg.min_free_disk_mb:
            reasons.append(f"free disk {snapshot.disk_free_mb:.0f} MB < {cfg.min_free_disk_mb} MB")
        return reasons

    def _is_below_low_watermarks(self, snapshot: ResourceSnapshot) -> bool:
        cfg = self.config
        if snapshot.vram_used_pct is not None and snapshot.vram_used_pct > cfg.low_vram_pct:
            return False
        if snapshot.vram_free_mb is not None and snapshot.vram_free_mb < cfg.min_free_vram_mb:
            return False
        if snapshot.ram_used_pct is not None and snapshot.ram_used_pct > cfg.low_ram_pct:
            return False
        if snapshot.disk_free_mb is not None and snapshot.disk_free_mb < cfg.min_free_disk_mb:
            return False
        return True

    def _evaluate_locked(self) -> int:
        snapshot = self._sampler()
        self._last_snapshot = snapshot
        now = self._clock()
        cfg = self.config

        reasons = self._pressure_reasons(snapshot)
        if reasons:
            self._last_throttle_time = now
            new_limit = max(1, self._current_limit - 1)
            if new_limit != self._current_limit:
                self._current_limit = new_limit
                self._throttle_count += 1
                print(
                    f"[Kira Governor] Resource pressure ({', '.join(reasons)}); "
                    f"throttling concurrency to {self._current_limit}/{cfg.max_concurrency}."
                )
            return self._current_limit

        if self._current_limit < cfg.max_concurrency and self._is_below_low_watermarks(snapshot):
            elapsed = (
                cfg.cooldown_seconds
                if self._last_throttle_time is None
                else (now - self._last_throttle_time)
            )
            if elapsed >= cfg.cooldown_seconds:
                self._current_limit = min(cfg.max_concurrency, self._current_limit + 1)
                self._last_throttle_time = now
                print(
                    f"[Kira Governor] Resources stabilized; raising concurrency limit to "
                    f"{self._current_limit}/{cfg.max_concurrency}."
                )
                self._cond.notify_all()

        return self._current_limit

    def evaluate(self) -> int:
        """Sample resources once and adjust current_limit according to hysteresis/cooldown."""
        with self._cond:
            if not self.config.enabled:
                return self._current_limit
            return self._evaluate_locked()

    def report_oom(self) -> int:
        """Immediately throttle concurrency to 1, reset cooldown, and release CUDA cache."""
        empty_cuda_cache()
        with self._cond:
            self._oom_count += 1
            self._current_limit = 1
            self._last_throttle_time = self._clock()
            print(
                f"[Kira Governor] CUDA OOM event #{self._oom_count}; "
                f"reducing concurrency immediately to 1/{self.config.max_concurrency}."
            )
            self._cond.notify_all()
            return self._current_limit

    @contextmanager
    def slot(self) -> Iterator[int]:
        """Acquire a governed execution slot, blocking while active >= current_limit."""
        with self._cond:
            if self.config.enabled:
                self._evaluate_locked()
            while self._active >= self._current_limit:
                self._cond.wait(timeout=self.config.poll_interval_seconds)
                if self.config.enabled:
                    self._evaluate_locked()
            self._active += 1
            granted_limit = self._current_limit
        try:
            yield granted_limit
        finally:
            with self._cond:
                self._active = max(0, self._active - 1)
                self._cond.notify_all()
