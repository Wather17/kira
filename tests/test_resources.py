from pathlib import Path
from types import SimpleNamespace
import threading
import time
from unittest.mock import MagicMock

import pytest

from kira import resources
from kira.resources import (
    AdaptiveResourceGovernor,
    GovernorConfig,
    ResourceSnapshot,
    detect_gpu_profile,
    sample_system_resources,
)


def _make_fake_torch(
    *,
    cuda_available: bool = True,
    device_name: str = "NVIDIA L4",
    total_gb: float = 22.5,
    free_gb: float = 18.0,
):
    total_bytes = int(total_gb * (1024 ** 3))
    free_bytes = int(free_gb * (1024 ** 3))
    empty_cache = MagicMock()
    cuda = SimpleNamespace(
        is_available=lambda: cuda_available,
        get_device_name=lambda idx=0: device_name,
        get_device_properties=lambda idx=0: SimpleNamespace(total_memory=total_bytes),
        mem_get_info=lambda: (free_bytes, total_bytes),
        empty_cache=empty_cache,
    )
    return SimpleNamespace(cuda=cuda), empty_cache


@pytest.mark.parametrize(
    "device_name,vram_gb,expected_tier,expected_tile,expected_parallel,expected_slots",
    [
        ("NVIDIA A100-SXM4-40GB", 39.6, "A100", 800, 3, 2),
        ("NVIDIA A100-SXM4-80GB", 79.2, "A100", 800, 3, 2),
        ("NVIDIA L4", 22.5, "L4", 600, 2, 2),
        ("Tesla T4", 15.0, "T4", 400, 2, 1),
        ("NVIDIA GeForce RTX 3060 Laptop", 8.0, "LOW_VRAM_GPU", 300, 1, 1),
    ],
)
def test_detect_gpu_profile_tiers(
    monkeypatch,
    device_name,
    vram_gb,
    expected_tier,
    expected_tile,
    expected_parallel,
    expected_slots,
):
    fake_torch, _ = _make_fake_torch(
        cuda_available=True,
        device_name=device_name,
        total_gb=vram_gb,
    )
    monkeypatch.setattr(resources, "torch", fake_torch)

    profile = detect_gpu_profile()

    assert profile.tier == expected_tier
    assert profile.gpu_name == device_name
    assert profile.vram_total_gb == pytest.approx(vram_gb, rel=1e-3)
    assert profile.recommended_tile == expected_tile
    assert profile.recommended_parallel_volumes == expected_parallel
    assert profile.recommended_gpu_slots == expected_slots


def test_detect_gpu_profile_cpu_fallbacks(monkeypatch):
    monkeypatch.setattr(resources, "torch", None)
    cpu_no_torch = detect_gpu_profile()
    assert cpu_no_torch.tier == "CPU"
    assert cpu_no_torch.gpu_name is None
    assert cpu_no_torch.vram_total_gb == 0.0
    assert cpu_no_torch.recommended_tile == 400
    assert cpu_no_torch.recommended_parallel_volumes == 1
    assert cpu_no_torch.recommended_gpu_slots == 1

    fake_torch, _ = _make_fake_torch(cuda_available=False)
    monkeypatch.setattr(resources, "torch", fake_torch)
    cpu_no_cuda = detect_gpu_profile()
    assert cpu_no_cuda == cpu_no_torch


def test_sample_system_resources_with_cuda_ram_and_disk(tmp_path, monkeypatch):
    fake_torch, _ = _make_fake_torch(
        cuda_available=True,
        device_name="NVIDIA L4",
        total_gb=24.0,
        free_gb=6.0,
    )
    monkeypatch.setattr(resources, "torch", fake_torch)

    fake_meminfo = tmp_path / "meminfo"
    fake_meminfo.write_text(
        "MemTotal:       16384000 kB\n"
        "MemFree:         2048000 kB\n"
        "MemAvailable:    4096000 kB\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(resources, "_MEMINFO_PATH", fake_meminfo)
    monkeypatch.setattr(
        resources.shutil,
        "disk_usage",
        lambda _p: SimpleNamespace(total=100 * 1024**3, used=90 * 1024**3, free=10 * 1024**3),
    )

    snapshot = sample_system_resources(disk_path=tmp_path / "future_dir" / "nested")

    assert snapshot.gpu_name == "NVIDIA L4"
    assert snapshot.gpu_tier == "L4"
    assert snapshot.vram_total_mb == pytest.approx(24.0 * 1024, rel=1e-3)
    assert snapshot.vram_free_mb == pytest.approx(6.0 * 1024, rel=1e-3)
    assert snapshot.vram_used_pct == pytest.approx(75.0, rel=1e-3)
    assert snapshot.ram_used_pct == pytest.approx(75.0, rel=1e-3)
    assert snapshot.ram_free_mb == pytest.approx(4000.0, rel=1e-3)
    assert snapshot.disk_free_mb == pytest.approx(10.0 * 1024, rel=1e-3)


def test_sample_system_resources_without_cuda_or_meminfo(tmp_path, monkeypatch):
    monkeypatch.setattr(resources, "torch", None)
    monkeypatch.setattr(resources, "_MEMINFO_PATH", tmp_path / "does_not_exist")

    snapshot = sample_system_resources(disk_path=tmp_path)

    assert snapshot.gpu_tier == "CPU"
    assert snapshot.gpu_name is None
    assert snapshot.vram_used_pct is None
    assert snapshot.vram_free_mb is None
    assert snapshot.vram_total_mb is None
    assert snapshot.ram_used_pct is None
    assert snapshot.ram_free_mb is None
    assert snapshot.disk_free_mb is not None and snapshot.disk_free_mb >= 0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_concurrency": 0},
        {"max_concurrency": True},
        {"low_vram_pct": 80.0, "high_vram_pct": 80.0},
        {"low_vram_pct": 85.0, "high_vram_pct": 80.0},
        {"low_vram_pct": 0.0, "high_vram_pct": 80.0},
        {"low_vram_pct": 60.0, "high_vram_pct": 100.0},
        {"low_ram_pct": 85.0, "high_ram_pct": 85.0},
        {"min_free_vram_mb": -1},
        {"min_free_disk_mb": -1},
        {"cooldown_seconds": -0.1},
        {"poll_interval_seconds": 0.0},
    ],
)
def test_governor_config_validation_rejects_invalid_values(kwargs):
    with pytest.raises(ValueError):
        GovernorConfig(**kwargs)


@pytest.mark.parametrize(
    "pressure_snapshot",
    [
        ResourceSnapshot(vram_used_pct=82.0, vram_free_mb=4096.0, ram_used_pct=40.0, disk_free_mb=8192.0),
        ResourceSnapshot(vram_used_pct=50.0, vram_free_mb=1500.0, ram_used_pct=40.0, disk_free_mb=8192.0),
        ResourceSnapshot(vram_used_pct=50.0, vram_free_mb=4096.0, ram_used_pct=86.0, disk_free_mb=8192.0),
        ResourceSnapshot(vram_used_pct=50.0, vram_free_mb=4096.0, ram_used_pct=40.0, disk_free_mb=1024.0),
    ],
)
def test_governor_throttles_on_each_resource_and_never_deadlocks_below_one(pressure_snapshot):
    now = [0.0]
    governor = AdaptiveResourceGovernor(
        config=GovernorConfig(max_concurrency=3, cooldown_seconds=10.0),
        sampler=lambda: pressure_snapshot,
        clock=lambda: now[0],
    )

    assert governor.current_limit == 3
    assert governor.evaluate() == 2
    assert governor.evaluate() == 1
    # Sustained pressure must never drop below 1 (no deadlock)
    assert governor.evaluate() == 1
    assert governor.current_limit == 1
    assert governor.throttle_count == 2


def test_governor_hysteresis_deadband_and_gradual_cooldown_recovery():
    now = [100.0]
    current_snapshot = [
        ResourceSnapshot(vram_used_pct=85.0, vram_free_mb=4096.0, ram_used_pct=50.0, disk_free_mb=10000.0)
    ]
    governor = AdaptiveResourceGovernor(
        config=GovernorConfig(
            max_concurrency=3,
            high_vram_pct=80.0,
            low_vram_pct=60.0,
            high_ram_pct=85.0,
            low_ram_pct=70.0,
            cooldown_seconds=10.0,
        ),
        sampler=lambda: current_snapshot[0],
        clock=lambda: now[0],
    )

    # Throttle 3 -> 2 -> 1
    assert governor.evaluate() == 2
    assert governor.evaluate() == 1

    # Inside VRAM hysteresis deadband (60 < 70 < 80): must NOT raise even after cooldown
    now[0] += 30.0
    current_snapshot[0] = ResourceSnapshot(
        vram_used_pct=70.0, vram_free_mb=6000.0, ram_used_pct=50.0, disk_free_mb=10000.0
    )
    assert governor.evaluate() == 1

    # Drop below low watermark, but reset clock just 5s after throttle by simulating RAM deadband first
    current_snapshot[0] = ResourceSnapshot(
        vram_used_pct=50.0, vram_free_mb=8000.0, ram_used_pct=75.0, disk_free_mb=10000.0
    )
    assert governor.evaluate() == 1

    # Now all resources are below low watermarks and cooldown elapsed -> step up 1 -> 2
    current_snapshot[0] = ResourceSnapshot(
        vram_used_pct=50.0, vram_free_mb=8000.0, ram_used_pct=55.0, disk_free_mb=10000.0
    )
    assert governor.evaluate() == 2

    # Immediate re-evaluation before next cooldown must stay at 2 (gradual recovery)
    now[0] += 5.0
    assert governor.evaluate() == 2

    # After another full cooldown -> step up 2 -> 3 (max_concurrency)
    now[0] += 5.0
    assert governor.evaluate() == 3

    # Must not exceed max_concurrency
    now[0] += 20.0
    assert governor.evaluate() == 3


def test_governor_does_not_recover_before_cooldown():
    now = [10.0]
    snapshot = [ResourceSnapshot(vram_used_pct=90.0, vram_free_mb=1024.0)]
    governor = AdaptiveResourceGovernor(
        config=GovernorConfig(max_concurrency=2, cooldown_seconds=10.0),
        sampler=lambda: snapshot[0],
        clock=lambda: now[0],
    )

    assert governor.evaluate() == 1

    snapshot[0] = ResourceSnapshot(vram_used_pct=40.0, vram_free_mb=12000.0)
    now[0] = 19.9
    assert governor.evaluate() == 1

    now[0] = 20.0
    assert governor.evaluate() == 2


def test_governor_report_oom_drops_immediately_to_one_and_clears_cuda_cache(monkeypatch):
    fake_torch, empty_cache = _make_fake_torch(cuda_available=True)
    monkeypatch.setattr(resources, "torch", fake_torch)

    now = [50.0]
    healthy = ResourceSnapshot(vram_used_pct=40.0, vram_free_mb=16000.0, ram_used_pct=40.0, disk_free_mb=20000.0)
    governor = AdaptiveResourceGovernor(
        config=GovernorConfig(max_concurrency=3, cooldown_seconds=10.0),
        sampler=lambda: healthy,
        clock=lambda: now[0],
    )

    assert governor.current_limit == 3
    assert governor.report_oom() == 1
    assert governor.current_limit == 1
    assert governor.oom_count == 1
    empty_cache.assert_called_once()

    # Cooldown was reset by report_oom(): cannot recover before 10s
    now[0] = 59.0
    assert governor.evaluate() == 1

    now[0] = 60.0
    assert governor.evaluate() == 2


def test_governor_slot_blocks_excess_thread_under_pressure_and_releases_on_exception():
    now = [0.0]
    snapshot = [ResourceSnapshot(vram_used_pct=85.0, vram_free_mb=1500.0)]
    governor = AdaptiveResourceGovernor(
        config=GovernorConfig(
            max_concurrency=2,
            cooldown_seconds=5.0,
            poll_interval_seconds=0.02,
        ),
        sampler=lambda: snapshot[0],
        clock=lambda: now[0],
    )

    worker1_entered = threading.Event()
    release_worker1 = threading.Event()
    worker2_entered = threading.Event()

    def worker1():
        with governor.slot():
            worker1_entered.set()
            release_worker1.wait(timeout=5)

    def worker2():
        with governor.slot():
            worker2_entered.set()

    t1 = threading.Thread(target=worker1)
    t1.start()
    assert worker1_entered.wait(timeout=2)
    assert governor.current_limit == 1
    assert governor.active_slots == 1

    t2 = threading.Thread(target=worker2)
    t2.start()

    # Under pressure (limit=1), worker2 must wait while worker1 holds the single slot
    assert not worker2_entered.wait(timeout=0.1)

    # Releasing worker1 lets worker2 proceed immediately
    release_worker1.set()
    assert worker2_entered.wait(timeout=2)
    t1.join(timeout=2)
    t2.join(timeout=2)
    assert governor.active_slots == 0

    # Exception inside slot must not leak active_slots
    with pytest.raises(RuntimeError, match="boom"):
        with governor.slot():
            assert governor.active_slots == 1
            raise RuntimeError("boom")
    assert governor.active_slots == 0


def test_governor_slot_wakes_waiter_when_resources_recover_after_cooldown():
    now = [0.0]
    snapshot = [ResourceSnapshot(vram_used_pct=88.0, vram_free_mb=1000.0)]
    governor = AdaptiveResourceGovernor(
        config=GovernorConfig(
            max_concurrency=2,
            cooldown_seconds=5.0,
            poll_interval_seconds=0.02,
        ),
        sampler=lambda: snapshot[0],
        clock=lambda: now[0],
    )

    worker1_entered = threading.Event()
    release_worker1 = threading.Event()
    worker2_entered = threading.Event()

    def worker1():
        with governor.slot():
            worker1_entered.set()
            release_worker1.wait(timeout=5)

    def worker2():
        with governor.slot():
            worker2_entered.set()

    t1 = threading.Thread(target=worker1)
    t1.start()
    assert worker1_entered.wait(timeout=2)

    t2 = threading.Thread(target=worker2)
    t2.start()
    assert not worker2_entered.wait(timeout=0.08)

    # Resources drop below low watermark and cooldown expires while worker1 is STILL active
    snapshot[0] = ResourceSnapshot(vram_used_pct=45.0, vram_free_mb=12000.0)
    now[0] = 6.0

    assert worker2_entered.wait(timeout=2)
    assert governor.current_limit == 2
    release_worker1.set()
    t1.join(timeout=2)
    t2.join(timeout=2)
    assert governor.active_slots == 0
