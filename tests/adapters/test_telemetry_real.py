import pytest

from gguf_mlops_factory.adapters.telemetry import SystemTelemetryAdapter
from gguf_mlops_factory.core.config import settings
from gguf_mlops_factory.core.exceptions import ResourceConstraintError


pytestmark = pytest.mark.hardware


def test_real_gpu_telemetry() -> None:
    adapter = SystemTelemetryAdapter()
    gpu = adapter.get_gpu_info()
    assert gpu["name"]
    assert gpu["total_vram_mb"] > 0
    assert gpu["free_vram_mb"] >= 0


def test_real_host_memory_telemetry() -> None:
    adapter = SystemTelemetryAdapter()
    host = adapter.get_memory_info()
    assert host["total_memory_gb"] > 0
    assert host["free_memory_gb"] > 0
    assert host["os_build"]


def test_verify_headroom_guard_real(monkeypatch: pytest.MonkeyPatch) -> None:
    adapter = SystemTelemetryAdapter()
    gpu, host = adapter.verify_headroom(enforce_ram_guard=False)
    assert gpu["total_vram_mb"] > 0
    assert host["total_memory_gb"] > 0

    monkeypatch.setattr(settings, "MIN_FREE_RAM_GB", 999999.0)
    with pytest.raises(ResourceConstraintError):
        adapter.verify_headroom(enforce_ram_guard=True)
