from pathlib import Path

import pytest

from gguf_mlops_factory.adapters.telemetry import SystemTelemetryAdapter
from gguf_mlops_factory.core.config import settings
from gguf_mlops_factory.core.exceptions import AdapterError
from gguf_mlops_factory.core.interfaces import GpuMetrics, HostMetrics
from gguf_mlops_factory.features.preflight import run_preflight


@pytest.fixture
def simulated_telemetry(monkeypatch: pytest.MonkeyPatch) -> tuple[GpuMetrics, HostMetrics]:
    gpu = GpuMetrics(
        name="Test GPU",
        total_vram_mb=12288,
        free_vram_mb=10000,
        used_vram_mb=2288,
        driver_version="560.0",
    )
    host = HostMetrics(total_memory_gb=16.0, free_memory_gb=12.0, os_build="test")
    monkeypatch.setattr(SystemTelemetryAdapter, "get_gpu_info", lambda self: gpu)
    monkeypatch.setattr(SystemTelemetryAdapter, "get_memory_info", lambda self: host)
    monkeypatch.setattr(SystemTelemetryAdapter, "get_disk_free_gb", lambda self: 100.0)
    monkeypatch.setattr(settings, "MIN_FREE_RAM_GB", 8.0)
    monkeypatch.setattr(settings, "MIN_FREE_VRAM_MB", 4096)
    monkeypatch.setattr(settings, "MIN_FREE_DISK_GB", 20.0)
    return gpu, host


def test_preflight_creates_workspace_and_reports_telemetry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    simulated_telemetry: tuple[GpuMetrics, HostMetrics],
) -> None:
    monkeypatch.setattr(settings, "GGUF_FACTORY_ROOT", tmp_path)
    monkeypatch.setattr("shutil.which", lambda name: name)

    report = run_preflight()

    assert report.toolchain_ready is True
    assert report.gpu == simulated_telemetry[0]
    assert report.host == simulated_telemetry[1]
    assert report.missing_tools == []
    assert report.workspace_root == str(tmp_path)
    for directory in ("external", "data", "outputs", "evals"):
        assert (tmp_path / directory).is_dir()


def test_preflight_reports_missing_tools_before_creating_workspace(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    simulated_telemetry: tuple[GpuMetrics, HostMetrics],
) -> None:
    monkeypatch.setattr(settings, "GGUF_FACTORY_ROOT", tmp_path)
    monkeypatch.setattr("shutil.which", lambda name: name if name == "git" else None)

    with pytest.raises(AdapterError, match="Missing required native build tools in PATH: cmake"):
        run_preflight()

    assert list(tmp_path.iterdir()) == []
