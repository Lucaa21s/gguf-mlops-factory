import json
import subprocess
from unittest.mock import MagicMock

import pytest

from gguf_mlops_factory.adapters.telemetry import SystemTelemetryAdapter
from gguf_mlops_factory.core.exceptions import AdapterError


def test_gpu_telemetry_parses_nvidia_smi_output(monkeypatch: pytest.MonkeyPatch) -> None:
    run = MagicMock(
        return_value=subprocess.CompletedProcess(
            args=[],
            returncode=0,
            stdout="NVIDIA GeForce RTX 3060, 12288, 10000, 2288, 560.0\n",
        )
    )
    monkeypatch.setattr(subprocess, "run", run)

    assert SystemTelemetryAdapter().get_gpu_info() == {
        "name": "NVIDIA GeForce RTX 3060",
        "total_vram_mb": 12288,
        "free_vram_mb": 10000,
        "used_vram_mb": 2288,
        "driver_version": "560.0",
    }
    run.assert_called_once_with(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.total,memory.free,memory.used,driver_version",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
        check=True,
        timeout=10,
    )


@pytest.mark.parametrize(
    "failure",
    [
        FileNotFoundError("nvidia-smi"),
        subprocess.CalledProcessError(1, ["nvidia-smi"]),
        subprocess.TimeoutExpired(["nvidia-smi"], 10),
    ],
)
def test_gpu_telemetry_wraps_command_errors(
    monkeypatch: pytest.MonkeyPatch, failure: Exception
) -> None:
    monkeypatch.setattr(subprocess, "run", MagicMock(side_effect=failure))

    with pytest.raises(AdapterError, match="Failed to query NVIDIA GPU"):
        SystemTelemetryAdapter().get_gpu_info()


def test_host_telemetry_parses_cim_output(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("gguf_mlops_factory.adapters.telemetry.platform.system", lambda: "Windows")
    monkeypatch.setattr("shutil.which", lambda name: name if name == "pwsh" else None)
    run = MagicMock(
        return_value=subprocess.CompletedProcess(
            args=[],
            returncode=0,
            stdout=json.dumps({"total": 16.0, "free": 12.5, "build": "26300"}),
        )
    )
    monkeypatch.setattr(subprocess, "run", run)

    assert SystemTelemetryAdapter().get_memory_info() == {
        "total_memory_gb": 16.0,
        "free_memory_gb": 12.5,
        "os_build": "26300",
    }
    command = run.call_args.args[0]
    assert command[:3] == ["pwsh", "-NoProfile", "-Command"]
    assert "Get-CimInstance Win32_OperatingSystem" in command[3]


def test_host_telemetry_fails_when_powershell_is_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("gguf_mlops_factory.adapters.telemetry.platform.system", lambda: "Windows")
    monkeypatch.setattr("shutil.which", lambda _name: None)
    run = MagicMock()
    monkeypatch.setattr(subprocess, "run", run)

    with pytest.raises(AdapterError, match="was found in PATH"):
        SystemTelemetryAdapter().get_memory_info()
    run.assert_not_called()


def test_host_telemetry_wraps_invalid_json(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("gguf_mlops_factory.adapters.telemetry.platform.system", lambda: "Windows")
    monkeypatch.setattr("shutil.which", lambda name: name)
    monkeypatch.setattr(
        subprocess,
        "run",
        MagicMock(return_value=subprocess.CompletedProcess(args=[], returncode=0, stdout="{")),
    )

    with pytest.raises(AdapterError, match="Failed to query Windows host RAM via CIM"):
        SystemTelemetryAdapter().get_memory_info()


def test_linux_memory_uses_available_not_free(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("gguf_mlops_factory.adapters.telemetry.platform.system", lambda: "Linux")
    monkeypatch.setattr("gguf_mlops_factory.adapters.telemetry.platform.release", lambda: "test")
    monkeypatch.setattr(
        "pathlib.Path.read_text",
        lambda *_args, **_kwargs: (
            "MemTotal: 16777216 kB\nMemFree: 1 kB\nMemAvailable: 8388608 kB\n"
        ),
    )
    assert SystemTelemetryAdapter().get_memory_info() == {
        "total_memory_gb": 16.0, "free_memory_gb": 8.0, "os_build": "test",
    }


def test_linux_memory_missing_available_fails_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("gguf_mlops_factory.adapters.telemetry.platform.system", lambda: "Linux")
    monkeypatch.setattr(
        "pathlib.Path.read_text", lambda *_args, **_kwargs: "MemTotal: 16777216 kB\n",
    )
    with pytest.raises(AdapterError, match="Linux host RAM"):
        SystemTelemetryAdapter().get_memory_info()
