import subprocess
import sys

import pytest


def test_cli_help_real() -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "gguf_mlops_factory.main", "--help"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "preflight" in proc.stdout
    assert "build-toolchain" in proc.stdout
    assert "run" in proc.stdout
    assert "bench" in proc.stdout
    assert "serve" in proc.stdout


@pytest.mark.hardware
def test_cli_preflight_real() -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "gguf_mlops_factory.main", "preflight", "--no-enforce-ram-guard"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Preflight Telemetry" in proc.stdout
    assert "Ready" in proc.stdout
