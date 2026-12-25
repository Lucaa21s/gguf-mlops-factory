from collections import namedtuple
from unittest.mock import patch

import pytest

from gguf_mlops_factory.adapters.telemetry import SystemTelemetryAdapter
from gguf_mlops_factory.core.config import Settings
from gguf_mlops_factory.core.exceptions import ResourceConstraintError
from gguf_mlops_factory.core.interfaces import BenchmarkEntry, GpuMetrics, HostMetrics
from gguf_mlops_factory.evolution.benchmark import _check_regression_and_distill

_DiskUsage = namedtuple("_DiskUsage", ["total", "used", "free"])


def test_settings_hardening_defaults() -> None:
    cfg = Settings()
    assert cfg.MIN_FREE_DISK_GB == 20.0
    assert cfg.API_HOST == "127.0.0.1"
    assert cfg.API_PORT == 8088
    assert cfg.LLAMA_CPP_COMMIT is None
    assert cfg.LLAMA_API_KEY is None
    assert cfg.API_KEY is None


def test_verify_headroom_blocks_low_disk() -> None:
    adapter = SystemTelemetryAdapter()
    gpu = GpuMetrics(
        name="RTX 3060",
        total_vram_mb=12288,
        free_vram_mb=10000,
        used_vram_mb=2288,
        driver_version="560.0",
    )
    host = HostMetrics(total_memory_gb=16.0, free_memory_gb=12.0, os_build="26300")
    low_free_bytes = int(5.0 * (1024**3))

    with (
        patch.object(adapter, "get_gpu_info", return_value=gpu),
        patch.object(adapter, "get_memory_info", return_value=host),
        patch("shutil.disk_usage", return_value=_DiskUsage(100, 95, low_free_bytes)),
        pytest.raises(ResourceConstraintError, match="Insufficient disk space"),
    ):
        adapter.verify_headroom()


def test_benchmark_regression_uses_rolling_median() -> None:
    history: list[BenchmarkEntry] = [
        {
            "timestamp": "2026-12-01T00:00:00+00:00",
            "model_name": "Qwen",
            "quant_type": "IQ4_XS",
            "depth": 0,
            "pp_tok_s": 2000.0,
            "tg_tok_s": 60.0,
        },
        {
            "timestamp": "2026-12-02T00:00:00+00:00",
            "model_name": "Qwen",
            "quant_type": "IQ4_XS",
            "depth": 0,
            "pp_tok_s": 2020.0,
            "tg_tok_s": 61.0,
        },
        {
            "timestamp": "2026-12-03T00:00:00+00:00",
            "model_name": "Qwen",
            "quant_type": "IQ4_XS",
            "depth": 0,
            "pp_tok_s": 2600.0,  # single high outlier
            "tg_tok_s": 80.0,  # single high outlier
        },
    ]
    new_ok: list[BenchmarkEntry] = [
        {
            "timestamp": "2026-12-04T00:00:00+00:00",
            "model_name": "Qwen",
            "quant_type": "IQ4_XS",
            "depth": 0,
            "pp_tok_s": 1990.0,  # within 5% of median (2020.0)
            "tg_tok_s": 59.5,  # within 5% of median (61.0)
        }
    ]
    with patch("gguf_mlops_factory.evolution.benchmark.distill_lesson_to_agents") as mock_distill:
        _check_regression_and_distill(history=history, new_entries=new_ok)
        mock_distill.assert_not_called()

    new_bad: list[BenchmarkEntry] = [
        {
            "timestamp": "2026-12-05T00:00:00+00:00",
            "model_name": "Qwen",
            "quant_type": "IQ4_XS",
            "depth": 0,
            "pp_tok_s": 1800.0,  # >10% drop below median (2020.0)
            "tg_tok_s": 60.5,
        }
    ]
    with patch("gguf_mlops_factory.evolution.benchmark.distill_lesson_to_agents") as mock_distill:
        _check_regression_and_distill(history=history, new_entries=new_bad)
        mock_distill.assert_called_once()