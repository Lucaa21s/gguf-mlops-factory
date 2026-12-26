"""Portable benchmark validation and protocol isolation tests."""

import json
import sqlite3
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from gguf_mlops_factory.core.config import settings
from gguf_mlops_factory.core.exceptions import PipelineError
from gguf_mlops_factory.core.interfaces import BenchmarkEntry
from gguf_mlops_factory.evolution.benchmark import (
    _check_regression_and_distill,
    _parse_benchmark,
    run_empirical_benchmark,
)
from gguf_mlops_factory.features.publisher import package_and_publish


def _records() -> list[dict[str, Any]]:
    common = {"n_depth": 0, "cpu_info": "Test CPU", "gpu_info": "Test GPU", "n_threads": 14}
    return [
        common | {"n_prompt": 512, "n_gen": 0, "avg_ts": 300.5},
        common | {"n_prompt": 0, "n_gen": 128, "avg_ts": 45.25},
    ]


@pytest.mark.parametrize("records", [
    [], {}, _records()[:1], _records() + _records(),
    [_records()[0] | {"avg_ts": float("nan")}, _records()[1]],
    [_records()[0] | {"avg_ts": 10**400}, _records()[1]],
    [_records()[0] | {"n_prompt": 100}, _records()[1]],
    [_records()[0] | {"n_depth": 2}, _records()[1]],
])
def test_benchmark_rejects_incomplete_or_invalid_results(records: Any) -> None:
    with pytest.raises(PipelineError):
        _parse_benchmark(json.dumps(records), (0,))


def test_benchmark_records_exact_protocol_in_registry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "GGUF_FACTORY_ROOT", tmp_path)
    model = tmp_path / "demo-Q8_0.gguf"
    model.write_bytes(b"GGUF-benchmark")
    bundle = package_and_publish("demo", [model])
    artifact = bundle / model.name
    adapter = MagicMock()
    adapter.get_build_identity.return_value.build_id = "a" * 64
    adapter.get_build_identity.return_value.llama_cpp_commit = "b" * 40
    adapter.run_bench.return_value = json.dumps(_records())
    monkeypatch.setattr("gguf_mlops_factory.evolution.benchmark.LlamaCppAdapter", lambda: adapter)
    monkeypatch.setattr(
        "gguf_mlops_factory.evolution.benchmark._hardware", lambda: ("GPU", "driver"),
    )
    entries = run_empirical_benchmark(artifact, "demo", "Q8_0", depths=(0,))
    assert len(entries) == 1
    entry = entries[0]
    assert entry["pp_tok_s"] == 300.5 and entry["tg_tok_s"] == 45.25
    assert entry["protocol"]["prompt_tokens"] == 512
    assert entry["protocol"]["hardware_identity_complete"] is True
    with sqlite3.connect(settings.data_dir / "registry.sqlite3") as connection:
        raw = connection.execute("SELECT protocol_json FROM benchmarks").fetchone()[0]
    protocol = json.loads(raw)
    assert protocol["protocol_fingerprint"] == entry["protocol_fingerprint"]
    assert protocol["llama_cpp_build_id"] == "a" * 64
    assert protocol["artifact_sha256"]


def test_modern_regression_does_not_compare_different_protocols() -> None:
    old = BenchmarkEntry(
        timestamp="2026-01-01", model_name="demo", quant_type="Q8_0", depth=0,
        pp_tok_s=100, tg_tok_s=100, protocol={"hardware_identity_complete": True},
        protocol_fingerprint="protocol-a",
    )
    recent: BenchmarkEntry = old.copy()
    recent["pp_tok_s"] = 50
    recent["tg_tok_s"] = 50
    recent["protocol_fingerprint"] = "protocol-b"
    with patch("gguf_mlops_factory.evolution.benchmark.distill_lesson_to_agents") as distill:
        _check_regression_and_distill([old], [recent])
        distill.assert_not_called()
        recent["protocol_fingerprint"] = "protocol-a"
        _check_regression_and_distill([old], [recent])
        assert distill.call_count == 2
