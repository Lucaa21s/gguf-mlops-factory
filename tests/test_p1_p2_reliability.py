import hashlib
import json
import shutil
import subprocess
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from gguf_mlops_factory.adapters.llama_cpp import REQUIRED_BINARIES, LlamaCppAdapter
from gguf_mlops_factory.adapters.telemetry import SystemTelemetryAdapter
from gguf_mlops_factory.core.config import settings
from gguf_mlops_factory.core.contracts import (
    ArtifactFileRecord,
    ArtifactManifest,
    ToolchainVersions,
)
from gguf_mlops_factory.core.exceptions import AdapterError, PipelineError
from gguf_mlops_factory.core.interfaces import GpuMetrics, HostMetrics
from gguf_mlops_factory.evolution.benchmark import _load_history
from gguf_mlops_factory.features.imatrix import generate_imatrix
from gguf_mlops_factory.features.quality import _load_quality_history
from gguf_mlops_factory.registry import RegistryStore
from gguf_mlops_factory.registry.ingestion import (
    _normalize_legacy_path,
    migrate_legacy_history,
)


def test_ensure_built_rebuilds_when_pin_commit_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "GGUF_FACTORY_ROOT", tmp_path)
    adapter = LlamaCppAdapter()
    adapter.repo_dir.mkdir(parents=True)
    bin_dir = adapter.build_dir / "bin"
    bin_dir.mkdir(parents=True)
    for name in REQUIRED_BINARIES:
        (bin_dir / f"{name}.exe").write_bytes(b"")

    monkeypatch.setattr(shutil, "which", lambda tool: f"/fake/{tool}")
    monkeypatch.setattr(adapter, "get_repo_commit", lambda: "oldsha1234567890")
    mock_run = MagicMock(return_value=subprocess.CompletedProcess(args=[], returncode=0))
    monkeypatch.setattr(subprocess, "run", mock_run)

    adapter.ensure_built(pin_commit="newsha0987654321")

    calls = [c.args[0] for c in mock_run.call_args_list]
    assert any("fetch" in cmd for cmd in calls)
    assert any("checkout" in cmd for cmd in calls)
    assert any(cmd[0] == "cmake" and "-B" in cmd for cmd in calls)
    assert any(cmd[0] == "cmake" and "--build" in cmd for cmd in calls)


def test_ensure_built_skips_when_pin_commit_matches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "GGUF_FACTORY_ROOT", tmp_path)
    adapter = LlamaCppAdapter()
    adapter.repo_dir.mkdir(parents=True)
    bin_dir = adapter.build_dir / "bin"
    bin_dir.mkdir(parents=True)
    for name in REQUIRED_BINARIES:
        (bin_dir / f"{name}.exe").write_bytes(b"")

    monkeypatch.setattr(shutil, "which", lambda tool: f"/fake/{tool}")
    monkeypatch.setattr(adapter, "get_repo_commit", lambda: "samesha1234567890")
    mock_run = MagicMock(return_value=subprocess.CompletedProcess(args=[], returncode=0))
    monkeypatch.setattr(subprocess, "run", mock_run)

    adapter.ensure_built(pin_commit="samesha")
    mock_run.assert_not_called()


def test_ensure_built_wraps_git_clone_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "GGUF_FACTORY_ROOT", tmp_path)
    adapter = LlamaCppAdapter()
    monkeypatch.setattr(shutil, "which", lambda tool: f"/fake/{tool}")
    monkeypatch.setattr(
        subprocess,
        "run",
        MagicMock(side_effect=subprocess.CalledProcessError(128, ["git", "clone"])),
    )

    with pytest.raises(AdapterError, match="Failed to clone"):
        adapter.ensure_built()


def test_serve_passes_api_key_via_env_not_argv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "GGUF_FACTORY_ROOT", tmp_path)
    adapter = LlamaCppAdapter()
    server_bin = tmp_path / "llama-server.exe"
    server_bin.write_bytes(b"")
    monkeypatch.setattr(adapter, "_find_binary", lambda name: server_bin)
    mock_run = MagicMock(return_value=subprocess.CompletedProcess(args=[], returncode=0))
    monkeypatch.setattr(subprocess, "run", mock_run)

    adapter.serve(api_key="super-secret-key")

    called_cmd: list[str] = mock_run.call_args.args[0]
    called_env: dict[str, str] = mock_run.call_args.kwargs["env"]
    assert "--api-key" not in called_cmd
    assert "super-secret-key" not in called_cmd
    assert called_env["LLAMA_API_KEY"] == "super-secret-key"


def test_generate_imatrix_passes_computed_n_gpu_layers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "GGUF_FACTORY_ROOT", tmp_path)
    model_gguf = tmp_path / "base.gguf"
    model_gguf.write_bytes(b"gguf")
    cal_file = tmp_path / "cal.txt"
    cal_file.write_text("calibration", encoding="utf-8")

    gpu = GpuMetrics(
        name="RTX 3060",
        total_vram_mb=12288,
        free_vram_mb=11000,
        used_vram_mb=1288,
        driver_version="560.0",
    )
    host = HostMetrics(total_memory_gb=16.0, free_memory_gb=12.0, os_build="26300")
    monkeypatch.setattr(
        SystemTelemetryAdapter,
        "verify_headroom",
        lambda self, **kwargs: (gpu, host),
    )
    monkeypatch.setattr(LlamaCppAdapter, "ensure_built", lambda self: tmp_path)

    captured: dict[str, object] = {}

    def fake_compute_imatrix(self: LlamaCppAdapter, **kwargs: object) -> Path:
        captured.update(kwargs)
        return Path(str(kwargs["out_imatrix"]))

    monkeypatch.setattr(LlamaCppAdapter, "compute_imatrix", fake_compute_imatrix)

    generate_imatrix(model_gguf=model_gguf, calibration_file=cal_file, model_slug="demo")
    assert captured["ctx_size"] == 1024
    assert captured["n_gpu_layers"] == 99


def test_migrate_legacy_quality_without_fingerprint_and_windows_path(
    tmp_path: Path,
) -> None:
    assert _normalize_legacy_path(r"outputs\Qwen\model-Q8_0.gguf").parts == (
        "outputs",
        "Qwen",
        "model-Q8_0.gguf",
    )

    store = RegistryStore(tmp_path / "registry.sqlite3")
    artifact_path = tmp_path / "model-Q8_0.gguf"
    artifact_path.write_bytes(b"legacy-q8-bytes")
    digest = hashlib.sha256(artifact_path.read_bytes()).hexdigest()

    store.register_manifest(
        ArtifactManifest(
            manifest_id="manifest-legacy",
            model_id="Qwen2.5-3B-Instruct",
            model_revision="a" * 40,
            build_id="build-legacy",
            run_fingerprint="run-legacy",
            build_parameters_hash="b" * 16,
            toolchain_versions=ToolchainVersions(
                llama_cpp_commit="c" * 40,
                python_version="3.13.0",
                cuda_arch="86",
            ),
            files=(
                ArtifactFileRecord(
                    artifact_id="Qwen2.5-3B-Instruct:q8",
                    filename=artifact_path.name,
                    role="weights",
                    quant_type="Q8_0",
                    sha256=digest,
                    size_bytes=artifact_path.stat().st_size,
                ),
            ),
        )
    )

    evals_dir = tmp_path / "evals"
    evals_dir.mkdir()
    # Entry intentionally omits eval_fingerprint, matching real committed evals/quality.json.
    (evals_dir / "quality.json").write_text(
        json.dumps(
            [
                {
                    "timestamp": "2026-12-24T20:33:11.929886+00:00",
                    "model_name": "Qwen2.5-3B-Instruct",
                    "quant_type": "Q8_0",
                    "model_path": str(artifact_path),
                    "ppl": None,
                    "mean_kld": 0.001272,
                    "same_top_p_pct": 98.235,
                    "status": "pass",
                }
            ]
        ),
        encoding="utf-8",
    )

    first = migrate_legacy_history(evals_dir, store)
    second = migrate_legacy_history(evals_dir, store)
    assert first == {"quality": 1, "benchmarks": 0, "skipped": 0}
    assert second == {"quality": 1, "benchmarks": 0, "skipped": 0}


def test_corrupted_history_json_raises_pipeline_error(tmp_path: Path) -> None:
    bad_quality = tmp_path / "quality.json"
    bad_quality.write_text("{corrupted", encoding="utf-8")
    with pytest.raises(PipelineError, match="Corrupted quality history JSON"):
        _load_quality_history(bad_quality)

    bad_bench = tmp_path / "benchmarks.json"
    bad_bench.write_text("[{broken", encoding="utf-8")
    with pytest.raises(PipelineError, match="Corrupted benchmark history JSON"):
        _load_history(bad_bench)
