import hashlib
import os
import shutil
import subprocess
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from gguf_mlops_factory.adapters.hf_hub import HfHubAdapter
from gguf_mlops_factory.adapters.llama_cpp import LlamaCppAdapter
from gguf_mlops_factory.core.config import settings


def test_toolchain_discovery_real() -> None:
    adapter = LlamaCppAdapter()
    assert adapter.repo_url.endswith("ggml-org/llama.cpp")
    assert shutil.which("git") is not None
    assert shutil.which("cmake") is not None


def test_real_file_sha256(tmp_path: Path) -> None:
    hub = HfHubAdapter()
    payload = b"dummy_gguf_data"
    test_file = tmp_path / "sample_artifact.gguf"
    test_file.write_bytes(payload)

    digest = hub.compute_sha256(test_file)
    assert digest == hashlib.sha256(payload).hexdigest()


def test_hf_hub_env_real() -> None:
    hub = HfHubAdapter()
    assert hub.api is not None
    assert os.environ.get("HF_HUB_ENABLE_HF_TRANSFER") == "1"


def test_build_serve_command_router_defaults(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    adapter = LlamaCppAdapter()
    server_bin = tmp_path / "llama-server.exe"
    server_bin.write_bytes(b"")
    cache_dir = tmp_path / "prompt-cache"

    monkeypatch.setattr(adapter, "_find_binary", lambda name: server_bin)

    cmd = adapter.build_serve_command(disk_cache_dir=cache_dir)

    assert cmd[0] == str(server_bin)
    assert "--models-dir" in cmd
    assert cmd[cmd.index("--models-dir") + 1] == str(settings.outputs_dir)
    assert "--models-autoload" in cmd
    assert "--models-memory-margin" in cmd
    assert cmd[cmd.index("--models-memory-margin") + 1] == "512"
    assert "--models-max" not in cmd
    assert cmd[cmd.index("--port") + 1] == "0"
    assert cmd[cmd.index("-c") + 1] == "0"
    assert "-fit" in cmd and cmd[cmd.index("-fit") + 1] == "on"
    assert cmd[cmd.index("--fit-target") + 1] == "512"
    assert cmd[cmd.index("--fit-ctx") + 1] == "4096"
    assert cmd[cmd.index("-fa") + 1] == "on"
    assert cmd[cmd.index("-ctk") + 1] == "q8_0"
    assert cmd[cmd.index("-ctv") + 1] == "q8_0"
    assert cmd[cmd.index("-np") + 1] == "-1"
    assert cmd[cmd.index("--cors-origins") + 1] == "localhost"
    assert cmd[cmd.index("--spec-type") + 1] == "ngram-mod"
    assert cmd[cmd.index("--spec-ngram-mod-n-max") + 1] == "8"
    assert cmd[cmd.index("--spec-ngram-mod-n-min") + 1] == "2"
    assert cmd[cmd.index("-cdisk") + 1] == str(cache_dir)
    assert cmd[cmd.index("--cache-disk-max-size") + 1] == "4096"


def test_build_serve_command_draft_model_and_overrides(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    adapter = LlamaCppAdapter()
    server_bin = tmp_path / "llama-server.exe"
    server_bin.write_bytes(b"")
    model_path = tmp_path / "model.gguf"
    draft_path = tmp_path / "draft.gguf"
    mmproj_path = tmp_path / "mmproj.gguf"

    monkeypatch.setattr(adapter, "_find_binary", lambda name: server_bin)

    cmd = adapter.build_serve_command(
        model_gguf=model_path,
        fit_vram=False,
        tensor_override="ffn_up=CPU",
        draft_model=draft_path,
        draft_max=6,
        draft_min=1,
        mmproj=mmproj_path,
    )

    assert cmd[cmd.index("-m") + 1] == str(model_path)
    assert "--models-dir" not in cmd
    assert "-fit" not in cmd
    assert cmd[cmd.index("-ot") + 1] == "ffn_up=CPU"
    assert cmd[cmd.index("-md") + 1] == str(draft_path)
    assert cmd[cmd.index("--spec-draft-n-max") + 1] == "6"
    assert cmd[cmd.index("--spec-draft-n-min") + 1] == "1"
    assert "--spec-type" not in cmd
    assert cmd[cmd.index("--mmproj") + 1] == str(mmproj_path)


def test_serve_enables_default_disk_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    adapter = LlamaCppAdapter()
    server_bin = tmp_path / "llama-server.exe"
    server_bin.write_bytes(b"")

    monkeypatch.setattr(settings, "GGUF_FACTORY_ROOT", tmp_path)
    monkeypatch.setattr(adapter, "_find_binary", lambda name: server_bin)
    mock_run = MagicMock(return_value=subprocess.CompletedProcess(args=[], returncode=0))
    monkeypatch.setattr(subprocess, "run", mock_run)

    adapter.serve()

    called_cmd: list[str] = mock_run.call_args.args[0]
    expected_cache = tmp_path / "data" / "prompt-cache"
    assert expected_cache.exists()
    assert called_cmd[called_cmd.index("-cdisk") + 1] == str(expected_cache)
    assert called_cmd[called_cmd.index("--cache-disk-max-size") + 1] == "4096"


def test_run_bench_modern_flags(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    adapter = LlamaCppAdapter()
    bench_bin = tmp_path / "llama-bench.exe"
    bench_bin.write_bytes(b"")
    model_path = tmp_path / "model.gguf"

    monkeypatch.setattr(adapter, "_find_binary", lambda name: bench_bin)
    mock_run = MagicMock(
        return_value=subprocess.CompletedProcess(args=[], returncode=0, stdout="[]")
    )
    monkeypatch.setattr(subprocess, "run", mock_run)

    output = adapter.run_bench(model_gguf=model_path)

    assert output == "[]"
    called_cmd: list[str] = mock_run.call_args.args[0]
    assert called_cmd[0] == str(bench_bin)
    assert called_cmd[called_cmd.index("-m") + 1] == str(model_path)
    assert called_cmd[called_cmd.index("-ngl") + 1] == "-1"
    assert called_cmd[called_cmd.index("-fa") + 1] == "on"
    assert called_cmd[called_cmd.index("-ctk") + 1] == "q8_0"
    assert called_cmd[called_cmd.index("-ctv") + 1] == "q8_0"
    assert called_cmd[called_cmd.index("-t") + 1] == str(settings.CPU_THREADS)
    assert called_cmd[called_cmd.index("-o") + 1] == "json"
