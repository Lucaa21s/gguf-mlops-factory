import hashlib
import os
import shutil
from pathlib import Path

from gguf_mlops_factory.adapters.hf_hub import HfHubAdapter
from gguf_mlops_factory.adapters.llama_cpp import LlamaCppAdapter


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
