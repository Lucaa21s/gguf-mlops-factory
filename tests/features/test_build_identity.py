import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from gguf_mlops_factory.adapters.llama_cpp import LlamaCppAdapter
from gguf_mlops_factory.core.config import settings
from gguf_mlops_factory.core.exceptions import PipelineError
from gguf_mlops_factory.core.fs import compute_file_sha256
from gguf_mlops_factory.features.orchestrator import (
    PipelineConfig,
    PipelineOrchestrator,
    compute_run_fingerprint,
)

MODEL_SHA = "a" * 40
TOOLCHAIN_SHA = "c" * 40


def test_fingerprint_uses_effective_configuration(tmp_path: Path) -> None:
    config = PipelineConfig(repo_id="org/model", model_slug="demo")
    canonical = compute_run_fingerprint(config, TOOLCHAIN_SHA, model_revision=MODEL_SHA)
    equivalent = replace(
        config,
        revision="v1",
        outtype=" BF16 ",
        quant_types=["q8_0", " Q4_K_M", "Q5_K_M", "Q8_0"],
    )
    assert compute_run_fingerprint(
        equivalent, TOOLCHAIN_SHA, model_revision=MODEL_SHA
    ) == canonical
    assert compute_run_fingerprint(
        config, TOOLCHAIN_SHA, model_revision="b" * 40
    ) != canonical
    assert compute_run_fingerprint(
        config, "d" * 40, model_revision=MODEL_SHA
    ) != canonical
    assert compute_run_fingerprint(
        replace(config, model_slug="other"), TOOLCHAIN_SHA, model_revision=MODEL_SHA
    ) != canonical

    corpus = tmp_path / "corpus.txt"
    corpus.write_text("original", encoding="utf-8")
    with_corpus = replace(config, external_corpus_path=corpus)
    original = compute_run_fingerprint(with_corpus, TOOLCHAIN_SHA, model_revision=MODEL_SHA)
    corpus.write_text("changed", encoding="utf-8")
    assert compute_run_fingerprint(
        with_corpus, TOOLCHAIN_SHA, model_revision=MODEL_SHA
    ) != original


def test_fingerprint_requires_immutable_revisions() -> None:
    config = PipelineConfig(repo_id="org/model", model_slug="demo")
    with pytest.raises(PipelineError, match="model revision"):
        compute_run_fingerprint(config, TOOLCHAIN_SHA)
    with pytest.raises(PipelineError, match="llama.cpp revision"):
        compute_run_fingerprint(config, None, model_revision=MODEL_SHA)
    with pytest.raises(PipelineError, match="At least one quantization type"):
        compute_run_fingerprint(
            replace(config, quant_types=[" "]), TOOLCHAIN_SHA, model_revision=MODEL_SHA
        )


def test_pipeline_isolates_revisions_and_revalidates_cached_artifacts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "GGUF_FACTORY_ROOT", tmp_path)
    monkeypatch.setattr(settings, "LLAMA_CPP_COMMIT", TOOLCHAIN_SHA)
    monkeypatch.setattr(
        "gguf_mlops_factory.features.orchestrator.run_preflight", MagicMock()
    )
    model_info = MagicMock(return_value=SimpleNamespace(sha=MODEL_SHA))
    monkeypatch.setattr("huggingface_hub.HfApi.model_info", model_info)

    def download_snapshot(*, local_dir: Path, revision: str, **_kwargs: object) -> str:
        (local_dir / "config.json").write_text("{}", encoding="utf-8")
        (local_dir / "model.safetensors").write_bytes(revision.encode())
        return str(local_dir)

    download = MagicMock(side_effect=download_snapshot)
    monkeypatch.setattr("gguf_mlops_factory.adapters.hf_hub.snapshot_download", download)
    ensure_built = MagicMock(return_value=tmp_path / "toolchain")
    monkeypatch.setattr(LlamaCppAdapter, "ensure_built", ensure_built)
    monkeypatch.setattr(LlamaCppAdapter, "get_repo_commit", lambda self: TOOLCHAIN_SHA)

    def convert(*, model_dir: Path, out_file: Path, **_kwargs: object) -> Path:
        out_file.write_bytes((model_dir / "model.safetensors").read_bytes())
        return out_file

    converter = MagicMock(side_effect=convert)
    monkeypatch.setattr(LlamaCppAdapter, "convert_to_gguf", converter)

    def quantize(*, input_gguf: Path, output_gguf: Path, **_kwargs: object) -> Path:
        output_gguf.write_bytes(input_gguf.read_bytes() + b"-quantized")
        return output_gguf

    quantizer = MagicMock(side_effect=quantize)
    monkeypatch.setattr(LlamaCppAdapter, "quantize", quantizer)
    publish = MagicMock(return_value=tmp_path / "release")
    monkeypatch.setattr("gguf_mlops_factory.features.orchestrator.package_and_publish", publish)

    orchestrator = PipelineOrchestrator(
        PipelineConfig(
            repo_id="org/model",
            model_slug="demo",
            quant_types=["Q8_0"],
            use_imatrix=False,
        )
    )
    orchestrator.run()
    first = json.loads(orchestrator.state_file.read_text(encoding="utf-8"))
    first_base = Path(first["base_gguf"])
    first_quant = publish.call_args.kwargs["artifacts"][0]
    assert first["model_revision"] == MODEL_SHA
    assert first["requested_model_revision"] == "main"
    assert publish.call_args.kwargs["model_revision"] == MODEL_SHA
    assert publish.call_args.kwargs["parent_artifacts"][0].sha256 == compute_file_sha256(first_base)
    assert ensure_built.call_args_list[0].kwargs["pin_commit"] == TOOLCHAIN_SHA
    assert download.call_args.kwargs["revision"] == MODEL_SHA

    orchestrator.run()
    assert converter.call_count == 1
    assert quantizer.call_count == 1
    first_base.write_bytes(b"corrupted")
    orchestrator.run()
    assert converter.call_count == 2
    assert quantizer.call_count == 2
    assert publish.call_args.kwargs["artifacts"][0] != first_quant
    assert first_base.read_bytes() == MODEL_SHA.encode()

    model_info.return_value = SimpleNamespace(sha="b" * 40)
    orchestrator.run()
    second = json.loads(orchestrator.state_file.read_text(encoding="utf-8"))
    second_base = Path(second["base_gguf"])
    second_quant = publish.call_args.kwargs["artifacts"][0]
    assert first["run_fingerprint"] != second["run_fingerprint"]
    assert second["model_revision"] == "b" * 40
    assert second["model_dir"] != first["model_dir"]
    assert second_base != first_base
    assert second_quant != first_quant
    assert first_base.read_bytes() == MODEL_SHA.encode()
    assert second_base.read_bytes() == ("b" * 40).encode()
    assert first_quant.read_bytes() == MODEL_SHA.encode() + b"-quantized"
    assert converter.call_count == 3
