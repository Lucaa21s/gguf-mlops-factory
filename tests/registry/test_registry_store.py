from pathlib import Path

import pytest

from gguf_mlops_factory.core.contracts import (
    ArtifactFileRecord,
    ArtifactManifest,
    ModelCapability,
    ToolchainVersions,
)
from gguf_mlops_factory.core.exceptions import PipelineError
from gguf_mlops_factory.registry import ArtifactRegistryStore


def _sample_manifest(params_hash: str = "hash1234") -> ArtifactManifest:
    return ArtifactManifest(
        manifest_id="manifest-001",
        model_id="Qwen/Qwen3-VL-8B-Instruct",
        model_revision="main",
        build_id="build-001",
        run_fingerprint="fp-001",
        build_parameters_hash=params_hash,
        toolchain_versions=ToolchainVersions(
            llama_cpp_commit="47bde17",
            python_version="3.13.0",
            cuda_arch="86",
        ),
        validation_status="pass",
        files=(
            ArtifactFileRecord(
                artifact_id="qwen3-vl:abc123",
                filename="Qwen3-VL-8B-Instruct-IQ4_XS.gguf",
                role="weights",
                quant_type="IQ4_XS",
                sha256="abc123",
                size_bytes=4_900_000_000,
                delivery_mode="hardlink",
            ),
        ),
    )


def test_register_manifest_idempotent_and_immutable(tmp_path: Path) -> None:
    store = ArtifactRegistryStore(db_path=tmp_path / "registry.db")
    manifest = _sample_manifest()
    store.register_manifest(manifest)
    store.register_manifest(manifest)  # idempotent

    artifacts = store.list_artifacts(model_id="Qwen/Qwen3-VL-8B-Instruct", quant_type="IQ4_XS")
    assert len(artifacts) == 1
    assert artifacts[0].delivery_mode == "hardlink"

    with pytest.raises(PipelineError, match="immutable"):
        store.register_manifest(_sample_manifest(params_hash="different"))


def test_capability_catalog_and_best_eval(tmp_path: Path) -> None:
    store = ArtifactRegistryStore(db_path=tmp_path / "registry.db")
    store.upsert_capability(
        ModelCapability(
            model_id="Qwen/Qwen3-VL-8B-Instruct",
            architecture="Qwen3VLForConditionalGeneration",
            modalities=("text", "image"),
            max_context=62208,
            tool_calling=True,
            structured_output=True,
            available_quants=("IQ4_XS",),
            estimated_vram_mb={"IQ4_XS": 5200},
            eval_id="eval-vl-1",
            validation_status="pass",
        )
    )
    store.upsert_capability(
        ModelCapability(
            model_id="Qwen/Qwen3.5-9B",
            architecture="Qwen3_5ForConditionalGeneration",
            modalities=("text", "image"),
            max_context=262144,
            tool_calling=True,
            available_quants=("IQ4_XS", "Q8_0"),
            estimated_vram_mb={"IQ4_XS": 5800, "Q8_0": 9900},
            validation_status="fail",
        )
    )

    matches = store.query_models(
        modality="image",
        min_context=32768,
        tool_calling=True,
        max_vram_mb=8192,
        only_passing=True,
    )
    assert [m.model_id for m in matches] == ["Qwen/Qwen3-VL-8B-Instruct"]

    store.record_eval(
        eval_id="eval-a",
        model_id="Qwen/Qwen3-VL-8B-Instruct",
        quant_type="Q4_K_M",
        eval_fingerprint="fp-1",
        status="pass",
        mean_kld=0.0161,
        same_top_p_pct=95.7,
    )
    store.record_eval(
        eval_id="eval-b",
        model_id="Qwen/Qwen3-VL-8B-Instruct",
        quant_type="IQ4_XS",
        eval_fingerprint="fp-2",
        status="pass",
        mean_kld=0.0116,
        same_top_p_pct=98.2,
    )
    best = store.best_eval_for_model("Qwen/Qwen3-VL-8B-Instruct")
    assert best is not None
    assert best["eval_id"] == "eval-b"