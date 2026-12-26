"""Regression tests for immutable provenance and artifact-correlated catalog evidence."""

import sqlite3
from pathlib import Path

import pytest

from gguf_mlops_factory.core.contracts import (
    ArtifactFileRecord,
    ArtifactManifest,
    CalibrationIdentity,
    ImatrixRecipe,
    ModelCapability,
    RegistryQuery,
    ToolchainVersions,
)
from gguf_mlops_factory.registry import RegistryStore


@pytest.fixture
def store(tmp_path: Path) -> RegistryStore:
    return RegistryStore(tmp_path / "registry.sqlite3")


def _manifest(version: str = "first", quant: str = "Q4_K_M") -> ArtifactManifest:
    return ArtifactManifest(
        manifest_id=f"manifest-{version}",
        build_id=f"build-{version}",
        build_parameters_hash="c" * 16,
        model_id="org/model",
        model_revision=("a" if version == "first" else "b") * 40,
        model_slug="model",
        toolchain_versions=ToolchainVersions(python_version="3.13.0", cuda_arch="86"),
        files=(
            ArtifactFileRecord(
                artifact_id="weights",
                filename=f"model-{quant}.gguf",
                role="weights",
                quant_type=quant,
                sha256="d" * 64,
                size_bytes=1024,
            ),
        ),
    )


def _capability(**kwargs: object) -> ModelCapability:
    return ModelCapability.model_validate(
        {
            "model_id": "org/model", "architecture": "llama", "max_context": 32768,
            "available_quants": ["Q4_K_M", "Q8_0"],
        } | kwargs
    )


def _measure(
    store: RegistryStore, artifact_id: str, vram_mb: int = 5000, context: int = 8192,
) -> None:
    store.add_resource_profile(
        "org/model", "Q4_K_M", vram_mb, context_size=context, gpu_name="Test GPU",
        measured=True, source="measurement", artifact_id=artifact_id,
    )


def _quality(store: RegistryStore, artifact_id: str, eval_id: str, kld: float) -> None:
    store.add_evaluation(
        eval_id, artifact_id, eval_id, 5.0, kld, 97.0, "pass",
        protocol={"context_size": 4096, "eval_file_sha256": "e" * 64},
    )


def test_full_manifest_persisted_and_conflicting_extra_provenance_rejected(
    store: RegistryStore,
) -> None:
    calibration = CalibrationIdentity(
        corpus_source="synthetic", corpus_sha256="a" * 64, corpus_size_bytes=120,
        imatrix_recipe=ImatrixRecipe(ctx_size=4096, n_gpu_layers=0, cpu_threads=4),
    )
    manifest = _manifest().model_copy(update={"calibration": calibration})
    store.register_manifest(manifest)
    store.register_manifest(manifest)
    assert store.get_manifest(manifest.build_id) == manifest
    changed = manifest.model_copy(update={"calibration": None})
    with pytest.raises(ValueError, match="different content"):
        store.register_manifest(changed)
    assert store.get_manifest(manifest.build_id) == manifest
    assert store.get_manifest("unknown") is None


def test_manifest_v2_roundtrip_preserves_content_identity(store: RegistryStore) -> None:
    manifest = _manifest().as_versioned()
    store.register_manifest(manifest)
    assert store.get_manifest(manifest.build_id) == manifest


def test_migrating_v3_preserves_records_without_fabricating_provenance(
    store: RegistryStore,
) -> None:
    manifest = _manifest()
    store.register_manifest(manifest)
    store.upsert_capability(_capability())
    store.add_resource_profile("org/model", "Q4_K_M", 5000, gpu_name="Test GPU", measured=True)
    _quality(store, "build-first:weights", "eval-first", 0.03)
    # Recreate the previous schema using only temporary test data.
    with sqlite3.connect(store.database_path) as connection:
        connection.execute("DROP INDEX idx_resource_artifact")
        connection.execute("ALTER TABLE resource_profiles DROP COLUMN artifact_id")
        connection.execute("ALTER TABLE capabilities DROP COLUMN eval_id")
        connection.execute("ALTER TABLE builds DROP COLUMN manifest_json")
        connection.execute("ALTER TABLE benchmarks DROP COLUMN protocol_json")
        connection.execute("PRAGMA user_version = 3")
    migrated = RegistryStore(store.database_path)
    assert migrated.get_manifest(manifest.build_id) is None
    with sqlite3.connect(store.database_path) as connection:
        assert connection.execute("PRAGMA user_version").fetchone()[0] == 5
        assert connection.execute("SELECT COUNT(*) FROM evaluations").fetchone()[0] == 1
        assert connection.execute("SELECT artifact_id FROM resource_profiles").fetchone()[0] is None
        assert connection.execute("PRAGMA foreign_key_check").fetchall() == []
    assert migrated.query_capabilities(RegistryQuery(measured_vram_only=True)) == []
    assert migrated.query_capabilities(RegistryQuery(max_mean_kld=0.05))
    migrated.register_manifest(manifest)
    assert migrated.get_manifest(manifest.build_id) == manifest


def test_quantization_uses_registered_inventory_not_manual_claim(store: RegistryStore) -> None:
    store.upsert_capability(_capability())
    declared = store.query_capabilities(RegistryQuery(quant_types=("Q8_0",)))
    assert declared[0]["match_scope"] == "model_declaration"
    assert store.query_capabilities(
        RegistryQuery(quant_types=("Q8_0",), require_registered_artifact=True)
    ) == []
    store.register_manifest(_manifest())
    assert store.query_capabilities(RegistryQuery(quant_types=("Q8_0",))) == []
    actual = store.query_capabilities(
        RegistryQuery(quant_types=("Q4_K_M",), require_registered_artifact=True)
    )[0]
    assert actual["registered_quants"] == ["Q4_K_M"]
    assert actual["available_quants"] == ["Q4_K_M", "Q8_0"]
    assert actual["matching_quants"] == ["Q4_K_M"]
    assert actual["match_scope"] == "registered_artifacts"
    assert actual["capability_scope"] == "model_declaration"


def test_measurement_does_not_leak_across_builds_or_join_with_wrong_quality(
    store: RegistryStore,
) -> None:
    store.register_manifest(_manifest())
    store.register_manifest(_manifest("second"))
    store.upsert_capability(_capability())
    _measure(store, "build-first:weights")
    _quality(store, "build-first:weights", "eval-first", 0.2)
    _quality(store, "build-second:weights", "eval-second", 0.01)
    # A legacy model-wide measurement must not be attached to the second build.
    store.add_resource_profile(
        "org/model", "Q4_K_M", 4000, context_size=8192, gpu_name="Test GPU", measured=True
    )
    query = RegistryQuery(measured_vram_only=True, max_vram_mb=6000, max_mean_kld=0.05)
    assert store.query_capabilities(query) == []
    _measure(store, "build-second:weights", vram_mb=5500)
    result = store.query_capabilities(query)[0]
    assert result["min_measured_vram_mb"] == 5500
    artifact = result["matching_artifacts"][0]
    assert artifact["build_id"] == "build-second"
    assert artifact["model_revision"] == "b" * 40
    assert artifact["matching_resource_profiles"][0]["artifact_id"] == "build-second:weights"
    assert artifact["matching_resource_profiles"][0]["evidence_scope"] == "artifact"


def test_measured_only_without_budget_and_gpu_context_filters(store: RegistryStore) -> None:
    store.register_manifest(_manifest())
    store.upsert_capability(_capability(estimated_vram_mb={"Q4_K_M": 4000}))
    assert store.query_capabilities(RegistryQuery(measured_vram_only=True)) == []
    _measure(store, "build-first:weights", context=4096)
    assert store.query_capabilities(RegistryQuery(measured_vram_only=True, min_context=8192)) == []
    assert store.query_capabilities(RegistryQuery(measured_vram_only=True, gpu_name="Other")) == []
    matched = store.query_capabilities(
        RegistryQuery(measured_vram_only=True, gpu_name="test gpu", min_context=4096)
    )
    assert matched[0]["min_measured_vram_mb"] == 5000
    assert matched[0]["matching_resource_profiles"][0]["measured"] is True


def test_build_filters_and_summary_refer_to_selected_artifacts(store: RegistryStore) -> None:
    first = _manifest()
    second = _manifest("second", "Q8_0").model_copy(update={"validation_status": "pass"})
    store.register_manifest(first)
    store.register_manifest(second)
    store.upsert_capability(_capability(estimated_vram_mb={"Q4_K_M": 3000, "Q8_0": 9000}))
    _quality(store, "build-first:weights", "eval-first", 0.2)
    _quality(store, "build-second:weights", "eval-second", 0.01)
    result = store.query_capabilities(
        RegistryQuery(model_revision=second.model_revision, build_validation_status="pass")
    )[0]
    assert result["matching_quants"] == ["Q8_0"]
    assert result["min_estimated_vram_mb"] == 9000
    assert result["matching_artifacts"][0]["build_id"] == second.build_id
    assert result["matching_artifacts"][0]["manifest_available"] is True
    assert store.query_capabilities(
        RegistryQuery(build_id=first.build_id, build_validation_status="pass")
    ) == []
    quality_only = store.query_capabilities(RegistryQuery(max_mean_kld=0.05))[0]
    assert quality_only["min_estimated_vram_mb"] == 9000


def test_profile_requires_valid_artifact_and_measurement_metadata(store: RegistryStore) -> None:
    store.register_manifest(_manifest())
    with pytest.raises(ValueError, match="GPU name and context"):
        store.add_resource_profile(
            "org/model", "Q4_K_M", 5000, measured=True, artifact_id="build-first:weights"
        )
    with pytest.raises(ValueError, match="does not match"):
        store.add_resource_profile("org/model", "Q8_0", 5000, artifact_id="build-first:weights")
    with pytest.raises(ValueError, match="does not match"):
        store.add_resource_profile("other/model", "Q4_K_M", 5000, artifact_id="build-first:weights")
    with pytest.raises(ValueError, match="does not match"):
        store.add_resource_profile("org/model", "Q4_K_M", 5000, artifact_id="missing")


def test_capability_evaluation_reference_must_belong_to_model(store: RegistryStore) -> None:
    store.register_manifest(_manifest())
    _quality(store, "build-first:weights", "eval-first", 0.01)
    store.upsert_capability(_capability(eval_id="eval-first"))
    assert store.query_capabilities(RegistryQuery())[0]["eval_id"] == "eval-first"
    with pytest.raises(ValueError, match="does not belong"):
        store.upsert_capability(_capability(model_id="other/model", eval_id="eval-first"))
    with pytest.raises(ValueError, match="does not belong"):
        store.upsert_capability(_capability(eval_id="missing"))
    assert store.query_capabilities(RegistryQuery())[0]["eval_id"] == "eval-first"


def test_legacy_declaration_measured_only_does_not_assume_context(store: RegistryStore) -> None:
    store.upsert_capability(_capability())
    store.add_resource_profile("org/model", "Q4_K_M", 5000, measured=True)
    matched = store.query_capabilities(RegistryQuery(measured_vram_only=True))[0]
    assert matched["match_scope"] == "model_declaration"
    assert matched["matching_resource_profiles"][0]["evidence_scope"] == "model_quant"
    assert store.query_capabilities(RegistryQuery(measured_vram_only=True, min_context=4096)) == []
    assert store.query_capabilities(
        RegistryQuery(measured_vram_only=True, gpu_name="Test GPU")
    ) == []


def test_declaration_ignores_undeclared_resource_profiles(store: RegistryStore) -> None:
    store.upsert_capability(_capability(available_quants=["Q4_K_M"]))
    store.add_resource_profile("org/model", "Q8_0", 1000, measured=True)
    assert store.query_capabilities(RegistryQuery(max_vram_mb=2000)) == []
    assert store.query_capabilities(RegistryQuery(measured_vram_only=True)) == []

    store.add_resource_profile("org/model", "Q4_K_M", 5000, measured=True)
    for query in (
        RegistryQuery(),
        RegistryQuery(measured_vram_only=True),
        RegistryQuery(quant_types=("Q4_K_M",), measured_vram_only=True),
    ):
        result = store.query_capabilities(query)[0]
        assert result["matching_quants"] == ["Q4_K_M"]
        assert [p["quant_type"] for p in result["matching_resource_profiles"]] == ["Q4_K_M"]
        assert result["min_measured_vram_mb"] == 5000

    store.upsert_capability(_capability(available_quants=[]))
    assert store.query_capabilities(RegistryQuery(measured_vram_only=True)) == []
    result = store.query_capabilities(RegistryQuery())[0]
    assert result["matching_quants"] == []
    assert result["matching_resource_profiles"] == []
    assert result["min_measured_vram_mb"] is None


def test_quality_filters_do_not_mix_multiple_evaluations(store: RegistryStore) -> None:
    store.register_manifest(_manifest())
    store.upsert_capability(_capability())
    store.add_evaluation("first", "build-first:weights", "fp1", 5.0, 0.01, 80.0, "warn")
    store.add_evaluation("second", "build-first:weights", "fp2", 5.0, 0.2, 99.0, "pass")
    assert store.query_capabilities(
        RegistryQuery(max_mean_kld=0.05, min_same_top_p_pct=95.0)
    ) == []


def test_undeclared_registered_quant_is_searchable(store: RegistryStore) -> None:
    store.register_manifest(_manifest(quant="Q6_K"))
    store.upsert_capability(_capability())
    result = store.query_capabilities(RegistryQuery(quant_types=("Q6_K",)))[0]
    assert result["registered_quants"] == ["Q6_K"]
    assert result["matching_artifacts"][0]["quant_type"] == "Q6_K"


def test_resolver_rejects_conflicting_adjacent_manifest(
    store: RegistryStore, tmp_path: Path
) -> None:
    manifest = _manifest()
    store.register_manifest(manifest)
    file = tmp_path / manifest.files[0].filename
    manifest_path = tmp_path / "MANIFEST.json"
    manifest_path.write_text(manifest.model_dump_json(), encoding="utf-8")
    assert store.resolve_artifact_id(file, manifest.files[0].sha256) == "build-first:weights"
    changed = manifest.model_copy(update={"model_slug": "changed"})
    manifest_path.write_text(changed.model_dump_json(), encoding="utf-8")
    assert store.resolve_artifact_id(file, manifest.files[0].sha256) is None
