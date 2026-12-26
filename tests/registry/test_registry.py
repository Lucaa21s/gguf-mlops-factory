import hashlib
import json
import sqlite3
from pathlib import Path

import pytest

from gguf_mlops_factory.core.contracts import (
    ArtifactFileRecord,
    ArtifactManifest,
    ModelCapability,
    ParentArtifactRef,
    RegistryQuery,
    ToolchainVersions,
)
from gguf_mlops_factory.registry import ModelCapabilityCatalog, RegistryStore
from gguf_mlops_factory.registry.ingestion import ingest_manifest, migrate_legacy_history


@pytest.fixture
def store(tmp_path: Path) -> RegistryStore:
    return RegistryStore(tmp_path / "registry.sqlite3")


def _manifest() -> ArtifactManifest:
    return ArtifactManifest(
        manifest_id="manifest-abc",
        model_id="org/model",
        model_revision="a" * 40,
        build_id="build-abc",
        run_fingerprint="run-abc",
        build_parameters_hash="b" * 64,
        toolchain_versions=ToolchainVersions(
            llama_cpp_commit="c" * 40,
            python_version="3.13.0",
            cuda_arch="86",
        ),
        parent_artifacts=(
            ParentArtifactRef(role="base_gguf", filename="model-bf16.gguf", sha256="d" * 64),
        ),
        files=(
            ArtifactFileRecord(
                artifact_id="org/model:artifact-abc",
                filename="model-Q4_K_M.gguf",
                role="weights",
                quant_type="Q4_K_M",
                sha256="e" * 64,
                size_bytes=1024,
                delivery_mode="copy",
            ),
        ),
    )


def test_registry_initializes_and_is_idempotent(tmp_path: Path) -> None:
    path = tmp_path / "nested" / "registry.sqlite3"
    RegistryStore(path)
    RegistryStore(path)
    assert path.exists()


def test_manifest_registration_and_ingestion_are_idempotent(
    store: RegistryStore, tmp_path: Path
) -> None:
    manifest = _manifest()
    path = tmp_path / "MANIFEST.json"
    path.write_text(manifest.model_dump_json(), encoding="utf-8")

    imported = ingest_manifest(path, store)
    store.register_manifest(imported)

    results = store.query_capabilities(RegistryQuery())
    assert results == []  # Manifest ingestion does not invent model capabilities.


def test_catalog_filters_modalities_context_and_resource_profile(
    store: RegistryStore,
) -> None:
    store.upsert_capability(
        ModelCapability(
            model_id="org/vision-model",
            architecture="qwen2_vl",
            modalities=("text", "image"),
            max_context=32768,
            available_quants=("Q4_K_M",),
            estimated_vram_mb={"Q4_K_M": 7600},
            validation_status="pass",
        )
    )
    catalog = ModelCapabilityCatalog(store)
    results = catalog.search(
        RegistryQuery(
            required_modalities=("text", "image"),
            min_context=8192,
            max_vram_mb=8000,
            quant_types=("Q4_K_M",),
            validation_status="pass",
        )
    )
    assert [item["model_id"] for item in results] == ["org/vision-model"]
    assert results[0]["min_estimated_vram_mb"] == 7600


def test_quality_and_quant_filters_must_match_same_artifact(
    store: RegistryStore,
) -> None:
    store.register_manifest(_manifest())
    store.upsert_capability(
        ModelCapability(
            model_id="org/model",
            architecture="llama",
            max_context=8192,
            available_quants=("Q4_K_M",),
            validation_status="pass",
        )
    )
    store.add_evaluation(
        eval_id="eval-abc",
        artifact_id="build-abc:org/model:artifact-abc",
        eval_fingerprint="fingerprint-abc",
        ppl=5.2,
        mean_kld=0.03,
        same_top_p_pct=97.0,
        status="pass",
        protocol={
            "eval_file_sha256": "f" * 64,
            "base_gguf_sha256": "a" * 64,
            "context_size": 4096,
        },
    )

    result = store.query_capabilities(
        RegistryQuery(
            quant_types=("Q4_K_M",),
            max_mean_kld=0.05,
            min_same_top_p_pct=95.0,
        )
    )
    assert len(result) == 1
    assert result[0]["matching_artifacts"][0]["mean_kld"] == 0.03
    assert result[0]["matching_artifacts"][0]["quant_type"] == "Q4_K_M"
    protocol_match = store.query_capabilities(
        RegistryQuery(
            max_mean_kld=0.05,
            eval_file_sha256="f" * 64,
            baseline_sha256="a" * 64,
            eval_context_size=4096,
            evaluation_status="pass",
        )
    )
    assert len(protocol_match) == 1
    protocol_mismatch = store.query_capabilities(
        RegistryQuery(max_mean_kld=0.05, eval_file_sha256="0" * 64)
    )
    assert protocol_mismatch == []

    no_match = store.query_capabilities(
        RegistryQuery(quant_types=("Q4_K_M",), max_mean_kld=0.01)
    )
    assert no_match == []

    other_manifest = _manifest().model_copy(
        update={
            "manifest_id": "manifest-other",
            "build_id": "build-other",
            "files": (
                ArtifactFileRecord(
                    artifact_id="org/model:artifact-other",
                    filename="model-Q5_K_M.gguf",
                    role="weights",
                    quant_type="Q5_K_M",
                    sha256="f" * 64,
                    size_bytes=2048,
                ),
            ),
        }
    )
    store.register_manifest(other_manifest)
    mismatched_artifact = store.query_capabilities(
        RegistryQuery(
            quant_types=("Q5_K_M",),
            max_mean_kld=0.05,
            min_same_top_p_pct=95.0,
        )
    )
    assert mismatched_artifact == []


def test_capability_upsert_replaces_estimated_profiles(store: RegistryStore) -> None:
    capability = ModelCapability(
        model_id="org/text-model",
        architecture="llama",
        max_context=8192,
        available_quants=("Q4_K_M",),
        estimated_vram_mb={"Q4_K_M": 7000},
    )
    store.upsert_capability(capability)
    store.upsert_capability(capability)

    results = store.query_capabilities(RegistryQuery(max_vram_mb=7500))
    assert len(results) == 1
    assert results[0]["min_estimated_vram_mb"] == 7000


def test_registry_query_validates_bounds() -> None:
    with pytest.raises(ValueError):
        RegistryQuery(min_context=0)
    with pytest.raises(ValueError):
        RegistryQuery(min_same_top_p_pct=101)



def test_legacy_history_migration_resolves_artifacts_without_guessing(
    store: RegistryStore, tmp_path: Path
) -> None:
    artifact_path = tmp_path / "model-Q4_K_M.gguf"
    artifact_path.write_bytes(b"verified artifact payload")
    digest = hashlib.sha256(artifact_path.read_bytes()).hexdigest()
    manifest = _manifest().model_copy(
        update={
            "files": (
                ArtifactFileRecord(
                    artifact_id="org/model:legacy",
                    filename=artifact_path.name,
                    role="weights",
                    quant_type="Q4_K_M",
                    sha256=digest,
                    size_bytes=artifact_path.stat().st_size,
                ),
            )
        }
    )
    store.register_manifest(manifest)

    evals_dir = tmp_path / "evals"
    evals_dir.mkdir()
    (evals_dir / "quality.json").write_text(
        json.dumps(
            [
                {
                    "timestamp": "2026-01-01T00:00:00+00:00",
                    "model_name": "org/model",
                    "quant_type": "Q4_K_M",
                    "model_path": str(artifact_path),
                    "ppl": 4.5,
                    "mean_kld": 0.02,
                    "same_top_p_pct": 98.0,
                    "status": "pass",
                    "eval_fingerprint": "legacy-eval",
                }
            ]
        ),
        encoding="utf-8",
    )
    (evals_dir / "benchmarks.json").write_text(
        json.dumps(
            [
                {
                    "timestamp": "2026-01-01T00:00:00+00:00",
                    "model_name": "org/model",
                    "quant_type": "Q4_K_M",
                    "depth": 4096,
                    "pp_tok_s": 120.0,
                    "tg_tok_s": 45.0,
                }
            ]
        ),
        encoding="utf-8",
    )

    result = migrate_legacy_history(evals_dir, store)
    assert result == {"quality": 1, "benchmarks": 1, "skipped": 0}

    matches = store.query_capabilities(
        RegistryQuery(max_mean_kld=0.05, min_same_top_p_pct=95.0)
    )
    assert matches == []  # Capability metadata is intentionally not inferred by migration.



def test_manifest_artifact_identity_is_immutable(store: RegistryStore) -> None:
    manifest = _manifest()
    store.register_manifest(manifest)
    changed_file = manifest.files[0].model_copy(update={"sha256": "f" * 64})
    changed_manifest = manifest.model_copy(update={"files": (changed_file,)})
    with pytest.raises(ValueError, match="different content"):
        store.register_manifest(changed_manifest)


def test_schema_v1_migrates_to_current_version(tmp_path: Path) -> None:
    path = tmp_path / "registry.sqlite3"
    with sqlite3.connect(path) as connection:
        connection.executescript(
            """
            CREATE TABLE builds (
                build_id TEXT PRIMARY KEY,
                model_id TEXT NOT NULL,
                manifest_id TEXT NOT NULL UNIQUE,
                model_revision TEXT NOT NULL,
                run_fingerprint TEXT NOT NULL,
                build_parameters_hash TEXT NOT NULL,
                validation_status TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE benchmarks (
                benchmark_id INTEGER PRIMARY KEY AUTOINCREMENT,
                artifact_id TEXT NOT NULL,
                depth INTEGER NOT NULL,
                pp_tok_s REAL NOT NULL,
                tg_tok_s REAL NOT NULL,
                gpu_name TEXT,
                driver_version TEXT,
                llama_cpp_commit TEXT,
                created_at TEXT NOT NULL
            );
            CREATE TABLE artifacts (artifact_id TEXT PRIMARY KEY);
            CREATE TABLE evaluations (eval_id TEXT PRIMARY KEY);
            CREATE TABLE capabilities (model_id TEXT PRIMARY KEY);
            CREATE TABLE resource_profiles (
                profile_id INTEGER PRIMARY KEY,
                model_id TEXT NOT NULL,
                quant_type TEXT NOT NULL
            );
            PRAGMA user_version = 1;
            """
        )

    RegistryStore(path)
    with sqlite3.connect(path) as connection:
        version = connection.execute("PRAGMA user_version").fetchone()[0]
        index = connection.execute(
            "SELECT name FROM sqlite_master WHERE type='index' AND name='idx_benchmarks_dedupe'"
        ).fetchone()
        columns = {
            row[1] for row in connection.execute("PRAGMA table_info(builds)").fetchall()
        }
        parent_table = connection.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='parent_artifacts'"
        ).fetchone()
    assert version == 4
    assert index is not None
    assert {"llama_cpp_commit", "python_version", "cuda_arch"} <= columns
    assert parent_table is not None

def test_vram_profile_respects_context_size(store: RegistryStore) -> None:
    store.upsert_capability(
        ModelCapability(
            model_id="org/context-model",
            architecture="llama",
            max_context=32768,
            available_quants=("Q4_K_M",),
        )
    )
    store.add_resource_profile(
        model_id="org/context-model",
        quant_type="Q4_K_M",
        estimated_vram_mb=7000,
        context_size=4096,
    )
    catalog = ModelCapabilityCatalog(store)
    assert catalog.search(RegistryQuery(min_context=8192, max_vram_mb=8000)) == []
    assert len(catalog.search(RegistryQuery(min_context=4096, max_vram_mb=8000))) == 1



def test_catalog_separates_estimated_and_measured_vram(store: RegistryStore) -> None:
    store.upsert_capability(
        ModelCapability(
            model_id="org/resource-model",
            architecture="llama",
            max_context=8192,
            available_quants=("Q4_K_M",),
            estimated_vram_mb={"Q4_K_M": 7000},
        )
    )
    store.add_resource_profile(
        model_id="org/resource-model",
        quant_type="Q4_K_M",
        estimated_vram_mb=8500,
        measured=True,
        gpu_name="Test GPU",
        source="benchmark",
    )
    catalog = ModelCapabilityCatalog(store)

    estimated_match = catalog.search(RegistryQuery(max_vram_mb=8000))
    assert len(estimated_match) == 1
    assert estimated_match[0]["min_estimated_vram_mb"] == 7000
    assert estimated_match[0]["min_measured_vram_mb"] == 8500

    measured_only = catalog.search(
        RegistryQuery(max_vram_mb=8000, measured_vram_only=True)
    )
    assert measured_only == []
    measured_match = catalog.search(
        RegistryQuery(max_vram_mb=9000, measured_vram_only=True)
    )
    assert len(measured_match) == 1
