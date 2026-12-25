import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from gguf_mlops_factory.core.config import settings
from gguf_mlops_factory.core.contracts import (
    ArtifactFileRecord,
    ArtifactManifest,
    ArtifactRole,
    ModelCapability,
    ValidationStatus,
)
from gguf_mlops_factory.core.exceptions import PipelineError

Modality = Literal["text", "image", "audio", "video"]

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS manifests (
    manifest_id TEXT PRIMARY KEY,
    schema_version TEXT NOT NULL,
    created_at TEXT NOT NULL,
    model_id TEXT NOT NULL,
    model_revision TEXT NOT NULL,
    build_id TEXT NOT NULL,
    run_fingerprint TEXT NOT NULL,
    build_parameters_hash TEXT NOT NULL,
    llama_cpp_commit TEXT NOT NULL,
    cuda_arch TEXT NOT NULL,
    validation_status TEXT NOT NULL,
    manifest_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS artifacts (
    artifact_id TEXT PRIMARY KEY,
    manifest_id TEXT NOT NULL,
    model_id TEXT NOT NULL,
    filename TEXT NOT NULL,
    role TEXT NOT NULL,
    quant_type TEXT,
    sha256 TEXT NOT NULL,
    size_bytes INTEGER NOT NULL,
    delivery_mode TEXT NOT NULL,
    FOREIGN KEY (manifest_id) REFERENCES manifests (manifest_id)
);

CREATE TABLE IF NOT EXISTS evals (
    eval_id TEXT PRIMARY KEY,
    model_id TEXT NOT NULL,
    artifact_id TEXT,
    quant_type TEXT NOT NULL,
    eval_fingerprint TEXT NOT NULL,
    ppl REAL,
    mean_kld REAL,
    same_top_p_pct REAL,
    status TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS capabilities (
    model_id TEXT PRIMARY KEY,
    architecture TEXT NOT NULL,
    modalities_json TEXT NOT NULL,
    max_context INTEGER NOT NULL,
    tool_calling INTEGER NOT NULL,
    structured_output INTEGER NOT NULL,
    embeddings INTEGER NOT NULL,
    available_quants_json TEXT NOT NULL,
    estimated_vram_json TEXT NOT NULL,
    eval_id TEXT,
    validation_status TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_artifacts_model ON artifacts (model_id, role, quant_type);
CREATE INDEX IF NOT EXISTS idx_evals_model ON evals (model_id, status, mean_kld);
CREATE INDEX IF NOT EXISTS idx_capabilities_status ON capabilities (validation_status);
"""


class ArtifactRegistryStore:
    """SQLite-backed artifact registry and Model Capability Catalog."""

    def __init__(self, db_path: Path | None = None) -> None:
        self.db_path = db_path if db_path is not None else settings.data_dir / "registry.db"
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.executescript(_SCHEMA_SQL)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def register_manifest(self, manifest: ArtifactManifest) -> None:
        """Persist an immutable build manifest and its artifact records atomically."""
        payload = manifest.model_dump_json()
        with self._connect() as conn:
            existing = conn.execute(
                "SELECT build_parameters_hash FROM manifests WHERE manifest_id = ?",
                (manifest.manifest_id,),
            ).fetchone()
            if existing is not None:
                if existing["build_parameters_hash"] == manifest.build_parameters_hash:
                    return
                raise PipelineError(
                    f"Refusing to overwrite immutable manifest '{manifest.manifest_id}'."
                )

            conn.execute(
                """
                INSERT INTO manifests (
                    manifest_id, schema_version, created_at, model_id, model_revision,
                    build_id, run_fingerprint, build_parameters_hash, llama_cpp_commit,
                    cuda_arch, validation_status, manifest_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    manifest.manifest_id,
                    manifest.schema_version,
                    manifest.created_at,
                    manifest.model_id,
                    manifest.model_revision,
                    manifest.build_id,
                    manifest.run_fingerprint,
                    manifest.build_parameters_hash,
                    manifest.toolchain_versions.llama_cpp_commit,
                    manifest.toolchain_versions.cuda_arch,
                    manifest.validation_status,
                    payload,
                ),
            )
            for rec in manifest.files:
                conn.execute(
                    """
                    INSERT OR IGNORE INTO artifacts (
                        artifact_id, manifest_id, model_id, filename, role,
                        quant_type, sha256, size_bytes, delivery_mode
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        rec.artifact_id,
                        manifest.manifest_id,
                        manifest.model_id,
                        rec.filename,
                        rec.role,
                        rec.quant_type,
                        rec.sha256,
                        rec.size_bytes,
                        rec.delivery_mode,
                    ),
                )

    def record_eval(
        self,
        eval_id: str,
        model_id: str,
        quant_type: str,
        eval_fingerprint: str,
        status: ValidationStatus,
        ppl: float | None = None,
        mean_kld: float | None = None,
        same_top_p_pct: float | None = None,
        artifact_id: str | None = None,
    ) -> None:
        now = datetime.now(UTC).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO evals (
                    eval_id, model_id, artifact_id, quant_type, eval_fingerprint,
                    ppl, mean_kld, same_top_p_pct, status, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    eval_id,
                    model_id,
                    artifact_id,
                    quant_type,
                    eval_fingerprint,
                    ppl,
                    mean_kld,
                    same_top_p_pct,
                    status,
                    now,
                ),
            )

    def best_eval_for_model(self, model_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT * FROM evals
                WHERE model_id = ? AND mean_kld IS NOT NULL
                ORDER BY mean_kld ASC, COALESCE(same_top_p_pct, 0.0) DESC
                LIMIT 1
                """,
                (model_id,),
            ).fetchone()
        return dict(row) if row is not None else None

    def upsert_capability(self, capability: ModelCapability) -> None:
        now = datetime.now(UTC).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO capabilities (
                    model_id, architecture, modalities_json, max_context,
                    tool_calling, structured_output, embeddings,
                    available_quants_json, estimated_vram_json, eval_id,
                    validation_status, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    capability.model_id,
                    capability.architecture,
                    json.dumps(list(capability.modalities)),
                    capability.max_context,
                    int(capability.tool_calling),
                    int(capability.structured_output),
                    int(capability.embeddings),
                    json.dumps(list(capability.available_quants)),
                    json.dumps(capability.estimated_vram_mb),
                    capability.eval_id,
                    capability.validation_status,
                    now,
                ),
            )

    def query_models(
        self,
        modality: Modality | None = None,
        min_context: int = 0,
        tool_calling: bool | None = None,
        max_vram_mb: int | None = None,
        only_passing: bool = False,
    ) -> list[ModelCapability]:
        clauses = ["max_context >= ?"]
        params: list[Any] = [min_context]
        if tool_calling is not None:
            clauses.append("tool_calling = ?")
            params.append(int(tool_calling))
        if only_passing:
            clauses.append("validation_status = 'pass'")

        sql = f"SELECT * FROM capabilities WHERE {' AND '.join(clauses)} ORDER BY model_id ASC"
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()

        results: list[ModelCapability] = []
        for row in rows:
            modalities = tuple(json.loads(row["modalities_json"]))
            if modality is not None and modality not in modalities:
                continue
            vram_map: dict[str, int] = json.loads(row["estimated_vram_json"])
            if max_vram_mb is not None and vram_map and min(vram_map.values()) > max_vram_mb:
                continue
            results.append(
                ModelCapability(
                    model_id=str(row["model_id"]),
                    architecture=str(row["architecture"]),
                    modalities=modalities,  # type: ignore[arg-type]
                    max_context=int(row["max_context"]),
                    tool_calling=bool(row["tool_calling"]),
                    structured_output=bool(row["structured_output"]),
                    embeddings=bool(row["embeddings"]),
                    available_quants=tuple(json.loads(row["available_quants_json"])),
                    estimated_vram_mb={str(k): int(v) for k, v in vram_map.items()},
                    eval_id=row["eval_id"],
                    validation_status=row["validation_status"],
                )
            )
        return results

    def list_artifacts(
        self,
        model_id: str | None = None,
        role: ArtifactRole | None = None,
        quant_type: str | None = None,
    ) -> list[ArtifactFileRecord]:
        clauses: list[str] = []
        params: list[Any] = []
        if model_id is not None:
            clauses.append("model_id = ?")
            params.append(model_id)
        if role is not None:
            clauses.append("role = ?")
            params.append(role)
        if quant_type is not None:
            clauses.append("quant_type = ?")
            params.append(quant_type)

        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM artifacts {where} ORDER BY filename ASC"
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()

        return [
            ArtifactFileRecord(
                artifact_id=str(row["artifact_id"]),
                filename=str(row["filename"]),
                role=row["role"],
                quant_type=row["quant_type"],
                sha256=str(row["sha256"]),
                size_bytes=int(row["size_bytes"]),
                delivery_mode=row["delivery_mode"],
            )
            for row in rows
        ]