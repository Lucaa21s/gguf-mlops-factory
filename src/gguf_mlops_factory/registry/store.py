"""SQLite persistence for models, builds, artifacts, capabilities, and evaluations."""

import json
import sqlite3
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from gguf_mlops_factory.core.contracts import (
    ArtifactManifest,
    ModelCapability,
    RegistryQuery,
)

_SCHEMA_VERSION = 3


class RegistryStore:
    """Small SQLite repository; each operation owns a short-lived connection."""

    def __init__(self, database_path: Path) -> None:
        self.database_path = database_path
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self.initialize()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self.database_path, timeout=30.0)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA busy_timeout = 30000")
        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def initialize(self) -> None:
        with self._connect() as connection:
            # SQLite can reject a concurrent journal-mode transition immediately,
            # even with busy_timeout configured. Retry only busy/locked errors.
            deadline = time.monotonic() + 30.0
            while True:
                try:
                    connection.execute("PRAGMA journal_mode = WAL")
                    break
                except sqlite3.OperationalError as exc:
                    if (
                        exc.sqlite_errorcode not in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED)
                        or time.monotonic() >= deadline
                    ):
                        raise
                    time.sleep(0.05)
            connection.execute("BEGIN IMMEDIATE")
            version = int(connection.execute("PRAGMA user_version").fetchone()[0])
            if version > _SCHEMA_VERSION:
                raise RuntimeError(
                    f"Registry schema version {version} is newer than supported "
                    f"version {_SCHEMA_VERSION}."
                )
            if version == 0:
                schema = """
                    CREATE TABLE models (
                        model_id TEXT PRIMARY KEY,
                        architecture TEXT NOT NULL,
                        created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                    );
                    CREATE TABLE builds (
                        build_id TEXT PRIMARY KEY,
                        model_id TEXT NOT NULL REFERENCES models(model_id),
                        manifest_id TEXT NOT NULL UNIQUE,
                        model_revision TEXT NOT NULL,
                        run_fingerprint TEXT NOT NULL,
                        build_parameters_hash TEXT NOT NULL,
                        validation_status TEXT NOT NULL,
                        created_at TEXT NOT NULL
                    );
                    CREATE TABLE artifacts (
                        artifact_id TEXT PRIMARY KEY,
                        build_id TEXT NOT NULL REFERENCES builds(build_id),
                        filename TEXT NOT NULL,
                        role TEXT NOT NULL,
                        quant_type TEXT,
                        sha256 TEXT NOT NULL,
                        size_bytes INTEGER NOT NULL CHECK(size_bytes >= 0),
                        delivery_mode TEXT NOT NULL,
                        UNIQUE(build_id, filename)
                    );
                    CREATE TABLE capabilities (
                        model_id TEXT PRIMARY KEY REFERENCES models(model_id),
                        architecture TEXT NOT NULL,
                        modalities_json TEXT NOT NULL,
                        max_context INTEGER NOT NULL CHECK(max_context > 0),
                        tool_calling INTEGER NOT NULL,
                        structured_output INTEGER NOT NULL,
                        embeddings INTEGER NOT NULL,
                        available_quants_json TEXT NOT NULL,
                        validation_status TEXT NOT NULL,
                        updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                    );
                    CREATE TABLE resource_profiles (
                        profile_id INTEGER PRIMARY KEY AUTOINCREMENT,
                        model_id TEXT NOT NULL REFERENCES models(model_id),
                        quant_type TEXT NOT NULL,
                        estimated_vram_mb INTEGER NOT NULL CHECK(estimated_vram_mb > 0),
                        context_size INTEGER,
                        gpu_name TEXT,
                        measured INTEGER NOT NULL DEFAULT 0,
                        source TEXT NOT NULL DEFAULT 'estimate',
                        created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                    );
                    CREATE TABLE evaluations (
                        eval_id TEXT PRIMARY KEY,
                        artifact_id TEXT NOT NULL REFERENCES artifacts(artifact_id),
                        eval_fingerprint TEXT NOT NULL,
                        ppl REAL,
                        mean_kld REAL,
                        same_top_p_pct REAL,
                        status TEXT NOT NULL,
                        protocol_json TEXT NOT NULL DEFAULT '{}',
                        created_at TEXT NOT NULL,
                        UNIQUE(artifact_id, eval_fingerprint)
                    );
                    CREATE TABLE benchmarks (
                        benchmark_id INTEGER PRIMARY KEY AUTOINCREMENT,
                        artifact_id TEXT NOT NULL REFERENCES artifacts(artifact_id),
                        depth INTEGER NOT NULL,
                        pp_tok_s REAL NOT NULL,
                        tg_tok_s REAL NOT NULL,
                        gpu_name TEXT,
                        driver_version TEXT,
                        llama_cpp_commit TEXT,
                        created_at TEXT NOT NULL
                    );
                    CREATE INDEX idx_artifacts_quant ON artifacts(quant_type);
                    CREATE INDEX idx_evaluations_quality ON evaluations(mean_kld, same_top_p_pct);
                    CREATE INDEX idx_resources_vram ON resource_profiles(estimated_vram_mb);
                    CREATE INDEX idx_benchmarks_artifact ON benchmarks(artifact_id, depth);
                    CREATE UNIQUE INDEX IF NOT EXISTS idx_benchmarks_dedupe
                        ON benchmarks(artifact_id, depth, pp_tok_s, tg_tok_s, created_at);
                    PRAGMA user_version = 1;
                    """
                for statement in schema.split(";"):
                    if statement.strip():
                        connection.execute(statement)
            if version < 2:
                connection.execute(
                    "CREATE UNIQUE INDEX IF NOT EXISTS idx_benchmarks_dedupe "
                    "ON benchmarks(artifact_id, depth, pp_tok_s, tg_tok_s, created_at)"
                )
                connection.execute("PRAGMA user_version = 2")
            if version < 3:
                connection.execute(
                    "ALTER TABLE builds ADD COLUMN llama_cpp_commit TEXT NOT NULL DEFAULT 'unknown'"
                )
                connection.execute(
                    "ALTER TABLE builds ADD COLUMN python_version TEXT NOT NULL DEFAULT 'unknown'"
                )
                connection.execute(
                    "ALTER TABLE builds ADD COLUMN cuda_arch TEXT NOT NULL DEFAULT 'unknown'"
                )
                connection.execute(
                    """
                    CREATE TABLE IF NOT EXISTS parent_artifacts (
                        build_id TEXT NOT NULL REFERENCES builds(build_id),
                        role TEXT NOT NULL,
                        filename TEXT NOT NULL,
                        sha256 TEXT,
                        PRIMARY KEY(build_id, role, filename)
                    )
                    """
                )
                connection.execute("PRAGMA user_version = 3")

    def register_manifest(self, manifest: ArtifactManifest) -> None:
        manifest = ArtifactManifest.model_validate(manifest.model_dump())
        fields = (
            "build_id", "model_id", "manifest_id", "model_revision", "run_fingerprint",
            "build_parameters_hash", "validation_status", "created_at",
            "llama_cpp_commit", "python_version", "cuda_arch",
        )
        values = (
            manifest.build_id, manifest.model_id, manifest.manifest_id,
            manifest.model_revision, manifest.run_fingerprint, manifest.build_parameters_hash,
            manifest.validation_status, manifest.created_at,
            manifest.toolchain_versions.llama_cpp_commit,
            manifest.toolchain_versions.python_version, manifest.toolchain_versions.cuda_arch,
        )
        parents = {(p.role, p.filename, p.sha256) for p in manifest.parent_artifacts}
        artifacts = {
            (
                f"{manifest.build_id}:{f.artifact_id}", f.filename, f.role, f.quant_type,
                f.sha256, f.size_bytes, f.delivery_mode,
            )
            for f in manifest.files
        }
        if (
            len({(p.role, p.filename) for p in manifest.parent_artifacts}) != len(parents)
            or len({f.artifact_id for f in manifest.files}) != len(manifest.files)
            or len({f.filename.casefold() for f in manifest.files}) != len(manifest.files)
            or len(parents) != len(manifest.parent_artifacts)
        ):
            raise ValueError("Manifest contains duplicate parent or artifact records.")
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            existing = connection.execute(
                "SELECT * FROM builds WHERE build_id=?", (manifest.build_id,)
            ).fetchone()
            if existing is not None:
                existing_parents = {
                    tuple(row) for row in connection.execute(
                        "SELECT role, filename, sha256 FROM parent_artifacts WHERE build_id=?",
                        (manifest.build_id,),
                    )
                }
                existing_artifacts = {
                    tuple(row) for row in connection.execute(
                        "SELECT artifact_id, filename, role, quant_type, sha256, size_bytes, "
                        "delivery_mode FROM artifacts WHERE build_id=?", (manifest.build_id,),
                    )
                }
                if (
                    tuple(existing[field] for field in fields) != values
                    or existing_parents != parents
                    or existing_artifacts != artifacts
                ):
                    raise ValueError(
                        f"Build '{manifest.build_id}' is already bound to different content."
                    )
                return
            connection.execute(
                """
                INSERT INTO models(model_id, architecture)
                VALUES (?, ?)
                ON CONFLICT(model_id) DO NOTHING
                """,
                (manifest.model_id, "unknown"),
            )
            connection.execute(
                """
                INSERT INTO builds(
                    build_id, model_id, manifest_id, model_revision, run_fingerprint,
                    build_parameters_hash, validation_status, created_at,
                    llama_cpp_commit, python_version, cuda_arch
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    manifest.build_id,
                    manifest.model_id,
                    manifest.manifest_id,
                    manifest.model_revision,
                    manifest.run_fingerprint,
                    manifest.build_parameters_hash,
                    manifest.validation_status,
                    manifest.created_at,
                    manifest.toolchain_versions.llama_cpp_commit,
                    manifest.toolchain_versions.python_version,
                    manifest.toolchain_versions.cuda_arch,
                ),
            )
            for parent in manifest.parent_artifacts:
                connection.execute(
                    """
                    INSERT INTO parent_artifacts(build_id, role, filename, sha256)
                    VALUES (?, ?, ?, ?)
                    """,
                    (manifest.build_id, parent.role, parent.filename, parent.sha256),
                )
            for item in manifest.files:
                connection.execute(
                    """
                    INSERT INTO artifacts(
                        artifact_id, build_id, filename, role, quant_type,
                        sha256, size_bytes, delivery_mode
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        f"{manifest.build_id}:{item.artifact_id}",
                        manifest.build_id,
                        item.filename,
                        item.role,
                        item.quant_type,
                        item.sha256,
                        item.size_bytes,
                        item.delivery_mode,
                    ),
                )

    def upsert_capability(self, capability: ModelCapability) -> None:
        with self._connect() as connection:
            connection.execute(
                "INSERT INTO models(model_id, architecture) VALUES (?, ?) "
                "ON CONFLICT(model_id) DO UPDATE SET architecture=excluded.architecture",
                (capability.model_id, capability.architecture),
            )
            connection.execute(
                """
                INSERT INTO capabilities(
                    model_id, architecture, modalities_json, max_context,
                    tool_calling, structured_output, embeddings,
                    available_quants_json, validation_status, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
                ON CONFLICT(model_id) DO UPDATE SET
                    architecture=excluded.architecture,
                    modalities_json=excluded.modalities_json,
                    max_context=excluded.max_context,
                    tool_calling=excluded.tool_calling,
                    structured_output=excluded.structured_output,
                    embeddings=excluded.embeddings,
                    available_quants_json=excluded.available_quants_json,
                    validation_status=excluded.validation_status,
                    updated_at=CURRENT_TIMESTAMP
                """,
                (
                    capability.model_id,
                    capability.architecture,
                    json.dumps(capability.modalities),
                    capability.max_context,
                    int(capability.tool_calling),
                    int(capability.structured_output),
                    int(capability.embeddings),
                    json.dumps(capability.available_quants),
                    capability.validation_status,
                ),
            )
            connection.execute(
                "DELETE FROM resource_profiles WHERE model_id=? AND source='capability-estimate'",
                (capability.model_id,),
            )
            for quant_type, vram_mb in capability.estimated_vram_mb.items():
                connection.execute(
                    """
                    INSERT INTO resource_profiles(
                        model_id, quant_type, estimated_vram_mb, source
                    ) VALUES (?, ?, ?, 'capability-estimate')
                    """,
                    (capability.model_id, quant_type, vram_mb),
                )

    def find_unique_artifact_id(self, model_id: str, quant_type: str) -> str | None:
        """Return an artifact only when model and quant identify exactly one record."""
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT DISTINCT a.artifact_id
                FROM artifacts a
                JOIN builds b ON b.build_id=a.build_id
                WHERE b.model_id=? AND a.quant_type=?
                LIMIT 2
                """,
                (model_id, quant_type),
            ).fetchall()
        return str(rows[0]["artifact_id"]) if len(rows) == 1 else None

    def find_artifact_id_by_sha256(self, sha256: str) -> str | None:
        """Resolve a digest only when it identifies exactly one registered artifact."""
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT artifact_id FROM artifacts WHERE sha256=? LIMIT 2", (sha256,)
            ).fetchall()
        return str(rows[0]["artifact_id"]) if len(rows) == 1 else None

    def resolve_artifact_id(self, path: Path, sha256: str) -> str | None:
        """Prefer the adjacent manifest; never guess between identical bytes across builds."""
        manifest_path = path.parent / "MANIFEST.json"
        if not manifest_path.exists():
            return self.find_artifact_id_by_sha256(sha256)
        try:
            manifest = ArtifactManifest.model_validate_json(manifest_path.read_bytes())
        except (OSError, ValueError):
            return None
        matches = [f for f in manifest.files if f.filename == path.name and f.sha256 == sha256]
        if len(matches) != 1:
            return None
        artifact_id = f"{manifest.build_id}:{matches[0].artifact_id}"
        with self._connect() as connection:
            row = connection.execute(
                "SELECT a.artifact_id FROM artifacts a JOIN builds b ON b.build_id=a.build_id "
                "WHERE a.artifact_id=? AND a.sha256=? AND a.filename=? AND b.manifest_id=?",
                (artifact_id, sha256, path.name, manifest.manifest_id),
            ).fetchone()
        return str(row["artifact_id"]) if row is not None else None

    def add_resource_profile(
        self,
        model_id: str,
        quant_type: str,
        estimated_vram_mb: int,
        context_size: int | None = None,
        gpu_name: str | None = None,
        measured: bool = False,
        source: str = "manual",
    ) -> None:
        if estimated_vram_mb <= 0:
            raise ValueError("estimated_vram_mb must be greater than zero.")
        if context_size is not None and context_size <= 0:
            raise ValueError("context_size must be greater than zero when provided.")
        with self._connect() as connection:
            model_exists = connection.execute(
                "SELECT 1 FROM models WHERE model_id=?",
                (model_id,),
            ).fetchone()
            if model_exists is None:
                raise ValueError(
                    f"Model '{model_id}' must be registered before adding resource profiles."
                )
            connection.execute(
                """
                INSERT INTO resource_profiles(
                    model_id, quant_type, estimated_vram_mb, context_size,
                    gpu_name, measured, source
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    model_id,
                    quant_type,
                    estimated_vram_mb,
                    context_size,
                    gpu_name,
                    int(measured),
                    source,
                ),
            )

    def add_evaluation(
        self,
        eval_id: str,
        artifact_id: str,
        eval_fingerprint: str,
        ppl: float | None,
        mean_kld: float | None,
        same_top_p_pct: float | None,
        status: str,
        protocol: dict[str, Any] | None = None,
        created_at: str = "",
    ) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO evaluations(
                    eval_id, artifact_id, eval_fingerprint, ppl, mean_kld,
                    same_top_p_pct, status, protocol_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, COALESCE(NULLIF(?, ''), CURRENT_TIMESTAMP))
                ON CONFLICT(artifact_id, eval_fingerprint) DO NOTHING
                """,
                (
                    eval_id,
                    artifact_id,
                    eval_fingerprint,
                    ppl,
                    mean_kld,
                    same_top_p_pct,
                    status,
                    json.dumps(protocol or {}, sort_keys=True),
                    created_at,
                ),
            )

    def add_benchmark(
        self,
        artifact_id: str,
        depth: int,
        pp_tok_s: float,
        tg_tok_s: float,
        gpu_name: str | None = None,
        driver_version: str | None = None,
        llama_cpp_commit: str | None = None,
        created_at: str = "",
    ) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO benchmarks(
                    artifact_id, depth, pp_tok_s, tg_tok_s, gpu_name,
                    driver_version, llama_cpp_commit, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, COALESCE(NULLIF(?, ''), CURRENT_TIMESTAMP))
                ON CONFLICT DO NOTHING
                """,
                (
                    artifact_id,
                    depth,
                    pp_tok_s,
                    tg_tok_s,
                    gpu_name,
                    driver_version,
                    llama_cpp_commit,
                    created_at,
                ),
            )

    def query_capabilities(self, query: RegistryQuery) -> list[dict[str, Any]]:
        clauses = ["1=1"]
        params: list[Any] = []
        if query.required_modalities:
            for modality in query.required_modalities:
                clauses.append(
                    "EXISTS (SELECT 1 FROM json_each(c.modalities_json) WHERE value = ?)"
                )
                params.append(modality)
        if query.min_context is not None:
            clauses.append("c.max_context >= ?")
            params.append(query.min_context)
        if query.require_tool_calling:
            clauses.append("c.tool_calling = 1")
        if query.require_structured_output:
            clauses.append("c.structured_output = 1")
        if query.require_embeddings:
            clauses.append("c.embeddings = 1")
        if query.validation_status is not None:
            clauses.append("c.validation_status = ?")
            params.append(query.validation_status)
        needs_eval = any(
            (
                query.max_mean_kld is not None,
                query.min_same_top_p_pct is not None,
                query.eval_file_sha256 is not None,
                query.baseline_sha256 is not None,
                query.eval_context_size is not None,
                query.evaluation_status is not None,
            )
        )
        if needs_eval:
            artifact_filters = ["b.model_id=c.model_id"]
            artifact_params: list[Any] = []
            artifact_from = (
                "artifacts a "
                "JOIN builds b ON b.build_id=a.build_id "
                "JOIN evaluations e ON e.artifact_id=a.artifact_id"
            )
            if query.quant_types:
                placeholders = ",".join("?" for _ in query.quant_types)
                artifact_filters.append(f"a.quant_type IN ({placeholders})")
                artifact_params.extend(query.quant_types)
            if query.max_vram_mb is not None:
                resource_clauses = [
                    "r.model_id=c.model_id",
                    "r.quant_type=a.quant_type",
                    "r.estimated_vram_mb <= ?",
                    "(r.context_size IS NULL OR r.context_size >= COALESCE(?, 1))",
                ]
                artifact_params.extend((query.max_vram_mb, query.min_context))
                if query.measured_vram_only:
                    resource_clauses.append("r.measured = 1")
                artifact_filters.append(
                    "EXISTS (SELECT 1 FROM resource_profiles r WHERE "
                    + " AND ".join(resource_clauses)
                    + ")"
                )
            if query.max_mean_kld is not None:
                artifact_filters.append("e.mean_kld <= ?")
                artifact_params.append(query.max_mean_kld)
            if query.min_same_top_p_pct is not None:
                artifact_filters.append("e.same_top_p_pct >= ?")
                artifact_params.append(query.min_same_top_p_pct)
            if query.eval_file_sha256 is not None:
                artifact_filters.append("json_extract(e.protocol_json, '$.eval_file_sha256') = ?")
                artifact_params.append(query.eval_file_sha256)
            if query.baseline_sha256 is not None:
                artifact_filters.append("json_extract(e.protocol_json, '$.base_gguf_sha256') = ?")
                artifact_params.append(query.baseline_sha256)
            if query.eval_context_size is not None:
                artifact_filters.append("json_extract(e.protocol_json, '$.context_size') = ?")
                artifact_params.append(query.eval_context_size)
            if query.evaluation_status is not None:
                artifact_filters.append("e.status = ?")
                artifact_params.append(query.evaluation_status)
            clauses.append(
                f"EXISTS (SELECT 1 FROM {artifact_from} WHERE "
                + " AND ".join(artifact_filters)
                + ")"
            )
            params.extend(artifact_params)
        elif query.max_vram_mb is not None:
            resource_filter = (
                "EXISTS (SELECT 1 FROM resource_profiles r WHERE r.model_id=c.model_id "
                "AND r.estimated_vram_mb <= ? "
                "AND (r.context_size IS NULL OR r.context_size >= COALESCE(?, 1))"
            )
            params.extend((query.max_vram_mb, query.min_context))
            if query.quant_types:
                placeholders = ",".join("?" for _ in query.quant_types)
                resource_filter += f" AND r.quant_type IN ({placeholders})"
                params.extend(query.quant_types)
            if query.measured_vram_only:
                resource_filter += " AND r.measured = 1"
            clauses.append(resource_filter + ")")
        if not needs_eval and query.quant_types:
            placeholders = ",".join("?" for _ in query.quant_types)
            clauses.append(
                "EXISTS (SELECT 1 FROM json_each(c.available_quants_json) "
                f"WHERE value IN ({placeholders}))"
            )
            params.extend(query.quant_types)

        profile_filter = "r.model_id=c.model_id"
        profile_params: list[Any] = []
        if query.quant_types:
            placeholders = ",".join("?" for _ in query.quant_types)
            profile_filter += f" AND r.quant_type IN ({placeholders})"
            profile_params.extend(query.quant_types)
        if query.min_context is not None:
            profile_filter += " AND (r.context_size IS NULL OR r.context_size >= ?)"
            profile_params.append(query.min_context)
        sql = (
            "SELECT c.*, "
            f"(SELECT MIN(r.estimated_vram_mb) FROM resource_profiles r WHERE {profile_filter} "
            "AND r.measured=0) AS min_estimated_vram_mb, "
            f"(SELECT MIN(r.estimated_vram_mb) FROM resource_profiles r WHERE {profile_filter} "
            "AND r.measured=1) AS min_measured_vram_mb "
            "FROM capabilities c WHERE "
            + " AND ".join(clauses)
            + " ORDER BY c.model_id"
        )
        with self._connect() as connection:
            rows = connection.execute(
                sql,
                profile_params + profile_params + params,
            ).fetchall()
            results: list[dict[str, Any]] = []
            for row in rows:
                item = dict(row)
                item["modalities"] = json.loads(item.pop("modalities_json"))
                item["available_quants"] = json.loads(item.pop("available_quants_json"))
                item["tool_calling"] = bool(item["tool_calling"])
                item["structured_output"] = bool(item["structured_output"])
                item["embeddings"] = bool(item["embeddings"])

                artifact_rows = connection.execute(
                    """
                    SELECT a.artifact_id, a.build_id, a.filename, a.role, a.quant_type, a.sha256,
                           a.size_bytes, e.eval_id, e.ppl, e.mean_kld,
                           e.same_top_p_pct, e.status AS eval_status,
                           e.protocol_json, e.created_at AS eval_created_at
                    FROM artifacts a
                    JOIN builds b ON b.build_id=a.build_id
                    LEFT JOIN evaluations e ON e.artifact_id=a.artifact_id
                    WHERE b.model_id=?
                    ORDER BY a.filename, e.created_at DESC
                    """,
                    (item["model_id"],),
                ).fetchall()
                matching_artifacts: list[dict[str, Any]] = []
                for artifact_row in artifact_rows:
                    artifact = dict(artifact_row)
                    if query.quant_types and artifact["quant_type"] not in query.quant_types:
                        continue
                    if query.max_vram_mb is not None:
                        resource_clauses = [
                            "model_id=?",
                            "quant_type=?",
                            "estimated_vram_mb<=?",
                            "(context_size IS NULL OR context_size >= COALESCE(?, 1))",
                        ]
                        resource_params: list[Any] = [
                            item["model_id"],
                            artifact["quant_type"],
                            query.max_vram_mb,
                            query.min_context,
                        ]
                        if query.measured_vram_only:
                            resource_clauses.append("measured=1")
                        profile = connection.execute(
                            "SELECT 1 FROM resource_profiles WHERE "
                            + " AND ".join(resource_clauses)
                            + " LIMIT 1",
                            resource_params,
                        ).fetchone()
                        if profile is None:
                            continue
                    if query.max_mean_kld is not None and (
                        artifact["mean_kld"] is None
                        or artifact["mean_kld"] > query.max_mean_kld
                    ):
                        continue
                    if query.min_same_top_p_pct is not None and (
                        artifact["same_top_p_pct"] is None
                        or artifact["same_top_p_pct"] < query.min_same_top_p_pct
                    ):
                        continue
                    protocol_json = artifact.pop("protocol_json")
                    protocol = json.loads(protocol_json) if protocol_json is not None else None
                    if query.eval_file_sha256 is not None and (
                        protocol is None
                        or protocol.get("eval_file_sha256") != query.eval_file_sha256
                    ):
                        continue
                    if query.baseline_sha256 is not None and (
                        protocol is None
                        or protocol.get("base_gguf_sha256") != query.baseline_sha256
                    ):
                        continue
                    if query.eval_context_size is not None and (
                        protocol is None
                        or protocol.get("context_size") != query.eval_context_size
                    ):
                        continue
                    if query.evaluation_status is not None and (
                        artifact["eval_status"] != query.evaluation_status
                    ):
                        continue
                    artifact["protocol"] = protocol
                    matching_artifacts.append(artifact)
                if needs_eval and not matching_artifacts:
                    continue
                item["matching_artifacts"] = matching_artifacts
                results.append(item)
        return results
