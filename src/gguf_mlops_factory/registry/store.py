"""SQLite persistence for models, builds, artifacts, capabilities, and evaluations."""

import json
import sqlite3
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Literal

from gguf_mlops_factory.core.contracts import (
    ArtifactManifest,
    ModelCapability,
    RegistryQuery,
)
from gguf_mlops_factory.registry.matching import match_model

_SCHEMA_VERSION = 5


def _canonical_manifest_json(manifest: ArtifactManifest) -> str:
    # Inventory and parent ordering are not semantically meaningful.
    evidence = manifest.model_dump(mode="json")
    evidence["files"] = sorted(evidence["files"], key=lambda item: item["filename"])
    evidence["parent_artifacts"] = sorted(
        evidence["parent_artifacts"], key=lambda item: (item["role"], item["filename"])
    )
    return json.dumps(evidence, sort_keys=True, separators=(",", ":"))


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

    def check_readable(self) -> None:
        """Probe the configured registry schema without scanning model inventory."""
        if not self.database_path.is_file():
            raise sqlite3.OperationalError("Registry database is missing.")
        with self._connect() as connection:
            connection.execute("SELECT model_id FROM models LIMIT 1").fetchone()
            connection.execute("SELECT model_id FROM capabilities LIMIT 1").fetchone()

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
            if version < 4:
                # No historical evidence is invented: these columns remain NULL
                # until the original manifest or an explicitly scoped profile is provided.
                connection.execute("ALTER TABLE builds ADD COLUMN manifest_json TEXT")
                connection.execute(
                    "ALTER TABLE resource_profiles ADD COLUMN artifact_id TEXT "
                    "REFERENCES artifacts(artifact_id)"
                )
                connection.execute(
                    "ALTER TABLE capabilities ADD COLUMN eval_id TEXT "
                    "REFERENCES evaluations(eval_id)"
                )
                connection.execute(
                    "CREATE INDEX idx_resource_artifact "
                    "ON resource_profiles(model_id, quant_type, artifact_id)"
                )
                connection.execute("PRAGMA user_version = 4")
            if version < 5:
                connection.execute(
                    "ALTER TABLE benchmarks ADD COLUMN protocol_json TEXT NOT NULL DEFAULT '{}'"
                )
                connection.execute("PRAGMA user_version = 5")

    def register_manifest(self, manifest: ArtifactManifest) -> None:
        self._register_manifest(manifest, dry_run=False)

    def inspect_manifest(
        self, manifest: ArtifactManifest
    ) -> Literal["registered", "incomplete", "unregistered"]:
        """Compare normalized registry rows and full evidence without changing them."""
        return self._register_manifest(manifest, dry_run=True)

    def _register_manifest(
        self, manifest: ArtifactManifest, *, dry_run: bool
    ) -> Literal["registered", "incomplete", "unregistered"]:
        manifest = ArtifactManifest.model_validate(manifest.model_dump())
        manifest_json = _canonical_manifest_json(manifest)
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
            connection.execute("BEGIN" if dry_run else "BEGIN IMMEDIATE")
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
                    or (
                        existing["manifest_json"] is not None
                        and existing["manifest_json"] != manifest_json
                    )
                ):
                    raise ValueError(
                        f"Build '{manifest.build_id}' is already bound to different content."
                    )
                if existing["manifest_json"] is None:
                    if dry_run:
                        return "incomplete"
                    connection.execute(
                        "UPDATE builds SET manifest_json=? WHERE build_id=?",
                        (manifest_json, manifest.build_id),
                    )
                return "registered"
            if connection.execute(
                "SELECT 1 FROM builds WHERE manifest_id=?", (manifest.manifest_id,)
            ).fetchone() is not None:
                raise ValueError("Manifest is already bound to a different build.")
            if dry_run:
                return "unregistered"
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
                    llama_cpp_commit, python_version, cuda_arch, manifest_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
                    manifest_json,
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
        return "registered"

    def get_manifest(self, build_id: str) -> ArtifactManifest | None:
        """Return complete recorded evidence, never fabricate missing legacy provenance."""
        with self._connect() as connection:
            row = connection.execute(
                "SELECT manifest_json FROM builds WHERE build_id=?", (build_id,)
            ).fetchone()
        if row is None or row["manifest_json"] is None:
            return None
        manifest = ArtifactManifest.model_validate_json(row["manifest_json"])
        if manifest.build_id != build_id:
            raise ValueError("Stored manifest does not match its build identifier.")
        return manifest

    def list_manifest_evidence(self) -> list[tuple[str, ArtifactManifest | None]]:
        """Return a consistent snapshot of registered build identities and manifest evidence."""
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT build_id, manifest_json FROM builds ORDER BY build_id"
            ).fetchall()
        results = []
        for row in rows:
            manifest = (
                ArtifactManifest.model_validate_json(row["manifest_json"])
                if row["manifest_json"] is not None else None
            )
            if manifest is not None and manifest.build_id != row["build_id"]:
                raise ValueError("Stored manifest does not match its build identifier.")
            results.append((str(row["build_id"]), manifest))
        return results

    def upsert_capability(self, capability: ModelCapability) -> None:
        capability = ModelCapability.model_validate(capability.model_dump())
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            if capability.eval_id is not None:
                owner = connection.execute(
                    "SELECT b.model_id FROM evaluations e "
                    "JOIN artifacts a ON a.artifact_id=e.artifact_id "
                    "JOIN builds b ON b.build_id=a.build_id WHERE e.eval_id=?",
                    (capability.eval_id,),
                ).fetchone()
                if owner is None or owner["model_id"] != capability.model_id:
                    raise ValueError("Capability evaluation does not belong to the model.")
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
                    available_quants_json, validation_status, eval_id, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
                ON CONFLICT(model_id) DO UPDATE SET
                    architecture=excluded.architecture,
                    modalities_json=excluded.modalities_json,
                    max_context=excluded.max_context,
                    tool_calling=excluded.tool_calling,
                    structured_output=excluded.structured_output,
                    embeddings=excluded.embeddings,
                    available_quants_json=excluded.available_quants_json,
                    validation_status=excluded.validation_status,
                    eval_id=excluded.eval_id,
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
                    capability.eval_id,
                ),
            )
            connection.execute(
                "DELETE FROM resource_profiles WHERE model_id=? AND source='capability-estimate' "
                "AND artifact_id IS NULL AND measured=0",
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
                "SELECT a.artifact_id, b.manifest_json FROM artifacts a "
                "JOIN builds b ON b.build_id=a.build_id "
                "WHERE a.artifact_id=? AND a.sha256=? AND a.filename=? AND b.manifest_id=?",
                (artifact_id, sha256, path.name, manifest.manifest_id),
            ).fetchone()
        if row is None or (
            row["manifest_json"] is not None
            and row["manifest_json"] != _canonical_manifest_json(manifest)
        ):
            return None
        return str(row["artifact_id"])

    def add_resource_profile(
        self,
        model_id: str,
        quant_type: str,
        estimated_vram_mb: int,
        context_size: int | None = None,
        gpu_name: str | None = None,
        measured: bool = False,
        source: str = "manual",
        *,
        artifact_id: str | None = None,
    ) -> None:
        if estimated_vram_mb <= 0:
            raise ValueError("estimated_vram_mb must be greater than zero.")
        if context_size is not None and context_size <= 0:
            raise ValueError("context_size must be greater than zero when provided.")
        if artifact_id is not None and measured and (
            context_size is None or not gpu_name or not gpu_name.strip()
        ):
            raise ValueError("Artifact measurements require a GPU name and context size.")
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            if artifact_id is not None:
                artifact = connection.execute(
                    "SELECT b.model_id, a.quant_type, a.role FROM artifacts a "
                    "JOIN builds b ON b.build_id=a.build_id WHERE a.artifact_id=?",
                    (artifact_id,),
                ).fetchone()
                if (
                    artifact is None
                    or artifact["model_id"] != model_id
                    or artifact["quant_type"] != quant_type
                    or artifact["role"] != "weights"
                ):
                    raise ValueError(
                        "Resource profile does not match a registered weight artifact."
                    )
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
                    gpu_name, measured, source, artifact_id
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    model_id,
                    quant_type,
                    estimated_vram_mb,
                    context_size,
                    gpu_name,
                    int(measured),
                    source,
                    artifact_id,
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

    def list_build_evaluations(self, build_id: str) -> list[dict[str, Any]]:
        """Return exact artifact-scoped observations, newest first, in one snapshot."""
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT e.*, a.sha256 AS artifact_sha256
                FROM evaluations e JOIN artifacts a ON a.artifact_id=e.artifact_id
                WHERE a.build_id=? AND a.role='weights'
                ORDER BY e.created_at DESC, e.rowid DESC
                """,
                (build_id,),
            ).fetchall()
        return [dict(row) for row in rows]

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
        *,
        protocol: dict[str, Any] | None = None,
    ) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO benchmarks(
                    artifact_id, depth, pp_tok_s, tg_tok_s, gpu_name,
                    driver_version, llama_cpp_commit, created_at, protocol_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, COALESCE(NULLIF(?, ''), CURRENT_TIMESTAMP), ?)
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
                    json.dumps(protocol or {}, sort_keys=True, allow_nan=False),
                ),
            )

    def query_capabilities(self, query: RegistryQuery) -> list[dict[str, Any]]:
        """Read a consistent snapshot and apply all evidence filters to the same candidate."""
        query = RegistryQuery.model_validate(query.model_dump())
        clauses = ["1=1"]
        params: list[Any] = []
        for modality in query.required_modalities:
            clauses.append("EXISTS (SELECT 1 FROM json_each(c.modalities_json) WHERE value=?)")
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
        sql = "SELECT c.* FROM capabilities c WHERE " + " AND ".join(clauses)
        with self._connect() as connection:
            connection.execute("BEGIN")
            rows = connection.execute(sql + " ORDER BY c.model_id", params).fetchall()
            results: list[dict[str, Any]] = []
            for row in rows:
                model_id = row["model_id"]
                artifacts = connection.execute(
                    """
                    SELECT a.artifact_id, a.build_id, a.filename, a.role, a.quant_type, a.sha256,
                           a.size_bytes, b.model_revision, b.validation_status AS build_status,
                           b.manifest_json IS NOT NULL AS manifest_available,
                           e.eval_id, e.ppl, e.mean_kld, e.same_top_p_pct, e.status AS eval_status,
                           e.protocol_json, e.created_at AS eval_created_at
                    FROM artifacts a
                    JOIN builds b ON b.build_id=a.build_id
                    LEFT JOIN evaluations e ON e.artifact_id=a.artifact_id
                    WHERE b.model_id=? AND a.role='weights'
                    ORDER BY a.filename, a.build_id, e.created_at DESC, e.eval_id
                    """,
                    (model_id,),
                ).fetchall()
                profiles = connection.execute(
                    "SELECT * FROM resource_profiles WHERE model_id=? ORDER BY profile_id",
                    (model_id,),
                ).fetchall()
                result = match_model(
                    dict(row), [dict(a) for a in artifacts], [dict(p) for p in profiles], query
                )
                if result is not None:
                    results.append(result)
            return results
