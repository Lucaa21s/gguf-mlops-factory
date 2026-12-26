"""Durable local job snapshots with a single active manager and transactional writes."""

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from gguf_mlops_factory.core.exceptions import AppError
from gguf_mlops_factory.core.locking import FileLease


class JobStoreError(AppError):
    """Job durability or exclusive ownership could not be guaranteed."""


class JobStore:
    """A separate SQLite database; each committed row contains its complete event history."""

    def __init__(self, path: Path) -> None:
        self.path = path.resolve()
        try:
            self._lease = FileLease(self.path.with_suffix(self.path.suffix + ".lock"))
        except OSError as exc:
            raise JobStoreError("Could not acquire exclusive ownership of the job store.") from exc
        try:
            with self._connect() as connection:
                connection.execute("PRAGMA journal_mode=WAL")
                version = connection.execute("PRAGMA user_version").fetchone()[0]
                if version not in (0, 1):
                    raise JobStoreError("Unsupported job store schema version.")
                connection.execute("BEGIN IMMEDIATE")
                connection.execute(
                    "CREATE TABLE IF NOT EXISTS jobs ("
                    "job_id TEXT PRIMARY KEY, created_at TEXT NOT NULL, "
                    "snapshot_json TEXT NOT NULL)"
                )
                connection.execute("PRAGMA user_version=1")
        except BaseException:
            self.close()
            raise

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        try:
            connection = sqlite3.connect(self.path, timeout=30)
            try:
                connection.execute("PRAGMA synchronous=FULL")
                with connection:
                    yield connection
            finally:
                connection.close()
        except sqlite3.Error as exc:
            raise JobStoreError("Job store operation failed.") from exc

    def save(self, snapshot: dict[str, Any]) -> None:
        payload = json.dumps(snapshot, sort_keys=True, allow_nan=False)
        with self._connect() as connection:
            connection.execute(
                "INSERT INTO jobs(job_id, created_at, snapshot_json) VALUES (?, ?, ?) "
                "ON CONFLICT(job_id) DO UPDATE SET snapshot_json=excluded.snapshot_json",
                (snapshot["job_id"], snapshot["created_at"], payload),
            )

    def load(self) -> list[dict[str, Any]]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT job_id, snapshot_json FROM jobs ORDER BY created_at, job_id"
            ).fetchall()
        snapshots = []
        for job_id, raw in rows:
            try:
                snapshot = json.loads(raw)
                if not isinstance(snapshot, dict) or snapshot.get("job_id") != job_id:
                    raise ValueError("Job identity mismatch.")
            except (TypeError, ValueError) as exc:
                raise JobStoreError("Invalid persisted job snapshot.") from exc
            snapshots.append(snapshot)
        return snapshots

    def check_readable(self) -> None:
        """Exercise the actual database without modifying snapshots."""
        if not self.path.is_file():
            raise JobStoreError("Job database is missing.")
        with self._connect() as connection:
            connection.execute("SELECT job_id FROM jobs LIMIT 1").fetchone()

    def close(self) -> None:
        self._lease.close()
