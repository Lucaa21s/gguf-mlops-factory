"""Thread-safe asynchronous build jobs with durable state and explicit recovery."""

import copy
import threading
import uuid
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import UTC, datetime
from itertools import islice
from pathlib import Path
from typing import Any, Literal

from pydantic import TypeAdapter, ValidationError
from structlog.contextvars import bound_contextvars

from gguf_mlops_factory.api.job_store import JobStore, JobStoreError
from gguf_mlops_factory.core.exceptions import AppError
from gguf_mlops_factory.core.fs import validate_commit_sha
from gguf_mlops_factory.core.logging import logger
from gguf_mlops_factory.features.acquisition import resolve_model_revision
from gguf_mlops_factory.features.orchestrator import PipelineConfig, PipelineOrchestrator

JobStatus = Literal["queued", "running", "succeeded", "failed", "cancelled", "interrupted"]
_ACTIVE = {"queued", "running"}
_RETRYABLE = {"failed", "cancelled", "interrupted"}


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


@dataclass
class BuildJob:
    job_id: str
    repo_id: str
    model_slug: str
    quant_types: list[str] | None = None
    outtype: str = "bf16"
    use_imatrix: bool = True
    external_corpus_path: str | None = None
    enforce_ram_guard: bool = True
    status: JobStatus = "queued"
    created_at: str = field(default_factory=_utc_now)
    updated_at: str = field(default_factory=_utc_now)
    result_bundle_dir: str | None = None
    error: str | None = None
    events: list[dict[str, str]] = field(default_factory=list)
    revision: str = "main"
    resolved_revision: str | None = None
    parent_job_id: str | None = None
    cancel_requested: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "repo_id": self.repo_id,
            "model_slug": self.model_slug,
            "quant_types": copy.deepcopy(self.quant_types),
            "outtype": self.outtype,
            "use_imatrix": self.use_imatrix,
            "external_corpus_path": self.external_corpus_path,
            "enforce_ram_guard": self.enforce_ram_guard,
            "status": self.status,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "result_bundle_dir": self.result_bundle_dir,
            "error": self.error,
            "events": copy.deepcopy(self.events),
            "revision": self.revision,
            "resolved_revision": self.resolved_revision,
            "parent_job_id": self.parent_job_id,
            "cancel_requested": self.cancel_requested,
        }


JobRunner = Callable[[BuildJob, threading.Event], str]
_JOB_ADAPTER: TypeAdapter[BuildJob] = TypeAdapter(BuildJob)


class JobCapacityError(JobStoreError):
    """The bounded worker queue has reached capacity."""


class JobHistoryCapacityError(JobStoreError):
    """The retained history limit was reached; no records were removed."""


class JobConflictError(ValueError):
    """The requested job transition is not valid."""


def _sanitize_error(exc: Exception) -> str:
    if isinstance(exc, AppError):
        return f"{type(exc).__name__}: Build failed due to a pipeline constraint or error."
    return f"{type(exc).__name__}: Internal build execution error."


class JobManager:
    """A bounded worker pool; the CLI opts into persistent single-manager ownership."""

    def __init__(
        self, runner: JobRunner | None = None, max_workers: int = 1, *,
        database_path: Path | None = None, max_pending_jobs: int = 32,
        build_policy: Callable[[BuildJob], None] | None = None,
        max_retained_jobs: int | None = None,
    ) -> None:
        if max_workers < 1:
            raise ValueError("max_workers must be at least 1.")
        if runner is None and max_workers != 1:
            raise ValueError("Native pipeline execution requires one worker per factory.")
        if max_pending_jobs < 1:
            raise ValueError("max_pending_jobs must be at least 1.")
        if max_retained_jobs is not None and max_retained_jobs < 1:
            raise ValueError("max_retained_jobs must be at least 1.")
        self._max_retained_jobs = max_retained_jobs
        self._max_pending_jobs = max_pending_jobs
        self._runner = runner
        self._build_policy = build_policy
        self._lock = threading.RLock()
        self._jobs: dict[str, BuildJob] = {}
        self._cancel_events: dict[str, threading.Event] = {}
        self._futures: set[Future[None]] = set()
        self._closed = False
        self._storage_failed = False
        self._interrupted: set[str] = set()
        self._store = JobStore(database_path) if database_path is not None else None
        try:
            if self._store is not None:
                for snapshot in self._store.load():
                    job = _JOB_ADAPTER.validate_python(snapshot)
                    if job.status in _ACTIVE:
                        job.status = "cancelled" if job.cancel_requested else "interrupted"
                        self._record_event(
                            job, job.status, "Previous manager exited before job completion."
                        )
                        self._store.save(job.to_dict())
                    self._jobs[job.job_id] = job
        except BaseException as exc:
            if self._store is not None:
                self._store.close()
            if isinstance(exc, ValidationError):
                raise JobStoreError("Invalid persisted job data.") from exc
            raise
        self._executor = ThreadPoolExecutor(
            max_workers=max_workers, thread_name_prefix="build-worker"
        )

    @staticmethod
    def _record_event(job: BuildJob, stage: str, message: str) -> None:
        now = _utc_now()
        job.updated_at = now
        job.events.append({"timestamp": now, "stage": stage, "message": message})

    def _commit(self, job: BuildJob) -> None:
        """Publish the new in-memory snapshot only after the durable commit succeeds."""
        if self._storage_failed:
            raise JobStoreError("Job storage is unavailable; restart the manager.")
        if self._store is not None:
            try:
                self._store.save(job.to_dict())
            except JobStoreError:
                self._storage_failed = True
                for event in self._cancel_events.values():
                    event.set()
                raise
        previous = self._jobs.get(job.job_id)
        self._jobs[job.job_id] = job
        if previous is None or previous.status != job.status:
            logger.info("job_state_changed", job_id=job.job_id, status=job.status)

    def _check_accepting(self) -> None:
        if self._closed or self._storage_failed:
            raise JobStoreError("Job manager is not accepting requests.")

    def _future_done(self, future: Future[None]) -> None:
        with self._lock:
            self._futures.discard(future)
            if self._closed and not self._futures and self._store is not None:
                self._store.close()

    def _enqueue(self, job: BuildJob) -> BuildJob:
        self._check_accepting()
        if self._max_retained_jobs is not None and len(self._jobs) >= self._max_retained_jobs:
            raise JobHistoryCapacityError("Retained job history limit reached.")
        if len(self._futures) >= self._max_pending_jobs:
            raise JobCapacityError("Job queue capacity reached.")
        if self._build_policy is not None:
            self._build_policy(job)
        self._record_event(job, "queued", f"Queued build for {job.repo_id} ({job.model_slug})")
        self._commit(job)
        event = threading.Event()
        self._cancel_events[job.job_id] = event
        try:
            future = self._executor.submit(self._run_worker, job.job_id, event)
        except RuntimeError as exc:
            self._cancel_events.pop(job.job_id, None)
            interrupted = copy.deepcopy(job)
            interrupted.status = "interrupted"
            self._record_event(interrupted, "interrupted", "Worker dispatch failed.")
            self._commit(interrupted)
            raise JobStoreError("Could not dispatch the persisted job.") from exc
        self._futures.add(future)
        future.add_done_callback(self._future_done)
        return copy.deepcopy(job)

    def submit(
        self,
        repo_id: str,
        model_slug: str,
        quant_types: list[str] | None = None,
        outtype: str = "bf16",
        use_imatrix: bool = True,
        external_corpus_path: str | None = None,
        enforce_ram_guard: bool = True,
        *,
        revision: str = "main",
    ) -> BuildJob:
        job = BuildJob(
            job_id=f"job-{uuid.uuid4().hex}",
            repo_id=repo_id,
            model_slug=model_slug,
            quant_types=copy.deepcopy(quant_types),
            outtype=outtype,
            use_imatrix=use_imatrix,
            external_corpus_path=external_corpus_path,
            enforce_ram_guard=enforce_ram_guard,
            revision=revision,
        )
        with self._lock:
            return self._enqueue(job)

    def retry(
        self, job_id: str, *, admission_check: Callable[[BuildJob], None] | None = None,
    ) -> BuildJob | None:
        """Create a separate attempt; reuse a recorded source commit when available."""
        with self._lock:
            original = self._jobs.get(job_id)
            if original is None:
                return None
            if original.status not in _RETRYABLE:
                raise JobConflictError(
                    "Only failed, cancelled, or interrupted jobs can be retried."
                )
            if any(
                attempt.parent_job_id == job_id and attempt.status in _ACTIVE
                for attempt in self._jobs.values()
            ):
                raise JobConflictError("An active retry already exists for this job.")
            job = BuildJob(
                job_id=f"job-{uuid.uuid4().hex}",
                repo_id=original.repo_id, model_slug=original.model_slug,
                quant_types=copy.deepcopy(original.quant_types), outtype=original.outtype,
                use_imatrix=original.use_imatrix,
                external_corpus_path=original.external_corpus_path,
                enforce_ram_guard=original.enforce_ram_guard,
                revision=original.revision, resolved_revision=original.resolved_revision,
                parent_job_id=original.job_id,
            )
            if admission_check is not None:
                admission_check(job)
            return self._enqueue(job)

    def shutdown(self, wait: bool = False) -> None:
        with self._lock:
            self._closed = True
            if not wait and not self._storage_failed:
                for job_id, current in list(self._jobs.items()):
                    if current.status not in _ACTIVE:
                        continue
                    job = copy.deepcopy(current)
                    if job.status == "queued":
                        job.status = "interrupted"
                        self._record_event(job, "interrupted", "Manager stopped before execution.")
                    else:
                        self._interrupted.add(job_id)
                        self._record_event(job, "shutdown_requested", "Manager stopping.")
                    try:
                        self._commit(job)
                    except JobStoreError:
                        logger.error("job_shutdown_persistence_failed", job_id=job_id)
                        break
                    self._cancel_events[job_id].set()
        self._executor.shutdown(wait=wait, cancel_futures=not wait)
        with self._lock:
            if not self._futures and self._store is not None:
                self._store.close()

    def _run_pipeline(self, job: BuildJob, cancel_event: threading.Event) -> str:
        if cancel_event.is_set():
            raise InterruptedError("Build cancelled before source resolution.")
        resolved = job.resolved_revision or resolve_model_revision(job.repo_id, job.revision)
        resolved = validate_commit_sha(resolved, label="model revision")
        with self._lock:
            current = copy.deepcopy(self._jobs[job.job_id])
            current.resolved_revision = resolved
            self._record_event(current, "revision_resolved", "Source commit recorded.")
            self._commit(current)
        cfg = PipelineConfig(
            repo_id=job.repo_id, model_slug=job.model_slug, revision=resolved,
            outtype=job.outtype, quant_types=job.quant_types, use_imatrix=job.use_imatrix,
            external_corpus_path=(
                Path(job.external_corpus_path) if job.external_corpus_path is not None else None
            ),
            enforce_ram_guard=job.enforce_ram_guard,
        )
        return str(PipelineOrchestrator(cfg).run(cancel_event=cancel_event))

    def _run_worker(self, job_id: str, cancel_event: threading.Event) -> None:
        try:
            with bound_contextvars(job_id=job_id):
                self._execute(job_id, cancel_event)
        except JobStoreError:
            logger.error("build_job_persistence_failed", job_id=job_id)
        finally:
            with self._lock:
                self._cancel_events.pop(job_id, None)
                self._interrupted.discard(job_id)

    def _execute(self, job_id: str, cancel_event: threading.Event) -> None:
        with self._lock:
            current = self._jobs[job_id]
            if current.status != "queued" or self._storage_failed:
                return
            job = copy.deepcopy(current)
            job.status = "running"
            self._record_event(job, "running", "Pipeline execution started.")
            self._commit(job)
        # The runner receives a detached snapshot, not the manager's mutable state.
        try:
            runner = self._runner or self._run_pipeline
            detached = copy.deepcopy(job)
            if self._build_policy is not None:
                self._build_policy(detached)
            bundle_dir = runner(detached, cancel_event)
        except JobStoreError:
            raise
        except InterruptedError:
            with self._lock:
                job = copy.deepcopy(self._jobs[job_id])
                job.status = (
                    "interrupted" if job_id in self._interrupted and not job.cancel_requested
                    else "cancelled"
                )
                self._record_event(job, job.status, "Pipeline execution interrupted.")
                self._commit(job)
        except Exception as exc:
            logger.error("build_job_failed", job_id=job_id, error_type=type(exc).__name__)
            with self._lock:
                job = copy.deepcopy(self._jobs[job_id])
                job.status = "failed"
                job.error = _sanitize_error(exc)
                self._record_event(job, "failed", job.error)
                self._commit(job)
        else:
            with self._lock:
                # Successful publication is a committed outcome, even if cancellation
                # was requested too late. Never discard the completed bundle path.
                job = copy.deepcopy(self._jobs[job_id])
                job.status = "succeeded"
                job.result_bundle_dir = bundle_dir
                self._record_event(job, "succeeded", f"Bundle ready: {bundle_dir}")
                self._commit(job)

    def get(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            job = self._jobs.get(job_id)
            return job.to_dict() if job is not None else None

    def list_jobs(self) -> list[dict[str, Any]]:
        with self._lock:
            return [job.to_dict() for job in self._jobs.values()]

    def list_jobs_page(self, offset: int, limit: int) -> tuple[list[dict[str, Any]], int]:
        """Return only the requested snapshots, in insertion order."""
        with self._lock:
            return [
                job.to_dict() for job in islice(self._jobs.values(), offset, offset + limit)
            ], len(self._jobs)

    def operational_snapshot(self) -> dict[str, Any]:
        """Return fixed-cardinality metrics without serializing job histories."""
        with self._lock:
            counts = dict.fromkeys(
                ("queued", "running", "succeeded", "failed", "cancelled", "interrupted"), 0
            )
            for job in self._jobs.values():
                counts[job.status] += 1
            return {
                "jobs_by_status": counts,
                "pending_futures": len(self._futures),
                "max_pending_jobs": self._max_pending_jobs,
                "retained_jobs": len(self._jobs),
                "max_retained_jobs": self._max_retained_jobs,
                "accepting": not self._closed and not self._storage_failed,
                "storage_available": not self._storage_failed,
            }

    def ready(self) -> bool:
        """Check manager lifecycle and read access, not GPU readiness or free capacity."""
        with self._lock:
            if self._closed or self._storage_failed:
                return False
            if self._store is not None:
                try:
                    self._store.check_readable()
                except JobStoreError:
                    return False
            return True

    def active_count(self) -> int:
        with self._lock:
            return sum(1 for job in self._jobs.values() if job.status in _ACTIVE)

    def storage_available(self) -> bool:
        with self._lock:
            return not self._storage_failed

    def cancel(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            current = self._jobs.get(job_id)
            if current is None:
                return None
            if current.status not in _ACTIVE or current.cancel_requested:
                return current.to_dict()
            job = copy.deepcopy(current)
            job.cancel_requested = True
            if job.status == "queued":
                job.status = "cancelled"
                self._record_event(job, "cancelled", "Cancelled before execution started.")
            else:
                self._record_event(job, "cancel_requested", "Cooperative cancellation requested.")
            self._commit(job)
            self._cancel_events[job_id].set()
            return job.to_dict()
