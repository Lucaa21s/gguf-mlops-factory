"""Thread-safe asynchronous build job manager with progress events."""

import threading
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from gguf_mlops_factory.features.orchestrator import PipelineConfig, PipelineOrchestrator

JobStatus = Literal["queued", "running", "succeeded", "failed", "cancelled"]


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

    def to_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "repo_id": self.repo_id,
            "model_slug": self.model_slug,
            "quant_types": self.quant_types,
            "outtype": self.outtype,
            "use_imatrix": self.use_imatrix,
            "external_corpus_path": self.external_corpus_path,
            "enforce_ram_guard": self.enforce_ram_guard,
            "status": self.status,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "result_bundle_dir": self.result_bundle_dir,
            "error": self.error,
            "events": list(self.events),
        }


JobRunner = Callable[[BuildJob, threading.Event], str]


def _default_pipeline_runner(job: BuildJob, cancel_event: threading.Event) -> str:
    if cancel_event.is_set():
        raise InterruptedError("Build cancelled before pipeline start.")
    cfg = PipelineConfig(
        repo_id=job.repo_id,
        model_slug=job.model_slug,
        outtype=job.outtype,
        quant_types=job.quant_types,
        use_imatrix=job.use_imatrix,
        external_corpus_path=(
            Path(job.external_corpus_path) if job.external_corpus_path is not None else None
        ),
        enforce_ram_guard=job.enforce_ram_guard,
    )
    bundle_dir = PipelineOrchestrator(cfg).run()
    return str(bundle_dir)


class JobManager:
    """Executes pipeline builds asynchronously in background worker threads."""

    def __init__(self, runner: JobRunner | None = None) -> None:
        self._runner = runner if runner is not None else _default_pipeline_runner
        self._lock = threading.Lock()
        self._jobs: dict[str, BuildJob] = {}
        self._cancel_events: dict[str, threading.Event] = {}

    def _record_event(self, job: BuildJob, stage: str, message: str) -> None:
        now = _utc_now()
        job.updated_at = now
        job.events.append({"timestamp": now, "stage": stage, "message": message})

    def submit(
        self,
        repo_id: str,
        model_slug: str,
        quant_types: list[str] | None = None,
        outtype: str = "bf16",
        use_imatrix: bool = True,
        external_corpus_path: str | None = None,
        enforce_ram_guard: bool = True,
    ) -> BuildJob:
        job_id = f"job-{uuid.uuid4().hex[:12]}"
        job = BuildJob(
            job_id=job_id,
            repo_id=repo_id,
            model_slug=model_slug,
            quant_types=quant_types,
            outtype=outtype,
            use_imatrix=use_imatrix,
            external_corpus_path=external_corpus_path,
            enforce_ram_guard=enforce_ram_guard,
        )
        cancel_event = threading.Event()
        with self._lock:
            self._record_event(job, "queued", f"Queued build for {repo_id} ({model_slug})")
            self._jobs[job_id] = job
            self._cancel_events[job_id] = cancel_event

        worker = threading.Thread(
            target=self._run_worker,
            args=(job_id, cancel_event),
            name=f"build-{job_id}",
            daemon=True,
        )
        worker.start()
        return job

    def _run_worker(self, job_id: str, cancel_event: threading.Event) -> None:
        with self._lock:
            job = self._jobs[job_id]
            if cancel_event.is_set():
                job.status = "cancelled"
                self._record_event(job, "cancelled", "Cancelled before execution started.")
                return
            job.status = "running"
            self._record_event(job, "running", "Pipeline execution started.")

        try:
            bundle_dir = self._runner(job, cancel_event)
        except InterruptedError as exc:
            with self._lock:
                job.status = "cancelled"
                job.error = str(exc)
                self._record_event(job, "cancelled", str(exc))
        except Exception as exc:
            with self._lock:
                job.status = "failed"
                job.error = str(exc)
                self._record_event(job, "failed", str(exc))
        else:
            with self._lock:
                if cancel_event.is_set():
                    job.status = "cancelled"
                    self._record_event(job, "cancelled", "Cancelled before finalization.")
                else:
                    job.status = "succeeded"
                    job.result_bundle_dir = bundle_dir
                    self._record_event(job, "succeeded", f"Bundle ready: {bundle_dir}")

    def get(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            job = self._jobs.get(job_id)
            return job.to_dict() if job is not None else None

    def list_jobs(self) -> list[dict[str, Any]]:
        with self._lock:
            return [job.to_dict() for job in self._jobs.values()]

    def active_count(self) -> int:
        with self._lock:
            return sum(1 for job in self._jobs.values() if job.status in {"queued", "running"})

    def cancel(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            cancel_event = self._cancel_events[job_id]
            cancel_event.set()
            if job.status in {"queued", "running"}:
                self._record_event(job, "cancel_requested", "Cooperative cancellation requested.")
            return job.to_dict()