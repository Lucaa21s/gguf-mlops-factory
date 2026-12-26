"""Job durability and recovery across manager lifetimes without native GPU work."""

import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from gguf_mlops_factory.api.job_store import JobStore, JobStoreError
from gguf_mlops_factory.api.jobs import BuildJob, JobConflictError, JobManager


def _wait(manager: JobManager, job_id: str, status: str) -> dict[str, Any]:
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        result = manager.get(job_id)
        if result is not None and result["status"] == status:
            return result
        time.sleep(0.02)
    raise AssertionError(f"Job did not reach {status}: {manager.get(job_id)}")


def _runner(job: BuildJob, _event: threading.Event) -> str:
    return f"outputs/{job.model_slug}/build"


def test_terminal_job_and_events_survive_restart(tmp_path: Path) -> None:
    path = tmp_path / "jobs.sqlite3"
    manager = JobManager(runner=_runner, database_path=path)
    try:
        submitted = manager.submit("org/model", "demo", ["Q8_0"])
        final = _wait(manager, submitted.job_id, "succeeded")
        submitted.quant_types = ["Q4_K_M"]
        final["events"].clear()
        assert manager.get(submitted.job_id) != final
    finally:
        manager.shutdown(wait=True)
    reopened = JobManager(runner=_runner, database_path=path)
    try:
        result = reopened.get(submitted.job_id)
        assert result is not None
        assert result["quant_types"] == ["Q8_0"]
        assert result["result_bundle_dir"] == "outputs/demo/build"
        assert [event["stage"] for event in result["events"]] == [
            "queued", "running", "succeeded",
        ]
        assert reopened.active_count() == 0
        with pytest.raises(JobConflictError, match="Only failed"):
            reopened.retry(submitted.job_id)
    finally:
        reopened.shutdown(wait=True)


def test_abrupt_exit_keeps_jobs_and_recovers_with_explicit_retry(tmp_path: Path) -> None:
    path = tmp_path / "jobs.sqlite3"
    script = """
import os
import sys
from pathlib import Path
from gguf_mlops_factory.api.job_store import JobStore
from gguf_mlops_factory.api.jobs import BuildJob

store = JobStore(Path(sys.argv[1]))
store.save(BuildJob("job-crashed", "org/model", "demo", status="running",
                    resolved_revision="a" * 40).to_dict())
store.save(BuildJob("job-queued", "org/model", "queued").to_dict())
store.save(BuildJob("job-cancel", "org/model", "cancel", status="running",
                    cancel_requested=True).to_dict())
os._exit(0)
"""
    env = os.environ | {"PYTHONPATH": os.pathsep.join(sys.path)}
    subprocess.run([sys.executable, "-c", script, str(path)], check=True, timeout=30, env=env)
    observed: list[BuildJob] = []

    def runner(job: BuildJob, _event: threading.Event) -> str:
        observed.append(job)
        return "outputs/demo"

    manager = JobManager(runner=runner, database_path=path)
    try:
        assert manager.active_count() == 0
        _wait(manager, "job-crashed", "interrupted")
        _wait(manager, "job-queued", "interrupted")
        _wait(manager, "job-cancel", "cancelled")
        assert not observed
        retry = manager.retry("job-crashed")
        assert retry is not None and retry.job_id != "job-crashed"
        assert retry.parent_job_id == "job-crashed"
        assert retry.resolved_revision == "a" * 40
        _wait(manager, retry.job_id, "succeeded")
        assert observed[0].resolved_revision == "a" * 40
        _wait(manager, "job-crashed", "interrupted")
    finally:
        manager.shutdown(wait=True)


def test_exclusive_job_store_ownership_and_shutdown(tmp_path: Path) -> None:
    path = tmp_path / "jobs.sqlite3"
    started = threading.Event()
    finish = threading.Event()

    def runner(_job: BuildJob, event: threading.Event) -> str:
        started.set()
        assert finish.wait(5)
        if event.is_set():
            raise InterruptedError("stop")
        return "outputs/demo"

    manager = JobManager(runner=runner, database_path=path)
    try:
        running = manager.submit("org/model", "running")
        assert started.wait(5)
        queued = manager.submit("org/model", "queued")
        with pytest.raises(JobStoreError, match="exclusive ownership"):
            JobManager(runner=_runner, database_path=path)
        manager.shutdown(wait=False)
        _wait(manager, queued.job_id, "interrupted")
        with pytest.raises(JobStoreError, match="exclusive ownership"):
            JobManager(runner=_runner, database_path=path)
    finally:
        finish.set()
        manager.shutdown(wait=True)
    reopened = JobManager(runner=_runner, database_path=path)
    try:
        _wait(reopened, running.job_id, "interrupted")
        _wait(reopened, queued.job_id, "interrupted")
    finally:
        reopened.shutdown(wait=True)


def test_late_cancellation_preserves_successful_publication(tmp_path: Path) -> None:
    started = threading.Event()
    finish = threading.Event()

    def runner(_job: BuildJob, _event: threading.Event) -> str:
        started.set()
        assert finish.wait(5)
        return "outputs/completed"

    manager = JobManager(runner=runner, database_path=tmp_path / "jobs.sqlite3")
    try:
        job = manager.submit("org/model", "demo")
        assert started.wait(5)
        cancelled = manager.cancel(job.job_id)
        assert cancelled is not None and cancelled["cancel_requested"] is True
        assert cancelled["status"] == "running"
        finish.set()
        result = _wait(manager, job.job_id, "succeeded")
        assert result["result_bundle_dir"] == "outputs/completed"
        assert manager.cancel(job.job_id) == result
    finally:
        finish.set()
        manager.shutdown(wait=True)


def test_storage_failure_rejects_submission_before_dispatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dispatched = threading.Event()

    def runner(_job: BuildJob, _event: threading.Event) -> str:
        dispatched.set()
        return "outputs/demo"

    def fail(_store: JobStore, _snapshot: dict[str, Any]) -> None:
        raise JobStoreError("simulated write failure")

    manager = JobManager(runner=runner, database_path=tmp_path / "jobs.sqlite3")
    monkeypatch.setattr(JobStore, "save", fail)
    try:
        with pytest.raises(JobStoreError, match="simulated write failure"):
            manager.submit("org/model", "demo")
        assert not manager.storage_available()
        assert not dispatched.is_set()
        assert manager.list_jobs() == []
    finally:
        manager.shutdown(wait=True)


def test_default_runner_pins_source_before_execution_and_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from unittest.mock import MagicMock

    resolved = MagicMock(return_value="a" * 40)
    pipeline = MagicMock()
    pipeline.return_value.run.side_effect = [RuntimeError("first attempt"), Path("outputs/demo")]
    monkeypatch.setattr("gguf_mlops_factory.api.jobs.resolve_model_revision", resolved)
    monkeypatch.setattr("gguf_mlops_factory.api.jobs.PipelineOrchestrator", pipeline)
    manager = JobManager(database_path=tmp_path / "jobs.sqlite3")
    try:
        first = manager.submit("org/model", "demo", revision="main")
        result = _wait(manager, first.job_id, "failed")
        assert result["resolved_revision"] == "a" * 40
        retry = manager.retry(first.job_id)
        assert retry is not None
        _wait(manager, retry.job_id, "succeeded")
        resolved.assert_called_once_with("org/model", "main")
        assert all(call.args[0].revision == "a" * 40 for call in pipeline.call_args_list)
    finally:
        manager.shutdown(wait=True)
