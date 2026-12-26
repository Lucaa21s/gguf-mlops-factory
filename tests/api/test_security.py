"""Transport, admission, operational diagnostics, and resource-bound regressions."""

import http.client
import json
import socket
import sqlite3
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from gguf_mlops_factory.api import BuildJob, ControlPlaneServer, JobManager
from gguf_mlops_factory.api.policy import validate_build
from gguf_mlops_factory.api.server import create_control_plane_server
from gguf_mlops_factory.core.config import Settings
from gguf_mlops_factory.registry import ModelCapabilityCatalog, RegistryStore

_OPERATOR = {"X-API-Key": "operator-secret"}
_READER = {"Authorization": "Bearer reader-secret"}
_BUILD = {"repo_id": "org/model", "model_slug": "demo"}


@contextmanager
def _running(
    tmp_path: Path, jobs: JobManager, *, max_connections: int = 16,
) -> Iterator[ControlPlaneServer]:
    catalog = ModelCapabilityCatalog(RegistryStore(tmp_path / "registry.sqlite3"))
    server = create_control_plane_server(
        catalog, jobs, port=0, api_key="operator-secret", read_api_key="reader-secret",
        corpus_dir=tmp_path / "corpora", max_connections=max_connections,
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
        jobs.shutdown(wait=True)


def _request(
    server: ControlPlaneServer, path: str, *, method: str = "GET",
    headers: dict[str, str] | None = None, payload: Any = None,
    raw: str | None = None,
) -> tuple[int, dict[str, Any], dict[str, str]]:
    connection = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=5)
    try:
        request_headers = dict(headers or {})
        body = raw if raw is not None else json.dumps(payload) if payload is not None else None
        if body is not None:
            request_headers.setdefault("Content-Type", "application/json")
        connection.request(method, path, body=body, headers=request_headers)
        response = connection.getresponse()
        response_body = response.read()
        return (
            response.status, json.loads(response_body) if response_body else {},
            dict(response.getheaders()),
        )
    finally:
        connection.close()


def _runner(job: BuildJob, _cancel: threading.Event) -> str:
    return f"outputs/{job.model_slug}"


def test_key_roles_and_non_ascii_credentials(tmp_path: Path) -> None:
    with _running(tmp_path, JobManager(runner=_runner)) as server:
        assert _request(server, "/health")[0] == 200
        assert _request(server, "/models")[0] == 401
        assert _request(server, "/models", headers={"X-API-Key": "café"})[0] == 401
        assert _request(server, "/models", headers=_READER)[0] == 200
        assert _request(
            server, "/catalog/query", method="POST", payload={}, headers=_READER
        )[0] == 200
        for path in ("/builds", "/jobs/unknown/retry", "/jobs/unknown/cancel"):
            assert _request(server, path, method="POST", headers=_READER)[0] == 403
        assert _request(server, "/models", headers=_OPERATOR | _READER)[0] == 401
        assert _request(server, "/metrics", headers=_READER)[0] == 200
        status, result, headers = _request(server, "/builds", method="POST",
                                           headers=_OPERATOR, payload=_BUILD)
        assert status == 202 and result["job_id"]
        assert len(headers["X-Request-ID"]) == 32
        assert headers["Cache-Control"] == "no-store"
        assert headers["X-Content-Type-Options"] == "nosniff"


@pytest.mark.parametrize("operator,reader", [("", None), ("é", None), (None, "reader"),
                                             ("same", "same"), ("a b", None)])
def test_invalid_key_configuration(
    tmp_path: Path, operator: str | None, reader: str | None,
) -> None:
    catalog = ModelCapabilityCatalog(RegistryStore(tmp_path / "registry.sqlite3"))
    jobs = JobManager(runner=_runner)
    try:
        with pytest.raises(ValueError):
            create_control_plane_server(
                catalog, jobs, port=0, api_key=operator, read_api_key=reader
            )
    finally:
        jobs.shutdown(wait=True)


@pytest.mark.parametrize("changes", [
    {"quant_types": ["DOES_NOT_EXIST"]}, {"outtype": "invalid"},
    {"enforce_ram_guard": False}, {"use_imatrix": 1}, {"revision": "../secret"},
    {"model_slug": "NUL.txt"}, {"unexpected_field": "private-value"},
])
def test_invalid_builds_rejected_before_persistence(
    tmp_path: Path, changes: dict[str, Any],
) -> None:
    manager = JobManager(runner=_runner, database_path=tmp_path / "jobs.sqlite3")
    with _running(tmp_path, manager) as server:
        status, body, _ = _request(
            server, "/builds", method="POST", headers=_OPERATOR, payload=_BUILD | changes,
        )
        assert status == 400
        assert "private-value" not in json.dumps(body)
        assert manager.list_jobs() == []


def test_corpus_boundary_and_retry_policy(tmp_path: Path) -> None:
    corpus = tmp_path / "corpora"
    corpus.mkdir()
    safe = corpus / "input.txt"
    safe.write_text("approved corpus", encoding="utf-8")
    secret = tmp_path / "secret.txt"
    secret.write_text("private", encoding="utf-8")

    def fail(job: BuildJob, _event: threading.Event) -> str:
        raise RuntimeError("runner failed")

    jobs = JobManager(runner=fail)
    legacy = jobs.submit("org/model", "legacy", external_corpus_path=str(secret))
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        if (jobs.get(legacy.job_id) or {}).get("status") == "failed":
            break
        time.sleep(0.01)
    with _running(tmp_path, jobs) as server:
        for path in (str(secret), "../secret.txt", "missing.txt"):
            assert _request(
                server, "/builds", method="POST", headers=_OPERATOR,
                payload=_BUILD | {"external_corpus_path": path},
            )[0] == 400
        assert _request(
            server, f"/jobs/{legacy.job_id}/retry", method="POST", headers=_OPERATOR,
        )[0] == 400
        status, result, _ = _request(
            server, "/builds", method="POST", headers=_OPERATOR,
            payload=_BUILD | {"external_corpus_path": "input.txt"},
        )
        assert status == 202
        assert result["external_corpus_path"] == str(safe.resolve())


def test_cli_policy_rechecks_corpus_before_worker_dispatch(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    safe = corpus / "input.txt"
    safe.write_text("approved", encoding="utf-8")
    started, finish = threading.Event(), threading.Event()
    dispatched: list[str] = []

    def runner(job: BuildJob, _event: threading.Event) -> str:
        dispatched.append(job.model_slug)
        if job.model_slug == "first":
            started.set()
            assert finish.wait(5)
        return "outputs/demo"

    jobs = JobManager(runner=runner, build_policy=lambda job: validate_build(job, corpus))
    try:
        jobs.submit("org/model", "first")
        assert started.wait(5)
        second = jobs.submit("org/model", "second", external_corpus_path=str(safe))
        safe.unlink()
        finish.set()
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            if (jobs.get(second.job_id) or {}).get("status") == "failed":
                break
            time.sleep(0.01)
        assert (jobs.get(second.job_id) or {}).get("status") == "failed"
        assert dispatched == ["first"]
    finally:
        finish.set()
        jobs.shutdown(wait=True)


@pytest.mark.parametrize("raw", [
    '{"repo_id":"org/model","repo_id":"secret","model_slug":"demo"}',
    '{"min_context": NaN}', '{"max_mean_kld": 1e999}', '[]', '{',
])
def test_ambiguous_or_invalid_json(tmp_path: Path, raw: str) -> None:
    with _running(tmp_path, JobManager(runner=_runner)) as server:
        assert _request(server, "/builds", method="POST", headers=_OPERATOR, raw=raw)[0] == 400


def test_request_framing_and_strict_catalog(tmp_path: Path) -> None:
    with _running(tmp_path, JobManager(runner=_runner)) as server:
        assert _request(
            server, "/builds", method="POST", headers=_OPERATOR | {"Content-Length": "1048577"},
        )[0] == 413
        assert _request(
            server, "/builds", method="POST", headers=_OPERATOR | {"Transfer-Encoding": "chunked"},
        )[0] == 400
        assert _request(
            server, "/builds", method="POST", raw="{}",
            headers=_OPERATOR | {"Content-Type": "text/plain"},
        )[0] == 400
        for body in ({"min_context": "4096"}, {"require_tool_calling": "false"},
                     {"unknown": "private-value"}):
            assert _request(
                server, "/catalog/query", method="POST", headers=_READER, payload=body,
            )[0] == 400
        with socket.create_connection(("127.0.0.1", server.server_port), timeout=5) as sock:
            sock.sendall(
                b"POST /builds HTTP/1.0\r\nX-API-Key: operator-secret\r\n"
                b"Content-Length: 0\r\nContent-Length: 1\r\n\r\n"
            )
            assert b"400" in sock.recv(4096).split(b"\r\n", 1)[0]


def test_queue_backpressure_paging_and_metrics(tmp_path: Path) -> None:
    started, finish = threading.Event(), threading.Event()

    def runner(job: BuildJob, _event: threading.Event) -> str:
        started.set()
        assert finish.wait(10)
        return f"outputs/{job.model_slug}"

    jobs = JobManager(runner=runner, max_pending_jobs=2)
    with _running(tmp_path, jobs) as server:
        try:
            status, first, _ = _request(
                server, "/builds", method="POST", headers=_OPERATOR, payload=_BUILD
            )
            assert status == 202 and started.wait(5)
            status, second, _ = _request(
                server, "/builds", method="POST", headers=_OPERATOR, payload=_BUILD
            )
            assert status == 202
            status, _, headers = _request(
                server, "/builds", method="POST", headers=_OPERATOR, payload=_BUILD
            )
            assert status == 429 and headers["Retry-After"] == "1"
            assert _request(server, "/jobs?limit=0", headers=_READER)[0] == 400
            status, page, _ = _request(server, "/jobs?offset=1&limit=1", headers=_READER)
            assert status == 200 and page["total"] == 2 and page["count"] == 1
            assert page["jobs"][0]["job_id"] == second["job_id"]
            status, metrics, _ = _request(server, "/metrics", headers=_READER)
            assert status == 200
            assert metrics["jobs"]["pending_futures"] == 2
            assert metrics["jobs"]["jobs_by_status"]["queued"] == 1
            assert metrics["jobs"]["jobs_by_status"]["running"] == 1
            assert metrics["http"]["responses_by_class"]["4xx"] >= 2
            assert first["job_id"] not in json.dumps(metrics)
        finally:
            finish.set()


def test_readiness_registry_failure_and_no_exception_leak(tmp_path: Path) -> None:
    jobs = JobManager(runner=_runner, database_path=tmp_path / "jobs.sqlite3")
    with _running(tmp_path, jobs) as server:
        assert _request(server, "/ready")[0] == 401
        status, body, _ = _request(server, "/ready", headers=_READER)
        assert status == 200 and body == {"status": "ready", "jobs": True, "registry": True}
        with patch.object(server.catalog.store, "check_readable",
                          side_effect=sqlite3.OperationalError("secret-path")):
            status, body, _ = _request(server, "/ready", headers=_READER)
            assert status == 503 and body["registry"] is False
            assert "secret-path" not in json.dumps(body)
        with patch.object(server.catalog, "search", side_effect=RuntimeError("secret-token")):
            status, body, _ = _request(server, "/models", headers=_READER)
            assert status == 500 and "secret-token" not in json.dumps(body)
        jobs.shutdown(wait=True)
        assert _request(server, "/ready", headers=_READER)[0] == 503


def test_connection_capacity_rejects_before_thread_creation(tmp_path: Path) -> None:
    with (
        _running(tmp_path, JobManager(runner=_runner), max_connections=1) as server,
        socket.create_connection(("127.0.0.1", server.server_port), timeout=5) as sock,
    ):
        # A partial request occupies the only handler, with no job submitted.
        sock.sendall(b"GET /health HTTP/1.0\r\n")
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            if not server._slots.acquire(blocking=False):
                break
            server._slots.release()
            time.sleep(0.01)
        else:
            pytest.fail("The handler did not acquire its connection slot.")
        with (
            socket.create_connection(("127.0.0.1", server.server_port), timeout=5) as other,
            other.makefile("rb") as response,
        ):
            assert b"503" in response.readline()
        assert server.metrics()["http"]["connection_rejections"] == 1
        sock.sendall(b"\r\n")
        with sock.makefile("rb") as response:
            assert b"200" in response.readline()


def test_secrets_are_not_in_settings_repr() -> None:
    settings = Settings(HF_TOKEN="hf-secret", API_KEY="operator-secret",
                        API_READ_KEY="reader-secret", LLAMA_API_KEY="llama-secret")
    for secret in ("hf-secret", "operator-secret", "reader-secret", "llama-secret"):
        assert secret not in repr(settings)


def test_history_limit_preserves_existing_jobs_across_restart(tmp_path: Path) -> None:
    path = tmp_path / "jobs.sqlite3"
    manager = JobManager(runner=_runner, database_path=path, max_retained_jobs=1)
    with _running(tmp_path, manager) as server:
        status, first, _ = _request(
            server, "/builds", method="POST", headers=_OPERATOR, payload=_BUILD,
        )
        assert status == 202
        assert _request(
            server, "/builds", method="POST", headers=_OPERATOR, payload=_BUILD,
        )[0] == 503
    reopened = JobManager(runner=_runner, database_path=path, max_retained_jobs=1)
    with _running(tmp_path, reopened) as server:
        assert _request(server, f"/jobs/{first['job_id']}", headers=_READER)[0] == 200
        assert _request(
            server, "/builds", method="POST", headers=_OPERATOR, payload=_BUILD,
        )[0] == 503
        assert len(reopened.list_jobs()) == 1
