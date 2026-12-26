"""Bounded stdlib HTTP control plane for the GGUF MLOps Factory."""

import json
import math
import socket
import sqlite3
import threading
import time
import uuid
from collections.abc import Callable
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

from pydantic import ValidationError
from structlog.contextvars import bound_contextvars

from gguf_mlops_factory.api.job_store import JobStoreError
from gguf_mlops_factory.api.jobs import (
    JobCapacityError,
    JobConflictError,
    JobHistoryCapacityError,
    JobManager,
)
from gguf_mlops_factory.api.policy import key_matches, parse_build, validate_build, validate_key
from gguf_mlops_factory.core.config import settings
from gguf_mlops_factory.core.contracts import RegistryQuery
from gguf_mlops_factory.core.logging import logger
from gguf_mlops_factory.registry.catalog import ModelCapabilityCatalog

_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
_MAX_BODY_BYTES = 1024 * 1024
_SOCKET_TIMEOUT_SECONDS = 30.0


class _InputError(ValueError):
    """Invalid external HTTP input."""


class _BodyTooLarge(OverflowError):
    """The declared request body exceeds the admission limit."""


def _finite_float(value: str) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError("Non-finite JSON number.")
    return result


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON field.")
        result[key] = value
    return result


def _reject_constant(value: str) -> None:
    raise ValueError("Non-finite JSON number.")


class ControlPlaneServer(ThreadingHTTPServer):
    """Bound connection concurrency before spawning any handler thread."""

    allow_reuse_address = True
    daemon_threads = True

    def __init__(
        self,
        server_address: tuple[str, int],
        catalog: ModelCapabilityCatalog,
        job_manager: JobManager,
        api_key: str | None = None,
        *,
        read_api_key: str | None = None,
        max_connections: int = 16,
        corpus_dir: Path | None = None,
    ) -> None:
        validate_key(api_key)
        validate_key(read_api_key)
        if read_api_key is not None and (api_key is None or read_api_key == api_key):
            raise ValueError("The read-only API key requires a distinct operator key.")
        if server_address[0] not in _LOOPBACK_HOSTS and api_key is None:
            raise ValueError("Refusing non-loopback bind without an operator API key.")
        if not 1 <= max_connections <= 256:
            raise ValueError("max_connections must be between 1 and 256.")
        if server_address[0] == "::1":
            self.address_family = socket.AF_INET6
        self.catalog = catalog
        self.job_manager = job_manager
        self.api_key = api_key
        self.read_api_key = read_api_key
        self.corpus_dir = (
            corpus_dir if corpus_dir is not None else settings.data_dir / "api-corpora"
        ).resolve()
        self.max_connections = max_connections
        self._slots = threading.BoundedSemaphore(max_connections)
        self._metrics_lock = threading.Lock()
        self._status_counts: dict[str, int] = {}
        self._overloaded = 0
        super().__init__(server_address, _ControlPlaneHandler)

    def process_request(
        self, request: socket.socket | tuple[bytes, socket.socket], client_address: Any,
    ) -> None:
        if not isinstance(request, socket.socket):
            raise TypeError("The HTTP control plane requires a TCP socket.")
        if not self._slots.acquire(blocking=False):
            with self._metrics_lock:
                self._overloaded += 1
            try:
                request.settimeout(0.1)
                request.sendall(
                    b"HTTP/1.0 503 Service Unavailable\r\nConnection: close\r\n"
                    b"Content-Length: 0\r\nRetry-After: 1\r\n\r\n"
                )
            except OSError:
                pass
            finally:
                self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except BaseException:
            self._slots.release()
            raise

    def process_request_thread(
        self, request: socket.socket | tuple[bytes, socket.socket], client_address: Any,
    ) -> None:
        try:
            super().process_request_thread(request, client_address)
        finally:
            self._slots.release()

    def handle_error(self, request: Any, client_address: Any) -> None:
        # Avoid traceback/request dumps, which may contain credentials or paths.
        logger.error("api_connection_failed")

    def record_status(self, status: int) -> None:
        with self._metrics_lock:
            key = f"{status // 100}xx"
            self._status_counts[key] = self._status_counts.get(key, 0) + 1

    def metrics(self) -> dict[str, Any]:
        with self._metrics_lock:
            http = {
                "responses_by_class": dict(self._status_counts),
                "connection_rejections": self._overloaded,
                "max_connections": self.max_connections,
            }
        return {"http": http, "jobs": self.job_manager.operational_snapshot()}


class _ControlPlaneHandler(BaseHTTPRequestHandler):
    server: ControlPlaneServer
    timeout = _SOCKET_TIMEOUT_SECONDS
    server_version = "GGUF-ControlPlane"
    sys_version = ""

    def setup(self) -> None:
        super().setup()
        self.request_id = uuid.uuid4().hex
        self.response_status: int | None = None
        self.route = "unknown"

    def log_message(self, format: str, *args: object) -> None:
        return

    def send_error(
        self, code: int, message: str | None = None, explain: str | None = None,
    ) -> None:
        self._send_json(HTTPStatus(code), {"error": "Invalid HTTP request."})

    def _send_json(self, status: HTTPStatus, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, allow_nan=False).encode()
        self.response_status = int(status)
        self.server.record_status(int(status))
        self.close_connection = True
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Request-ID", self.request_id)
        if status == HTTPStatus.UNAUTHORIZED:
            self.send_header("WWW-Authenticate", "Bearer")
        if status == HTTPStatus.TOO_MANY_REQUESTS:
            self.send_header("Retry-After", "1")
        self.end_headers()
        self.wfile.write(body)

    def _read_json_body(self) -> dict[str, Any]:
        lengths = self.headers.get_all("Content-Length", [])
        if self.headers.get_all("Transfer-Encoding") or len(lengths) > 1:
            raise _InputError("Unsupported or ambiguous request framing.")
        raw_len = lengths[0] if lengths else "0"
        if raw_len.startswith("-") and raw_len[1:].isascii() and raw_len[1:].isdecimal():
            raise _InputError("Negative Content-Length header.")
        if not raw_len.isascii() or not raw_len.isdecimal() or len(raw_len) > 12:
            raise _InputError("Invalid Content-Length header.")
        length = int(raw_len)
        if length > _MAX_BODY_BYTES:
            raise _BodyTooLarge(f"Request body exceeds maximum size of {_MAX_BODY_BYTES} bytes.")
        if not length:
            return {}
        if self.command != "POST":
            raise _InputError("GET requests cannot contain a body.")
        if self.headers.get_content_type() != "application/json":
            raise _InputError("Expected application/json request body.")
        try:
            raw = self.rfile.read(length)
            if len(raw) != length:
                raise _InputError("Incomplete request body.")
            parsed = json.loads(
                raw.decode("utf-8"), object_pairs_hook=_unique_object,
                parse_constant=_reject_constant, parse_float=_finite_float,
            )
        except (UnicodeError, ValueError, RecursionError) as exc:
            raise _InputError("Invalid JSON request body.") from exc
        if not isinstance(parsed, dict):
            raise _InputError("JSON body must be an object.")
        return parsed

    def _authorized(self, *, write: bool) -> bool:
        if self.server.api_key is None:
            return True
        keys = self.headers.get_all("X-API-Key", [])
        auth = self.headers.get_all("Authorization", [])
        if len(keys) + len(auth) != 1:
            provided = ""
        elif keys:
            provided = keys[0]
        elif auth[0].lower().startswith("bearer "):
            provided = auth[0][7:]
        else:
            provided = ""
        if key_matches(provided, self.server.api_key):
            return True
        if key_matches(provided, self.server.read_api_key):
            if not write:
                return True
            self._send_json(HTTPStatus.FORBIDDEN, {"error": "Operator access required."})
            return False
        self._send_json(HTTPStatus.UNAUTHORIZED, {"error": "Invalid or missing API key."})
        return False

    def _page(self, query: str) -> tuple[int, int]:
        try:
            values = parse_qs(query, keep_blank_values=True, max_num_fields=2)
            if values.keys() - {"offset", "limit"} or any(len(v) != 1 for v in values.values()):
                raise ValueError("Invalid pagination parameters.")
            offset = int(values.get("offset", ["0"])[0])
            limit = int(values.get("limit", ["100"])[0])
            if not 0 <= offset <= 1_000_000 or not 1 <= limit <= 500:
                raise ValueError("Expected offset 0..1000000 and limit 1..500.")
        except ValueError as exc:
            raise _InputError("Invalid pagination parameters.") from exc
        return offset, limit

    def _send_page(
        self, key: str, rows: list[Any], total: int, offset: int, limit: int,
    ) -> None:
        self._send_json(HTTPStatus.OK, {
            key: rows, "count": len(rows), "total": total, "offset": offset, "limit": limit,
        })

    def _dispatch(self) -> None:
        try:
            target = urlsplit(self.path)
        except ValueError as exc:
            raise _InputError("Malformed request target.") from exc
        path = target.path
        jobs = self.server.job_manager
        is_get = self.command == "GET"
        if is_get and path == "/health":
            self.route = "/health"
            self._read_json_body()
            available = jobs.storage_available()
            health: dict[str, Any] = {"status": "ok" if available else "degraded"}
            if self.server.api_key is None:
                health["active_jobs"] = jobs.active_count()
            self._send_json(
                HTTPStatus.OK if available else HTTPStatus.SERVICE_UNAVAILABLE, health,
            )
            return

        # Querying the catalog is read-only even though it accepts POST filters.
        write = not is_get and path != "/catalog/query"
        if not self._authorized(write=write):
            return
        body = self._read_json_body()

        if is_get and path == "/ready":
            self.route = "/ready"
            try:
                self.server.catalog.store.check_readable()
                registry_ready = True
            except (OSError, sqlite3.Error):
                registry_ready = False
            jobs_ready = jobs.ready()
            ready = jobs_ready and registry_ready
            self._send_json(
                HTTPStatus.OK if ready else HTTPStatus.SERVICE_UNAVAILABLE,
                {"status": "ready" if ready else "not_ready",
                 "jobs": jobs_ready, "registry": registry_ready},
            )
            return

        if is_get and path == "/metrics":
            self.route = "/metrics"
            self._send_json(HTTPStatus.OK, self.server.metrics())
            return

        if (is_get and path == "/models") or (not is_get and path == "/catalog/query"):
            self.route = "/models" if is_get else "/catalog/query"
            offset, limit = self._page(target.query)
            if body.keys() - RegistryQuery.model_fields.keys():
                raise _InputError("Unknown catalog query field.")
            try:
                query = RegistryQuery.model_validate_json(json.dumps(body), strict=True)
            except ValidationError as exc:
                # ValidationError.errors() may contain raw credentials or non-JSON values.
                raise _InputError("Invalid RegistryQuery payload.") from exc
            models = self.server.catalog.search(query)
            self._send_page("models", models[offset:offset + limit], len(models), offset, limit)
            return

        if is_get and path == "/jobs":
            self.route = "/jobs"
            offset, limit = self._page(target.query)
            rows, total = jobs.list_jobs_page(offset, limit)
            self._send_page("jobs", rows, total, offset, limit)
            return

        if not is_get and path == "/builds":
            self.route = "/builds"
            try:
                draft = parse_build(body, self.server.corpus_dir)
            except ValueError as exc:
                raise _InputError(str(exc)) from exc
            job = jobs.submit(
                repo_id=draft.repo_id, model_slug=draft.model_slug,
                quant_types=draft.quant_types, outtype=draft.outtype,
                use_imatrix=draft.use_imatrix, external_corpus_path=draft.external_corpus_path,
                enforce_ram_guard=draft.enforce_ram_guard, revision=draft.revision,
            )
            logger.info("api_job_submitted", job_id=job.job_id)
            self._send_json(HTTPStatus.ACCEPTED, job.to_dict())
            return

        parts = path.split("/")
        if len(parts) == 3 and parts[1] == "jobs" and is_get:
            self.route = "/jobs/:id"
            result = jobs.get(parts[2])
        elif len(parts) == 4 and parts[1] == "jobs" and not is_get:
            if body:
                raise _InputError("Job actions do not accept a payload.")
            if parts[3] == "retry":
                self.route = "/jobs/:id/retry"
                try:
                    retry = jobs.retry(
                        parts[2],
                        admission_check=lambda job: validate_build(job, self.server.corpus_dir),
                    )
                except JobConflictError:
                    raise
                except ValueError as exc:
                    raise _InputError(str(exc)) from exc
                result = retry.to_dict() if retry is not None else None
                if result is not None:
                    logger.info("api_job_retried", job_id=result["job_id"])
                    self._send_json(HTTPStatus.ACCEPTED, result)
                    return
            elif parts[3] == "cancel":
                self.route = "/jobs/:id/cancel"
                result = jobs.cancel(parts[2])
            else:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Route not found."})
                return
        else:
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Route not found."})
            return
        if result is None:
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Job not found."})
        else:
            self._send_json(HTTPStatus.OK, result)

    def _handle(self, handler: Callable[[], None]) -> None:
        started = time.monotonic()
        with bound_contextvars(request_id=self.request_id):
            try:
                handler()
            except JobCapacityError:
                self._send_json(HTTPStatus.TOO_MANY_REQUESTS, {"error": "Job queue is full."})
            except JobConflictError as exc:
                self._send_json(HTTPStatus.CONFLICT, {"error": str(exc)})
            except JobHistoryCapacityError:
                self._send_json(
                    HTTPStatus.SERVICE_UNAVAILABLE, {"error": "Retained job history limit reached."}
                )
            except (JobStoreError, sqlite3.Error):
                self._send_json(HTTPStatus.SERVICE_UNAVAILABLE, {"error": "Storage unavailable."})
            except _BodyTooLarge as exc:
                self._send_json(
                    HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"error": str(exc)}
                )
            except _InputError as exc:
                # Only fixed-message admission/parser errors reach here.
                if self.response_status is None:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                logger.info("api_request_rejected", error_type=type(exc).__name__)
            except TimeoutError:
                if self.response_status is None:
                    self._send_json(HTTPStatus.REQUEST_TIMEOUT, {"error": "Request timed out."})
            except OSError:
                logger.warning("api_connection_interrupted")
            except Exception as exc:
                logger.error("api_request_failed", error_type=type(exc).__name__)
                if self.response_status is None:
                    self._send_json(
                        HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "Internal server error."}
                    )
            finally:
                logger.info(
                    "api_request_completed", method=self.command, route=self.route,
                    status=self.response_status,
                    duration_ms=round((time.monotonic() - started) * 1000, 2),
                )

    def do_GET(self) -> None:
        self._handle(self._dispatch)

    def do_POST(self) -> None:
        self._handle(self._dispatch)


def create_control_plane_server(
    catalog: ModelCapabilityCatalog,
    job_manager: JobManager,
    host: str = "127.0.0.1",
    port: int = 8088,
    api_key: str | None = None,
    *,
    read_api_key: str | None = None,
    max_connections: int = 16,
    corpus_dir: Path | None = None,
) -> ControlPlaneServer:
    """Create the HTTP control plane (use a TLS reverse proxy for remote access)."""
    return ControlPlaneServer(
        (host, port), catalog, job_manager, api_key,
        read_api_key=read_api_key, max_connections=max_connections, corpus_dir=corpus_dir,
    )
