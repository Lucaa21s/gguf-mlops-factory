"""Stdlib HTTP control plane for the GGUF MLOps Factory."""

import hmac
import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from pydantic import ValidationError

from gguf_mlops_factory.api.job_store import JobStoreError
from gguf_mlops_factory.api.jobs import JobConflictError, JobManager
from gguf_mlops_factory.core.config import settings
from gguf_mlops_factory.core.contracts import RegistryQuery
from gguf_mlops_factory.core.fs import (
    validate_contained_file,
    validate_repo_id,
    validate_slug,
)
from gguf_mlops_factory.registry.catalog import ModelCapabilityCatalog

_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
_MAX_BODY_BYTES = 1024 * 1024  # 1 MiB
_SOCKET_TIMEOUT_SECONDS = 30.0


class ControlPlaneServer(ThreadingHTTPServer):
    """Threading HTTP server holding references to catalog, jobs, and API key."""

    allow_reuse_address = True
    daemon_threads = True

    def __init__(
        self,
        server_address: tuple[str, int],
        catalog: ModelCapabilityCatalog,
        job_manager: JobManager,
        api_key: str | None = None,
    ) -> None:
        self.catalog = catalog
        self.job_manager = job_manager
        self.api_key = api_key
        super().__init__(server_address, _ControlPlaneHandler)


class _ControlPlaneHandler(BaseHTTPRequestHandler):
    server: ControlPlaneServer
    timeout = _SOCKET_TIMEOUT_SECONDS

    def log_message(self, format: str, *args: object) -> None:
        # Silence default stderr HTTP access logging in tests/embedded runs.
        return

    def _send_json(self, status: HTTPStatus, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, indent=2).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json_body(self) -> dict[str, Any] | None:
        raw_len = self.headers.get("Content-Length", "0")
        try:
            length = int(raw_len)
        except ValueError:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid Content-Length header."})
            return None
        if length < 0:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Negative Content-Length header."})
            return None
        if length > _MAX_BODY_BYTES:
            self._send_json(
                HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                {"error": f"Request body exceeds maximum size of {_MAX_BODY_BYTES} bytes."},
            )
            return None
        if length == 0:
            return {}
        try:
            parsed = json.loads(self.rfile.read(length).decode("utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError):
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid JSON request body."})
            return None
        if not isinstance(parsed, dict):
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "JSON body must be an object."})
            return None
        return parsed

    def _authorized(self) -> bool:
        expected = self.server.api_key
        if not expected:
            return True
        provided = self.headers.get("X-API-Key", "")
        if not provided:
            auth_header = self.headers.get("Authorization", "")
            if auth_header.startswith("Bearer "):
                provided = auth_header[7:]
        if provided and hmac.compare_digest(provided, expected):
            return True
        self._send_json(HTTPStatus.UNAUTHORIZED, {"error": "Invalid or missing API key."})
        return False

    def do_GET(self) -> None:
        path = self.path.split("?", 1)[0]
        if path == "/health":
            available = self.server.job_manager.storage_available()
            self._send_json(
                HTTPStatus.OK if available else HTTPStatus.SERVICE_UNAVAILABLE,
                {
                    "status": "ok" if available else "degraded",
                    "active_jobs": self.server.job_manager.active_count(),
                },
            )
            return

        if not self._authorized():
            return

        if path == "/models":
            models = self.server.catalog.search(RegistryQuery())
            self._send_json(HTTPStatus.OK, {"models": models, "count": len(models)})
            return

        if path == "/jobs":
            jobs = self.server.job_manager.list_jobs()
            self._send_json(HTTPStatus.OK, {"jobs": jobs, "count": len(jobs)})
            return

        if path.startswith("/jobs/"):
            job_id = path[len("/jobs/") :]
            job = self.server.job_manager.get(job_id)
            if job is None:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Job not found: {job_id}"})
                return
            self._send_json(HTTPStatus.OK, job)
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Route not found: {path}"})

    def do_POST(self) -> None:
        if not self._authorized():
            return

        path = self.path.split("?", 1)[0]
        if path == "/catalog/query":
            body = self._read_json_body()
            if body is None:
                return
            try:
                query = RegistryQuery.model_validate(body)
            except ValidationError as exc:
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {"error": "Invalid RegistryQuery payload.", "details": exc.errors()},
                )
                return
            matches = self.server.catalog.search(query)
            self._send_json(HTTPStatus.OK, {"models": matches, "count": len(matches)})
            return

        if path == "/builds":
            body = self._read_json_body()
            if body is None:
                return
            repo_id = body.get("repo_id")
            model_slug = body.get("model_slug")
            if not isinstance(repo_id, str) or not repo_id.strip():
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "'repo_id' is required."})
                return
            if not isinstance(model_slug, str) or not model_slug.strip():
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "'model_slug' is required."})
                return
            try:
                safe_repo_id = validate_repo_id(repo_id)
                safe_model_slug = validate_slug(model_slug, label="model_slug")
            except ValueError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return
            raw_corpus = body.get("external_corpus_path")
            safe_corpus_path: str | None = None
            if raw_corpus is not None:
                if not isinstance(raw_corpus, str):
                    self._send_json(
                        HTTPStatus.BAD_REQUEST,
                        {"error": "'external_corpus_path' must be a string."},
                    )
                    return
                try:
                    safe_corpus_path = str(
                        validate_contained_file(
                            raw_corpus,
                            allowed_roots=(settings.data_dir, settings.GGUF_FACTORY_ROOT),
                            label="external_corpus_path",
                        )
                    )
                except ValueError as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                    return
            quant_types = body.get("quant_types")
            if quant_types is not None and not (
                isinstance(quant_types, list) and all(isinstance(q, str) for q in quant_types)
            ):
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {"error": "'quant_types' must be a list of strings."},
                )
                return
            revision = body.get("revision", "main")
            outtype = body.get("outtype", "bf16")
            use_imatrix = body.get("use_imatrix", True)
            enforce_ram_guard = body.get("enforce_ram_guard", True)
            if not isinstance(revision, str) or not revision.strip():
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid model revision."})
                return
            try:
                if not isinstance(outtype, str):
                    raise ValueError("Invalid conversion outtype.")
                outtype = validate_slug(outtype.lower(), label="outtype")
            except ValueError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return
            if not isinstance(use_imatrix, bool) or not isinstance(enforce_ram_guard, bool):
                self._send_json(
                    HTTPStatus.BAD_REQUEST, {"error": "Expected boolean build options."}
                )
                return
            try:
                job = self.server.job_manager.submit(
                    repo_id=safe_repo_id,
                    model_slug=safe_model_slug,
                    quant_types=quant_types,
                    outtype=outtype,
                    use_imatrix=use_imatrix,
                    external_corpus_path=safe_corpus_path,
                    enforce_ram_guard=enforce_ram_guard,
                    revision=revision,
                )
            except JobStoreError:
                self._send_json(HTTPStatus.SERVICE_UNAVAILABLE, {"error": "Job store unavailable."})
                return
            self._send_json(HTTPStatus.ACCEPTED, job.to_dict())
            return

        if path.startswith("/jobs/") and path.endswith("/retry"):
            job_id = path[len("/jobs/") : -len("/retry")]
            try:
                retried = self.server.job_manager.retry(job_id)
            except JobConflictError as exc:
                self._send_json(HTTPStatus.CONFLICT, {"error": str(exc)})
                return
            except JobStoreError:
                self._send_json(HTTPStatus.SERVICE_UNAVAILABLE, {"error": "Job store unavailable."})
                return
            if retried is None:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Job not found: {job_id}"})
                return
            self._send_json(HTTPStatus.ACCEPTED, retried.to_dict())
            return

        if path.startswith("/jobs/") and path.endswith("/cancel"):
            job_id = path[len("/jobs/") : -len("/cancel")]
            try:
                cancelled = self.server.job_manager.cancel(job_id)
            except JobStoreError:
                self._send_json(HTTPStatus.SERVICE_UNAVAILABLE, {"error": "Job store unavailable."})
                return
            if cancelled is None:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Job not found: {job_id}"})
                return
            self._send_json(HTTPStatus.OK, cancelled)
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Route not found: {path}"})


def create_control_plane_server(
    catalog: ModelCapabilityCatalog,
    job_manager: JobManager,
    host: str = "127.0.0.1",
    port: int = 8088,
    api_key: str | None = None,
) -> ControlPlaneServer:
    """Create the HTTP control plane, refusing unauthenticated off-loopback binds."""
    if host not in _LOOPBACK_HOSTS and not api_key:
        raise ValueError(
            f"Refusing to bind control plane to non-loopback host '{host}' without an api_key."
        )
    return ControlPlaneServer(
        server_address=(host, port),
        catalog=catalog,
        job_manager=job_manager,
        api_key=api_key,
    )