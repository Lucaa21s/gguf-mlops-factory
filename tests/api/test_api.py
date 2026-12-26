import json
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import pytest

from gguf_mlops_factory.api import BuildJob, JobManager, create_control_plane_server
from gguf_mlops_factory.core.contracts import ModelCapability
from gguf_mlops_factory.registry import ModelCapabilityCatalog, RegistryStore


def _http_json(
    url: str,
    method: str = "GET",
    payload: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, Any]]:
    data = json.dumps(payload).encode() if payload is not None else None
    req_headers = {"Content-Type": "application/json"}
    if headers:
        req_headers.update(headers)
    req = urllib.request.Request(url, data=data, headers=req_headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, json.loads(resp.read().decode())
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode())


def test_control_plane_refuses_public_bind_without_api_key(tmp_path: Path) -> None:
    store = RegistryStore(tmp_path / "registry.sqlite3")
    catalog = ModelCapabilityCatalog(store)
    jobs = JobManager()
    with pytest.raises(ValueError, match="non-loopback"):
        create_control_plane_server(
            catalog=catalog,
            job_manager=jobs,
            host="0.0.0.0",
            port=0,
            api_key=None,
        )


def test_control_plane_auth_catalog_and_async_build_job(tmp_path: Path) -> None:
    store = RegistryStore(tmp_path / "registry.sqlite3")
    store.upsert_capability(
        ModelCapability(
            model_id="Qwen/Qwen3-VL-8B-Instruct",
            architecture="Qwen3VLForConditionalGeneration",
            modalities=("text", "image"),
            max_context=62208,
            tool_calling=True,
            available_quants=("IQ4_XS",),
            estimated_vram_mb={"IQ4_XS": 5200},
            validation_status="pass",
        )
    )
    catalog = ModelCapabilityCatalog(store)

    def fake_runner(job: BuildJob, cancel_event: threading.Event) -> str:
        assert not cancel_event.is_set()
        if job.model_slug == "retry-test" and job.parent_job_id is None:
            raise RuntimeError("simulated failure")
        return f"outputs/{job.model_slug}-release"

    jobs = JobManager(runner=fake_runner)
    server = create_control_plane_server(
        catalog=catalog,
        job_manager=jobs,
        host="127.0.0.1",
        port=0,
        api_key="secret-token",
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_port}"
    auth = {"X-API-Key": "secret-token"}

    try:
        # /health is unauthenticated
        code, health = _http_json(f"{base}/health")
        assert code == 200
        assert health["status"] == "ok"

        # Protected endpoints reject missing auth
        code, _ = _http_json(f"{base}/models")
        assert code == 401

        # Catalog query returns matching multimodal model
        code, result = _http_json(
            f"{base}/catalog/query",
            method="POST",
            payload={
                "required_modalities": ["text", "image"],
                "min_context": 32768,
                "require_tool_calling": True,
                "max_vram_mb": 8192,
            },
            headers=auth,
        )
        assert code == 200
        assert result["count"] == 1
        assert result["models"][0]["model_id"] == "Qwen/Qwen3-VL-8B-Instruct"
        assert result["models"][0]["match_scope"] == "model_declaration"
        code, strict_result = _http_json(
            f"{base}/catalog/query",
            method="POST",
            payload={"require_registered_artifact": True},
            headers=auth,
        )
        assert code == 200
        assert strict_result["count"] == 0
        code, measured_result = _http_json(
            f"{base}/catalog/query",
            method="POST",
            payload={"measured_vram_only": True},
            headers=auth,
        )
        assert code == 200
        assert measured_result["count"] == 0

        # Async build job returns 202 and completes in background
        code, created = _http_json(
            f"{base}/builds",
            method="POST",
            payload={
                "repo_id": "Qwen/Qwen3-VL-8B-Instruct",
                "model_slug": "Qwen3-VL-8B-Instruct",
                "quant_types": ["IQ4_XS"],
            },
            headers={"Authorization": "Bearer secret-token"},
        )
        assert code == 202
        job_id = created["job_id"]

        final: dict[str, Any] = {}
        for _ in range(50):
            code, final = _http_json(f"{base}/jobs/{job_id}", headers=auth)
            assert code == 200
            if final["status"] == "succeeded":
                break
            time.sleep(0.02)

        assert final["status"] == "succeeded"
        assert final["result_bundle_dir"] == "outputs/Qwen3-VL-8B-Instruct-release"
        assert len(final["events"]) >= 3
        code, _ = _http_json(f"{base}/jobs/{job_id}/retry", method="POST", headers=auth)
        assert code == 409

        code, created_retry = _http_json(
            f"{base}/builds", method="POST",
            payload={"repo_id": "org/model", "model_slug": "retry-test", "revision": "v1"},
            headers=auth,
        )
        assert code == 202
        failed_id = created_retry["job_id"]
        for _ in range(100):
            _, failed = _http_json(f"{base}/jobs/{failed_id}", headers=auth)
            if failed["status"] == "failed":
                break
            time.sleep(0.02)
        assert failed["status"] == "failed"
        code, retried = _http_json(f"{base}/jobs/{failed_id}/retry", method="POST", headers=auth)
        assert code == 202
        assert retried["parent_job_id"] == failed_id
        assert retried["job_id"] != failed_id
        assert retried["revision"] == "v1"
        for _ in range(100):
            _, recovered = _http_json(f"{base}/jobs/{retried['job_id']}", headers=auth)
            if recovered["status"] == "succeeded":
                break
            time.sleep(0.02)
        assert recovered["status"] == "succeeded"
        code, _ = _http_json(
            f"{base}/builds", method="POST", headers=auth,
            payload={"repo_id": "org/model", "model_slug": "bad", "use_imatrix": "false"},
        )
        assert code == 400
    finally:
        jobs.shutdown(wait=True)
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)