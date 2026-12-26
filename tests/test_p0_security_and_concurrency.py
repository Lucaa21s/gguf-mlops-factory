import http.client
import json
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from gguf_mlops_factory.api import BuildJob, JobManager, create_control_plane_server
from gguf_mlops_factory.core.config import settings
from gguf_mlops_factory.core.contracts import (
    ArtifactFileRecord,
    ArtifactManifest,
    ModelCapability,
    RegistryQuery,
    ToolchainVersions,
)
from gguf_mlops_factory.core.exceptions import PipelineError
from gguf_mlops_factory.core.fs import (
    atomic_write_json,
    compute_file_sha256,
    validate_contained_file,
    validate_repo_id,
    validate_slug,
)
from gguf_mlops_factory.evolution.distiller import distill_skill_module
from gguf_mlops_factory.features.calibration import build_calibration_corpus
from gguf_mlops_factory.features.orchestrator import PipelineConfig, PipelineOrchestrator
from gguf_mlops_factory.features.publisher import package_and_publish
from gguf_mlops_factory.registry import ModelCapabilityCatalog, RegistryStore


def _raw_post(
    host: str,
    port: int,
    path: str,
    body: bytes,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, Any]]:
    conn = http.client.HTTPConnection(host, port, timeout=5)
    try:
        conn.putrequest("POST", path)
        conn.putheader("Content-Type", "application/json")
        if headers is None or "Content-Length" not in headers:
            conn.putheader("Content-Length", str(len(body)))
        if headers:
            for key, value in headers.items():
                conn.putheader(key, value)
        conn.endheaders()
        if body:
            conn.send(body)
        resp = conn.getresponse()
        return resp.status, json.loads(resp.read().decode("utf-8"))
    finally:
        conn.close()


@pytest.mark.parametrize(
    "bad_slug",
    ["", "../escape", "a/b", "a\\b", "C:evil", "foo..bar", "-leading-dash"],
)
def test_validate_slug_rejects_traversal(bad_slug: str) -> None:
    with pytest.raises(ValueError):
        validate_slug(bad_slug, label="model_slug")


@pytest.mark.parametrize(
    "bad_repo",
    ["", "../org/model", "org/model/extra", "org\\model", "/org/model", "C:model"],
)
def test_validate_repo_id_rejects_traversal(bad_repo: str) -> None:
    with pytest.raises(ValueError):
        validate_repo_id(bad_repo)


def test_fs_helpers_and_containment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "GGUF_FACTORY_ROOT", tmp_path)
    allowed_dir = settings.data_dir / "calibration"
    allowed_dir.mkdir(parents=True, exist_ok=True)
    ok_file = allowed_dir / "corpus.txt"
    ok_file.write_text("real corpus text", encoding="utf-8")

    outside_file = tmp_path.parent / f"outside_{tmp_path.name}.txt"
    outside_file.write_text("secret", encoding="utf-8")
    try:
        resolved = validate_contained_file(ok_file, (settings.data_dir, tmp_path))
        assert resolved == ok_file.resolve()

        with pytest.raises(ValueError, match="allowed directory"):
            validate_contained_file(outside_file, (settings.data_dir, tmp_path))

        model_dir = tmp_path / "model"
        model_dir.mkdir()
        with pytest.raises(PipelineError, match="allowed directory"):
            build_calibration_corpus(
                model_dir=model_dir,
                model_slug="safe-slug",
                external_corpus_path=outside_file,
            )
    finally:
        outside_file.unlink(missing_ok=True)

    with pytest.raises(ValueError):
        distill_skill_module("../evil", "desc", "inst")

    fake_gguf = tmp_path / "a.gguf"
    fake_gguf.write_bytes(b"gguf")
    with pytest.raises(PipelineError):
        package_and_publish(model_slug="../escape", artifacts=[fake_gguf])

    json_target = tmp_path / "nested" / "state.json"
    atomic_write_json(json_target, {"ok": True})
    assert json.loads(json_target.read_text(encoding="utf-8")) == {"ok": True}
    assert len(compute_file_sha256(json_target)) == 64


def test_server_rejects_oversized_negative_and_invalid_content_length(tmp_path: Path) -> None:
    store = RegistryStore(tmp_path / "registry.sqlite3")
    catalog = ModelCapabilityCatalog(store)
    jobs = JobManager()
    server = create_control_plane_server(
        catalog=catalog,
        job_manager=jobs,
        host="127.0.0.1",
        port=0,
        api_key="test-key",
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    auth = {"X-API-Key": "test-key"}
    try:
        # Oversized Content-Length -> 413
        status, body = _raw_post(
            "127.0.0.1",
            server.server_port,
            "/catalog/query",
            b"",
            headers={**auth, "Content-Length": str(1024 * 1024 + 1)},
        )
        assert status == 413
        assert "exceeds maximum size" in body["error"]

        # Negative Content-Length -> 400
        status, body = _raw_post(
            "127.0.0.1",
            server.server_port,
            "/catalog/query",
            b"",
            headers={**auth, "Content-Length": "-5"},
        )
        assert status == 400
        assert "Negative" in body["error"]

        # Non-integer Content-Length -> 400
        status, body = _raw_post(
            "127.0.0.1",
            server.server_port,
            "/catalog/query",
            b"",
            headers={**auth, "Content-Length": "not-a-number"},
        )
        assert status == 400
        assert "Invalid" in body["error"]

        # Traversal in POST /builds -> 400
        payload = json.dumps(
            {"repo_id": "org/model", "model_slug": "../escape"}
        ).encode("utf-8")
        status, _ = _raw_post("127.0.0.1", server.server_port, "/builds", payload, headers=auth)
        assert status == 400
    finally:
        jobs.shutdown(wait=False)
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_job_manager_is_bounded_and_sanitizes_errors() -> None:
    lock = threading.Lock()
    active = 0
    max_seen_active = 0
    first_started = threading.Event()
    allow_first_finish = threading.Event()

    def controlled_runner(job: BuildJob, cancel_event: threading.Event) -> str:
        nonlocal active, max_seen_active
        with lock:
            active += 1
            max_seen_active = max(max_seen_active, active)
        try:
            if job.model_slug == "job-one":
                first_started.set()
                allow_first_finish.wait(timeout=2)
                return "outputs/job-one"
            if job.model_slug == "job-boom":
                raise RuntimeError("sensitive /secret/path details")
            if cancel_event.is_set():
                raise InterruptedError("cancelled")
            return f"outputs/{job.model_slug}"
        finally:
            with lock:
                active -= 1

    manager = JobManager(runner=controlled_runner, max_workers=1)
    try:
        j1 = manager.submit("org/m1", "job-one")
        assert first_started.wait(timeout=2)
        j2 = manager.submit("org/m2", "job-two")
        j3 = manager.submit("org/m3", "job-boom")

        # Cancel queued job before worker picks it up
        manager.cancel(j2.job_id)
        allow_first_finish.set()

        for _ in range(100):
            s1 = manager.get(j1.job_id)
            s2 = manager.get(j2.job_id)
            s3 = manager.get(j3.job_id)
            if (
                s1 and s1["status"] == "succeeded"
                and s2 and s2["status"] == "cancelled"
                and s3 and s3["status"] == "failed"
            ):
                break
            time.sleep(0.02)

        assert max_seen_active == 1
        assert s1 is not None and s1["status"] == "succeeded"
        assert s2 is not None and s2["status"] == "cancelled"
        assert s3 is not None and s3["status"] == "failed"
        assert "/secret/path" not in str(s3["error"])
    finally:
        manager.shutdown(wait=True)


def test_orchestrator_aborts_mid_run_on_cancel_event(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "GGUF_FACTORY_ROOT", tmp_path)
    cancel_event = threading.Event()
    called_stages: list[str] = []

    def fake_preflight(enforce_ram_guard: bool = True) -> None:
        called_stages.append("preflight")
        cancel_event.set()

    def fake_acquire(repo_id: str, revision: str = "main") -> Path:
        called_stages.append("acquisition")
        return tmp_path / "model"

    monkeypatch.setattr("gguf_mlops_factory.features.orchestrator.run_preflight", fake_preflight)
    monkeypatch.setattr(
        "gguf_mlops_factory.features.orchestrator.acquire_verified_model", fake_acquire
    )

    orchestrator = PipelineOrchestrator(PipelineConfig(repo_id="org/model", model_slug="demo"))
    with pytest.raises(InterruptedError, match="acquisition"):
        orchestrator.run(cancel_event=cancel_event)

    assert called_stages == ["preflight"]


def test_registry_correlates_max_vram_and_quality_on_same_artifact(tmp_path: Path) -> None:
    store = RegistryStore(tmp_path / "registry.sqlite3")
    manifest = ArtifactManifest(
        manifest_id="manifest-cross",
        model_id="org/cross-model",
        model_revision="a" * 40,
        build_id="build-cross",
        run_fingerprint="run-cross",
        build_parameters_hash="b" * 16,
        toolchain_versions=ToolchainVersions(
            llama_cpp_commit="c" * 40,
            python_version="3.13.0",
            cuda_arch="86",
        ),
        files=(
            ArtifactFileRecord(
                artifact_id="org/cross-model:iq3",
                filename="cross-IQ3_XXS.gguf",
                role="weights",
                quant_type="IQ3_XXS",
                sha256="1" * 64,
                size_bytes=1000,
            ),
            ArtifactFileRecord(
                artifact_id="org/cross-model:q8",
                filename="cross-Q8_0.gguf",
                role="weights",
                quant_type="Q8_0",
                sha256="2" * 64,
                size_bytes=3000,
            ),
        ),
    )
    store.register_manifest(manifest)
    store.upsert_capability(
        ModelCapability(
            model_id="org/cross-model",
            architecture="llama",
            max_context=8192,
            available_quants=("IQ3_XXS", "Q8_0"),
            estimated_vram_mb={"IQ3_XXS": 3500, "Q8_0": 11000},
            validation_status="pass",
        )
    )
    # IQ3_XXS fits VRAM (3500 <= 6000) but FAILS KLD (0.25 > 0.05)
    store.add_evaluation(
        eval_id="eval-iq3",
        artifact_id="build-cross:org/cross-model:iq3",
        eval_fingerprint="fp-1",
        ppl=7.0,
        mean_kld=0.25,
        same_top_p_pct=85.0,
        status="fail",
    )
    # Q8_0 PASSES KLD (0.01 <= 0.05) but EXCEEDS VRAM (11000 > 6000)
    store.add_evaluation(
        eval_id="eval-q8",
        artifact_id="build-cross:org/cross-model:q8",
        eval_fingerprint="fp-2",
        ppl=4.2,
        mean_kld=0.01,
        same_top_p_pct=99.0,
        status="pass",
    )

    # Without quant_types specified, neither artifact satisfies BOTH constraints!
    no_match = store.query_capabilities(
        RegistryQuery(max_vram_mb=6000, max_mean_kld=0.05)
    )
    assert no_match == []

    # With a higher VRAM budget, Q8_0 satisfies both constraints on the same artifact.
    matched = store.query_capabilities(
        RegistryQuery(max_vram_mb=12000, max_mean_kld=0.05)
    )
    assert len(matched) == 1
    assert [a["quant_type"] for a in matched[0]["matching_artifacts"]] == ["Q8_0"]
