"""Fail-closed quality gate over verified, registered immutable releases."""

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from gguf_mlops_factory.adapters.hf_hub import HfHubAdapter
from gguf_mlops_factory.core.config import settings
from gguf_mlops_factory.core.contracts import ArtifactFileRecord, ArtifactManifest
from gguf_mlops_factory.core.evaluation import (
    QualityMetrics,
    QualityProtocol,
    Sha256,
    evaluation_fingerprint,
    evaluation_id,
    evidence_digest,
)
from gguf_mlops_factory.core.exceptions import PipelineError
from gguf_mlops_factory.core.fs import atomic_write_json
from gguf_mlops_factory.core.locking import FileLease
from gguf_mlops_factory.core.release import verify_release_bundle
from gguf_mlops_factory.registry import RegistryStore


class GatePolicy(BaseModel):
    """Explicit acceptance criteria for one evaluation recipe, not a universal score."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True, allow_inf_nan=False)

    eval_file_sha256: Sha256
    context_size: int = Field(default=512, gt=0)
    chunks: int | None = Field(default=None, gt=0)
    cpu_threads: int = Field(gt=0)
    max_mean_kld: float = Field(default=0.05, ge=0)
    min_same_top_p_pct: float = Field(default=95.0, ge=0, le=100)
    max_ppl: float | None = Field(default=None, gt=0)


def _protocol_matches(
    protocol: QualityProtocol, artifact: ArtifactFileRecord, manifest: ArtifactManifest,
    baseline_sha: str, policy: GatePolicy,
) -> bool:
    return (
        protocol.quant_gguf_sha256 == artifact.sha256
        and protocol.base_gguf_sha256 == baseline_sha
        and protocol.eval_file_sha256 == policy.eval_file_sha256
        and protocol.context_size == policy.context_size
        and protocol.chunks == policy.chunks
        and protocol.cpu_threads == policy.cpu_threads
        and protocol.n_gpu_layers is None
        and protocol.llama_cpp_commit == manifest.toolchain_versions.llama_cpp_commit
        and protocol.llama_cpp_build_id == manifest.toolchain_versions.llama_cpp_build_id
    )


def _check_artifact(
    item: ArtifactFileRecord, manifest: ArtifactManifest, baseline_sha: str,
    policy: GatePolicy, rows: list[dict[str, Any]],
) -> dict[str, Any]:
    artifact_id = f"{manifest.build_id}:{item.artifact_id}"
    result: dict[str, Any] = {
        "artifact_id": artifact_id, "filename": item.filename,
        "sha256": item.sha256, "quant_type": item.quant_type,
        "status": "blocked", "reason": "missing_matching_quality_evidence",
    }
    for row in rows:
        if row["artifact_id"] != artifact_id:
            continue
        try:
            protocol = QualityProtocol.model_validate_json(row["protocol_json"])
        except (TypeError, ValueError):
            continue
        if not _protocol_matches(protocol, item, manifest, baseline_sha, policy):
            continue
        # The newest matching observation is authoritative; never cherry-pick an older pass.
        result["eval_id"] = row["eval_id"]
        try:
            metrics = QualityMetrics(
                ppl=row["ppl"], mean_kld=row["mean_kld"], same_top_p_pct=row["same_top_p_pct"],
            )
            fingerprint = evaluation_fingerprint(protocol, metrics, row["created_at"])
            if (
                fingerprint != row["eval_fingerprint"]
                or evaluation_id(artifact_id, fingerprint) != row["eval_id"]
                or row["artifact_sha256"] != item.sha256
                or metrics.status(protocol) != row["status"]
            ):
                raise ValueError("Evaluation evidence identity mismatch.")
        except (ValidationError, TypeError, ValueError):
            result["reason"] = "invalid_quality_evidence"
            return result
        result["metrics"] = metrics.model_dump(mode="json")
        result["eval_fingerprint"] = fingerprint
        if metrics.mean_kld is None or metrics.same_top_p_pct is None or metrics.ppl is None:
            result["reason"] = "incomplete_quality_metrics"
        elif (
            metrics.mean_kld > policy.max_mean_kld
            or metrics.same_top_p_pct < policy.min_same_top_p_pct
            or (policy.max_ppl is not None and metrics.ppl > policy.max_ppl)
        ):
            result["reason"] = "quality_threshold_not_met"
        else:
            result.update(status="pass", reason="quality_thresholds_met")
        return result
    return result


def check_release_quality(
    bundle_dir: Path, registry: RegistryStore, policy: GatePolicy,
) -> dict[str, Any]:
    """Verify all weight artifacts against exact, current registered quality evidence."""
    policy = GatePolicy.model_validate(policy.model_dump())
    manifest = verify_release_bundle(bundle_dir)
    if registry.inspect_manifest(manifest) != "registered":
        raise PipelineError("Release manifest evidence is not fully registered.")
    parents = [p.sha256 for p in manifest.parent_artifacts if p.role == "base_gguf"]
    baseline_sha = parents[0] if len(parents) == 1 else None
    if baseline_sha is None or len(baseline_sha) != 64 or any(
        char not in "0123456789abcdef" for char in baseline_sha
    ):
        raise PipelineError("Release has no unambiguous baseline SHA-256 evidence.")
    if manifest.toolchain_versions.llama_cpp_build is None:
        raise PipelineError("Release has no complete toolchain build evidence.")
    if manifest.calibration is not None and (
        policy.eval_file_sha256 == manifest.calibration.corpus_sha256
    ):
        raise PipelineError("Evaluation corpus must not be identical to the calibration corpus.")
    weights = [item for item in manifest.files if item.role == "weights"]
    if not weights:
        raise PipelineError("Release contains no weight artifacts to evaluate.")
    rows = registry.list_build_evaluations(manifest.build_id)
    results = [
        _check_artifact(item, manifest, baseline_sha, policy, rows) for item in weights
    ]
    report: dict[str, Any] = {
        "schema_version": 1, "build_id": manifest.build_id, "manifest_id": manifest.manifest_id,
        "created_at": datetime.now(UTC).isoformat(), "policy": policy.model_dump(mode="json"),
        "baseline_sha256": baseline_sha,
        "toolchain_build_id": manifest.toolchain_versions.llama_cpp_build_id,
        "status": "pass" if all(item["status"] == "pass" for item in results) else "blocked",
        "artifacts": results,
    }
    report["report_id"] = evidence_digest(report)
    return report


def gate_release(
    bundle_dir: Path, registry: RegistryStore, policy: GatePolicy,
    *, publish_repo: str | None = None,
) -> dict[str, Any]:
    """Persist a separate gate report and optionally publish only a passing release."""
    try:
        lease = FileLease(settings.data_dir / "pipeline.lock")
    except OSError as exc:
        raise PipelineError("Factory native execution is already active.") from exc
    with lease:
        report = check_release_quality(bundle_dir, registry, policy)
        report_path = (
            settings.evals_dir / "gates" / report["build_id"] / f"{report['report_id']}.json"
        )
        atomic_write_json(report_path, report)
        if publish_repo is not None and report["status"] == "pass":
            # The verified release remains immutable; the report lives outside the bundle.
            url = HfHubAdapter().upload_bundle(
                bundle_dir, publish_repo, expected_build_id=report["build_id"],
            )
            # Publication is an operational outcome, not part of the immutable gate report.
            return report | {"report_path": str(report_path), "published_url": url}
        return report | {"report_path": str(report_path)}
