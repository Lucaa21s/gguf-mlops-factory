"""Canonical quality evidence and comparable evaluation protocol contracts."""

import hashlib
import json
from typing import Annotated, Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from gguf_mlops_factory.core.contracts import EvalStatus

Sha256 = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
CommitSha = Annotated[str, Field(pattern=r"^[0-9a-f]{40}$")]


def evidence_digest(value: Any) -> str:
    """Hash the canonical JSON representation without allowing non-finite values."""
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


class BaselineProtocol(BaseModel):
    """Inputs that determine a reusable baseline logits cache."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True, allow_inf_nan=False)

    schema_version: Literal[2] = 2
    base_gguf_sha256: Sha256
    eval_file_sha256: Sha256
    context_size: int = Field(gt=0)
    chunks: int | None = Field(default=None, gt=0)
    cpu_threads: int = Field(gt=0)
    n_gpu_layers: int | None = None
    llama_cpp_commit: CommitSha
    llama_cpp_build_id: Sha256

    @property
    def fingerprint(self) -> str:
        return evidence_digest(self.model_dump(mode="json"))


class QualityProtocol(BaselineProtocol):
    """Bind one measurement to exact baseline, target, corpus, toolchain and policy."""

    quant_gguf_sha256: Sha256
    baseline_logits_sha256: Sha256
    warn_kld: float = Field(ge=0)
    max_kld: float = Field(ge=0)

    @model_validator(mode="after")
    def validate_thresholds(self) -> Self:
        if self.warn_kld > self.max_kld:
            raise ValueError("Warning KLD threshold must not exceed failure threshold.")
        return self


class QualityMetrics(BaseModel):
    """Reject impossible metrics. Missing observations remain unknown, never zero."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True, allow_inf_nan=False)

    ppl: float | None = Field(default=None, gt=0)
    mean_kld: float | None = Field(default=None, ge=0)
    same_top_p_pct: float | None = Field(default=None, ge=0, le=100)

    def status(self, protocol: QualityProtocol) -> EvalStatus:
        if self.mean_kld is None or self.ppl is None or self.same_top_p_pct is None:
            return "unknown"
        if self.mean_kld > protocol.max_kld:
            return "fail"
        if self.mean_kld > protocol.warn_kld:
            return "warn"
        return "pass"


def evaluation_fingerprint(
    protocol: QualityProtocol, metrics: QualityMetrics, observed_at: str,
) -> str:
    """Identify an immutable observation, allowing distinct outcomes under one recipe."""
    return evidence_digest({
        "protocol": protocol.model_dump(mode="json"),
        "metrics": metrics.model_dump(mode="json"),
        "observed_at": observed_at,
    })


def evaluation_id(artifact_id: str, fingerprint: str) -> str:
    return hashlib.sha256(f"{artifact_id}:{fingerprint}".encode()).hexdigest()
