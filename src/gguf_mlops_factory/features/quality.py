"""Native quality evaluation with verified input and baseline cache identities."""

import json
import math
import re
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, NotRequired, TypedDict

from pydantic import ValidationError

from gguf_mlops_factory.adapters.llama_cpp import LlamaCppAdapter
from gguf_mlops_factory.core.config import settings
from gguf_mlops_factory.core.contracts import ToolchainBuildIdentity
from gguf_mlops_factory.core.evaluation import (
    BaselineProtocol,
    QualityMetrics,
    QualityProtocol,
    evaluation_fingerprint,
    evaluation_id,
    evidence_digest,
)
from gguf_mlops_factory.core.exceptions import PipelineError
from gguf_mlops_factory.core.fs import atomic_write_json, compute_file_sha256
from gguf_mlops_factory.core.locking import FileLease
from gguf_mlops_factory.core.logging import logger
from gguf_mlops_factory.registry import RegistryStore

_NUMBER = r"([^\s%]+)"
_PPL_RE = re.compile(r"Final estimate:\s*PPL\s*=\s*" + _NUMBER)
_MEAN_PPL_Q_RE = re.compile(r"Mean\s+PPL\(Q\):\s*" + _NUMBER)
_MEAN_KLD_RE = re.compile(r"Mean\s+KLD:\s*" + _NUMBER)
_TOP_P_RE = re.compile(r"Same\s+top\s+p:\s*" + _NUMBER + r"[^\n%]*%")


class QualityEntry(TypedDict):
    timestamp: str
    model_name: str
    quant_type: str
    model_path: str
    ppl: float | None
    mean_kld: float | None
    same_top_p_pct: float | None
    status: str
    eval_fingerprint: str
    llama_cpp_build_id: NotRequired[str]
    protocol: NotRequired[dict[str, Any]]


def _digest(path: Path) -> str:
    if path.is_symlink() or path.is_junction() or not path.is_file() or path.stat().st_size <= 0:
        raise PipelineError(f"Expected a non-empty regular evaluation input: {path}")
    return compute_file_sha256(path)


def compute_eval_fingerprint(
    base_gguf: Path,
    eval_file: Path,
    ctx_size: int,
    chunks: int | None,
    *,
    toolchain_build_id: str | None = None,
) -> str:
    """Compatibility helper: full baseline identity, not a measurement identity."""
    return evidence_digest({
        "schema_version": 2, "base_gguf_sha256": _digest(base_gguf),
        "eval_file_sha256": _digest(eval_file), "context_size": ctx_size, "chunks": chunks,
        "cpu_threads": settings.CPU_THREADS, "llama_cpp_build_id": toolchain_build_id,
    })


def _metric(pattern: re.Pattern[str], output: str, minimum: float, maximum: float) -> float | None:
    matches = list(pattern.finditer(output))
    if not matches:
        return None
    try:
        number = float(matches[-1].group(1))
    except ValueError:
        return None
    return number if math.isfinite(number) and minimum <= number <= maximum else None


def parse_perplexity_output(raw_output: str) -> tuple[float | None, float | None, float | None]:
    """Parse decimal/scientific notation; reject out-of-range or missing observations."""
    ppl_pattern = (
        _MEAN_PPL_Q_RE if re.search(r"Mean\s+PPL\(Q\):", raw_output) else _PPL_RE
    )
    ppl = _metric(ppl_pattern, raw_output, 0, math.inf)
    return (
        ppl if ppl is not None and ppl > 0 else None,
        _metric(_MEAN_KLD_RE, raw_output, 0, math.inf),
        _metric(_TOP_P_RE, raw_output, 0, 100),
    )


def _load_quality_history(history_path: Path) -> list[QualityEntry]:
    if not history_path.exists():
        return []
    try:
        raw = json.loads(history_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise PipelineError(
            f"Corrupted quality history JSON at '{history_path}': {exc}"
        ) from exc
    if not isinstance(raw, list):
        raise PipelineError(
            f"Invalid quality history format at '{history_path}': expected a JSON list."
        )
    return [item for item in raw if isinstance(item, dict)]  # type: ignore[misc]


def _verify_inputs(expected: dict[Path, str]) -> None:
    for path, digest in expected.items():
        if _digest(path) != digest:
            raise PipelineError("Evaluation input changed during native execution.")


def _cache_digest(
    logits: Path, metadata: Path, protocol: BaselineProtocol,
) -> str | None:
    try:
        info = json.loads(metadata.read_bytes())
        digest = _digest(logits)
        if info == {
            "protocol": protocol.model_dump(mode="json"), "sha256": digest,
            "size_bytes": logits.stat().st_size,
        }:
            return digest
    except (OSError, ValueError, PipelineError):
        pass
    return None


def _baseline_logits(
    adapter: LlamaCppAdapter, protocol: BaselineProtocol, identity: ToolchainBuildIdentity,
    base_gguf: Path, eval_file: Path,
) -> tuple[Path, str]:
    cache_dir = settings.data_dir / "evaluation-cache" / protocol.fingerprint
    cache_dir.mkdir(parents=True, exist_ok=True)
    logits = cache_dir / "baseline.logits"
    metadata = cache_dir / "identity.json"
    digest = _cache_digest(logits, metadata, protocol)
    if digest is not None:
        logger.info("quality_baseline_logits_cache_hit", fingerprint=protocol.fingerprint)
        return logits, digest
    temporary = cache_dir / f".baseline-{uuid.uuid4().hex}.tmp"
    try:
        adapter.run_perplexity(
            model_gguf=base_gguf, eval_file=eval_file, ctx_size=protocol.context_size,
            n_gpu_layers=protocol.n_gpu_layers, save_all_logits=temporary, chunks=protocol.chunks,
        )
        _verify_inputs({
            base_gguf: protocol.base_gguf_sha256, eval_file: protocol.eval_file_sha256,
        })
        if adapter.get_build_identity() != identity or protocol.cpu_threads != settings.CPU_THREADS:
            raise PipelineError("Native toolchain or evaluation configuration changed.")
        digest = _digest(temporary)
        size = temporary.stat().st_size
        temporary.replace(logits)
        atomic_write_json(metadata, {
            "protocol": protocol.model_dump(mode="json"), "sha256": digest, "size_bytes": size,
        })
        return logits, digest
    finally:
        temporary.unlink(missing_ok=True)


def evaluate_quant_quality(
    base_gguf: Path,
    quant_gguf: Path,
    eval_file: Path,
    model_name: str,
    quant_type: str,
    ctx_size: int = 512,
    chunks: int | None = None,
    warn_kld: float = 0.05,
    max_kld: float = 0.10,
) -> QualityEntry:
    """Serialize native work alongside pipeline runs and verify every measurement input."""
    if (
        ctx_size <= 0 or (chunks is not None and chunks <= 0)
        or not math.isfinite(warn_kld) or not math.isfinite(max_kld)
        or not 0 <= warn_kld <= max_kld
    ):
        raise PipelineError("Invalid evaluation context, chunk count or KLD thresholds.")
    try:
        lease = FileLease(settings.data_dir / "pipeline.lock")
    except OSError as exc:
        raise PipelineError("Factory native execution is already active.") from exc
    with lease:
        try:
            return _evaluate_locked(
                base_gguf, quant_gguf, eval_file, model_name, quant_type,
                ctx_size, chunks, warn_kld, max_kld,
            )
        except (OSError, ValidationError) as exc:
            raise PipelineError("Could not verify or record quality evidence.") from exc


def _evaluate_locked(
    base_gguf: Path, quant_gguf: Path, eval_file: Path, model_name: str, quant_type: str,
    ctx_size: int, chunks: int | None, warn_kld: float, max_kld: float,
) -> QualityEntry:
    base_sha, quant_sha, eval_sha = _digest(base_gguf), _digest(quant_gguf), _digest(eval_file)
    adapter = LlamaCppAdapter()
    adapter.ensure_built()
    identity = adapter.get_build_identity()
    baseline = BaselineProtocol(
        base_gguf_sha256=base_sha, eval_file_sha256=eval_sha, context_size=ctx_size,
        chunks=chunks, cpu_threads=settings.CPU_THREADS, llama_cpp_commit=identity.llama_cpp_commit,
        llama_cpp_build_id=identity.build_id,
    )
    logits, logits_sha = _baseline_logits(adapter, baseline, identity, base_gguf, eval_file)
    protocol = QualityProtocol(
        **baseline.model_dump(), quant_gguf_sha256=quant_sha, baseline_logits_sha256=logits_sha,
        warn_kld=warn_kld, max_kld=max_kld,
    )
    raw_output = adapter.run_perplexity(
        model_gguf=quant_gguf, eval_file=eval_file, ctx_size=ctx_size,
        n_gpu_layers=protocol.n_gpu_layers, kl_divergence_base=logits, chunks=chunks,
    )
    _verify_inputs({
        base_gguf: base_sha, quant_gguf: quant_sha, eval_file: eval_sha, logits: logits_sha,
    })
    if adapter.get_build_identity() != identity or baseline.cpu_threads != settings.CPU_THREADS:
        raise PipelineError("Native toolchain or evaluation configuration changed.")
    ppl, mean_kld, same_top_p = parse_perplexity_output(raw_output)
    metrics = QualityMetrics(ppl=ppl, mean_kld=mean_kld, same_top_p_pct=same_top_p)
    status = metrics.status(protocol)
    observed_at = datetime.now(UTC).isoformat()
    fingerprint = evaluation_fingerprint(protocol, metrics, observed_at)
    entry = QualityEntry(
        timestamp=observed_at, model_name=model_name, quant_type=quant_type,
        model_path=str(quant_gguf), ppl=ppl, mean_kld=mean_kld, same_top_p_pct=same_top_p,
        status=status, eval_fingerprint=fingerprint, llama_cpp_build_id=identity.build_id,
        protocol=protocol.model_dump(mode="json"),
    )
    # Registry is authoritative for registered artifacts; JSON is a local history view.
    registry = RegistryStore(settings.data_dir / "registry.sqlite3")
    artifact_id = registry.resolve_artifact_id(quant_gguf, quant_sha)
    if artifact_id is not None:
        registry.add_evaluation(
            eval_id=evaluation_id(artifact_id, fingerprint), artifact_id=artifact_id,
            eval_fingerprint=fingerprint, ppl=ppl, mean_kld=mean_kld,
            same_top_p_pct=same_top_p, status=status, protocol=entry["protocol"],
            created_at=entry["timestamp"],  # Preserve chronological ordering across retries.
        )
    settings.evals_dir.mkdir(parents=True, exist_ok=True)
    history_path = settings.evals_dir / "quality.json"
    history = _load_quality_history(history_path)
    history.append(entry)
    atomic_write_json(history_path, history)
    logger.info("quality_eval_recorded", status=status, eval_fingerprint=fingerprint)
    return entry
