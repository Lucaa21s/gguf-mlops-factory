import hashlib
import json
import re
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import NotRequired, TypedDict

from gguf_mlops_factory.adapters.llama_cpp import LlamaCppAdapter
from gguf_mlops_factory.core.config import settings
from gguf_mlops_factory.core.exceptions import PipelineError
from gguf_mlops_factory.core.fs import atomic_write_json, compute_file_sha256
from gguf_mlops_factory.core.logging import logger
from gguf_mlops_factory.registry import RegistryStore

_PPL_RE = re.compile(r"Final estimate:\s*PPL\s*=\s*([0-9]+(?:\.[0-9]+)?)")
_MEAN_PPL_Q_RE = re.compile(r"Mean\s+PPL\(Q\):\s*([0-9]+(?:\.[0-9]+)?)")
_MEAN_KLD_RE = re.compile(r"Mean\s+KLD:\s*([0-9]+(?:\.[0-9]+)?)")
_TOP_P_RE = re.compile(r"Same\s+top\s+p:\s*([0-9]+(?:\.[0-9]+)?)[^\n%]*%")

_SAMPLE_BYTES = 1024 * 1024  # 1 MiB head/tail fingerprint sample for large GGUFs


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


def _fast_file_digest(path: Path) -> str:
    """Compute a fast deterministic digest for large binary GGUF files."""
    stat = path.stat()
    hasher = hashlib.sha256()
    hasher.update(str(stat.st_size).encode("utf-8"))
    hasher.update(str(stat.st_mtime_ns).encode("utf-8"))
    with path.open("rb") as fh:
        hasher.update(fh.read(_SAMPLE_BYTES))
        if stat.st_size > _SAMPLE_BYTES * 2:
            fh.seek(-_SAMPLE_BYTES, 2)
            hasher.update(fh.read(_SAMPLE_BYTES))
    return hasher.hexdigest()[:16]


def _full_file_digest(path: Path) -> str:
    return compute_file_sha256(path, chunk_size=65536)[:16]


def _full_sha256(path: Path) -> str:
    return compute_file_sha256(path, chunk_size=65536)


def compute_eval_fingerprint(
    base_gguf: Path,
    eval_file: Path,
    ctx_size: int,
    chunks: int | None,
    *,
    toolchain_build_id: str | None = None,
) -> str:
    payload = "|".join(
        [
            f"base={_fast_file_digest(base_gguf)}",
            f"eval={_full_file_digest(eval_file)}",
            f"ctx={ctx_size}",
            f"chunks={chunks if chunks is not None else 'all'}",
        ]
    )
    if toolchain_build_id is not None:
        payload += f"|llama_cpp_build={toolchain_build_id}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]


def parse_perplexity_output(raw_output: str) -> tuple[float | None, float | None, float | None]:
    ppl_match = _PPL_RE.search(raw_output) or _MEAN_PPL_Q_RE.search(raw_output)
    kld_match = _MEAN_KLD_RE.search(raw_output)
    top_p_match = _TOP_P_RE.search(raw_output)

    ppl = float(ppl_match.group(1)) if ppl_match else None
    mean_kld = float(kld_match.group(1)) if kld_match else None
    same_top_p = float(top_p_match.group(1)) if top_p_match else None
    return ppl, mean_kld, same_top_p


def _classify_kld(mean_kld: float | None, warn_kld: float, max_kld: float) -> str:
    if mean_kld is None:
        return "unknown"
    if mean_kld > max_kld:
        return "fail"
    if mean_kld > warn_kld:
        return "warn"
    return "pass"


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
    if not base_gguf.exists():
        raise PipelineError(f"Baseline GGUF not found for quality eval: {base_gguf}")
    if not quant_gguf.exists():
        raise PipelineError(f"Quantized GGUF not found for quality eval: {quant_gguf}")
    if not eval_file.exists():
        raise PipelineError(f"Evaluation text file not found: {eval_file}")

    adapter = LlamaCppAdapter()
    adapter.ensure_built()
    toolchain_build = adapter.get_build_identity()

    fingerprint = compute_eval_fingerprint(
        base_gguf=base_gguf,
        eval_file=eval_file,
        ctx_size=ctx_size,
        chunks=chunks,
        toolchain_build_id=toolchain_build.build_id,
    )
    cache_dir = settings.data_dir / "interim" / model_name
    cache_dir.mkdir(parents=True, exist_ok=True)
    logits_file = cache_dir / f"{model_name}.{fingerprint}.baseline.logits"

    if not logits_file.exists():
        logger.info(
            "quality_baseline_logits_start",
            base_gguf=str(base_gguf),
            eval_fingerprint=fingerprint,
            logits_file=str(logits_file),
        )
        temporary_logits = logits_file.with_name(f".{logits_file.name}.{uuid.uuid4().hex}.tmp")
        try:
            adapter.run_perplexity(
                model_gguf=base_gguf,
                eval_file=eval_file,
                ctx_size=ctx_size,
                save_all_logits=temporary_logits,
                chunks=chunks,
            )
            if adapter.get_build_identity() != toolchain_build:
                raise PipelineError("Native toolchain changed during baseline evaluation.")
            temporary_logits.replace(logits_file)
        finally:
            temporary_logits.unlink(missing_ok=True)
    else:
        logger.info(
            "quality_baseline_logits_cache_hit",
            eval_fingerprint=fingerprint,
            logits_file=str(logits_file),
        )

    raw_output = adapter.run_perplexity(
        model_gguf=quant_gguf,
        eval_file=eval_file,
        ctx_size=ctx_size,
        kl_divergence_base=logits_file,
        chunks=chunks,
    )
    if adapter.get_build_identity() != toolchain_build:
        raise PipelineError("Native toolchain changed during quantized evaluation.")
    ppl, mean_kld, same_top_p = parse_perplexity_output(raw_output)
    status = _classify_kld(mean_kld, warn_kld=warn_kld, max_kld=max_kld)

    entry = QualityEntry(
        timestamp=datetime.now(UTC).isoformat(),
        model_name=model_name,
        quant_type=quant_type,
        model_path=str(quant_gguf),
        ppl=ppl,
        mean_kld=mean_kld,
        same_top_p_pct=same_top_p,
        status=status,
        eval_fingerprint=fingerprint,
        llama_cpp_build_id=toolchain_build.build_id,
    )

    settings.evals_dir.mkdir(parents=True, exist_ok=True)
    history_path = settings.evals_dir / "quality.json"
    history = _load_quality_history(history_path)
    history.append(entry)
    atomic_write_json(history_path, history)

    registry = RegistryStore(settings.data_dir / "registry.sqlite3")
    artifact_id = registry.resolve_artifact_id(quant_gguf, _full_sha256(quant_gguf))
    if artifact_id is not None:
        eval_id = hashlib.sha256(f"{artifact_id}:{fingerprint}".encode()).hexdigest()
        registry.add_evaluation(
            eval_id=eval_id,
            artifact_id=artifact_id,
            eval_fingerprint=fingerprint,
            ppl=ppl,
            mean_kld=mean_kld,
            same_top_p_pct=same_top_p,
            status=status,
            protocol={
                "base_gguf_sha256": _full_sha256(base_gguf),
                "eval_file_sha256": _full_sha256(eval_file),
                "context_size": ctx_size,
                "chunks": chunks,
                "llama_cpp_commit": toolchain_build.llama_cpp_commit,
                "llama_cpp_build_id": toolchain_build.build_id,
            },
        )

    logger.info(
        "quality_eval_recorded",
        model=model_name,
        quant_type=quant_type,
        ppl=ppl,
        mean_kld=mean_kld,
        status=status,
        eval_fingerprint=fingerprint,
    )
    return entry