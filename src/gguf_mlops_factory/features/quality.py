import json
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import TypedDict

from gguf_mlops_factory.adapters.llama_cpp import LlamaCppAdapter
from gguf_mlops_factory.core.config import settings
from gguf_mlops_factory.core.exceptions import PipelineError
from gguf_mlops_factory.core.logging import logger

_PPL_RE = re.compile(r"(?:Final estimate:\s*PPL\s*=|Mean\s+PPL\(Q\):)\s*([0-9]+(?:\.[0-9]+)?)")
_MEAN_KLD_RE = re.compile(r"Mean\s+KLD:\s*([0-9]+(?:\.[0-9]+)?)")
_TOP_P_RE = re.compile(r"Same\s+top\s+p:\s*([0-9]+(?:\.[0-9]+)?)[^\n%]*%")


class QualityEntry(TypedDict):
    timestamp: str
    model_name: str
    quant_type: str
    model_path: str
    ppl: float | None
    mean_kld: float | None
    same_top_p_pct: float | None
    status: str


def parse_perplexity_output(raw_output: str) -> tuple[float | None, float | None, float | None]:
    ppl_match = _PPL_RE.search(raw_output)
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
        if isinstance(raw, list):
            return [item for item in raw if isinstance(item, dict)]  # type: ignore[misc]
    except json.JSONDecodeError:
        pass
    return []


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

    cache_dir = settings.data_dir / "interim" / model_name
    cache_dir.mkdir(parents=True, exist_ok=True)
    logits_file = cache_dir / f"{model_name}.baseline.logits"

    if not logits_file.exists():
        logger.info("quality_baseline_logits_start", base_gguf=str(base_gguf))
        adapter.run_perplexity(
            model_gguf=base_gguf,
            eval_file=eval_file,
            ctx_size=ctx_size,
            save_all_logits=logits_file,
            chunks=chunks,
        )

    raw_output = adapter.run_perplexity(
        model_gguf=quant_gguf,
        eval_file=eval_file,
        ctx_size=ctx_size,
        kl_divergence_base=logits_file,
        chunks=chunks,
    )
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
    )

    settings.evals_dir.mkdir(parents=True, exist_ok=True)
    history_path = settings.evals_dir / "quality.json"
    history = _load_quality_history(history_path)
    history.append(entry)
    history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")

    logger.info(
        "quality_eval_recorded",
        model=model_name,
        quant_type=quant_type,
        ppl=ppl,
        mean_kld=mean_kld,
        status=status,
    )
    return entry
