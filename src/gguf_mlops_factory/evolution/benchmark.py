import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from gguf_mlops_factory.adapters.llama_cpp import LlamaCppAdapter
from gguf_mlops_factory.core.config import settings
from gguf_mlops_factory.core.exceptions import PipelineError
from gguf_mlops_factory.core.interfaces import BenchmarkEntry
from gguf_mlops_factory.core.logging import logger


def _load_history(history_path: Path) -> list[BenchmarkEntry]:
    if not history_path.exists():
        return []
    try:
        raw = json.loads(history_path.read_text(encoding="utf-8"))
        if isinstance(raw, list):
            return [item for item in raw if isinstance(item, dict)]  # type: ignore[misc]
    except json.JSONDecodeError:
        pass
    return []


def run_empirical_benchmark(
    model_gguf: Path,
    model_name: str,
    quant_type: str,
    depths: tuple[int, ...] = (0, 4096, 16384),
) -> list[BenchmarkEntry]:
    if not model_gguf.exists():
        raise PipelineError(f"GGUF artifact not found for benchmarking: {model_gguf}")

    adapter = LlamaCppAdapter()
    adapter.ensure_built()
    raw_output = adapter.run_bench(model_gguf=model_gguf, depths=depths)

    try:
        records: list[dict[str, Any]] = json.loads(raw_output)
    except json.JSONDecodeError as exc:
        raise PipelineError(f"Failed to parse llama-bench JSON output: {exc}") from exc

    settings.evals_dir.mkdir(parents=True, exist_ok=True)
    history_path = settings.evals_dir / "benchmarks.json"
    history = _load_history(history_path)

    timestamp = datetime.now(UTC).isoformat()
    new_entries: list[BenchmarkEntry] = []

    for rec in records:
        depth = int(rec.get("n_depth", 0))
        n_prompt = int(rec.get("n_prompt", 0))
        n_gen = int(rec.get("n_gen", 0))
        avg_ts = float(rec.get("avg_ts", 0.0))

        pp_tok_s = avg_ts if n_prompt > 0 and n_gen == 0 else 0.0
        tg_tok_s = avg_ts if n_gen > 0 and n_prompt == 0 else 0.0

        entry = BenchmarkEntry(
            timestamp=timestamp,
            model_name=model_name,
            quant_type=quant_type,
            depth=depth,
            pp_tok_s=round(pp_tok_s, 2),
            tg_tok_s=round(tg_tok_s, 2),
        )
        new_entries.append(entry)
        history.append(entry)

    history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
    logger.info("benchmark_recorded", model=model_name, entries=len(new_entries))
    return new_entries
