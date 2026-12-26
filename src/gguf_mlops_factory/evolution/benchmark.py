import json
from datetime import UTC, datetime
from pathlib import Path
from statistics import median
from typing import Any

from gguf_mlops_factory.adapters.llama_cpp import LlamaCppAdapter
from gguf_mlops_factory.adapters.telemetry import SystemTelemetryAdapter
from gguf_mlops_factory.core.config import settings
from gguf_mlops_factory.core.exceptions import AdapterError, PipelineError
from gguf_mlops_factory.core.fs import atomic_write_json, compute_file_sha256
from gguf_mlops_factory.core.interfaces import BenchmarkEntry
from gguf_mlops_factory.core.logging import logger
from gguf_mlops_factory.evolution.distiller import distill_lesson_to_agents
from gguf_mlops_factory.registry import RegistryStore


def _load_history(history_path: Path) -> list[BenchmarkEntry]:
    if not history_path.exists():
        return []
    try:
        raw = json.loads(history_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise PipelineError(
            f"Corrupted benchmark history JSON at '{history_path}': {exc}"
        ) from exc
    if not isinstance(raw, list):
        raise PipelineError(
            f"Invalid benchmark history format at '{history_path}': expected a JSON list."
        )
    return [item for item in raw if isinstance(item, dict)]  # type: ignore[misc]


def _check_regression_and_distill(
    history: list[BenchmarkEntry],
    new_entries: list[BenchmarkEntry],
    threshold_pct: float = 5.0,
    window: int = 5,
) -> None:
    for entry in new_entries:
        prior = [
            h
            for h in history
            if h.get("model_name") == entry["model_name"]
            and h.get("quant_type") == entry["quant_type"]
            and int(h.get("depth", -1)) == entry["depth"]
        ]
        if not prior:
            continue

        recent = prior[-window:] if window > 0 else prior
        pp_samples = [float(h.get("pp_tok_s", 0.0)) for h in recent]
        tg_samples = [float(h.get("tg_tok_s", 0.0)) for h in recent]
        pp_valid = [v for v in pp_samples if v > 0]
        tg_valid = [v for v in tg_samples if v > 0]
        baseline_pp = round(median(pp_valid), 2) if pp_valid else 0.0
        baseline_tg = round(median(tg_valid), 2) if tg_valid else 0.0

        if baseline_pp > 0 and entry["pp_tok_s"] > 0:
            drop_pp = ((baseline_pp - entry["pp_tok_s"]) / baseline_pp) * 100.0
            if drop_pp > threshold_pct:
                title_pp = (
                    f"Regressão pp ({entry['model_name']} {entry['quant_type']} d={entry['depth']})"
                )
                body_pp = (
                    f"Prompt processing caiu {drop_pp:.1f}% ({entry['pp_tok_s']} vs "
                    f"baseline mediana {baseline_pp} tok/s). Auditar flags CUDA sm_86 e VRAM livre."
                )
                distill_lesson_to_agents(rule_title=title_pp, rule_body=body_pp)

        if baseline_tg > 0 and entry["tg_tok_s"] > 0:
            drop_tg = ((baseline_tg - entry["tg_tok_s"]) / baseline_tg) * 100.0
            if drop_tg > threshold_pct:
                title_tg = (
                    f"Regressão tg ({entry['model_name']} {entry['quant_type']} d={entry['depth']})"
                )
                body_tg = (
                    f"Token generation caiu {drop_tg:.1f}% ({entry['tg_tok_s']} vs "
                    f"baseline mediana {baseline_tg} tok/s). Auditar offload -ngl 99 na RTX 3060."
                )
                distill_lesson_to_agents(rule_title=title_tg, rule_body=body_tg)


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
    toolchain_build = adapter.get_build_identity()
    raw_output = adapter.run_bench(model_gguf=model_gguf, depths=depths)
    if adapter.get_build_identity() != toolchain_build:
        raise PipelineError("Native toolchain changed during benchmarking.")

    try:
        records: list[dict[str, Any]] = json.loads(raw_output)
    except json.JSONDecodeError as exc:
        raise PipelineError(f"Failed to parse llama-bench JSON output: {exc}") from exc

    settings.evals_dir.mkdir(parents=True, exist_ok=True)
    history_path = settings.evals_dir / "benchmarks.json"
    history = _load_history(history_path)

    grouped: dict[int, dict[str, float]] = {}
    for rec in records:
        depth = int(rec.get("n_depth", 0))
        n_prompt = int(rec.get("n_prompt", 0))
        n_gen = int(rec.get("n_gen", 0))
        avg_ts = float(rec.get("avg_ts", 0.0))

        bucket = grouped.setdefault(depth, {"pp": 0.0, "tg": 0.0})
        if n_prompt > 0 and n_gen == 0:
            bucket["pp"] = round(avg_ts, 2)
        elif n_gen > 0 and n_prompt == 0:
            bucket["tg"] = round(avg_ts, 2)

    timestamp = datetime.now(UTC).isoformat()
    new_entries: list[BenchmarkEntry] = []
    for depth in sorted(grouped):
        metrics = grouped[depth]
        entry = BenchmarkEntry(
            timestamp=timestamp,
            model_name=model_name,
            quant_type=quant_type,
            depth=depth,
            pp_tok_s=metrics["pp"],
            tg_tok_s=metrics["tg"],
            llama_cpp_build_id=toolchain_build.build_id,
        )
        new_entries.append(entry)

    _check_regression_and_distill(history=history, new_entries=new_entries)
    history.extend(new_entries)
    atomic_write_json(history_path, history)

    registry = RegistryStore(settings.data_dir / "registry.sqlite3")
    artifact_id = registry.resolve_artifact_id(
        model_gguf, compute_file_sha256(model_gguf, chunk_size=65536)
    )
    gpu_name: str | None = None
    driver_version: str | None = None
    try:
        gpu_metrics = SystemTelemetryAdapter().get_gpu_info()
        gpu_name = gpu_metrics["name"]
        driver_version = gpu_metrics["driver_version"]
    except (AdapterError, IndexError, ValueError):
        logger.warning("benchmark_gpu_telemetry_unavailable")
    llama_cpp_commit = toolchain_build.llama_cpp_commit
    if artifact_id is not None:
        for entry in new_entries:
            registry.add_benchmark(
                artifact_id=artifact_id,
                depth=entry["depth"],
                pp_tok_s=entry["pp_tok_s"],
                tg_tok_s=entry["tg_tok_s"],
                gpu_name=gpu_name,
                driver_version=driver_version,
                llama_cpp_commit=llama_cpp_commit,
                created_at=timestamp,
            )

    logger.info("benchmark_recorded", model=model_name, entries=len(new_entries))
    return new_entries