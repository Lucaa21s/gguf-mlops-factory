import json
import math
import platform
from datetime import UTC, datetime
from pathlib import Path
from statistics import median
from typing import Any

from gguf_mlops_factory.adapters.llama_cpp import LlamaCppAdapter
from gguf_mlops_factory.adapters.llama_cpp.serve import (
    BENCH_GENERATION_TOKENS,
    BENCH_PROMPT_TOKENS,
    BENCH_REPETITIONS,
)
from gguf_mlops_factory.adapters.telemetry import SystemTelemetryAdapter
from gguf_mlops_factory.core.config import settings
from gguf_mlops_factory.core.evaluation import evidence_digest
from gguf_mlops_factory.core.exceptions import AdapterError, PipelineError
from gguf_mlops_factory.core.fs import atomic_write_json, compute_file_sha256
from gguf_mlops_factory.core.interfaces import BenchmarkEntry
from gguf_mlops_factory.core.locking import FileLease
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
        protocol = entry.get("protocol")
        fingerprint = entry.get("protocol_fingerprint")
        if protocol is not None and (
            not fingerprint or not protocol.get("hardware_identity_complete")
        ):
            continue  # Unknown hardware cannot establish a comparable regression.
        prior = [
            h
            for h in history
            if h.get("model_name") == entry["model_name"]
            and h.get("quant_type") == entry["quant_type"]
            and int(h.get("depth", -1)) == entry["depth"]
            and h.get("protocol_fingerprint") == fingerprint
            and (protocol is None) == (h.get("protocol") is None)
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
                    f"PP regression ({entry['model_name']} {entry['quant_type']} "
                    f"d={entry['depth']})"
                )
                body_pp = (
                    f"Prompt processing dropped {drop_pp:.1f}% ({entry['pp_tok_s']} vs "
                    f"median baseline {baseline_pp} tok/s). "
                    "Review comparable runtime evidence."
                )
                distill_lesson_to_agents(rule_title=title_pp, rule_body=body_pp)

        if baseline_tg > 0 and entry["tg_tok_s"] > 0:
            drop_tg = ((baseline_tg - entry["tg_tok_s"]) / baseline_tg) * 100.0
            if drop_tg > threshold_pct:
                title_tg = (
                    f"TG regression ({entry['model_name']} {entry['quant_type']} "
                    f"d={entry['depth']})"
                )
                body_tg = (
                    f"Token generation dropped {drop_tg:.1f}% ({entry['tg_tok_s']} vs "
                    f"median baseline {baseline_tg} tok/s). "
                    "Review comparable runtime evidence."
                )
                distill_lesson_to_agents(rule_title=title_tg, rule_body=body_tg)


def _parse_benchmark(
    raw_output: str, depths: tuple[int, ...],
) -> dict[int, dict[str, dict[str, Any]]]:
    """Require one valid prompt and generation observation for every requested depth."""
    try:
        records = json.loads(raw_output)
    except (ValueError, RecursionError) as exc:
        raise PipelineError("Failed to parse llama-bench JSON output.") from exc
    if not isinstance(records, list) or not records:
        raise PipelineError("llama-bench did not return a non-empty record list.")
    grouped: dict[int, dict[str, dict[str, Any]]] = {}
    for rec in records:
        if not isinstance(rec, dict):
            raise PipelineError("Invalid llama-bench record.")
        depth, prompt, gen = rec.get("n_depth"), rec.get("n_prompt"), rec.get("n_gen")
        if (
            type(depth) is not int or depth not in depths
            or type(prompt) is not int or type(gen) is not int
        ):
            raise PipelineError("Unexpected llama-bench depth or token counts.")
        if prompt == BENCH_PROMPT_TOKENS and gen == 0:
            kind = "pp"
        elif prompt == 0 and gen == BENCH_GENERATION_TOKENS:
            kind = "tg"
        else:
            raise PipelineError("Unexpected llama-bench workload.")
        speed = rec.get("avg_ts")
        if isinstance(speed, bool) or not isinstance(speed, (int, float)):
            raise PipelineError("Invalid llama-bench throughput.")
        try:
            numeric_speed = float(speed)
        except OverflowError as exc:
            raise PipelineError("Invalid llama-bench throughput.") from exc
        if not math.isfinite(numeric_speed) or numeric_speed <= 0:
            raise PipelineError("Invalid llama-bench throughput.")
        bucket = grouped.setdefault(depth, {})
        if kind in bucket:
            raise PipelineError("Ambiguous duplicate llama-bench result.")
        bucket[kind] = rec
    if set(grouped) != set(depths) or any(set(row) != {"pp", "tg"} for row in grouped.values()):
        raise PipelineError("Incomplete llama-bench workload results.")
    return grouped


def _hardware() -> tuple[str | None, str | None]:
    try:
        gpu = SystemTelemetryAdapter().get_gpu_info()
        return gpu["name"], gpu["driver_version"]
    except (AdapterError, IndexError, OSError, ValueError):
        logger.warning("benchmark_gpu_telemetry_unavailable")
        return None, None


def _bench_configuration(record: dict[str, Any]) -> dict[str, Any]:
    # Preserve effective native options where the tool actually reports them.
    fields = (
        "n_batch", "n_ubatch", "n_threads", "n_gpu_layers", "type_k", "type_v",
        "flash_attn", "cpu_info", "gpu_info", "devices", "split_mode",
    )
    return {key: record[key] for key in fields if key in record}


def run_empirical_benchmark(
    model_gguf: Path,
    model_name: str,
    quant_type: str,
    depths: tuple[int, ...] = (0, 4096, 16384),
) -> list[BenchmarkEntry]:
    """Run explicit workload parameters, bind observations to artifact and environment."""
    if not depths or len(set(depths)) != len(depths) or any(d < 0 for d in depths):
        raise PipelineError("Benchmark depths must be distinct non-negative integers.")
    try:
        lease = FileLease(settings.data_dir / "pipeline.lock")
    except OSError as exc:
        raise PipelineError("Factory native execution is already active.") from exc
    with lease:
        try:
            return _benchmark_locked(model_gguf, model_name, quant_type, depths)
        except (OSError, ValueError) as exc:
            raise PipelineError("Could not verify or record benchmark evidence.") from exc


def _benchmark_locked(
    model_gguf: Path, model_name: str, quant_type: str, depths: tuple[int, ...],
) -> list[BenchmarkEntry]:
    if (
        model_gguf.is_symlink() or model_gguf.is_junction()
        or not model_gguf.is_file() or model_gguf.stat().st_size <= 0
    ):
        raise PipelineError(f"Expected a non-empty regular GGUF artifact: {model_gguf}")
    artifact_sha = compute_file_sha256(model_gguf)
    cpu_threads = settings.CPU_THREADS
    adapter = LlamaCppAdapter()
    adapter.ensure_built()
    toolchain_build = adapter.get_build_identity()
    gpu_name, driver_version = _hardware()
    raw_output = adapter.run_bench(model_gguf=model_gguf, depths=depths)
    if (
        adapter.get_build_identity() != toolchain_build
        or compute_file_sha256(model_gguf) != artifact_sha
        or cpu_threads != settings.CPU_THREADS
    ):
        raise PipelineError("Native toolchain, artifact or benchmark configuration changed.")
    if _hardware() != (gpu_name, driver_version):
        raise PipelineError("Observed GPU identity changed during benchmarking.")
    grouped = _parse_benchmark(raw_output, depths)
    timestamp = datetime.now(UTC).isoformat()
    new_entries: list[BenchmarkEntry] = []
    for depth in sorted(grouped):
        pp, tg = grouped[depth]["pp"], grouped[depth]["tg"]
        pp_config, tg_config = _bench_configuration(pp), _bench_configuration(tg)
        hardware_complete = bool(
            gpu_name and driver_version and pp_config.get("cpu_info")
            and pp_config.get("gpu_info") and tg_config.get("cpu_info")
            and tg_config.get("gpu_info")
        )
        protocol = {
            "schema_version": 2, "artifact_sha256": artifact_sha,
            "llama_cpp_build_id": toolchain_build.build_id,
            "llama_cpp_commit": toolchain_build.llama_cpp_commit,
            "depth": depth, "requested_depths": list(depths),
            "prompt_tokens": BENCH_PROMPT_TOKENS, "generation_tokens": BENCH_GENERATION_TOKENS,
            "repetitions": BENCH_REPETITIONS, "cpu_threads": cpu_threads,
            "n_gpu_layers": -1, "flash_attn": "on", "kv_cache_type": "q8_0",
            "gpu_name": gpu_name, "driver_version": driver_version,
            "platform": platform.platform(), "machine": platform.machine(),
            "pp_configuration": pp_config, "tg_configuration": tg_config,
            "hardware_identity_complete": hardware_complete,
        }
        new_entries.append(BenchmarkEntry(
            timestamp=timestamp, model_name=model_name, quant_type=quant_type, depth=depth,
            pp_tok_s=float(pp["avg_ts"]), tg_tok_s=float(tg["avg_ts"]),
            llama_cpp_build_id=toolchain_build.build_id,
            protocol=protocol, protocol_fingerprint=evidence_digest(protocol),
        ))

    registry = RegistryStore(settings.data_dir / "registry.sqlite3")
    artifact_id = registry.resolve_artifact_id(model_gguf, artifact_sha)
    if artifact_id is not None:
        for entry in new_entries:
            registry.add_benchmark(
                artifact_id=artifact_id, depth=entry["depth"],
                pp_tok_s=entry["pp_tok_s"], tg_tok_s=entry["tg_tok_s"],
                gpu_name=gpu_name, driver_version=driver_version,
                llama_cpp_commit=toolchain_build.llama_cpp_commit, created_at=timestamp,
                protocol=entry["protocol"] | {
                    "protocol_fingerprint": entry["protocol_fingerprint"],
                },
            )

    settings.evals_dir.mkdir(parents=True, exist_ok=True)
    history_path = settings.evals_dir / "benchmarks.json"
    history = _load_history(history_path)
    atomic_write_json(history_path, history + new_entries)
    _check_regression_and_distill(history=history, new_entries=new_entries)
    logger.info("benchmark_recorded", model=model_name, entries=len(new_entries))
    return new_entries
