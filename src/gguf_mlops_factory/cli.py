import json
from pathlib import Path
from typing import Annotated, Literal, cast

import typer
from rich.console import Console
from rich.table import Table

from gguf_mlops_factory.adapters.llama_cpp import LlamaCppAdapter
from gguf_mlops_factory.api import JobManager, create_control_plane_server
from gguf_mlops_factory.api.policy import validate_build
from gguf_mlops_factory.core.config import settings
from gguf_mlops_factory.core.contracts import (
    EvalStatus,
    ModelCapability,
    RegistryQuery,
    ValidationStatus,
)
from gguf_mlops_factory.core.exceptions import AppError
from gguf_mlops_factory.core.fs import compute_file_sha256
from gguf_mlops_factory.core.logging import setup_logging
from gguf_mlops_factory.evolution.benchmark import run_empirical_benchmark
from gguf_mlops_factory.features.orchestrator import PipelineConfig, PipelineOrchestrator
from gguf_mlops_factory.features.preflight import run_preflight
from gguf_mlops_factory.features.quality import evaluate_quant_quality
from gguf_mlops_factory.features.release_gate import GatePolicy, gate_release
from gguf_mlops_factory.registry import ModelCapabilityCatalog, RegistryStore
from gguf_mlops_factory.registry.ingestion import ingest_manifest, migrate_legacy_history
from gguf_mlops_factory.registry.reconciliation import reconcile_releases

app = typer.Typer(
    name="gguf-mlops-factory",
    help="Native Windows 11 + CUDA GGUF conversion, imatrix calibration, and quantization factory.",
    no_args_is_help=True,
)
console = Console()


@app.callback()
def main_callback() -> None:
    setup_logging(settings.LOG_LEVEL, settings.LOG_FORMAT)


@app.command("preflight")
def cmd_preflight(
    enforce_ram_guard: Annotated[
        bool,
        typer.Option(
            "--enforce-ram-guard/--no-enforce-ram-guard", help="Enforce >= 8 GB free RAM."
        ),
    ] = True,
) -> None:
    try:
        report = run_preflight(enforce_ram_guard=enforce_ram_guard)
    except AppError as exc:
        console.print(f"[bold red]Preflight Failed:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc

    table = Table(title="GGUF MLOps Factory — Preflight Telemetry")
    table.add_column("Subsystem", style="cyan")
    table.add_column("Metric / Value", style="green")
    table.add_row("Workspace Root", report.workspace_root)
    table.add_row("GPU", f"{report.gpu['name']} (Driver {report.gpu['driver_version']})")
    table.add_row(
        "VRAM (Free / Total)",
        f"{report.gpu['free_vram_mb']} MB / {report.gpu['total_vram_mb']} MB",
    )
    table.add_row(
        "Host RAM (Free / Total)",
        f"{report.host['free_memory_gb']} GB / {report.host['total_memory_gb']} GB",
    )
    table.add_row("Native Toolchain", "Ready (git, cmake)")
    console.print(table)


@app.command("build-toolchain")
def cmd_build_toolchain(
    force: Annotated[
        bool,
        typer.Option("--force", help="Force full CMake rebuild of llama.cpp."),
    ] = False,
    update: Annotated[
        bool,
        typer.Option("--update", help="Run git pull --ff-only and incremental rebuild."),
    ] = False,
    fa_all_quants: Annotated[
        bool,
        typer.Option("--fa-all-quants", help="Compile FlashAttention for all KV quant types."),
    ] = False,
    fa_quants: Annotated[
        str | None,
        typer.Option(
            "--fa-quants",
            help="Comma-separated GGML_CUDA_FA_QUANTS list (default: f16,q8_0,q4_0).",
        ),
    ] = None,
    pin_commit: Annotated[
        str | None,
        typer.Option(
            "--pin-commit",
            help="Optional llama.cpp commit SHA to checkout reproducibly.",
        ),
    ] = None,
) -> None:
    try:
        adapter = LlamaCppAdapter()
        build_dir = adapter.ensure_built(
            force_rebuild=force,
            update=update,
            fa_all_quants=fa_all_quants,
            fa_quants=fa_quants,
            pin_commit=pin_commit,
        )
        console.print(f"[bold green]llama.cpp CUDA build ready:[/bold green] {build_dir}")
    except AppError as exc:
        console.print(f"[bold red]Build Failed:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc


@app.command("run")
def cmd_run(
    repo_id: Annotated[str, typer.Option("--repo-id", help="Hugging Face source model repo ID.")],
    slug: Annotated[str, typer.Option("--slug", help="Canonical output GGUF base name.")],
    outtype: Annotated[str, typer.Option("--outtype", help="Base GGUF precision.")] = "bf16",
    quant: Annotated[
        list[str] | None,
        typer.Option("--quant", help="Target quantization types (repeatable)."),
    ] = None,
    imatrix: Annotated[
        bool,
        typer.Option("--imatrix/--no-imatrix", help="Compute importance matrix before quantizing."),
    ] = True,
    external_corpus: Annotated[
        Path | None,
        typer.Option(
            "--external-corpus",
            help="Optional real calibration dataset text file (recommended over synthetic).",
        ),
    ] = None,
    publish_repo: Annotated[
        str | None,
        typer.Option("--publish-repo", help="Optional HF target repo ID for release upload."),
    ] = None,
    enforce_ram_guard: Annotated[
        bool,
        typer.Option("--enforce-ram-guard/--no-enforce-ram-guard"),
    ] = True,
    revision: Annotated[
        str, typer.Option("--revision", help="Hugging Face model ref or commit SHA.")
    ] = "main",
) -> None:
    cfg = PipelineConfig(
        repo_id=repo_id,
        model_slug=slug,
        revision=revision,
        outtype=outtype,
        quant_types=quant,
        use_imatrix=imatrix,
        external_corpus_path=external_corpus,
        hf_publish_repo_id=publish_repo,
        enforce_ram_guard=enforce_ram_guard,
    )
    try:
        bundle_dir = PipelineOrchestrator(cfg).run()
        console.print(f"[bold green]Pipeline Completed. Release Bundle:[/bold green] {bundle_dir}")
    except AppError as exc:
        console.print(f"[bold red]Pipeline Failed:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc


@app.command("bench")
def cmd_bench(
    model_path: Annotated[Path, typer.Option("--model", help="Path to quantized .gguf artifact.")],
    name: Annotated[str, typer.Option("--name", help="Model display name for evals log.")],
    quant_type: Annotated[str, typer.Option("--quant-type", help="Quantization label.")] = "Q4_K_M",
    depth: Annotated[list[int] | None, typer.Option("--depth", min=0)] = None,
) -> None:
    try:
        entries = run_empirical_benchmark(
            model_gguf=model_path,
            model_name=name,
            quant_type=quant_type,
            depths=tuple(depth) if depth else (0, 4096, 16384),
        )
        console.print(
            f"[bold green]Recorded {len(entries)} benchmark entries[/bold green] "
            f"in {settings.evals_dir / 'benchmarks.json'}"
        )
    except AppError as exc:
        console.print(f"[bold red]Benchmark Failed:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc


@app.command("serve")
def cmd_serve(
    model: Annotated[
        Path | None,
        typer.Option("--model", "-m", help="Path to GGUF model (omit for router mode)."),
    ] = None,
    models_dir: Annotated[
        Path | None,
        typer.Option("--models-dir", help="Directory with GGUF models for router mode."),
    ] = None,
    memory_margin: Annotated[
        int,
        typer.Option("--memory-margin", help="VRAM margin in MB for LRU eviction."),
    ] = 512,
    host: Annotated[str, typer.Option("--host", help="Bind host address.")] = "127.0.0.1",
    port: Annotated[int, typer.Option("--port", help="Bind port (0 = auto-assign).")] = 0,
    ctx_size: Annotated[
        int,
        typer.Option("--ctx-size", "-c", help="Context size (0 = native model max)."),
    ] = 0,
    fit: Annotated[
        bool,
        typer.Option("--fit/--no-fit", help="Enable automatic VRAM/context fitting."),
    ] = True,
    flash_attn: Annotated[
        str,
        typer.Option("--flash-attn", "-fa", help="Flash Attention mode (on/off/auto)."),
    ] = "on",
    kv_cache: Annotated[
        str,
        typer.Option("--kv-cache", help="KV cache quantization type for K and V."),
    ] = "q8_0",
    parallel: Annotated[
        int,
        typer.Option("--parallel", "-np", help="Number of slots (-1 = auto Unified KV)."),
    ] = -1,
    cors_origins: Annotated[
        str,
        typer.Option("--cors-origins", help="Allowed CORS origins."),
    ] = "localhost",
    tensor_override: Annotated[
        str | None,
        typer.Option("--tensor-override", "-ot", help="Override tensor buffer types."),
    ] = None,
    spec_type: Annotated[
        str,
        typer.Option(
            "--spec-type",
            help="Speculative strategy ('ngram-mod', 'draft-mtp,ngram-mod', or 'none').",
        ),
    ] = "ngram-mod",
    draft_model: Annotated[
        Path | None,
        typer.Option("--draft-model", "-md", help="Optional draft model GGUF path."),
    ] = None,
    draft_max: Annotated[
        int,
        typer.Option("--draft-max", help="Max speculative draft tokens."),
    ] = 8,
    draft_min: Annotated[
        int,
        typer.Option("--draft-min", help="Min speculative draft tokens."),
    ] = 2,
    mmproj: Annotated[
        Path | None,
        typer.Option("--mmproj", help="Optional multimodal projector GGUF path."),
    ] = None,
    image_min_tokens: Annotated[
        int | None,
        typer.Option(
            "--image-min-tokens",
            help="Minimum image tokens for vision grounding (e.g. 1024 for Qwen-VL).",
        ),
    ] = None,
    image_max_tokens: Annotated[
        int | None,
        typer.Option(
            "--image-max-tokens",
            help="Maximum image tokens for vision models (e.g. 4096 for Qwen-VL).",
        ),
    ] = None,
    chat_template_file: Annotated[
        Path | None,
        typer.Option(
            "--chat-template-file",
            help=(
                "Optional Jinja chat template file "
                "(e.g. external/llama.cpp/models/templates/*.jinja)."
            ),
        ),
    ] = None,
    api_key: Annotated[
        str | None,
        typer.Option(
            "--api-key",
            help="Optional API key required by llama-server (recommended beyond localhost).",
        ),
    ] = None,
) -> None:
    try:
        adapter = LlamaCppAdapter()
        resolved_models_dir = models_dir if models_dir is not None else settings.outputs_dir
        adapter.serve(
            model_gguf=model,
            models_dir=resolved_models_dir,
            models_memory_margin=memory_margin,
            host=host,
            port=port,
            ctx_size=ctx_size,
            fit_vram=fit,
            flash_attn=flash_attn,
            kv_cache_type=kv_cache,
            parallel=parallel,
            cors_origins=cors_origins,
            tensor_override=tensor_override,
            spec_type=spec_type,
            draft_model=draft_model,
            draft_max=draft_max,
            draft_min=draft_min,
            mmproj=mmproj,
            image_min_tokens=image_min_tokens,
            image_max_tokens=image_max_tokens,
            chat_template_file=chat_template_file,
            api_key=api_key if api_key is not None else settings.LLAMA_API_KEY,
        )
    except AppError as exc:
        console.print(f"[bold red]Serve Failed:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc


@app.command("serve-api")
def cmd_serve_api(
    host: Annotated[
        str | None,
        typer.Option("--host", help="Bind host for the HTTP control plane."),
    ] = None,
    port: Annotated[
        int | None,
        typer.Option("--port", help="Bind port for the HTTP control plane."),
    ] = None,
    api_key: Annotated[
        str | None,
        typer.Option("--api-key", help="Optional API key for control plane endpoints."),
    ] = None,
) -> None:
    resolved_host = host if host is not None else settings.API_HOST
    resolved_port = port if port is not None else settings.API_PORT
    resolved_key = api_key if api_key is not None else settings.API_KEY
    catalog = ModelCapabilityCatalog(_registry_store())
    job_manager: JobManager | None = None
    try:
        job_manager = JobManager(
            database_path=settings.data_dir / "jobs.sqlite3",
            max_pending_jobs=settings.API_MAX_PENDING_JOBS,
            max_retained_jobs=settings.API_MAX_RETAINED_JOBS,
            build_policy=lambda job: validate_build(job, settings.data_dir / "api-corpora"),
        )
        server = create_control_plane_server(
            catalog=catalog,
            job_manager=job_manager,
            host=resolved_host,
            port=resolved_port,
            api_key=resolved_key or None,
            read_api_key=settings.API_READ_KEY or None,
            max_connections=settings.API_MAX_CONNECTIONS,
        )
    except (AppError, OSError, ValueError) as exc:
        if job_manager is not None:
            job_manager.shutdown(wait=False)
        console.print(f"[bold red]Control Plane Failed:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc

    console.print(
        f"[bold green]Control plane listening on[/bold green] "
        f"http://{resolved_host}:{server.server_port}"
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        console.print("\n[yellow]Control plane stopped.[/yellow]")
    finally:
        server.server_close()
        job_manager.shutdown(wait=False)


@app.command("eval-quality")
def cmd_eval_quality(
    base_model: Annotated[
        Path,
        typer.Option("--base-model", help="Path to BF16/F16 baseline GGUF."),
    ],
    model: Annotated[
        Path,
        typer.Option("--model", "-m", help="Path to quantized GGUF to evaluate."),
    ],
    eval_file: Annotated[
        Path,
        typer.Option("--eval-file", "-f", help="Path to evaluation corpus text file."),
    ],
    name: Annotated[str, typer.Option("--name", help="Model display name for quality log.")],
    quant_type: Annotated[str, typer.Option("--quant-type", help="Quantization label.")] = "Q4_K_M",
    ctx_size: Annotated[int, typer.Option("--ctx-size", "-c", help="Eval context size.")] = 512,
    chunks: Annotated[
        int | None,
        typer.Option("--chunks", help="Optional limit on evaluation chunks."),
    ] = None,
    warn_kld: Annotated[
        float,
        typer.Option("--warn-kld", help="Mean KLD threshold for warning status."),
    ] = 0.05,
    max_kld: Annotated[
        float,
        typer.Option("--max-kld", help="Mean KLD threshold for fail status."),
    ] = 0.10,
) -> None:
    try:
        entry = evaluate_quant_quality(
            base_gguf=base_model,
            quant_gguf=model,
            eval_file=eval_file,
            model_name=name,
            quant_type=quant_type,
            ctx_size=ctx_size,
            chunks=chunks,
            warn_kld=warn_kld,
            max_kld=max_kld,
        )
        console.print(
            f"[bold green]Quality Eval ({entry['status'].upper()}):[/bold green] "
            f"PPL={entry['ppl']} | Mean KLD={entry['mean_kld']} | "
            f"Same Top-P={entry['same_top_p_pct']}% -> {settings.evals_dir / 'quality.json'}"
        )
    except AppError as exc:
        console.print(f"[bold red]Quality Eval Failed:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc


registry_app = typer.Typer(
    name="registry",
    help="Inspect and manage the local SQLite model registry.",
    no_args_is_help=True,
)
app.add_typer(registry_app, name="registry")


def _registry_store() -> RegistryStore:
    return RegistryStore(settings.data_dir / "registry.sqlite3")


@registry_app.command("import-manifest")
def cmd_registry_import_manifest(
    manifest: Annotated[Path, typer.Argument(help="Path to an immutable MANIFEST.json.")],
) -> None:
    try:
        imported = ingest_manifest(manifest, _registry_store())
        console.print(
            f"[bold green]Imported {imported.model_id} / {imported.build_id}[/bold green]"
        )
    except (AppError, OSError, ValueError) as exc:
        console.print(f"[bold red]Manifest import failed:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc


@registry_app.command("reconcile-releases")
def cmd_registry_reconcile_releases(
    repair: Annotated[
        bool, typer.Option(
            "--repair", help="Register verified missing evidence; never delete files."
        )
    ] = False,
) -> None:
    try:
        results = reconcile_releases(settings.outputs_dir, _registry_store(), repair=repair)
        console.print_json(json.dumps(results))
        if any(row["status"] not in {"registered", "repaired"} for row in results):
            raise typer.Exit(code=1)
    except (AppError, OSError, ValueError) as exc:
        console.print(f"[bold red]Release reconciliation failed:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc


@registry_app.command("gate-release")
def cmd_registry_gate_release(
    bundle: Annotated[Path, typer.Argument(help="Verified release bundle directory.")],
    eval_file: Annotated[Path, typer.Option("--eval-file", help="Independent evaluation corpus.")],
    ctx_size: Annotated[int, typer.Option("--ctx-size", min=1)] = 512,
    chunks: Annotated[int | None, typer.Option("--chunks", min=1)] = None,
    max_kld: Annotated[float, typer.Option("--max-kld", min=0)] = 0.05,
    min_top_p: Annotated[float, typer.Option("--min-top-p", min=0, max=100)] = 95.0,
    max_ppl: Annotated[float | None, typer.Option("--max-ppl", min=0)] = None,
    publish_repo: Annotated[
        str | None, typer.Option("--publish-repo", help="Publish only if the quality gate passes."),
    ] = None,
) -> None:
    try:
        if not eval_file.is_file() or eval_file.stat().st_size <= 0:
            raise ValueError("Evaluation corpus must be a non-empty file.")
        policy = GatePolicy(
            eval_file_sha256=compute_file_sha256(eval_file), context_size=ctx_size,
            chunks=chunks, cpu_threads=settings.CPU_THREADS, max_mean_kld=max_kld,
            min_same_top_p_pct=min_top_p, max_ppl=max_ppl,
        )
        result = gate_release(bundle, _registry_store(), policy, publish_repo=publish_repo)
        console.print_json(json.dumps(result))
        if result["status"] != "pass":
            raise typer.Exit(code=1)
    except (AppError, OSError, ValueError) as exc:
        console.print(f"[bold red]Release gate failed:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc


@registry_app.command("show-manifest")
def cmd_registry_show_manifest(
    build_id: Annotated[str, typer.Argument(help="Registered immutable build identifier.")],
) -> None:
    try:
        manifest = _registry_store().get_manifest(build_id)
        if manifest is None:
            raise ValueError("Complete manifest unavailable; import the original manifest.")
        console.print_json(manifest.model_dump_json())
    except (OSError, ValueError) as exc:
        console.print(f"[bold red]Manifest lookup failed:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc


@registry_app.command("add-capability")
def cmd_registry_add_capability(
    model_id: Annotated[str, typer.Option("--model-id", help="Canonical model identifier.")],
    architecture: Annotated[str, typer.Option("--architecture", help="Model architecture.")],
    max_context: Annotated[int, typer.Option("--max-context", min=1)],
    modalities: Annotated[
        str,
        typer.Option("--modalities", help="Comma-separated: text,image,audio,video."),
    ] = "text",
    quants: Annotated[
        str, typer.Option("--quants", help="Comma-separated available quant types.")
    ] = "",
    vram: Annotated[str, typer.Option("--vram", help="Comma-separated QUANT=MB estimates.")] = "",
    tool_calling: Annotated[bool, typer.Option("--tool-calling/--no-tool-calling")] = False,
    structured_output: Annotated[
        bool, typer.Option("--structured-output/--no-structured-output")
    ] = False,
    embeddings: Annotated[bool, typer.Option("--embeddings/--no-embeddings")] = False,
    eval_id: Annotated[str | None, typer.Option("--eval-id")] = None,
    validation_status: Annotated[str, typer.Option("--validation-status")] = "unvalidated",
) -> None:
    try:
        vram_map: dict[str, int] = {}
        for pair in filter(None, (part.strip() for part in vram.split(","))):
            quant, value = pair.split("=", maxsplit=1)
            vram_map[quant.strip()] = int(value)
        capability = ModelCapability(
            model_id=model_id,
            architecture=architecture,
            max_context=max_context,
            modalities=cast(
                tuple[Literal["text", "image", "audio", "video"], ...],
                tuple(filter(None, (item.strip() for item in modalities.split(",")))),
            ),
            available_quants=tuple(filter(None, (item.strip() for item in quants.split(",")))),
            estimated_vram_mb=vram_map,
            tool_calling=tool_calling,
            structured_output=structured_output,
            embeddings=embeddings,
            eval_id=eval_id,
            validation_status=cast(ValidationStatus, validation_status),
        )
        _registry_store().upsert_capability(capability)
        console.print(f"[bold green]Capability registered:[/bold green] {model_id}")
    except (ValueError, TypeError) as exc:
        console.print(f"[bold red]Invalid capability:[/bold red] {exc}")
        raise typer.Exit(code=2) from exc


@registry_app.command("add-resource-profile")
def cmd_registry_add_resource_profile(
    model_id: Annotated[str, typer.Option("--model-id", help="Registered model identifier.")],
    quant: Annotated[str, typer.Option("--quant", help="GGUF quantization type.")],
    vram_mb: Annotated[int, typer.Option("--vram-mb", min=1)],
    context_size: Annotated[int | None, typer.Option("--context-size", min=1)] = None,
    gpu_name: Annotated[str | None, typer.Option("--gpu-name")] = None,
    measured: Annotated[
        bool,
        typer.Option("--measured/--estimated", help="Mark the profile as empirically measured."),
    ] = False,
    source: Annotated[str, typer.Option("--source", help="Profile provenance label.")] = "manual",
    artifact_id: Annotated[
        str | None, typer.Option("--artifact-id", help="Exact registered weight artifact ID.")
    ] = None,
) -> None:
    try:
        _registry_store().add_resource_profile(
            model_id=model_id,
            quant_type=quant,
            estimated_vram_mb=vram_mb,
            context_size=context_size,
            gpu_name=gpu_name,
            measured=measured,
            source=source,
            artifact_id=artifact_id,
        )
        console.print(f"[bold green]Resource profile registered:[/bold green] {model_id} / {quant}")
    except (ValueError, TypeError) as exc:
        console.print(f"[bold red]Invalid resource profile:[/bold red] {exc}")
        raise typer.Exit(code=2) from exc


@registry_app.command("search")
def cmd_registry_search(
    modality: Annotated[
        list[str] | None,
        typer.Option("--modality", help="Required modality; repeatable."),
    ] = None,
    min_context: Annotated[int | None, typer.Option("--min-context", min=1)] = None,
    max_vram_mb: Annotated[int | None, typer.Option("--max-vram-mb", min=1)] = None,
    measured_vram_only: Annotated[
        bool,
        typer.Option("--measured-vram-only", help="Only match measured resource profiles."),
    ] = False,
    require_registered_artifact: Annotated[
        bool, typer.Option("--require-registered-artifact")
    ] = False,
    build_id: Annotated[str | None, typer.Option("--build-id")] = None,
    model_revision: Annotated[str | None, typer.Option("--model-revision")] = None,
    build_validation_status: Annotated[
        str | None, typer.Option("--build-validation-status")
    ] = None,
    gpu_name: Annotated[str | None, typer.Option("--gpu-name")] = None,
    quant: Annotated[
        list[str] | None,
        typer.Option("--quant", help="Required quantization; repeatable."),
    ] = None,
    max_mean_kld: Annotated[float | None, typer.Option("--max-mean-kld", min=0)] = None,
    min_top_p: Annotated[float | None, typer.Option("--min-top-p", min=0, max=100)] = None,
    eval_file_sha256: Annotated[str | None, typer.Option("--eval-file-sha256")] = None,
    baseline_sha256: Annotated[str | None, typer.Option("--baseline-sha256")] = None,
    eval_context_size: Annotated[int | None, typer.Option("--eval-context-size", min=1)] = None,
    evaluation_status: Annotated[
        str | None,
        typer.Option("--evaluation-status", help="Filter by pass, warn, fail, or unknown."),
    ] = None,
    tool_calling: Annotated[bool, typer.Option("--tool-calling/--no-tool-calling")] = False,
    structured_output: Annotated[
        bool, typer.Option("--structured-output/--no-structured-output")
    ] = False,
    embeddings: Annotated[bool, typer.Option("--embeddings/--no-embeddings")] = False,
) -> None:
    try:
        query = RegistryQuery(
            required_modalities=cast(
                tuple[Literal["text", "image", "audio", "video"], ...],
                tuple(modality or ()),
            ),
            min_context=min_context,
            max_vram_mb=max_vram_mb,
            measured_vram_only=measured_vram_only,
            require_registered_artifact=require_registered_artifact,
            build_id=build_id,
            model_revision=model_revision,
            build_validation_status=cast(ValidationStatus | None, build_validation_status),
            gpu_name=gpu_name,
            quant_types=tuple(quant or ()),
            max_mean_kld=max_mean_kld,
            min_same_top_p_pct=min_top_p,
            eval_file_sha256=eval_file_sha256,
            baseline_sha256=baseline_sha256,
            eval_context_size=eval_context_size,
            evaluation_status=cast(EvalStatus | None, evaluation_status),
            require_tool_calling=tool_calling,
            require_structured_output=structured_output,
            require_embeddings=embeddings,
        )
    except ValueError as exc:
        console.print(f"[bold red]Invalid registry query:[/bold red] {exc}")
        raise typer.Exit(code=2) from exc
    results = ModelCapabilityCatalog(_registry_store()).search(query)
    table = Table(title="Model Capability Catalog")
    for column in (
        "model_id",
        "architecture",
        "modalities",
        "max_context",
        "available_quants",
        "registered_quants",
        "match_scope",
        "min_estimated_vram_mb",
        "min_measured_vram_mb",
        "matching_artifacts",
        "validation_status",
    ):
        table.add_column(column)
    for item in results:
        table.add_row(
            str(item["model_id"]),
            str(item["architecture"]),
            json.dumps(item["modalities"]),
            str(item["max_context"]),
            json.dumps(item["available_quants"]),
            json.dumps(item["registered_quants"]),
            str(item["match_scope"]),
            str(item["min_estimated_vram_mb"] or "unknown"),
            str(item["min_measured_vram_mb"] or "unknown"),
            json.dumps(item["matching_artifacts"]),
            str(item["validation_status"]),
        )
    console.print(table)
    console.print(f"{len(results)} model(s) matched.")


@registry_app.command("migrate-history")
def cmd_registry_migrate_history(
    evals_dir: Annotated[
        Path,
        typer.Option(
            "--evals-dir",
            help="Directory containing legacy quality.json and benchmarks.json.",
        ),
    ] = settings.evals_dir,
) -> None:
    try:
        result = migrate_legacy_history(evals_dir, _registry_store())
        console.print(
            "[bold green]Legacy history migration complete:[/bold green] "
            f"quality={result['quality']}, benchmarks={result['benchmarks']}, "
            f"skipped={result['skipped']}"
        )
    except (OSError, ValueError) as exc:
        console.print(f"[bold red]History migration failed:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc