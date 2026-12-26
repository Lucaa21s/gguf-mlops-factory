from pathlib import Path

from gguf_mlops_factory.adapters.llama_cpp import LlamaCppAdapter
from gguf_mlops_factory.adapters.telemetry import SystemTelemetryAdapter
from gguf_mlops_factory.core.config import settings
from gguf_mlops_factory.core.exceptions import PipelineError
from gguf_mlops_factory.core.logging import logger


def _select_imatrix_ctx_and_layers(free_vram_mb: int) -> tuple[int, int]:
    if free_vram_mb >= 10000:
        return 1024, 99
    if free_vram_mb >= 6000:
        return 512, 64
    return 256, 32


def generate_imatrix(
    model_gguf: Path,
    calibration_file: Path,
    model_slug: str,
    dkl_probe: bool = False,
    probe_chunks: int | None = None,
    parse_special: bool = True,
    output_format: str = "gguf",
    no_ppl: bool = False,
    chunks: int | None = None,
    *,
    workspace_dir: Path | None = None,
    toolchain: LlamaCppAdapter | None = None,
) -> Path:
    if not model_gguf.exists():
        raise PipelineError(f"Base GGUF file not found for imatrix: {model_gguf}")
    if not calibration_file.exists():
        raise PipelineError(f"Calibration corpus not found: {calibration_file}")

    telemetry = SystemTelemetryAdapter()
    gpu, _ = telemetry.verify_headroom(enforce_ram_guard=False)
    ctx_size, n_gpu_layers = _select_imatrix_ctx_and_layers(gpu["free_vram_mb"])

    out_dir = (
        workspace_dir / "interim"
        if workspace_dir is not None
        else settings.data_dir / "interim" / model_slug
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    ext = "imatrix.gguf" if output_format == "gguf" else "imatrix"
    out_imatrix = out_dir / f"{model_slug}.{ext}"

    adapter = toolchain if toolchain is not None else LlamaCppAdapter()
    if toolchain is None:
        adapter.ensure_built()
    else:
        adapter.get_build_identity()
    result_path = adapter.compute_imatrix(
        model_gguf=model_gguf,
        calibration_file=calibration_file,
        out_imatrix=out_imatrix,
        ctx_size=ctx_size,
        n_gpu_layers=n_gpu_layers,
        dkl_probe=dkl_probe,
        probe_chunks=probe_chunks,
        parse_special=parse_special,
        output_format=output_format,
        no_ppl=no_ppl,
        chunks=chunks,
    )
    logger.info(
        "imatrix_generated",
        imatrix_path=str(result_path),
        ctx_size=ctx_size,
        n_gpu_layers=n_gpu_layers,
        output_format=output_format,
        parse_special=parse_special,
        dkl_probe=dkl_probe,
    )
    return result_path