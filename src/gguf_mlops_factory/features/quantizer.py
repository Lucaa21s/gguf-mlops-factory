from pathlib import Path

from gguf_mlops_factory.adapters.llama_cpp import LlamaCppAdapter
from gguf_mlops_factory.core.config import settings
from gguf_mlops_factory.core.exceptions import PipelineError
from gguf_mlops_factory.core.logging import logger

SUPPORTED_QUANTS: tuple[str, ...] = ("Q4_K_M", "Q5_K_M", "Q6_K", "Q8_0", "IQ4_XS")


def quantize_model(
    base_gguf: Path,
    model_slug: str,
    quant_types: list[str] | None = None,
    imatrix_path: Path | None = None,
) -> list[Path]:
    if not base_gguf.exists():
        raise PipelineError(f"Base GGUF file not found for quantization: {base_gguf}")

    raw_targets = quant_types if quant_types else ["Q4_K_M", "Q5_K_M", "Q8_0"]
    targets = list(dict.fromkeys(q.strip().upper() for q in raw_targets if q.strip()))
    invalid = [q for q in targets if q not in SUPPORTED_QUANTS]
    if invalid:
        raise PipelineError(
            f"Unsupported quantization types: {', '.join(invalid)}. "
            f"Supported: {', '.join(SUPPORTED_QUANTS)}"
        )

    adapter = LlamaCppAdapter()
    adapter.ensure_built()

    out_dir = settings.outputs_dir / model_slug
    out_dir.mkdir(parents=True, exist_ok=True)

    produced: list[Path] = []
    for normalized_q in targets:
        out_file = out_dir / f"{model_slug}-{normalized_q}.gguf"
        use_imatrix = imatrix_path if normalized_q != "Q8_0" else None

        quantized = adapter.quantize(
            input_gguf=base_gguf,
            output_gguf=out_file,
            quant_type=normalized_q,
            imatrix_path=use_imatrix,
        )
        produced.append(quantized)
        logger.info("quantization_artifact_ready", quant_type=normalized_q, path=str(quantized))

    return produced
