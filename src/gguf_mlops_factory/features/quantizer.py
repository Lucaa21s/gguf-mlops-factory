from dataclasses import dataclass
from pathlib import Path

from gguf_mlops_factory.adapters.llama_cpp import LlamaCppAdapter
from gguf_mlops_factory.core.config import settings
from gguf_mlops_factory.core.exceptions import PipelineError
from gguf_mlops_factory.core.logging import logger

SUPPORTED_QUANTS: tuple[str, ...] = (
    "Q4_K_M",
    "Q5_K_M",
    "Q6_K",
    "Q8_0",
    "IQ3_XXS",
    "IQ3_XS",
    "IQ3_M",
    "IQ4_NL",
    "IQ4_XS",
)

DEFAULT_MAX_BUFFER_SIZE_MIB = 4096
DEFAULT_QUANT_TYPES = ("Q4_K_M", "Q5_K_M", "Q8_0")


@dataclass(frozen=True)
class QuantRecipe:
    tensor_types: tuple[str, ...] = ()
    tensor_type_file: Path | None = None
    token_embedding_type: str | None = None
    output_tensor_type: str | None = None
    target_bpw: float | None = None
    target_size: str | None = None
    target_scoring: str | None = None
    target_exclude: tuple[str, ...] = ()
    max_buffer_size_mib: int = DEFAULT_MAX_BUFFER_SIZE_MIB
    leave_output_tensor: bool = False
    pure: bool = False
    dry_run: bool = False


def normalize_quant_types(quant_types: list[str] | None) -> list[str]:
    """Resolve defaults and normalize quantization targets without duplicate work."""
    raw_targets = quant_types if quant_types else DEFAULT_QUANT_TYPES
    targets = list(dict.fromkeys(q.strip().upper() for q in raw_targets if q.strip()))
    if not targets:
        raise PipelineError("At least one quantization type is required.")
    invalid = [q for q in targets if q not in SUPPORTED_QUANTS]
    if invalid:
        raise PipelineError(
            f"Unsupported quantization types: {', '.join(invalid)}. "
            f"Supported: {', '.join(SUPPORTED_QUANTS)}"
        )
    return targets


def quantize_model(
    base_gguf: Path,
    model_slug: str,
    quant_types: list[str] | None = None,
    imatrix_path: Path | None = None,
    recipe: QuantRecipe | None = None,
    *,
    workspace_dir: Path | None = None,
    toolchain: LlamaCppAdapter | None = None,
) -> list[Path]:
    if not base_gguf.exists():
        raise PipelineError(f"Base GGUF file not found for quantization: {base_gguf}")

    active_recipe = recipe if recipe is not None else QuantRecipe()
    if active_recipe.target_bpw is not None and active_recipe.target_size is not None:
        raise PipelineError("QuantRecipe cannot specify both target_bpw and target_size.")

    targets = normalize_quant_types(quant_types)

    adapter = toolchain if toolchain is not None else LlamaCppAdapter()
    if toolchain is None:
        adapter.ensure_built()
    else:
        adapter.get_build_identity()

    out_dir = (
        workspace_dir / "quantized"
        if workspace_dir is not None
        else settings.outputs_dir / model_slug
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    state_dir = (
        workspace_dir / "state" if workspace_dir is not None else settings.data_dir / "state"
    )
    state_dir.mkdir(parents=True, exist_ok=True)

    produced: list[Path] = []
    for normalized_q in targets:
        out_file = out_dir / f"{model_slug}-{normalized_q}.gguf"
        use_imatrix = imatrix_path if normalized_q != "Q8_0" else None
        state_file = (
            state_dir / f"{model_slug}-{normalized_q}.bpw_state"
            if (active_recipe.target_bpw is not None or active_recipe.target_size is not None)
            else None
        )

        quantized = adapter.quantize(
            input_gguf=base_gguf,
            output_gguf=out_file,
            quant_type=normalized_q,
            imatrix_path=use_imatrix,
            tensor_types=list(active_recipe.tensor_types) or None,
            tensor_type_file=active_recipe.tensor_type_file,
            token_embedding_type=active_recipe.token_embedding_type,
            output_tensor_type=active_recipe.output_tensor_type,
            target_bpw=active_recipe.target_bpw,
            target_size=active_recipe.target_size,
            target_scoring=active_recipe.target_scoring,
            target_exclude=list(active_recipe.target_exclude) or None,
            state_file=state_file,
            max_buffer_size_mib=active_recipe.max_buffer_size_mib,
            leave_output_tensor=active_recipe.leave_output_tensor,
            pure=active_recipe.pure,
            dry_run=active_recipe.dry_run,
        )
        produced.append(quantized)
        logger.info("quantization_artifact_ready", quant_type=normalized_q, path=str(quantized))

    return produced