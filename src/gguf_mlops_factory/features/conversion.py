import json
from dataclasses import dataclass
from pathlib import Path

from gguf_mlops_factory.adapters.llama_cpp import LlamaCppAdapter
from gguf_mlops_factory.core.config import settings
from gguf_mlops_factory.core.exceptions import PipelineError
from gguf_mlops_factory.core.logging import logger


@dataclass(frozen=True)
class ConversionArtifacts:
    base_gguf: Path
    mmproj_gguf: Path | None


def _has_multimodal_projector(model_dir: Path) -> bool:
    config_path = model_dir / "config.json"
    if not config_path.exists():
        return False
    try:
        config_data = json.loads(config_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return False
    return any(key in config_data for key in ("vision_config", "audio_config", "mm_projector_type"))


def convert_hf_to_gguf(
    model_dir: Path,
    model_slug: str,
    outtype: str = "bf16",
) -> ConversionArtifacts:
    if not model_dir.exists() or not model_dir.is_dir():
        raise PipelineError(f"Upstream model directory not found: {model_dir}")

    adapter = LlamaCppAdapter()
    adapter.ensure_built()

    work_dir = settings.data_dir / "interim" / model_slug
    work_dir.mkdir(parents=True, exist_ok=True)

    base_out = work_dir / f"{model_slug}-{outtype.upper()}.gguf"
    base_gguf = adapter.convert_to_gguf(model_dir=model_dir, out_file=base_out, outtype=outtype)

    mmproj_gguf: Path | None = None
    if _has_multimodal_projector(model_dir):
        mmproj_out = work_dir / f"mmproj-{model_slug}-F16.gguf"
        mmproj_gguf = adapter.convert_mmproj(
            model_dir=model_dir,
            out_file=mmproj_out,
            outtype="f16",
        )

    logger.info(
        "conversion_completed",
        base_gguf=str(base_gguf),
        mmproj_gguf=str(mmproj_gguf) if mmproj_gguf else None,
    )
    return ConversionArtifacts(base_gguf=base_gguf, mmproj_gguf=mmproj_gguf)
