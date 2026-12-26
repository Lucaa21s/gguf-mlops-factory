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


@dataclass(frozen=True)
class ConversionOptions:
    use_temp_file: bool = True
    fp8_as_q8: bool = False
    fuse_qkv: bool = False
    fuse_gate_up_exps: bool = False
    target_model_dir: Path | None = None
    sentence_transformers_dense: bool = False
    split_max_size: str | None = None
    metadata_path: Path | None = None
    no_mtp: bool = False
    no_ple: bool = False
    dry_run: bool = False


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
    options: ConversionOptions | None = None,
    *,
    workspace_dir: Path | None = None,
    toolchain: LlamaCppAdapter | None = None,
) -> ConversionArtifacts:
    if not model_dir.exists() or not model_dir.is_dir():
        raise PipelineError(f"Upstream model directory not found: {model_dir}")

    opts = options if options is not None else ConversionOptions()
    adapter = toolchain if toolchain is not None else LlamaCppAdapter()
    if toolchain is None:
        adapter.ensure_built()
    else:
        adapter.get_build_identity()

    work_dir = (
        workspace_dir / "interim"
        if workspace_dir is not None
        else settings.data_dir / "interim" / model_slug
    )
    work_dir.mkdir(parents=True, exist_ok=True)

    base_out = work_dir / f"{model_slug}-{outtype.upper()}.gguf"
    base_gguf = adapter.convert_to_gguf(
        model_dir=model_dir,
        out_file=base_out,
        outtype=outtype,
        use_temp_file=opts.use_temp_file,
        fp8_as_q8=opts.fp8_as_q8,
        fuse_qkv=opts.fuse_qkv,
        fuse_gate_up_exps=opts.fuse_gate_up_exps,
        target_model_dir=opts.target_model_dir,
        sentence_transformers_dense=opts.sentence_transformers_dense,
        split_max_size=opts.split_max_size,
        metadata_path=opts.metadata_path,
        no_mtp=opts.no_mtp,
        no_ple=opts.no_ple,
        dry_run=opts.dry_run,
    )

    mmproj_gguf: Path | None = None
    if _has_multimodal_projector(model_dir):
        mmproj_out = work_dir / f"mmproj-{model_slug}-F16.gguf"
        mmproj_gguf = adapter.convert_mmproj(
            model_dir=model_dir,
            out_file=mmproj_out,
            outtype="f16",
            use_temp_file=opts.use_temp_file,
            dry_run=opts.dry_run,
        )

    logger.info(
        "conversion_completed",
        base_gguf=str(base_gguf),
        mmproj_gguf=str(mmproj_gguf) if mmproj_gguf else None,
    )
    return ConversionArtifacts(base_gguf=base_gguf, mmproj_gguf=mmproj_gguf)