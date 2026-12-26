import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from gguf_mlops_factory.core.config import settings
from gguf_mlops_factory.core.exceptions import PipelineError
from gguf_mlops_factory.core.fs import (
    atomic_write_bytes,
    validate_contained_file,
    validate_slug,
)
from gguf_mlops_factory.core.logging import logger


def _read_json_safe(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (json.JSONDecodeError, OSError):
        return {}


def _detect_chat_wrapper(tokenizer_cfg: dict[str, Any]) -> tuple[str, str, str]:
    """Detect native model chat framing from tokenizer_config.json."""
    template = str(tokenizer_cfg.get("chat_template", ""))
    bos = str(tokenizer_cfg.get("bos_token") or "")
    eos = str(tokenizer_cfg.get("eos_token") or "")

    if "<|im_start|>" in template and "<|im_end|>" in template:
        return (
            "<|im_start|>system\n{system}<|im_end|>\n"
            "<|im_start|>user\n{user}<|im_end|>\n"
            "<|im_start|>assistant\n{assistant}<|im_end|>",
            "<|im_start|>",
            "<|im_end|>",
        )
    if "<|start_header_id|>" in template and "<|eot_id|>" in template:
        return (
            f"{bos}<|start_header_id|>system<|end_header_id|>\n\n{{system}}<|eot_id|>"
            "<|start_header_id|>user<|end_header_id|>\n\n{user}<|eot_id|>"
            "<|start_header_id|>assistant<|end_header_id|>\n\n{assistant}<|eot_id|>",
            "<|start_header_id|>",
            "<|eot_id|>",
        )
    if "[INST]" in template and "[/INST]" in template:
        return (
            f"{bos}[INST] <<SYS>>\n{{system}}\n<</SYS>>\n\n{{user}} [/INST] {{assistant}}{eos}",
            "[INST]",
            "[/INST]",
        )
    return (
        f"{bos}System: {{system}}\nUser: {{user}}\nAssistant: {{assistant}}{eos}",
        bos or "User:",
        eos or "\n",
    )


def _extract_model_specs(
    model_dir: Path,
    config_data: dict[str, Any],
    gen_data: dict[str, Any],
    tok_data: dict[str, Any],
) -> list[str]:
    blocks: list[str] = []
    arch_list = config_data.get("architectures") or ["UnknownArchitecture"]
    arch = str(arch_list[0]) if isinstance(arch_list, list) and arch_list else str(arch_list)
    model_type = str(config_data.get("model_type", "unknown"))

    spec_summary = {
        "model_directory": model_dir.name,
        "architecture": arch,
        "model_type": model_type,
        "hidden_size": config_data.get("hidden_size"),
        "num_hidden_layers": config_data.get("num_hidden_layers"),
        "num_attention_heads": config_data.get("num_attention_heads"),
        "num_key_value_heads": config_data.get("num_key_value_heads"),
        "intermediate_size": config_data.get("intermediate_size"),
        "vocab_size": config_data.get("vocab_size"),
        "max_position_embeddings": config_data.get("max_position_embeddings"),
        "rope_theta": config_data.get("rope_theta"),
        "torch_dtype": config_data.get("torch_dtype"),
        "multimodal": any(
            k in config_data for k in ("vision_config", "audio_config", "mm_projector_type")
        ),
        "generation_defaults": {
            "temperature": gen_data.get("temperature"),
            "top_p": gen_data.get("top_p"),
            "top_k": gen_data.get("top_k"),
            "eos_token_id": gen_data.get("eos_token_id"),
        },
        "special_tokens": {
            "bos_token": tok_data.get("bos_token"),
            "eos_token": tok_data.get("eos_token"),
            "pad_token": tok_data.get("pad_token"),
        },
    }
    blocks.append(json.dumps(spec_summary, indent=2, ensure_ascii=False))

    readme_path = model_dir / "README.md"
    if readme_path.exists():
        raw_readme = readme_path.read_text(encoding="utf-8", errors="ignore")
        cleaned = re.sub(r"^---\s*\n.*?\n---\s*\n", "", raw_readme, flags=re.DOTALL)
        sections = [s.strip() for s in re.split(r"\n(?=#{1,3}\s+)", cleaned) if len(s.strip()) > 80]
        blocks.extend(sections[:12])

    return blocks


@dataclass(frozen=True)
class PreparedCalibrationCorpus:
    """A captured corpus whose exact bytes will be passed to llama-imatrix."""

    content: bytes
    source: Literal["external", "synthetic"]

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.content).hexdigest()


def prepare_calibration_corpus(
    model_dir: Path,
    model_slug: str = "default",
    extra_blocks: list[str] | None = None,
    min_chars: int = 24576,
    external_corpus_path: Path | None = None,
) -> PreparedCalibrationCorpus:
    """Render or capture calibration bytes before assigning a run fingerprint."""
    try:
        model_slug = validate_slug(model_slug, label="model_slug")
    except ValueError as exc:
        raise PipelineError(str(exc)) from exc

    if not model_dir.exists() or not model_dir.is_dir():
        raise PipelineError(f"Model directory not found for calibration: {model_dir}")

    if external_corpus_path is not None:
        try:
            validated_corpus = validate_contained_file(
                external_corpus_path,
                allowed_roots=(settings.data_dir, settings.GGUF_FACTORY_ROOT),
                label="external_corpus_path",
            )
            content = validated_corpus.read_bytes()
            if not content.decode("utf-8").strip():
                raise PipelineError(f"External calibration corpus is empty: {validated_corpus}")
        except (ValueError, OSError) as exc:
            raise PipelineError(f"Could not read external calibration corpus: {exc}") from exc
        return PreparedCalibrationCorpus(content=content, source="external")

    logger.warning(
        "calibration_corpus_synthetic_fallback",
        model_slug=model_slug,
        hint=(
            "Provide external_corpus_path with a real diverse dataset (e.g. wikitext-2) "
            "for representative imatrix calibration, especially on hybrid models."
        ),
    )

    config_data = _read_json_safe(model_dir / "config.json")
    gen_data = _read_json_safe(model_dir / "generation_config.json")
    tok_data = _read_json_safe(model_dir / "tokenizer_config.json")

    wrapper, start_tag, end_tag = _detect_chat_wrapper(tok_data)
    official_blocks = _extract_model_specs(model_dir, config_data, gen_data, tok_data)

    arch_name = str((config_data.get("architectures") or ["Transformer"])[0])
    hidden_size = int(config_data.get("hidden_size") or 2048)
    num_layers = int(config_data.get("num_hidden_layers") or 24)
    vocab_size = int(config_data.get("vocab_size") or 32000)

    samples: list[str] = []
    for idx, doc_block in enumerate(official_blocks):
        user_prompt = (
            f"Analyze official specification section #{idx + 1} for {model_slug}:\n{doc_block}"
        )
        samples.append(
            wrapper.format(
                system=(
                    f"You are {model_slug} ({arch_name}, {num_layers} layers, "
                    f"hidden_size={hidden_size}). Follow official documentation strictly."
                ),
                user=user_prompt,
                assistant=(
                    f"Verified technical specification #{idx + 1} for {arch_name} "
                    f"(vocab_size={vocab_size}, layers={num_layers}):\n{doc_block}"
                ),
            )
        )

    domain_turns: list[tuple[str, str]] = [
        (
            "Write a deterministic SHA-256 verification function in Python 3.13 with strict types.",
            (
                "```python\n"
                "import hashlib\n"
                "from pathlib import Path\n\n"
                "def compute_sha256(path: Path) -> str:\n"
                "    digest = hashlib.sha256()\n"
                "    with path.open('rb') as stream:\n"
                "        for chunk in iter(lambda: stream.read(65536), b''):\n"
                "            digest.update(chunk)\n"
                "    return digest.hexdigest()\n"
                "```"
            ),
        ),
        (
            f"Compute exact KV cache and weight memory footprint for {arch_name} on 12288 MB VRAM.",
            (
                f"Architecture {arch_name} has {num_layers} layers and hidden_size={hidden_size}. "
                f"With 12288 MB total VRAM, reserving 1024 MB for KV cache and 7680 MB for weights "
                f"leaves 12288 - 1024 - 7680 = 3584 MB of free compute headroom."
            ),
        ),
        (
            "Emit a strict JSON tool call verifying quantization parameters for CUDA sm_86.",
            json.dumps(
                {
                    "tool": "quantize_gguf",
                    "arguments": {
                        "model_slug": model_slug,
                        "architecture": arch_name,
                        "cuda_arch": "sm_86",
                        "quant_type": "Q4_K_M",
                        "use_imatrix": True,
                    },
                },
                indent=2,
            ),
        ),
        (
            "Explique tecnicamente como a matriz de importância (imatrix) preserva a precisão.",
            (
                "A matriz de importância (imatrix) registra a variância das ativações de entrada "
                "nas projeções lineares (q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, "
                "down_proj) durante a calibração para alocar maior resolução nos pesos críticos."
            ),
        ),
    ]

    for user_msg, assistant_msg in domain_turns:
        samples.append(
            wrapper.format(
                system=f"You are {model_slug}. Provide exact technical answers.",
                user=user_msg,
                assistant=assistant_msg,
            )
        )

    if extra_blocks:
        for extra in extra_blocks:
            cleaned_extra = extra.strip()
            if cleaned_extra:
                samples.append(
                    wrapper.format(
                        system=f"You are {model_slug}.",
                        user="Process domain calibration block.",
                        assistant=cleaned_extra,
                    )
                )

    expanded: list[str] = []
    total_len = 0
    cycle = 0
    while total_len < min_chars:
        for item in samples:
            entry = item if cycle == 0 else f"[Calibration Pass {cycle}]\n{item}"
            expanded.append(entry)
            total_len += len(entry) + 8
            if total_len >= min_chars:
                break
        cycle += 1

    corpus_text = "\n\n---\n\n".join(expanded) + "\n"
    logger.info(
        "calibration_corpus_prepared",
        model_slug=model_slug,
        architecture=arch_name,
        chat_start_tag=start_tag,
        chat_end_tag=end_tag,
        block_count=len(expanded),
    )
    return PreparedCalibrationCorpus(content=corpus_text.encode("utf-8"), source="synthetic")


def materialize_calibration_corpus(
    corpus: PreparedCalibrationCorpus, model_slug: str, *, workspace_dir: Path | None = None
) -> Path:
    """Write the exact captured corpus bytes to the calibration directory."""
    try:
        model_slug = validate_slug(model_slug, label="model_slug")
    except ValueError as exc:
        raise PipelineError(str(exc)) from exc
    cal_dir = (
        workspace_dir / "calibration"
        if workspace_dir is not None
        else settings.data_dir / "calibration"
    )
    corpus_path = cal_dir / f"{model_slug}_calibration.txt"
    try:
        atomic_write_bytes(corpus_path, corpus.content)
    except OSError as exc:
        raise PipelineError(f"Could not write calibration corpus: {exc}") from exc
    logger.info(
        "calibration_corpus_built",
        corpus_path=str(corpus_path),
        model_slug=model_slug,
        source=corpus.source,
        sha256=corpus.sha256,
        bytes_written=len(corpus.content),
    )
    return corpus_path


def build_calibration_corpus(
    model_dir: Path,
    model_slug: str = "default",
    extra_blocks: list[str] | None = None,
    min_chars: int = 24576,
    external_corpus_path: Path | None = None,
    *,
    workspace_dir: Path | None = None,
) -> Path:
    corpus = prepare_calibration_corpus(
        model_dir, model_slug, extra_blocks, min_chars, external_corpus_path
    )
    return materialize_calibration_corpus(corpus, model_slug, workspace_dir=workspace_dir)
