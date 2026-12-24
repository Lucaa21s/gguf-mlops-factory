from pathlib import Path

from gguf_mlops_factory.core.config import settings
from gguf_mlops_factory.core.logging import logger

DEFAULT_CALIBRATION_BLOCKS: tuple[str, ...] = (
    # Anchor & instruction following
    "You are an exact, deterministic engineering assistant. Follow constraints strictly.",
    # Systems & Python 3.15 / PowerShell reasoning
    (
        "def compute_sha256(path: Path) -> str:\n"
        "    import hashlib\n"
        "    h = hashlib.sha256()\n"
        "    with path.open('rb') as f:\n"
        "        for chunk in iter(lambda: f.read(65536), b''):\n"
        "            h.update(chunk)\n"
        "    return h.hexdigest()\n"
    ),
    # Structured JSON & schema adherence
    '{"schema_version": "1.0", "status": "verified", "architecture": "sm_86", "quant": "Q4_K_M"}',
    # Mathematical & logical chain-of-thought
    (
        "Problem: A GPU has 12288 MB of VRAM. If KV cache uses 1024 MB and model weights use "
        "7680 MB, remaining free VRAM is 12288 - 1024 - 7680 = 3584 MB."
    ),
    # Multilingual technical synthesis (English + Portuguese)
    (
        "A quantização guiada por matriz de importância (imatrix) preserva os pesos críticos "
        "das camadas de atenção e projeção MLP sob restrições severas de largura de banda."
    ),
)


def build_calibration_corpus(
    model_slug: str = "default",
    extra_blocks: list[str] | None = None,
) -> Path:
    cal_dir = settings.data_dir / "calibration"
    cal_dir.mkdir(parents=True, exist_ok=True)
    corpus_path = cal_dir / f"{model_slug}_calibration.txt"

    blocks = list(DEFAULT_CALIBRATION_BLOCKS)
    if extra_blocks:
        blocks.extend(block.strip() for block in extra_blocks if block.strip())

    corpus_text = "\n\n---\n\n".join(blocks) + "\n"
    corpus_path.write_text(corpus_text, encoding="utf-8")

    logger.info(
        "calibration_corpus_built",
        corpus_path=str(corpus_path),
        block_count=len(blocks),
        bytes_written=corpus_path.stat().st_size,
    )
    return corpus_path
