import json
from pathlib import Path

import pytest

from gguf_mlops_factory.core.config import settings
from gguf_mlops_factory.evolution.distiller import distill_lesson_to_agents, distill_skill_module
from gguf_mlops_factory.features.calibration import build_calibration_corpus
from gguf_mlops_factory.features.preflight import run_preflight
from gguf_mlops_factory.features.publisher import package_and_publish


@pytest.mark.hardware
def test_preflight_real() -> None:
    report = run_preflight(enforce_ram_guard=False)
    assert report.toolchain_ready is True
    assert report.gpu["total_vram_mb"] > 0
    assert report.host["total_memory_gb"] > 0


def test_calibration_and_packaging_real(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "GGUF_FACTORY_ROOT", tmp_path)

    model_dir = tmp_path / "upstream_model"
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["Qwen2ForCausalLM"],
                "model_type": "qwen2",
                "hidden_size": 896,
                "num_hidden_layers": 24,
                "vocab_size": 151936,
            }
        ),
        encoding="utf-8",
    )
    (model_dir / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "bos_token": "<|endoftext|>",
                "eos_token": "<|im_end|>",
                "chat_template": (
                    "{% for m in messages %}<|im_start|>{{ m.role }}\n"
                    "{{ m.content }}<|im_end|>{% endfor %}"
                ),
            }
        ),
        encoding="utf-8",
    )
    (model_dir / "README.md").write_text(
        "# Official Model Card\n\n## Architecture Details\n"
        "This model uses Grouped-Query Attention (GQA) with SwiGLU activation and RoPE embeddings "
        "optimized for long-context deterministic reasoning and code synthesis.",
        encoding="utf-8",
    )

    corpus = build_calibration_corpus(
        model_dir=model_dir,
        model_slug="unit-smoke",
        extra_blocks=["Custom domain verification anchor block."],
    )
    assert corpus.exists()
    content = corpus.read_text(encoding="utf-8")
    assert len(content) >= 24576
    assert "<|im_start|>system" in content
    assert "Qwen2ForCausalLM" in content
    assert "Grouped-Query Attention (GQA)" in content
    assert "Custom domain verification anchor block." in content

    fake_gguf = tmp_path / "unit-smoke-Q4_K_M.gguf"
    fake_gguf.write_bytes(b"GGUF\x03\x00\x00\x00real_bytes")

    bundle = package_and_publish(
        model_slug="unit-smoke",
        artifacts=[fake_gguf],
        hf_repo_id=None,
    )
    manifest_file = bundle / "SHA256SUMS.json"
    assert manifest_file.exists()

    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    assert manifest["model_slug"] == "unit-smoke"
    assert "unit-smoke-Q4_K_M.gguf" in manifest["files"]
    assert len(manifest["files"]["unit-smoke-Q4_K_M.gguf"]["sha256"]) == 64


def test_self_evolution_distiller_real(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "GGUF_FACTORY_ROOT", tmp_path)

    agents_path = distill_lesson_to_agents(
        rule_title="SM86 CUDA Architecture Pinning",
        rule_body="Always pass -DCMAKE_CUDA_ARCHITECTURES=86 on RTX 3060.",
    )
    assert agents_path.exists()
    assert "SM86 CUDA Architecture Pinning" in agents_path.read_text(encoding="utf-8")

    skill_path = distill_skill_module(
        skill_slug="cuda-sm86-build",
        description="Build llama.cpp targeting RTX 3060 Ampere sm_86",
        instructions="Run cmake -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86.",
    )
    assert skill_path.exists()
    assert "name: cuda-sm86-build" in skill_path.read_text(encoding="utf-8")
