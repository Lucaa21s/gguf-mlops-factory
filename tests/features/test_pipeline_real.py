import json
from pathlib import Path

import pytest

from gguf_mlops_factory.core.config import settings
from gguf_mlops_factory.evolution.distiller import distill_lesson_to_agents, distill_skill_module
from gguf_mlops_factory.features.calibration import build_calibration_corpus
from gguf_mlops_factory.features.preflight import run_preflight
from gguf_mlops_factory.features.publisher import package_and_publish


def test_preflight_real() -> None:
    report = run_preflight(enforce_ram_guard=False)
    assert report.toolchain_ready is True
    assert report.gpu["total_vram_mb"] > 0
    assert report.host["total_memory_gb"] > 0


def test_calibration_and_packaging_real(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "GGUF_FACTORY_ROOT", tmp_path)

    corpus = build_calibration_corpus(
        model_slug="unit-smoke",
        extra_blocks=["Custom domain verification anchor block."],
    )
    assert corpus.exists()
    content = corpus.read_text(encoding="utf-8")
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
