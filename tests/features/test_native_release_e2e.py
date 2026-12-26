"""Explicitly opted-in native acquisition-to-quality-gate test; no remote publishing."""

import json
import os
import shutil
from pathlib import Path

import pytest

from gguf_mlops_factory.core.config import settings
from gguf_mlops_factory.core.fs import compute_file_sha256, validate_commit_sha
from gguf_mlops_factory.core.release import verify_release_bundle
from gguf_mlops_factory.evolution.benchmark import run_empirical_benchmark
from gguf_mlops_factory.features.orchestrator import PipelineConfig, PipelineOrchestrator
from gguf_mlops_factory.features.quality import evaluate_quant_quality
from gguf_mlops_factory.features.release_gate import GatePolicy, gate_release
from gguf_mlops_factory.registry import RegistryStore


@pytest.mark.hardware
def test_native_pinned_pipeline_quality_and_benchmark(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    if os.environ.get("GGUF_NATIVE_E2E") != "1":
        pytest.skip(
            "Set GGUF_NATIVE_E2E=1 and supply pinned model/toolchain and independent corpora."
        )
    required = (
        "GGUF_E2E_REPO_ID", "GGUF_E2E_MODEL_REVISION", "GGUF_E2E_LLAMA_COMMIT",
        "GGUF_E2E_CALIBRATION_FILE", "GGUF_E2E_EVAL_FILE",
    )
    if missing := [name for name in required if not os.environ.get(name)]:
        pytest.fail(f"Missing native E2E configuration: {', '.join(missing)}")
    monkeypatch.setattr(settings, "GGUF_FACTORY_ROOT", tmp_path)
    monkeypatch.setattr(
        settings, "LLAMA_CPP_COMMIT",
        validate_commit_sha(os.environ["GGUF_E2E_LLAMA_COMMIT"]),
    )
    calibration = tmp_path / "calibration.txt"
    corpus = tmp_path / "evaluation.txt"
    shutil.copyfile(os.environ["GGUF_E2E_CALIBRATION_FILE"], calibration)
    shutil.copyfile(os.environ["GGUF_E2E_EVAL_FILE"], corpus)
    assert compute_file_sha256(calibration) != compute_file_sha256(corpus)
    bundle = PipelineOrchestrator(PipelineConfig(
        repo_id=os.environ["GGUF_E2E_REPO_ID"], model_slug="native-e2e",
        revision=validate_commit_sha(os.environ["GGUF_E2E_MODEL_REVISION"]),
        quant_types=["Q4_K_M"], external_corpus_path=calibration, use_imatrix=True,
    )).run()
    manifest = verify_release_bundle(bundle)
    state_path = settings.data_dir / "state" / "native-e2e.json"
    state = json.loads(state_path.read_text(encoding="utf-8"))
    baseline = Path(state["base_gguf"])
    quant = bundle / "native-e2e-Q4_K_M.gguf"
    evaluate_quant_quality(baseline, quant, corpus, "native-e2e", "Q4_K_M")
    entries = run_empirical_benchmark(quant, "native-e2e", "Q4_K_M", depths=(0,))
    assert len(entries) == 1 and entries[0]["pp_tok_s"] > 0 and entries[0]["tg_tok_s"] > 0
    registry = RegistryStore(settings.data_dir / "registry.sqlite3")
    policy = GatePolicy(
        eval_file_sha256=compute_file_sha256(corpus), cpu_threads=settings.CPU_THREADS,
        max_mean_kld=float(os.environ.get("GGUF_E2E_MAX_KLD", "0.10")),
        min_same_top_p_pct=float(os.environ.get("GGUF_E2E_MIN_TOP_P", "90")),
    )
    result = gate_release(bundle, registry, policy)
    assert result["build_id"] == manifest.build_id
    assert result["status"] == "pass", result
    assert registry.inspect_manifest(manifest) == "registered"
