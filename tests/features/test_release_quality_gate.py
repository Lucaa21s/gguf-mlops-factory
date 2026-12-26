"""Portable integration of real packaging, hash verification, Registry and quality gate."""

import json
import os
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from typer.testing import CliRunner

from gguf_mlops_factory.cli import app
from gguf_mlops_factory.core.config import settings
from gguf_mlops_factory.core.contracts import (
    CalibrationIdentity,
    ImatrixRecipe,
    NativeFileDigest,
    ParentArtifactRef,
    ToolchainBuildIdentity,
)
from gguf_mlops_factory.core.exceptions import AdapterError, PipelineError
from gguf_mlops_factory.core.fs import compute_file_sha256
from gguf_mlops_factory.core.locking import FileLease
from gguf_mlops_factory.core.release import verify_release_bundle
from gguf_mlops_factory.features.publisher import package_and_publish
from gguf_mlops_factory.features.quality import (
    compute_eval_fingerprint,
    evaluate_quant_quality,
    parse_perplexity_output,
)
from gguf_mlops_factory.features.release_gate import GatePolicy, check_release_quality, gate_release
from gguf_mlops_factory.registry import RegistryStore

_VALID_METRICS = "Mean PPL(Q): 7.4\nMean KLD: 2.5e-2\nSame top p: 97.5 %"


@dataclass
class Scenario:
    bundle: Path
    baseline: Path
    corpus: Path
    identity: ToolchainBuildIdentity
    registry: RegistryStore
    adapter: MagicMock
    calibration_sha: str

    @property
    def policy(self) -> GatePolicy:
        return GatePolicy(
            eval_file_sha256=compute_file_sha256(self.corpus), cpu_threads=settings.CPU_THREADS,
        )

    def evaluate(self, quant: str) -> None:
        evaluate_quant_quality(
            self.baseline, self.bundle / f"demo-{quant}.gguf", self.corpus,
            "demo", quant,
        )


@pytest.fixture
def scenario(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Scenario:
    monkeypatch.setattr(settings, "GGUF_FACTORY_ROOT", tmp_path)
    base = tmp_path / "base.gguf"
    base.write_bytes(b"GGUF-baseline")
    corpus = tmp_path / "eval.txt"
    corpus.write_text("Independent test corpus.", encoding="utf-8")
    cal = tmp_path / "calibration.txt"
    cal.write_text("Different calibration corpus.", encoding="utf-8")
    identity = ToolchainBuildIdentity(
        llama_cpp_commit="a" * 40, platform="test", machine="test",
        requested_generator="Ninja", generator="Ninja",
        cmake_definitions=(("CMAKE_CUDA_ARCHITECTURES", "86"),), cmake_version="test",
        cxx_compiler_id="test", cxx_compiler_version="test", cuda_compiler_id="test",
        cuda_compiler_version="test", cmake_cache_sha256="b" * 64,
        build_environment_sha256="c" * 64,
        files=(NativeFileDigest(path="bin/llama-perplexity", sha256="d" * 64, size_bytes=1),),
    )
    artifacts = [tmp_path / f"demo-{q}.gguf" for q in ("Q4_K_M", "Q8_0")]
    for path in artifacts:
        path.write_bytes(f"GGUF-{path.name}".encode())
    calibration_sha = compute_file_sha256(cal)
    bundle = package_and_publish(
        "demo", artifacts, repo_id="org/demo", model_revision="e" * 40,
        toolchain_build=identity,
        parent_artifacts=[
            ParentArtifactRef(
                role="base_gguf", filename=base.name, sha256=compute_file_sha256(base),
            )
        ],
        calibration=CalibrationIdentity(
            corpus_source="external", corpus_sha256=calibration_sha,
            corpus_size_bytes=cal.stat().st_size,
            imatrix_recipe=ImatrixRecipe(ctx_size=512, n_gpu_layers=1, cpu_threads=1),
        ),
    )
    adapter = MagicMock()
    adapter.get_build_identity.return_value = identity

    def run(**kwargs: Any) -> str:
        if "save_all_logits" in kwargs:
            kwargs["save_all_logits"].write_bytes(b"valid logits")
            return ""
        return _VALID_METRICS

    adapter.run_perplexity.side_effect = run
    monkeypatch.setattr("gguf_mlops_factory.features.quality.LlamaCppAdapter", lambda: adapter)
    return Scenario(
        bundle, base, corpus, identity,
        RegistryStore(settings.data_dir / "registry.sqlite3"), adapter, calibration_sha,
    )


def test_full_baseline_fingerprint_detects_same_size_and_mtime_middle_change(
    tmp_path: Path,
) -> None:
    base = tmp_path / "base.gguf"
    base.write_bytes(b"a" * (3 * 1024 * 1024))
    corpus = tmp_path / "eval.txt"
    corpus.write_text("test corpus", encoding="utf-8")
    stat = base.stat()
    before = compute_eval_fingerprint(base, corpus, 512, None)
    with base.open("r+b") as handle:
        handle.seek(1536 * 1024)
        handle.write(b"b")
    os.utime(base, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    assert compute_eval_fingerprint(base, corpus, 512, None) != before


def test_release_gate_requires_every_artifact_and_preserves_manifest(scenario: Scenario) -> None:
    manifest = verify_release_bundle(scenario.bundle)
    manifest_bytes = (scenario.bundle / "MANIFEST.json").read_bytes()
    scenario.evaluate("Q4_K_M")
    partial = check_release_quality(scenario.bundle, scenario.registry, scenario.policy)
    assert partial["status"] == "blocked"
    assert {x["reason"] for x in partial["artifacts"]} == {
        "quality_thresholds_met", "missing_matching_quality_evidence",
    }
    scenario.evaluate("Q8_0")
    with patch("gguf_mlops_factory.features.release_gate.HfHubAdapter") as hub:
        report = gate_release(
            scenario.bundle, scenario.registry, scenario.policy, publish_repo="org/delivery",
        )
        assert report["status"] == "pass"
        hub.return_value.upload_bundle.assert_called_once_with(
            scenario.bundle, "org/delivery", expected_build_id=manifest.build_id,
        )
    assert (scenario.bundle / "MANIFEST.json").read_bytes() == manifest_bytes
    assert verify_release_bundle(scenario.bundle).validation_status == "unvalidated"
    assert Path(report["report_path"]).is_file()
    assert scenario.registry.inspect_manifest(manifest) == "registered"
    # A baseline is reused across separate quantizations, with verified logits.
    assert scenario.adapter.run_perplexity.call_count == 3


def test_gate_blocks_publication_and_cli_returns_nonzero(scenario: Scenario) -> None:
    with patch("gguf_mlops_factory.features.release_gate.HfHubAdapter") as hub:
        report = gate_release(
            scenario.bundle, scenario.registry, scenario.policy, publish_repo="org/delivery",
        )
        assert report["status"] == "blocked"
        hub.assert_not_called()
    result = CliRunner().invoke(
        app, ["registry", "gate-release", str(scenario.bundle), "--eval-file", str(scenario.corpus)]
    )
    assert result.exit_code == 1
    assert "missing_matching_quality_evidence" in result.stdout


def test_latest_matching_failed_attempt_blocks_older_pass(scenario: Scenario) -> None:
    scenario.evaluate("Q4_K_M")
    scenario.evaluate("Q8_0")
    scenario.adapter.run_perplexity.side_effect = None
    scenario.adapter.run_perplexity.return_value = (
        "Mean PPL(Q): 8.1\nMean KLD: 0.3\nSame top p: 70 %"
    )
    scenario.evaluate("Q4_K_M")
    report = check_release_quality(scenario.bundle, scenario.registry, scenario.policy)
    assert report["status"] == "blocked"
    assert report["artifacts"][0]["reason"] == "quality_threshold_not_met"
    # A fresh matching observation is retained even when its numeric outcome repeats.
    scenario.adapter.run_perplexity.return_value = _VALID_METRICS
    scenario.evaluate("Q4_K_M")
    assert check_release_quality(scenario.bundle, scenario.registry, scenario.policy)["status"] == (
        "pass"
    )


def test_gate_rejects_wrong_context_corpus_and_calibration_overlap(scenario: Scenario) -> None:
    scenario.evaluate("Q4_K_M")
    scenario.evaluate("Q8_0")
    for policy in (
        scenario.policy.model_copy(update={"context_size": 1024}),
        scenario.policy.model_copy(update={"eval_file_sha256": "f" * 64}),
    ):
        result = check_release_quality(scenario.bundle, scenario.registry, policy)
        assert result["status"] == "blocked"
    with pytest.raises(PipelineError, match="calibration corpus"):
        check_release_quality(
            scenario.bundle, scenario.registry,
            scenario.policy.model_copy(update={"eval_file_sha256": scenario.calibration_sha}),
        )


def test_tampered_registry_measurement_cannot_pass(scenario: Scenario) -> None:
    scenario.evaluate("Q4_K_M")
    scenario.evaluate("Q8_0")
    with sqlite3.connect(scenario.registry.database_path) as connection:
        connection.execute("UPDATE evaluations SET mean_kld=0.001")
    report = check_release_quality(scenario.bundle, scenario.registry, scenario.policy)
    assert report["status"] == "blocked"
    assert all(row["reason"] == "invalid_quality_evidence" for row in report["artifacts"])


def test_invalid_logits_cache_is_rebuilt(scenario: Scenario) -> None:
    scenario.evaluate("Q4_K_M")
    logits = next((settings.data_dir / "evaluation-cache").glob("*/baseline.logits"))
    logits.write_bytes(b"stale logits")
    scenario.evaluate("Q8_0")
    assert logits.read_bytes() == b"valid logits"
    assert scenario.adapter.run_perplexity.call_count == 4


def test_native_failure_leaves_no_certified_cache_and_releases_lock(scenario: Scenario) -> None:
    original = scenario.adapter.run_perplexity.side_effect

    def fail(**kwargs: Any) -> str:
        kwargs["save_all_logits"].write_bytes(b"partial native output")
        raise AdapterError("simulated native timeout")

    scenario.adapter.run_perplexity.side_effect = fail
    with pytest.raises(AdapterError, match="timeout"):
        scenario.evaluate("Q4_K_M")
    assert not list((settings.data_dir / "evaluation-cache").glob("*/identity.json"))
    assert not list((settings.data_dir / "evaluation-cache").glob("*/baseline.logits"))
    scenario.adapter.run_perplexity.side_effect = original
    scenario.evaluate("Q4_K_M")
    assert scenario.adapter.run_perplexity.call_count == 3


def test_input_mutation_aborts_evaluation_before_registry_write(scenario: Scenario) -> None:
    original = scenario.adapter.run_perplexity.side_effect

    def mutate(**kwargs: Any) -> str:
        if "kl_divergence_base" in kwargs:
            scenario.corpus.write_text("changed during evaluation", encoding="utf-8")
        return str(original(**kwargs))

    scenario.adapter.run_perplexity.side_effect = mutate
    with pytest.raises(PipelineError, match="input changed"):
        scenario.evaluate("Q4_K_M")
    manifest = verify_release_bundle(scenario.bundle)
    assert not scenario.registry.list_build_evaluations(manifest.build_id)


def test_native_evaluation_respects_pipeline_lock(scenario: Scenario) -> None:
    with (
        FileLease(settings.data_dir / "pipeline.lock"),
        pytest.raises(PipelineError, match="already active"),
    ):
        scenario.evaluate("Q4_K_M")
    scenario.adapter.run_perplexity.assert_not_called()


def test_missing_metrics_remain_unknown_and_cannot_pass(scenario: Scenario) -> None:
    scenario.evaluate("Q4_K_M")
    scenario.adapter.run_perplexity.side_effect = None
    scenario.adapter.run_perplexity.return_value = "Mean PPL(Q): 8.0\nMean KLD: 0.01"
    scenario.evaluate("Q8_0")
    result = check_release_quality(scenario.bundle, scenario.registry, scenario.policy)
    assert result["status"] == "blocked"
    assert result["artifacts"][1]["reason"] == "incomplete_quality_metrics"
    history = json.loads((settings.evals_dir / "quality.json").read_text(encoding="utf-8"))
    assert history[-1]["status"] == "unknown"


def test_gate_rejects_physical_artifact_tampering(scenario: Scenario) -> None:
    scenario.evaluate("Q4_K_M")
    scenario.evaluate("Q8_0")
    (scenario.bundle / "demo-Q8_0.gguf").write_bytes(b"tampered")
    with pytest.raises(PipelineError, match="Release verification failed"):
        check_release_quality(scenario.bundle, scenario.registry, scenario.policy)



def test_quality_parser_prefers_quantized_metric_and_rejects_invalid_final_value() -> None:
    output = "Final estimate: PPL = 7.5\nMean PPL(Q): nan\nMean KLD: 1e-2\nSame top p: 101 %"
    assert parse_perplexity_output(output) == (None, 0.01, None)
