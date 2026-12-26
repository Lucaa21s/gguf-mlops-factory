import hashlib
import json
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from pydantic import ValidationError

from gguf_mlops_factory.adapters.llama_cpp import LlamaCppAdapter
from gguf_mlops_factory.adapters.telemetry import SystemTelemetryAdapter
from gguf_mlops_factory.adapters.upstream_integrity import (
    VerifiedSnapshot,
    parse_hub_files,
    verify_downloaded_snapshot,
)
from gguf_mlops_factory.core.config import settings
from gguf_mlops_factory.core.contracts import (
    ArtifactManifest,
    CalibrationIdentity,
    ImatrixRecipe,
    NativeFileDigest,
    ToolchainBuildIdentity,
    UpstreamSnapshotIdentity,
)
from gguf_mlops_factory.core.exceptions import AdapterError, PipelineError
from gguf_mlops_factory.core.fs import compute_file_sha256
from gguf_mlops_factory.features.calibration import (
    materialize_calibration_corpus,
    prepare_calibration_corpus,
)
from gguf_mlops_factory.features.imatrix import select_imatrix_recipe
from gguf_mlops_factory.features.orchestrator import (
    PipelineConfig,
    PipelineOrchestrator,
    compute_run_fingerprint,
)
from gguf_mlops_factory.features.publisher import package_and_publish
from gguf_mlops_factory.features.quality import compute_eval_fingerprint

MODEL_SHA = "a" * 40
TOOLCHAIN_SHA = "c" * 40


def _snapshot_sibling(path: str, content: bytes, *, lfs: bool = False) -> SimpleNamespace:
    git_hash = hashlib.sha1(f"blob {len(content)}\0".encode() + content, usedforsecurity=False)
    return SimpleNamespace(
        rfilename=path,
        size=len(content),
        blob_id=git_hash.hexdigest(),
        lfs=SimpleNamespace(size=len(content), sha256=hashlib.sha256(content).hexdigest())
        if lfs else None,
    )


def _verified_fixture_snapshot(model_dir: Path) -> VerifiedSnapshot:
    siblings = [
        _snapshot_sibling(path.relative_to(model_dir).as_posix(), path.read_bytes())
        for path in model_dir.rglob("*") if path.is_file()
    ]
    return VerifiedSnapshot(
        directory=model_dir,
        identity=verify_downloaded_snapshot(
            model_dir, "org/model", MODEL_SHA, parse_hub_files(siblings)
        ),
    )


def _native_build() -> ToolchainBuildIdentity:
    return ToolchainBuildIdentity(
        llama_cpp_commit=TOOLCHAIN_SHA,
        platform="test",
        machine="test",
        requested_generator="Ninja",
        generator="Ninja",
        cmake_definitions=(("CMAKE_CUDA_ARCHITECTURES", "86"),),
        cmake_version="4.1.0",
        cxx_compiler_id="GNU",
        cxx_compiler_version="14.1",
        cuda_compiler_id="NVIDIA",
        cuda_compiler_version="12.8",
        cmake_cache_sha256="1" * 64,
        build_environment_sha256="2" * 64,
        files=(NativeFileDigest(path="bin/llama-quantize", sha256="3" * 64, size_bytes=1),),
    )


def test_fingerprint_tracks_native_build_identity() -> None:
    config = PipelineConfig(repo_id="org/model", model_slug="demo")
    identity = _native_build()
    changed = identity.model_copy(update={"cmake_cache_sha256": "4" * 64})
    first = compute_run_fingerprint(
        config, TOOLCHAIN_SHA, model_revision=MODEL_SHA, toolchain_build=identity
    )
    assert first != compute_run_fingerprint(
        config, TOOLCHAIN_SHA, model_revision=MODEL_SHA, toolchain_build=changed
    )
    assert first != compute_run_fingerprint(config, TOOLCHAIN_SHA, model_revision=MODEL_SHA)
    with pytest.raises(PipelineError, match="does not match"):
        compute_run_fingerprint(
            config, "d" * 40, model_revision=MODEL_SHA, toolchain_build=identity
        )


def test_eval_fingerprint_invalidates_logits_for_different_native_build(tmp_path: Path) -> None:
    baseline = tmp_path / "baseline.gguf"
    evaluation = tmp_path / "eval.txt"
    baseline.write_bytes(b"GGUF")
    evaluation.write_text("quality corpus", encoding="utf-8")
    first = compute_eval_fingerprint(
        baseline, evaluation, 512, None, toolchain_build_id="a" * 64
    )
    second = compute_eval_fingerprint(
        baseline, evaluation, 512, None, toolchain_build_id="b" * 64
    )
    assert first != second
    assert first != compute_eval_fingerprint(baseline, evaluation, 512, None)


def test_manifest_records_verified_native_build(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "GGUF_FACTORY_ROOT", tmp_path)
    artifact = tmp_path / "demo-Q8_0.gguf"
    artifact.write_bytes(b"GGUF")
    identity = _native_build()
    bundle = package_and_publish("demo", [artifact], toolchain_build=identity)
    manifest = ArtifactManifest.model_validate_json(
        (bundle / "MANIFEST.json").read_text(encoding="utf-8")
    )
    assert manifest.toolchain_versions.llama_cpp_commit == TOOLCHAIN_SHA
    assert manifest.toolchain_versions.llama_cpp_build_id == identity.build_id
    assert manifest.toolchain_versions.llama_cpp_build == identity
    assert manifest.toolchain_versions.cuda_arch == "86"


def test_fingerprint_uses_effective_configuration(tmp_path: Path) -> None:
    config = PipelineConfig(repo_id="org/model", model_slug="demo")
    canonical = compute_run_fingerprint(config, TOOLCHAIN_SHA, model_revision=MODEL_SHA)
    equivalent = replace(
        config,
        revision="v1",
        outtype=" BF16 ",
        quant_types=["q8_0", " Q4_K_M", "Q5_K_M", "Q8_0"],
    )
    assert compute_run_fingerprint(
        equivalent, TOOLCHAIN_SHA, model_revision=MODEL_SHA
    ) == canonical
    assert compute_run_fingerprint(
        config, TOOLCHAIN_SHA, model_revision="b" * 40
    ) != canonical
    assert compute_run_fingerprint(
        config, "d" * 40, model_revision=MODEL_SHA
    ) != canonical
    assert compute_run_fingerprint(
        replace(config, model_slug="other"), TOOLCHAIN_SHA, model_revision=MODEL_SHA
    ) != canonical

    corpus = tmp_path / "corpus.txt"
    corpus.write_text("original", encoding="utf-8")
    with_corpus = replace(config, external_corpus_path=corpus)
    original = compute_run_fingerprint(with_corpus, TOOLCHAIN_SHA, model_revision=MODEL_SHA)
    corpus.write_text("changed", encoding="utf-8")
    assert compute_run_fingerprint(
        with_corpus, TOOLCHAIN_SHA, model_revision=MODEL_SHA
    ) != original


def test_fingerprint_requires_immutable_revisions() -> None:
    config = PipelineConfig(repo_id="org/model", model_slug="demo")
    with pytest.raises(PipelineError, match="model revision"):
        compute_run_fingerprint(config, TOOLCHAIN_SHA)
    with pytest.raises(PipelineError, match="llama.cpp revision"):
        compute_run_fingerprint(config, None, model_revision=MODEL_SHA)
    with pytest.raises(PipelineError, match="At least one quantization type"):
        compute_run_fingerprint(
            replace(config, quant_types=[" "]), TOOLCHAIN_SHA, model_revision=MODEL_SHA
        )


def test_pipeline_isolates_revisions_and_revalidates_cached_artifacts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "GGUF_FACTORY_ROOT", tmp_path)
    monkeypatch.setattr(settings, "LLAMA_CPP_COMMIT", TOOLCHAIN_SHA)
    monkeypatch.setattr(
        "gguf_mlops_factory.features.orchestrator.run_preflight", MagicMock()
    )
    current_revision = [MODEL_SHA]

    def model_metadata(
        *, revision: str, files_metadata: bool = False, **_kwargs: object
    ) -> SimpleNamespace:
        if not files_metadata:
            return SimpleNamespace(sha=current_revision[0])
        return SimpleNamespace(
            sha=revision,
            siblings=[
                _snapshot_sibling("config.json", b"{}"),
                _snapshot_sibling("model.safetensors", revision.encode(), lfs=True),
            ],
        )

    model_info = MagicMock(side_effect=model_metadata)
    monkeypatch.setattr("huggingface_hub.HfApi.model_info", model_info)

    def download_snapshot(*, local_dir: Path, revision: str, **_kwargs: object) -> str:
        (local_dir / "config.json").write_text("{}", encoding="utf-8")
        (local_dir / "model.safetensors").write_bytes(revision.encode())
        return str(local_dir)

    download = MagicMock(side_effect=download_snapshot)
    monkeypatch.setattr("gguf_mlops_factory.adapters.hf_hub.snapshot_download", download)
    ensure_built = MagicMock(return_value=tmp_path / "toolchain")
    monkeypatch.setattr(LlamaCppAdapter, "ensure_built", ensure_built)
    identity = _native_build()
    verify = MagicMock(return_value=identity)
    monkeypatch.setattr(LlamaCppAdapter, "get_build_identity", verify)

    def convert(*, model_dir: Path, out_file: Path, **_kwargs: object) -> Path:
        out_file.write_bytes((model_dir / "model.safetensors").read_bytes())
        return out_file

    converter = MagicMock(side_effect=convert)
    monkeypatch.setattr(LlamaCppAdapter, "convert_to_gguf", converter)

    def quantize(*, input_gguf: Path, output_gguf: Path, **_kwargs: object) -> Path:
        output_gguf.write_bytes(input_gguf.read_bytes() + b"-quantized")
        return output_gguf

    quantizer = MagicMock(side_effect=quantize)
    monkeypatch.setattr(LlamaCppAdapter, "quantize", quantizer)
    publish = MagicMock(return_value=tmp_path / "release")
    monkeypatch.setattr("gguf_mlops_factory.features.orchestrator.package_and_publish", publish)

    select = MagicMock(side_effect=AssertionError("Imatrix must be disabled."))
    monkeypatch.setattr(
        "gguf_mlops_factory.features.orchestrator.select_imatrix_recipe", select
    )
    orchestrator = PipelineOrchestrator(
        PipelineConfig(
            repo_id="org/model",
            model_slug="demo",
            quant_types=["Q8_0"],
            use_imatrix=False,
        )
    )
    orchestrator.run()
    first = json.loads(orchestrator.state_file.read_text(encoding="utf-8"))
    first_base = Path(first["base_gguf"])
    first_quant = publish.call_args.kwargs["artifacts"][0]
    assert first["model_revision"] == MODEL_SHA
    assert "calibration_identity" not in first
    assert publish.call_args.kwargs["calibration"] is None
    assert first["llama_cpp_build_id"] == identity.build_id
    assert publish.call_args.kwargs["toolchain_build"] == identity
    assert first["requested_model_revision"] == "main"
    snapshot = UpstreamSnapshotIdentity.model_validate_json(first["upstream_snapshot"])
    assert snapshot.snapshot_id == first["upstream_snapshot_id"]
    assert snapshot.repo_id == "org/model"
    assert snapshot.revision == MODEL_SHA
    assert publish.call_args.kwargs["upstream_snapshot"] == snapshot
    assert publish.call_args.kwargs["model_revision"] == MODEL_SHA
    assert publish.call_args.kwargs["parent_artifacts"][0].sha256 == compute_file_sha256(first_base)
    assert ensure_built.call_args_list[0].kwargs["pin_commit"] == TOOLCHAIN_SHA
    assert download.call_args.kwargs["revision"] == MODEL_SHA

    orchestrator.run()
    assert converter.call_count == 1
    assert quantizer.call_count == 1
    first_base.write_bytes(b"corrupted")
    orchestrator.run()
    assert converter.call_count == 2
    assert quantizer.call_count == 2
    assert publish.call_args.kwargs["artifacts"][0] != first_quant
    assert first_base.read_bytes() == MODEL_SHA.encode()

    current_revision[0] = "b" * 40
    orchestrator.run()
    second = json.loads(orchestrator.state_file.read_text(encoding="utf-8"))
    second_base = Path(second["base_gguf"])
    second_quant = publish.call_args.kwargs["artifacts"][0]
    assert first["run_fingerprint"] != second["run_fingerprint"]
    assert second["model_revision"] == "b" * 40
    assert second["model_dir"] != first["model_dir"]
    assert second_base != first_base
    assert second_quant != first_quant
    assert first_base.read_bytes() == MODEL_SHA.encode()
    assert second_base.read_bytes() == ("b" * 40).encode()
    assert first_quant.read_bytes() == MODEL_SHA.encode() + b"-quantized"
    assert converter.call_count == 3

    # A new native build of the same source commit must not resume the previous run.
    verify.return_value = identity.model_copy(update={"cmake_cache_sha256": "4" * 64})
    orchestrator.run()
    third = json.loads(orchestrator.state_file.read_text(encoding="utf-8"))
    assert third["model_revision"] == second["model_revision"]
    assert third["llama_cpp_commit"] == second["llama_cpp_commit"]
    assert third["llama_cpp_build_id"] != second["llama_cpp_build_id"]
    assert third["run_fingerprint"] != second["run_fingerprint"]
    assert Path(third["base_gguf"]) != second_base
    assert converter.call_count == 4

    # Returning to an earlier fingerprint reuses its independent verified checkpoint.
    current_revision[0] = MODEL_SHA
    verify.return_value = identity
    orchestrator.run()
    resumed = json.loads(orchestrator.state_file.read_text(encoding="utf-8"))
    assert resumed["run_fingerprint"] == first["run_fingerprint"]
    assert converter.call_count == 4
    assert quantizer.call_count == 4



@pytest.mark.parametrize(
    ("free_vram_mb", "ctx_size", "n_gpu_layers"),
    [(5999, 256, 32), (6000, 512, 64), (9999, 512, 64), (10000, 1024, 99)],
)
def test_recipe_selects_effective_vram_tier(
    monkeypatch: pytest.MonkeyPatch, free_vram_mb: int, ctx_size: int, n_gpu_layers: int
) -> None:
    telemetry = MagicMock(return_value=({"free_vram_mb": free_vram_mb}, {}))
    monkeypatch.setattr(SystemTelemetryAdapter, "verify_headroom", telemetry)
    monkeypatch.setattr(settings, "CPU_THREADS", 7)
    recipe = select_imatrix_recipe(probe_chunks=10)
    assert recipe == ImatrixRecipe(ctx_size=ctx_size, n_gpu_layers=n_gpu_layers, cpu_threads=7)
    telemetry.assert_called_once_with(enforce_ram_guard=False)


def test_corpus_preserves_external_bytes_and_synthetic_is_content_addressed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "GGUF_FACTORY_ROOT", tmp_path)
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    source = tmp_path / "external.txt"
    content = "calibration corpus\r\nUnicode: café\n".encode()
    source.write_bytes(content)
    captured = prepare_calibration_corpus(model_dir, external_corpus_path=source)
    assert captured.source == "external"
    assert captured.sha256 == compute_file_sha256(source)
    source.write_bytes(b"changed after capture")
    output = materialize_calibration_corpus(captured, "demo")
    assert output.read_bytes() == content

    config_file = model_dir / "config.json"
    config_file.write_text('{"hidden_size":128}', encoding="utf-8")
    first = prepare_calibration_corpus(model_dir)
    assert first.source == "synthetic"
    assert first == prepare_calibration_corpus(model_dir)
    assert b"\r\n" not in first.content
    config_file.write_text('{"hidden_size":256}', encoding="utf-8")
    assert prepare_calibration_corpus(model_dir).sha256 != first.sha256


@pytest.mark.parametrize("content", [b"", b" \r\n", b"\xff"])
def test_invalid_external_corpus_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, content: bytes
) -> None:
    monkeypatch.setattr(settings, "GGUF_FACTORY_ROOT", tmp_path)
    source = tmp_path / "corpus.txt"
    source.write_bytes(content)
    with pytest.raises(PipelineError, match="calibration corpus"):
        prepare_calibration_corpus(tmp_path, external_corpus_path=source)


def test_fingerprint_tracks_corpus_and_effective_recipe() -> None:
    config = PipelineConfig(repo_id="org/model", model_slug="demo")
    identity = CalibrationIdentity(
        corpus_source="synthetic",
        corpus_sha256="a" * 64,
        corpus_size_bytes=100,
        imatrix_recipe=ImatrixRecipe(ctx_size=512, n_gpu_layers=64, cpu_threads=14),
    )

    def fingerprint(calibration: CalibrationIdentity) -> str:
        return compute_run_fingerprint(
            config, TOOLCHAIN_SHA, model_revision=MODEL_SHA,
            toolchain_build=_native_build(), calibration=calibration,
        )

    original = fingerprint(identity)
    assert original != fingerprint(identity.model_copy(update={"corpus_sha256": "b" * 64}))
    updates: list[dict[str, int | str | bool]] = [
        {"ctx_size": 1024}, {"n_gpu_layers": 32}, {"cpu_threads": 8},
        {"parse_special": False}, {"dkl_probe": True}, {"output_format": "dat"},
        {"chunks": 10}, {"no_ppl": True},
    ]
    for update in updates:
        changed_recipe = identity.imatrix_recipe.model_copy(update=update)
        changed = identity.model_copy(update={"imatrix_recipe": changed_recipe})
        assert original != fingerprint(changed)
    with pytest.raises(PipelineError, match="disabled imatrix"):
        compute_run_fingerprint(
            replace(config, use_imatrix=False), TOOLCHAIN_SHA,
            model_revision=MODEL_SHA, calibration=identity,
        )


def test_external_corpus_change_between_capture_and_fingerprint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "GGUF_FACTORY_ROOT", tmp_path)
    source = tmp_path / "corpus.txt"
    source.write_bytes(b"original")
    corpus = prepare_calibration_corpus(tmp_path, external_corpus_path=source)
    identity = CalibrationIdentity(
        corpus_source=corpus.source, corpus_sha256=corpus.sha256,
        corpus_size_bytes=len(corpus.content),
        imatrix_recipe=ImatrixRecipe(ctx_size=512, n_gpu_layers=64, cpu_threads=14),
    )
    source.write_bytes(b"changed")
    config = PipelineConfig(repo_id="org/model", model_slug="demo", external_corpus_path=source)
    with pytest.raises(PipelineError, match="changed after input capture"):
        compute_run_fingerprint(
            config, TOOLCHAIN_SHA, model_revision=MODEL_SHA, calibration=identity
        )


@dataclass
class CalibrationPipeline:
    orchestrator: PipelineOrchestrator
    model_dir: Path
    source: Path
    telemetry: MagicMock
    converter: MagicMock
    imatrix: MagicMock
    quantizer: MagicMock
    publish: MagicMock

    def state(self) -> dict[str, str]:
        return self.orchestrator._load_state()


@pytest.fixture
def calibrated_pipeline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> CalibrationPipeline:
    monkeypatch.setattr(settings, "GGUF_FACTORY_ROOT", tmp_path)
    monkeypatch.setattr(settings, "CPU_THREADS", 7)
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text('{"hidden_size":128}', encoding="utf-8")
    source = tmp_path / "corpus.txt"
    source.write_bytes(b"external calibration\r\n")
    monkeypatch.setattr("gguf_mlops_factory.features.orchestrator.run_preflight", MagicMock())
    monkeypatch.setattr(
        "gguf_mlops_factory.features.orchestrator.resolve_model_revision",
        MagicMock(return_value=MODEL_SHA),
    )
    monkeypatch.setattr(
        "gguf_mlops_factory.features.orchestrator.acquire_verified_model",
        MagicMock(side_effect=lambda **_kwargs: _verified_fixture_snapshot(model_dir)),
    )
    monkeypatch.setattr(LlamaCppAdapter, "ensure_built", MagicMock())
    monkeypatch.setattr(
        LlamaCppAdapter, "get_build_identity", MagicMock(return_value=_native_build())
    )
    telemetry = MagicMock(return_value=({"free_vram_mb": 11000}, {}))
    monkeypatch.setattr(SystemTelemetryAdapter, "verify_headroom", telemetry)

    def convert(*, out_file: Path, **_kwargs: object) -> Path:
        out_file.write_bytes(b"GGUF")
        return out_file

    def imatrix(*, out_imatrix: Path, calibration_file: Path, **_kwargs: object) -> Path:
        out_imatrix.write_bytes(b"imatrix:" + calibration_file.read_bytes())
        return out_imatrix

    def quantize(*, output_gguf: Path, imatrix_path: Path, **_kwargs: object) -> Path:
        output_gguf.write_bytes(b"GGUF:" + imatrix_path.read_bytes())
        return output_gguf

    converter = MagicMock(side_effect=convert)
    imatrix_mock = MagicMock(side_effect=imatrix)
    quantizer = MagicMock(side_effect=quantize)
    publish = MagicMock(return_value=tmp_path / "release")
    monkeypatch.setattr(LlamaCppAdapter, "convert_to_gguf", converter)
    monkeypatch.setattr(LlamaCppAdapter, "compute_imatrix", imatrix_mock)
    monkeypatch.setattr(LlamaCppAdapter, "quantize", quantizer)
    monkeypatch.setattr("gguf_mlops_factory.features.orchestrator.package_and_publish", publish)
    orchestrator = PipelineOrchestrator(
        PipelineConfig(
            repo_id="org/model", model_slug="demo", quant_types=["Q4_K_M"],
            external_corpus_path=source,
        )
    )
    return CalibrationPipeline(
        orchestrator, model_dir, source, telemetry, converter, imatrix_mock, quantizer, publish
    )


def test_pipeline_freezes_recipe_and_invalidates_only_on_effective_change(
    calibrated_pipeline: CalibrationPipeline,
) -> None:
    run = calibrated_pipeline
    run.orchestrator.run()
    state = run.state()
    calibration = CalibrationIdentity.model_validate_json(state["calibration_identity"])
    recipe = calibration.imatrix_recipe
    assert recipe.ctx_size == 1024
    assert recipe.n_gpu_layers == 99
    assert recipe.cpu_threads == 7
    assert calibration.corpus_sha256 == compute_file_sha256(run.source)
    assert Path(state["calibration_corpus"]).read_bytes() == run.source.read_bytes()
    assert run.imatrix.call_args.kwargs["ctx_size"] == recipe.ctx_size
    assert run.imatrix.call_args.kwargs["n_gpu_layers"] == recipe.n_gpu_layers
    assert run.imatrix.call_args.kwargs["cpu_threads"] == recipe.cpu_threads
    assert run.imatrix.call_args.kwargs["parse_special"] is recipe.parse_special
    assert run.publish.call_args.kwargs["calibration"] == calibration
    run.telemetry.assert_called_once_with(enforce_ram_guard=False)

    run.telemetry.return_value = ({"free_vram_mb": 10000}, {})
    run.orchestrator.run()
    assert run.state()["run_fingerprint"] == state["run_fingerprint"]
    assert run.imatrix.call_count == run.quantizer.call_count == 1

    run.telemetry.return_value = ({"free_vram_mb": 9999}, {})
    run.orchestrator.run()
    new_state = run.state()
    assert new_state["run_fingerprint"] != state["run_fingerprint"]
    assert new_state["imatrix_path"] != state["imatrix_path"]
    assert run.imatrix.call_count == run.quantizer.call_count == 2
    assert run.imatrix.call_args.kwargs["ctx_size"] == 512
    assert run.imatrix.call_args.kwargs["n_gpu_layers"] == 64
    assert run.telemetry.call_count == 3


def test_pipeline_rebuilds_corrupted_corpus_and_dependent_artifacts(
    calibrated_pipeline: CalibrationPipeline,
) -> None:
    run = calibrated_pipeline
    run.orchestrator.run()
    first = run.state()
    Path(first["calibration_corpus"]).write_bytes(b"corrupted")
    run.orchestrator.run()
    second = run.state()
    assert second["run_fingerprint"] == first["run_fingerprint"]
    assert Path(second["calibration_corpus"]).read_bytes() == run.source.read_bytes()
    assert second["imatrix_path"] != first["imatrix_path"]
    assert second["quantized_Q4_K_M"] != first["quantized_Q4_K_M"]
    assert run.converter.call_count == 1
    assert run.imatrix.call_count == run.quantizer.call_count == 2


def test_pipeline_fingerprints_synthetic_corpus_changes(
    calibrated_pipeline: CalibrationPipeline,
) -> None:
    run = calibrated_pipeline
    run.orchestrator = PipelineOrchestrator(
        replace(run.orchestrator.config, external_corpus_path=None)
    )
    run.orchestrator.run()
    first = run.state()
    (run.model_dir / "config.json").write_text('{"hidden_size":256}', encoding="utf-8")
    run.orchestrator.run()
    second = run.state()
    assert first["model_revision"] == second["model_revision"]
    assert first["calibration_corpus_sha256"] != second["calibration_corpus_sha256"]
    assert first["run_fingerprint"] != second["run_fingerprint"]
    assert run.imatrix.call_count == run.quantizer.call_count == 2


def test_pipeline_does_not_publish_if_imatrix_input_changes(
    calibrated_pipeline: CalibrationPipeline,
) -> None:
    run = calibrated_pipeline

    def modify_corpus(*, out_imatrix: Path, calibration_file: Path, **_kwargs: object) -> Path:
        calibration_file.write_bytes(b"changed during imatrix")
        out_imatrix.write_bytes(b"imatrix")
        return out_imatrix

    run.imatrix.side_effect = modify_corpus
    with pytest.raises(PipelineError, match="changed during imatrix"):
        run.orchestrator.run()
    run.quantizer.assert_not_called()
    run.publish.assert_not_called()
    assert "imatrix_path" not in run.state()


@pytest.mark.parametrize("empty_file", [False, True])
def test_pipeline_rejects_missing_or_empty_imatrix(
    calibrated_pipeline: CalibrationPipeline, empty_file: bool
) -> None:
    run = calibrated_pipeline

    def no_valid_output(*, out_imatrix: Path, **_kwargs: object) -> Path:
        if empty_file:
            out_imatrix.write_bytes(b"")
        return out_imatrix

    run.imatrix.side_effect = no_valid_output
    with pytest.raises(PipelineError, match="no valid output"):
        run.orchestrator.run()
    run.quantizer.assert_not_called()
    run.publish.assert_not_called()


def test_pipeline_rejects_changed_external_source_before_publication(
    calibrated_pipeline: CalibrationPipeline,
) -> None:
    run = calibrated_pipeline
    def change_source(*, output_gguf: Path, **_kwargs: object) -> Path:
        run.source.write_bytes(b"changed during quantization")
        output_gguf.write_bytes(b"GGUF")
        return output_gguf

    run.quantizer.side_effect = change_source
    with pytest.raises(PipelineError, match="changed after input capture"):
        run.orchestrator.run()
    run.publish.assert_not_called()


def test_manifest_persists_calibration_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "GGUF_FACTORY_ROOT", tmp_path)
    artifact = tmp_path / "demo-Q4_K_M.gguf"
    artifact.write_bytes(b"GGUF")
    identity = CalibrationIdentity(
        corpus_source="synthetic", corpus_sha256="a" * 64, corpus_size_bytes=100,
        imatrix_recipe=ImatrixRecipe(ctx_size=512, n_gpu_layers=64, cpu_threads=7),
    )
    bundle = package_and_publish("demo", [artifact], calibration=identity)
    manifest = ArtifactManifest.model_validate_json(
        (bundle / "MANIFEST.json").read_text(encoding="utf-8")
    )
    assert manifest.calibration == identity
    changed = identity.model_copy(update={"corpus_sha256": "b" * 64})
    assert package_and_publish("demo", [artifact], calibration=changed) != bundle
    legacy = manifest.model_dump(exclude={"calibration"}) | {"schema_version": "1.0"}
    assert ArtifactManifest.model_validate(legacy).calibration is None



def test_fingerprint_binds_verified_upstream_snapshot(tmp_path: Path) -> None:
    config = PipelineConfig(repo_id="org/model", model_slug="demo", use_imatrix=False)
    source = tmp_path / "config.json"
    source.write_bytes(b"first")
    first = _verified_fixture_snapshot(tmp_path).identity
    source.write_bytes(b"other")
    second = _verified_fixture_snapshot(tmp_path).identity
    fp = compute_run_fingerprint(
        config, TOOLCHAIN_SHA, model_revision=MODEL_SHA, upstream_snapshot=first
    )
    assert fp != compute_run_fingerprint(
        config, TOOLCHAIN_SHA, model_revision=MODEL_SHA, upstream_snapshot=second
    )
    assert fp != compute_run_fingerprint(config, TOOLCHAIN_SHA, model_revision=MODEL_SHA)
    with pytest.raises(PipelineError, match="does not match"):
        compute_run_fingerprint(
            config, TOOLCHAIN_SHA, model_revision="b" * 40, upstream_snapshot=first
        )
    with pytest.raises(PipelineError, match="does not match"):
        compute_run_fingerprint(
            replace(config, repo_id="another/model"), TOOLCHAIN_SHA,
            model_revision=MODEL_SHA, upstream_snapshot=first,
        )


def test_pipeline_rejects_mutated_upstream_before_recording_conversion(
    calibrated_pipeline: CalibrationPipeline,
) -> None:
    run = calibrated_pipeline

    def change_source(*, out_file: Path, **_kwargs: object) -> Path:
        (run.model_dir / "config.json").write_bytes(b'{"hidden_size":256}')
        out_file.write_bytes(b"GGUF")
        return out_file

    run.converter.side_effect = change_source
    with pytest.raises(AdapterError, match="changed after acquisition"):
        run.orchestrator.run()
    assert "base_gguf" not in run.state()
    run.imatrix.assert_not_called()
    run.quantizer.assert_not_called()
    run.publish.assert_not_called()


def test_pipeline_rechecks_upstream_before_publication(
    calibrated_pipeline: CalibrationPipeline,
) -> None:
    run = calibrated_pipeline

    def change_source(*, output_gguf: Path, **_kwargs: object) -> Path:
        (run.model_dir / "config.json").write_bytes(b'{"hidden_size":256}')
        output_gguf.write_bytes(b"GGUF")
        return output_gguf

    run.quantizer.side_effect = change_source
    with pytest.raises(AdapterError, match="changed after acquisition"):
        run.orchestrator.run()
    run.publish.assert_not_called()


def test_manifest_carries_verified_upstream_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "GGUF_FACTORY_ROOT", tmp_path)
    model_dir = tmp_path / "source"
    model_dir.mkdir()
    (model_dir / "config.json").write_bytes(b"{}")
    first = _verified_fixture_snapshot(model_dir).identity
    artifact = tmp_path / "demo-Q4_K_M.gguf"
    artifact.write_bytes(b"GGUF")
    bundle = package_and_publish("demo", [artifact], upstream_snapshot=first)
    manifest = ArtifactManifest.model_validate_json(
        (bundle / "MANIFEST.json").read_text(encoding="utf-8")
    )
    assert manifest.model_id == first.repo_id
    assert manifest.model_revision == first.revision
    assert manifest.upstream_snapshot == first
    assert manifest.upstream_snapshot_id == first.snapshot_id
    legacy = manifest.model_dump(exclude={"upstream_snapshot", "upstream_snapshot_id"})
    legacy["schema_version"] = "1.0"
    assert ArtifactManifest.model_validate(legacy).upstream_snapshot is None
    tampered = manifest.model_dump()
    tampered["upstream_snapshot_id"] = "0" * 64
    with pytest.raises(ValidationError, match="evidence does not match"):
        ArtifactManifest.model_validate(tampered)

    with pytest.raises(PipelineError, match="does not match"):
        package_and_publish(
            "mismatch", [artifact], repo_id="wrong/model", upstream_snapshot=first
        )
    assert not (settings.outputs_dir / "mismatch-release").exists()
    (model_dir / "config.json").write_bytes(b"changed")
    second = _verified_fixture_snapshot(model_dir).identity
    assert package_and_publish("demo", [artifact], upstream_snapshot=second) != bundle
