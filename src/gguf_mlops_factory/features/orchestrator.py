import hashlib
import json
import sys
import threading
import uuid
from dataclasses import dataclass
from pathlib import Path

from gguf_mlops_factory.adapters.llama_cpp import LlamaCppAdapter
from gguf_mlops_factory.adapters.upstream_integrity import revalidate_snapshot
from gguf_mlops_factory.core.config import settings
from gguf_mlops_factory.core.contracts import (
    CalibrationIdentity,
    ParentArtifactRef,
    ToolchainBuildIdentity,
    UpstreamSnapshotIdentity,
)
from gguf_mlops_factory.core.exceptions import PipelineError
from gguf_mlops_factory.core.fs import (
    atomic_write_json,
    compute_file_sha256,
    validate_commit_sha,
    validate_contained_file,
    validate_repo_id,
    validate_slug,
)
from gguf_mlops_factory.core.locking import FileLease
from gguf_mlops_factory.core.logging import logger
from gguf_mlops_factory.features.acquisition import acquire_verified_model, resolve_model_revision
from gguf_mlops_factory.features.calibration import (
    PreparedCalibrationCorpus,
    materialize_calibration_corpus,
    prepare_calibration_corpus,
)
from gguf_mlops_factory.features.conversion import convert_hf_to_gguf
from gguf_mlops_factory.features.imatrix import execute_imatrix, select_imatrix_recipe
from gguf_mlops_factory.features.preflight import run_preflight
from gguf_mlops_factory.features.publisher import package_and_publish
from gguf_mlops_factory.features.quantizer import normalize_quant_types, quantize_model


@dataclass(frozen=True)
class PipelineConfig:
    repo_id: str
    model_slug: str
    revision: str = "main"
    outtype: str = "bf16"
    quant_types: list[str] | None = None
    use_imatrix: bool = True
    external_corpus_path: Path | None = None
    hf_publish_repo_id: str | None = None
    private: bool = True
    enforce_ram_guard: bool = True


def _hash_optional_file(path: Path | None) -> str | None:
    if path is None:
        return None
    if not path.is_file():
        raise PipelineError(f"Calibration corpus is not a file: {path}")
    try:
        return compute_file_sha256(path)
    except OSError as exc:
        raise PipelineError(f"Could not hash calibration corpus: {exc}") from exc


def _check_cancelled(cancel_event: threading.Event | None, stage: str) -> None:
    if cancel_event is not None and cancel_event.is_set():
        raise InterruptedError(f"Pipeline cancelled before stage '{stage}'.")


def compute_run_fingerprint(
    config: PipelineConfig,
    llama_cpp_commit: str | None,
    *,
    model_revision: str | None = None,
    toolchain_build: ToolchainBuildIdentity | None = None,
    calibration: CalibrationIdentity | None = None,
    upstream_snapshot: UpstreamSnapshotIdentity | None = None,
) -> str:
    """Hash the canonical effective inputs for a pipeline run."""
    try:
        source_sha = validate_commit_sha(
            model_revision if model_revision is not None else config.revision,
            label="model revision",
        )
        toolchain_sha = validate_commit_sha(llama_cpp_commit or "", label="llama.cpp revision")
    except ValueError as exc:
        raise PipelineError(str(exc)) from exc

    if toolchain_build is not None and toolchain_build.llama_cpp_commit != toolchain_sha:
        raise PipelineError("Toolchain build identity does not match the llama.cpp revision.")

    if upstream_snapshot is not None and (
        upstream_snapshot.repo_id != config.repo_id or upstream_snapshot.revision != source_sha
    ):
        raise PipelineError("Upstream snapshot identity does not match the repository or revision.")

    external_sha256 = (
        _hash_optional_file(config.external_corpus_path) if config.use_imatrix else None
    )
    if calibration is not None:
        if not config.use_imatrix:
            raise PipelineError("Calibration identity is incompatible with disabled imatrix.")
        expected_source = "external" if config.external_corpus_path is not None else "synthetic"
        if calibration.corpus_source != expected_source:
            raise PipelineError("Calibration corpus source does not match pipeline configuration.")
        if external_sha256 is not None and calibration.corpus_sha256 != external_sha256:
            raise PipelineError("External calibration corpus changed after input capture.")

    fingerprint_version = 2
    if toolchain_build is not None:
        fingerprint_version = 3
    if calibration is not None:
        fingerprint_version = 4
    if upstream_snapshot is not None:
        fingerprint_version = 5

    payload = {
        "fingerprint_version": fingerprint_version,
        "repo_id": config.repo_id,
        "model_slug": config.model_slug,
        "model_revision": source_sha,
        "outtype": config.outtype.strip().lower(),
        "quant_types": sorted(normalize_quant_types(config.quant_types)),
        "use_imatrix": config.use_imatrix,
        "external_corpus_sha256": external_sha256,
        "llama_cpp_commit": toolchain_sha,
        "python_version": sys.version.split()[0],
        "cuda_architectures": settings.CUDA_ARCHITECTURES,
        "cpu_threads": settings.CPU_THREADS,
    }
    if toolchain_build is not None:
        payload["llama_cpp_build_id"] = toolchain_build.build_id
    if calibration is not None:
        payload["calibration"] = calibration.model_dump(mode="json")
    if upstream_snapshot is not None:
        payload["upstream_snapshot_id"] = upstream_snapshot.snapshot_id
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:32]


def _restore_stage_file(state: dict[str, str], key: str, workspace: Path) -> Path | None:
    raw = state.get(key)
    expected_hash = state.get(f"{key}_sha256")
    if not raw or not expected_hash:
        return None
    try:
        path = validate_contained_file(raw, allowed_roots=(workspace,), label=key)
        if compute_file_sha256(path) == expected_hash:
            return path
    except (OSError, ValueError):
        pass
    return None


def _record_stage_file(state: dict[str, str], key: str, path: Path, workspace: Path) -> None:
    try:
        checked = validate_contained_file(path, allowed_roots=(workspace,), label=key)
        state[key] = str(checked)
        state[f"{key}_sha256"] = compute_file_sha256(checked)
    except (OSError, ValueError) as exc:
        raise PipelineError(f"Could not verify pipeline artifact '{key}': {exc}") from exc


class PipelineOrchestrator:
    def __init__(self, config: PipelineConfig) -> None:
        try:
            safe_slug = validate_slug(config.model_slug, label="model_slug")
            safe_repo = validate_repo_id(config.repo_id)
            safe_outtype = validate_slug(config.outtype.strip().lower(), label="outtype")
            if config.external_corpus_path is not None:
                validate_contained_file(
                    config.external_corpus_path,
                    allowed_roots=(settings.data_dir, settings.GGUF_FACTORY_ROOT),
                    label="external_corpus_path",
                )
        except ValueError as exc:
            raise PipelineError(str(exc)) from exc
        self.config = PipelineConfig(
            repo_id=safe_repo,
            model_slug=safe_slug,
            revision=config.revision,
            outtype=safe_outtype,
            quant_types=normalize_quant_types(config.quant_types),
            use_imatrix=config.use_imatrix,
            external_corpus_path=config.external_corpus_path,
            hf_publish_repo_id=config.hf_publish_repo_id,
            private=config.private,
            enforce_ram_guard=config.enforce_ram_guard,
        )
        self.state_file = settings.data_dir / "state" / f"{safe_slug}.json"
        self.state_file.parent.mkdir(parents=True, exist_ok=True)
        self._checkpoint_file: Path | None = None

    def _load_state(self, path: Path | None = None) -> dict[str, str]:
        source = path if path is not None else self.state_file
        if not source.exists():
            return {}
        try:
            loaded = json.loads(source.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                return {str(k): str(v) for k, v in loaded.items()}
        except json.JSONDecodeError:
            pass
        return {}

    def _save_state(self, state: dict[str, str]) -> None:
        if self._checkpoint_file is not None:
            atomic_write_json(self._checkpoint_file, state)
        # Retain the existing per-slug state file as a last-run inspection view.
        atomic_write_json(self.state_file, state)

    def run(self, cancel_event: threading.Event | None = None) -> Path:
        try:
            lease = FileLease(settings.data_dir / "pipeline.lock")
        except OSError as exc:
            raise PipelineError(
                "Another pipeline owns this factory or its lock is unavailable."
            ) from exc
        with lease:
            return self._run_locked(cancel_event)

    def _run_locked(self, cancel_event: threading.Event | None) -> Path:
        # Resolve the source and prepare the actual toolchain before identifying the run.
        _check_cancelled(cancel_event, "preflight")
        run_preflight(enforce_ram_guard=self.config.enforce_ram_guard)
        _check_cancelled(cancel_event, "acquisition")
        model_revision = resolve_model_revision(self.config.repo_id, self.config.revision)
        _check_cancelled(cancel_event, "acquisition")
        snapshot = acquire_verified_model(repo_id=self.config.repo_id, revision=model_revision)
        model_dir = snapshot.directory
        upstream_snapshot = snapshot.identity

        _check_cancelled(cancel_event, "conversion")
        adapter = LlamaCppAdapter()
        adapter.ensure_built(pin_commit=settings.LLAMA_CPP_COMMIT)
        toolchain_build = adapter.get_build_identity()
        llama_commit = toolchain_build.llama_cpp_commit

        prepared_corpus: PreparedCalibrationCorpus | None = None
        calibration: CalibrationIdentity | None = None
        if self.config.use_imatrix:
            _check_cancelled(cancel_event, "calibration")
            prepared_corpus = prepare_calibration_corpus(
                model_dir=model_dir,
                model_slug=self.config.model_slug,
                external_corpus_path=self.config.external_corpus_path,
            )
            calibration = CalibrationIdentity(
                corpus_source=prepared_corpus.source,
                corpus_sha256=prepared_corpus.sha256,
                corpus_size_bytes=len(prepared_corpus.content),
                imatrix_recipe=select_imatrix_recipe(),
            )

        fingerprint = compute_run_fingerprint(
            self.config,
            llama_cpp_commit=llama_commit,
            model_revision=model_revision,
            toolchain_build=toolchain_build,
            calibration=calibration,
            upstream_snapshot=upstream_snapshot,
        )
        workspace = settings.data_dir / "runs" / self.config.model_slug / fingerprint

        self._checkpoint_file = workspace / "PIPELINE_STATE.json"
        # Migrate an eligible legacy per-slug checkpoint only if the canonical
        # fingerprint checkpoint does not exist. Corrupt canonical state is not reused.
        state = self._load_state(
            self._checkpoint_file if self._checkpoint_file.exists() else self.state_file
        )
        previous_fp = state.get("run_fingerprint")
        if previous_fp != fingerprint or state.get("model_dir") != str(model_dir):
            if state:
                logger.warning(
                    "pipeline_state_invalidated",
                    model_slug=self.config.model_slug,
                    previous_fingerprint=previous_fp,
                    new_fingerprint=fingerprint,
                )
            state = {}

        state.pop("bundle_dir", None)
        state.update(
            run_fingerprint=fingerprint,
            llama_cpp_commit=llama_commit,
            llama_cpp_build_id=toolchain_build.build_id,
            model_revision=model_revision,
            requested_model_revision=self.config.revision,
            model_dir=str(model_dir),
            upstream_snapshot_id=upstream_snapshot.snapshot_id,
            upstream_snapshot=upstream_snapshot.model_dump_json(),
            preflight="passed",
        )
        if calibration is not None:
            state["calibration_identity"] = calibration.model_dump_json()
        self._save_state(state)
        logger.info(
            "pipeline_start",
            model_slug=self.config.model_slug,
            run_fingerprint=fingerprint,
            model_revision=model_revision,
            llama_cpp_commit=llama_commit,
            resume_keys=list(state),
        )

        # Stage 3: Conversion
        _check_cancelled(cancel_event, "conversion")
        base_gguf = _restore_stage_file(state, "base_gguf", workspace)
        mmproj_gguf = _restore_stage_file(state, "mmproj_gguf", workspace)
        if base_gguf is None or (state.get("mmproj_gguf") and mmproj_gguf is None):
            artifacts = convert_hf_to_gguf(
                model_dir=model_dir,
                model_slug=self.config.model_slug,
                outtype=self.config.outtype,
                workspace_dir=workspace,
                toolchain=adapter,
            )
            # Do not record conversion outputs unless the complete source still verifies.
            revalidate_snapshot(model_dir, upstream_snapshot)
            base_gguf = artifacts.base_gguf
            mmproj_gguf = artifacts.mmproj_gguf
            _record_stage_file(state, "base_gguf", base_gguf, workspace)
            state["base_outtype"] = self.config.outtype
            if mmproj_gguf is not None:
                _record_stage_file(state, "mmproj_gguf", mmproj_gguf, workspace)
            else:
                state.pop("mmproj_gguf", None)
                state.pop("mmproj_gguf_sha256", None)
            state.pop("imatrix_path", None)
            state.pop("imatrix_path_sha256", None)
            state.pop("quantized_count", None)
            self._save_state(state)

        # Stage 4 & 5: Official Model Calibration + Importance Matrix
        _check_cancelled(cancel_event, "calibration")
        imatrix_path: Path | None = None
        if calibration is not None and prepared_corpus is not None:
            corpus_path = _restore_stage_file(state, "calibration_corpus", workspace)
            if (
                corpus_path is None
                or state.get("calibration_corpus_sha256") != calibration.corpus_sha256
            ):
                corpus_path = materialize_calibration_corpus(
                    prepared_corpus, self.config.model_slug, workspace_dir=workspace
                )
                _record_stage_file(state, "calibration_corpus", corpus_path, workspace)
                if state["calibration_corpus_sha256"] != calibration.corpus_sha256:
                    raise PipelineError(
                        "Materialized calibration corpus does not match its identity."
                    )
                # A corrupted or missing corpus must not certify a cached imatrix.
                state.pop("imatrix_path", None)
                state.pop("imatrix_path_sha256", None)
                state.pop("quantized_count", None)
                self._save_state(state)

            # The run no longer needs to retain the corpus bytes in memory.
            prepared_corpus = None
            imatrix_path = _restore_stage_file(state, "imatrix_path", workspace)
            if imatrix_path is None:
                # Each attempt gets a fresh output path, so a stale file cannot pass verification.
                imatrix_path = execute_imatrix(
                    model_gguf=base_gguf,
                    calibration_file=corpus_path,
                    model_slug=self.config.model_slug,
                    recipe=calibration.imatrix_recipe,
                    workspace_dir=workspace / "imatrix" / uuid.uuid4().hex,
                    toolchain=adapter,
                )
                if _restore_stage_file(state, "calibration_corpus", workspace) is None:
                    raise PipelineError("Calibration corpus changed during imatrix calculation.")
                if not imatrix_path.is_file() or imatrix_path.stat().st_size == 0:
                    raise PipelineError("Importance matrix calculation produced no valid output.")
                _record_stage_file(state, "imatrix_path", imatrix_path, workspace)
                state.pop("quantized_count", None)
                self._save_state(state)

        # Stage 6: Quantization
        _check_cancelled(cancel_event, "quantization")
        targets = normalize_quant_types(self.config.quant_types)
        quantized_files: list[Path] = []
        if state.get("quantized_count") == str(len(targets)):
            for quant_type in targets:
                cached = _restore_stage_file(state, f"quantized_{quant_type}", workspace)
                if cached is None or cached.name != f"{self.config.model_slug}-{quant_type}.gguf":
                    quantized_files = []
                    break
                quantized_files.append(cached)

        if not quantized_files:
            # Never overwrite a prior quantized file: it might be linked into a release.
            attempt_dir = workspace / "quantization" / uuid.uuid4().hex
            quantized_files = quantize_model(
                base_gguf=base_gguf,
                model_slug=self.config.model_slug,
                quant_types=targets,
                imatrix_path=imatrix_path,
                workspace_dir=attempt_dir,
                toolchain=adapter,
            )
            if len(quantized_files) != len(targets):
                raise PipelineError("Quantization did not produce the requested artifact count.")
            for quant_type, artifact in zip(targets, quantized_files, strict=True):
                if artifact.name != f"{self.config.model_slug}-{quant_type}.gguf":
                    raise PipelineError("Quantization produced an unexpected artifact name.")
                _record_stage_file(state, f"quantized_{quant_type}", artifact, workspace)
            state["quantized_count"] = str(len(quantized_files))
            self._save_state(state)

        # Stage 7: Packaging & Publishing
        _check_cancelled(cancel_event, "packaging")
        if adapter.get_build_identity() != toolchain_build:
            raise PipelineError("Native toolchain identity changed during the pipeline run.")
        if calibration is not None:
            if _restore_stage_file(state, "calibration_corpus", workspace) is None:
                raise PipelineError("Calibration corpus changed during the pipeline run.")
            if calibration.corpus_source == "synthetic":
                current_corpus = prepare_calibration_corpus(
                    model_dir=model_dir, model_slug=self.config.model_slug
                )
                if current_corpus.sha256 != calibration.corpus_sha256:
                    raise PipelineError("Calibration source changed during the pipeline run.")
            if _restore_stage_file(state, "imatrix_path", workspace) is None:
                raise PipelineError("Importance matrix changed during the pipeline run.")
        revalidate_snapshot(model_dir, upstream_snapshot)
        if compute_run_fingerprint(
            self.config,
            llama_cpp_commit=llama_commit,
            model_revision=model_revision,
            toolchain_build=toolchain_build,
            calibration=calibration,
            upstream_snapshot=upstream_snapshot,
        ) != fingerprint:
            raise PipelineError("Pipeline inputs changed during the run.")
        if _restore_stage_file(state, "base_gguf", workspace) is None:
            raise PipelineError("Base GGUF changed during the pipeline run.")
        expected_hashes: dict[str, str] = {}
        for quant_type, artifact in zip(targets, quantized_files, strict=True):
            expected_hashes[artifact.name] = state[f"quantized_{quant_type}_sha256"]
        if mmproj_gguf is not None:
            expected_hashes[mmproj_gguf.name] = state["mmproj_gguf_sha256"]
        parents = [
            ParentArtifactRef(
                role="base_gguf", filename=base_gguf.name, sha256=state["base_gguf_sha256"]
            )
        ]
        if imatrix_path is not None:
            parents.append(
                ParentArtifactRef(
                    role="imatrix",
                    filename=imatrix_path.name,
                    sha256=state["imatrix_path_sha256"],
                )
            )
        bundle_dir = package_and_publish(
            model_slug=self.config.model_slug,
            artifacts=quantized_files,
            mmproj_gguf=mmproj_gguf,
            hf_repo_id=self.config.hf_publish_repo_id,
            private=self.config.private,
            repo_id=self.config.repo_id,
            model_revision=model_revision,
            run_fingerprint=fingerprint,
            llama_cpp_commit=llama_commit,
            parent_artifacts=parents,
            toolchain_build=toolchain_build,
            calibration=calibration,
            upstream_snapshot=upstream_snapshot,
            expected_file_hashes=expected_hashes,
        )
        state["bundle_dir"] = str(bundle_dir)
        self._save_state(state)

        logger.info(
            "pipeline_completed",
            bundle_dir=str(bundle_dir),
            run_fingerprint=fingerprint,
            llama_cpp_commit=llama_commit,
        )
        return bundle_dir