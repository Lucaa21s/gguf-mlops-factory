import hashlib
import json
import sys
import threading
import uuid
from dataclasses import dataclass
from pathlib import Path

from gguf_mlops_factory.adapters.llama_cpp import LlamaCppAdapter
from gguf_mlops_factory.core.config import settings
from gguf_mlops_factory.core.contracts import ParentArtifactRef, ToolchainBuildIdentity
from gguf_mlops_factory.core.exceptions import PipelineError
from gguf_mlops_factory.core.fs import (
    atomic_write_json,
    compute_file_sha256,
    validate_commit_sha,
    validate_contained_file,
    validate_repo_id,
    validate_slug,
)
from gguf_mlops_factory.core.logging import logger
from gguf_mlops_factory.features.acquisition import acquire_model, resolve_model_revision
from gguf_mlops_factory.features.calibration import build_calibration_corpus
from gguf_mlops_factory.features.conversion import convert_hf_to_gguf
from gguf_mlops_factory.features.imatrix import generate_imatrix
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
    return compute_file_sha256(path)


def _check_cancelled(cancel_event: threading.Event | None, stage: str) -> None:
    if cancel_event is not None and cancel_event.is_set():
        raise InterruptedError(f"Pipeline cancelled before stage '{stage}'.")


def compute_run_fingerprint(
    config: PipelineConfig,
    llama_cpp_commit: str | None,
    *,
    model_revision: str | None = None,
    toolchain_build: ToolchainBuildIdentity | None = None,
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

    payload = {
        "fingerprint_version": 3 if toolchain_build is not None else 2,
        "repo_id": config.repo_id,
        "model_slug": config.model_slug,
        "model_revision": source_sha,
        "outtype": config.outtype.strip().lower(),
        "quant_types": sorted(normalize_quant_types(config.quant_types)),
        "use_imatrix": config.use_imatrix,
        "external_corpus_sha256": (
            _hash_optional_file(config.external_corpus_path) if config.use_imatrix else None
        ),
        "llama_cpp_commit": toolchain_sha,
        "python_version": sys.version.split()[0],
        "cuda_architectures": settings.CUDA_ARCHITECTURES,
        "cpu_threads": settings.CPU_THREADS,
    }
    if toolchain_build is not None:
        payload["llama_cpp_build_id"] = toolchain_build.build_id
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
            outtype=config.outtype.strip().lower(),
            quant_types=normalize_quant_types(config.quant_types),
            use_imatrix=config.use_imatrix,
            external_corpus_path=config.external_corpus_path,
            hf_publish_repo_id=config.hf_publish_repo_id,
            private=config.private,
            enforce_ram_guard=config.enforce_ram_guard,
        )
        self.state_file = settings.data_dir / "state" / f"{safe_slug}.json"
        self.state_file.parent.mkdir(parents=True, exist_ok=True)

    def _load_state(self) -> dict[str, str]:
        if not self.state_file.exists():
            return {}
        try:
            loaded = json.loads(self.state_file.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                return {str(k): str(v) for k, v in loaded.items()}
        except json.JSONDecodeError:
            pass
        return {}

    def _save_state(self, state: dict[str, str]) -> None:
        atomic_write_json(self.state_file, state)

    def run(self, cancel_event: threading.Event | None = None) -> Path:
        # Resolve the source and prepare the actual toolchain before identifying the run.
        _check_cancelled(cancel_event, "preflight")
        run_preflight(enforce_ram_guard=self.config.enforce_ram_guard)
        _check_cancelled(cancel_event, "acquisition")
        model_revision = resolve_model_revision(self.config.repo_id, self.config.revision)
        _check_cancelled(cancel_event, "acquisition")
        model_dir = acquire_model(repo_id=self.config.repo_id, revision=model_revision)

        _check_cancelled(cancel_event, "conversion")
        adapter = LlamaCppAdapter()
        adapter.ensure_built(pin_commit=settings.LLAMA_CPP_COMMIT)
        toolchain_build = adapter.get_build_identity()
        llama_commit = toolchain_build.llama_cpp_commit
        fingerprint = compute_run_fingerprint(
            self.config,
            llama_cpp_commit=llama_commit,
            model_revision=model_revision,
            toolchain_build=toolchain_build,
        )
        workspace = settings.data_dir / "runs" / self.config.model_slug / fingerprint

        state = self._load_state()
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

        state.update(
            run_fingerprint=fingerprint,
            llama_cpp_commit=llama_commit,
            llama_cpp_build_id=toolchain_build.build_id,
            model_revision=model_revision,
            requested_model_revision=self.config.revision,
            model_dir=str(model_dir),
            preflight="passed",
        )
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
        if self.config.use_imatrix:
            imatrix_path = _restore_stage_file(state, "imatrix_path", workspace)
            if imatrix_path is None:
                corpus_path = build_calibration_corpus(
                    model_dir=model_dir,
                    model_slug=self.config.model_slug,
                    external_corpus_path=self.config.external_corpus_path,
                    workspace_dir=workspace,
                )
                imatrix_path = generate_imatrix(
                    model_gguf=base_gguf,
                    calibration_file=corpus_path,
                    model_slug=self.config.model_slug,
                    workspace_dir=workspace,
                    toolchain=adapter,
                )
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
        if compute_run_fingerprint(
            self.config,
            llama_cpp_commit=llama_commit,
            model_revision=model_revision,
            toolchain_build=toolchain_build,
        ) != fingerprint:
            raise PipelineError("Pipeline inputs changed during the run.")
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