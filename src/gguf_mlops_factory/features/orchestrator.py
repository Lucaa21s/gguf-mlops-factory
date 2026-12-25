import hashlib
import json
import threading
from dataclasses import dataclass
from pathlib import Path

from gguf_mlops_factory.adapters.llama_cpp import LlamaCppAdapter
from gguf_mlops_factory.core.config import settings
from gguf_mlops_factory.core.contracts import ParentArtifactRef
from gguf_mlops_factory.core.exceptions import PipelineError
from gguf_mlops_factory.core.fs import (
    atomic_write_json,
    compute_file_sha256,
    validate_contained_file,
    validate_repo_id,
    validate_slug,
)
from gguf_mlops_factory.core.logging import logger
from gguf_mlops_factory.features.acquisition import acquire_model
from gguf_mlops_factory.features.calibration import build_calibration_corpus
from gguf_mlops_factory.features.conversion import convert_hf_to_gguf
from gguf_mlops_factory.features.imatrix import generate_imatrix
from gguf_mlops_factory.features.preflight import run_preflight
from gguf_mlops_factory.features.publisher import package_and_publish
from gguf_mlops_factory.features.quantizer import quantize_model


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


def _hash_optional_file(path: Path | None) -> str:
    if path is None or not path.exists() or not path.is_file():
        return "none"
    return compute_file_sha256(path, chunk_size=65536)[:16]


def _check_cancelled(cancel_event: threading.Event | None, stage: str) -> None:
    if cancel_event is not None and cancel_event.is_set():
        raise InterruptedError(f"Pipeline cancelled before stage '{stage}'.")


def compute_run_fingerprint(config: PipelineConfig, llama_cpp_commit: str | None) -> str:
    quants = ",".join(sorted(config.quant_types)) if config.quant_types else "default"
    corpus_hash = _hash_optional_file(config.external_corpus_path)
    payload = "|".join(
        [
            f"repo={config.repo_id}",
            f"rev={config.revision}",
            f"outtype={config.outtype.lower()}",
            f"quants={quants}",
            f"imatrix={config.use_imatrix}",
            f"corpus={corpus_hash}",
            f"llama_cpp={llama_cpp_commit or 'unknown'}",
        ]
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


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
            outtype=config.outtype,
            quant_types=config.quant_types,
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
        _check_cancelled(cancel_event, "preflight")
        llama_commit = LlamaCppAdapter().get_repo_commit()
        fingerprint = compute_run_fingerprint(self.config, llama_cpp_commit=llama_commit)

        state = self._load_state()
        previous_fp = state.get("run_fingerprint")
        if previous_fp and previous_fp != fingerprint:
            logger.warning(
                "pipeline_state_invalidated",
                model_slug=self.config.model_slug,
                previous_fingerprint=previous_fp,
                new_fingerprint=fingerprint,
            )
            state = {}

        state["run_fingerprint"] = fingerprint
        state["llama_cpp_commit"] = llama_commit or "unknown"
        logger.info(
            "pipeline_start",
            model_slug=self.config.model_slug,
            run_fingerprint=fingerprint,
            llama_cpp_commit=llama_commit,
            resume_keys=list(state),
        )

        # Stage 1: Preflight
        run_preflight(enforce_ram_guard=self.config.enforce_ram_guard)
        state["preflight"] = "passed"
        self._save_state(state)

        # Stage 2: Acquisition
        _check_cancelled(cancel_event, "acquisition")
        if "model_dir" in state and Path(state["model_dir"]).exists():
            model_dir = Path(state["model_dir"])
        else:
            model_dir = acquire_model(repo_id=self.config.repo_id, revision=self.config.revision)
            state["model_dir"] = str(model_dir)
            self._save_state(state)

        # Stage 3: Conversion
        _check_cancelled(cancel_event, "conversion")
        same_outtype = state.get("base_outtype") == self.config.outtype.lower()
        if same_outtype and "base_gguf" in state and Path(state["base_gguf"]).exists():
            base_gguf = Path(state["base_gguf"])
            mmproj_gguf = (
                Path(state["mmproj_gguf"])
                if state.get("mmproj_gguf") and Path(state["mmproj_gguf"]).exists()
                else None
            )
        else:
            artifacts = convert_hf_to_gguf(
                model_dir=model_dir,
                model_slug=self.config.model_slug,
                outtype=self.config.outtype,
            )
            base_gguf = artifacts.base_gguf
            mmproj_gguf = artifacts.mmproj_gguf
            state["base_gguf"] = str(base_gguf)
            state["base_outtype"] = self.config.outtype.lower()
            state["mmproj_gguf"] = str(mmproj_gguf) if mmproj_gguf else ""
            state.pop("imatrix_path", None)
            self._save_state(state)

        # Stage 4 & 5: Official Model Calibration + Importance Matrix
        _check_cancelled(cancel_event, "calibration")
        imatrix_path: Path | None = None
        if self.config.use_imatrix:
            if "imatrix_path" in state and Path(state["imatrix_path"]).exists():
                imatrix_path = Path(state["imatrix_path"])
            else:
                corpus_path = build_calibration_corpus(
                    model_dir=model_dir,
                    model_slug=self.config.model_slug,
                    external_corpus_path=self.config.external_corpus_path,
                )
                imatrix_path = generate_imatrix(
                    model_gguf=base_gguf,
                    calibration_file=corpus_path,
                    model_slug=self.config.model_slug,
                )
                state["imatrix_path"] = str(imatrix_path)
                self._save_state(state)

        # Stage 6: Quantization
        _check_cancelled(cancel_event, "quantization")
        quantized_files = quantize_model(
            base_gguf=base_gguf,
            model_slug=self.config.model_slug,
            quant_types=self.config.quant_types,
            imatrix_path=imatrix_path,
        )
        state["quantized_count"] = str(len(quantized_files))
        self._save_state(state)

        # Stage 7: Packaging & Publishing
        _check_cancelled(cancel_event, "packaging")
        parents = [ParentArtifactRef(role="base_gguf", filename=base_gguf.name)]
        if imatrix_path is not None:
            parents.append(ParentArtifactRef(role="imatrix", filename=imatrix_path.name))
        bundle_dir = package_and_publish(
            model_slug=self.config.model_slug,
            artifacts=quantized_files,
            mmproj_gguf=mmproj_gguf,
            hf_repo_id=self.config.hf_publish_repo_id,
            private=self.config.private,
            repo_id=self.config.repo_id,
            model_revision=self.config.revision,
            run_fingerprint=fingerprint,
            llama_cpp_commit=llama_commit,
            parent_artifacts=parents,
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