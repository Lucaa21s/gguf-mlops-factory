import hashlib
import json
from datetime import UTC, datetime
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

ArtifactRole = Literal["weights", "mmproj", "imatrix"]
ValidationStatus = Literal["unvalidated", "pass", "warn", "fail"]
EvalStatus = Literal["pass", "warn", "fail", "unknown"]


class NativeFileDigest(BaseModel):
    """A build-relative path and digest of a native runtime file."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    path: str
    sha256: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
    size_bytes: int = Field(gt=0)


class ToolchainBuildIdentity(BaseModel):
    """Content-addressed local evidence for one completed llama.cpp build."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: Literal[1] = 1
    llama_cpp_commit: Annotated[str, Field(pattern=r"^[0-9a-f]{40}$")]
    platform: str
    machine: str
    requested_generator: str | None
    generator: str
    configuration: Literal["Release"] = "Release"
    cmake_definitions: tuple[tuple[str, str], ...]
    cmake_version: str
    cxx_compiler_id: str
    cxx_compiler_version: str
    cuda_compiler_id: str
    cuda_compiler_version: str
    cmake_cache_sha256: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
    build_environment_sha256: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
    files: tuple[NativeFileDigest, ...]

    @property
    def build_id(self) -> str:
        payload = json.dumps(self.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class ImatrixRecipe(BaseModel):
    """Effective arguments selected for one importance matrix calculation."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    ctx_size: int = Field(gt=0)
    n_gpu_layers: int = Field(ge=0)
    cpu_threads: int
    dkl_probe: bool = False
    probe_chunks: int | None = None
    parse_special: bool = True
    output_format: str = "gguf"
    no_ppl: bool = False
    chunks: int | None = None


class CalibrationIdentity(BaseModel):
    """Exact corpus content and imatrix recipe bound to a pipeline run."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: Literal[1] = 1
    corpus_source: Literal["external", "synthetic"]
    corpus_sha256: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
    corpus_size_bytes: int = Field(gt=0)
    imatrix_recipe: ImatrixRecipe


class ToolchainVersions(BaseModel):
    model_config = ConfigDict(frozen=True)

    llama_cpp_commit: str = "unknown"
    python_version: str
    cuda_arch: str
    llama_cpp_build_id: str | None = None
    llama_cpp_build: ToolchainBuildIdentity | None = None


class ParentArtifactRef(BaseModel):
    model_config = ConfigDict(frozen=True)

    role: ArtifactRole | Literal["base_gguf"]
    filename: str
    sha256: str | None = None


class ArtifactFileRecord(BaseModel):
    model_config = ConfigDict(frozen=True)

    artifact_id: str
    filename: str
    role: ArtifactRole
    quant_type: str | None = None
    sha256: str
    size_bytes: int
    delivery_mode: Literal["hardlink", "copy", "existing"] = "copy"


class ArtifactManifest(BaseModel):
    """Immutable, versioned build provenance manifest for a release bundle."""

    model_config = ConfigDict(frozen=True)

    schema_version: str = "1.0"
    manifest_id: str
    created_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    model_id: str
    model_revision: str = "unknown"
    build_id: str
    run_fingerprint: str = "unknown"
    build_parameters_hash: str
    parent_artifacts: tuple[ParentArtifactRef, ...] = ()
    toolchain_versions: ToolchainVersions
    validation_status: ValidationStatus = "unvalidated"
    calibration: CalibrationIdentity | None = None
    files: tuple[ArtifactFileRecord, ...] = ()


class ModelCapability(BaseModel):
    """Functional capability descriptor stored by the Model Capability Catalog."""

    model_config = ConfigDict(frozen=True)

    model_id: str
    architecture: str
    modalities: tuple[Literal["text", "image", "audio", "video"], ...] = ("text",)
    max_context: int = Field(gt=0)
    tool_calling: bool = False
    structured_output: bool = False
    embeddings: bool = False
    available_quants: tuple[str, ...] = ()
    estimated_vram_mb: dict[str, Annotated[int, Field(gt=0)]] = Field(default_factory=dict)
    eval_id: str | None = None
    validation_status: ValidationStatus = "unvalidated"


class RegistryQuery(BaseModel):
    """Composable filters for capability, quality, context, and memory fit."""

    model_config = ConfigDict(frozen=True)

    required_modalities: tuple[Literal["text", "image", "audio", "video"], ...] = ()
    min_context: int | None = Field(default=None, gt=0)
    max_vram_mb: int | None = Field(default=None, gt=0)
    measured_vram_only: bool = False
    quant_types: tuple[str, ...] = ()
    max_mean_kld: float | None = Field(default=None, ge=0)
    min_same_top_p_pct: float | None = Field(default=None, ge=0, le=100)
    eval_file_sha256: str | None = None
    baseline_sha256: str | None = None
    eval_context_size: int | None = Field(default=None, gt=0)
    evaluation_status: EvalStatus | None = None
    require_tool_calling: bool = False
    require_structured_output: bool = False
    require_embeddings: bool = False
    validation_status: ValidationStatus | None = None


class EvalReport(BaseModel):
    """A reproducible quality evaluation linked to a concrete artifact."""

    model_config = ConfigDict(frozen=True)

    eval_id: str
    artifact_id: str
    eval_fingerprint: str
    ppl: float | None = None
    mean_kld: float | None = None
    same_top_p_pct: float | None = None
    status: EvalStatus
    protocol: dict[str, str | int | float | bool | None] = Field(default_factory=dict)
    created_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
