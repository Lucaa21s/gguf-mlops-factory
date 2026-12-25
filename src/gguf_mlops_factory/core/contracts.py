from datetime import UTC, datetime
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

ArtifactRole = Literal["weights", "mmproj", "imatrix"]
ValidationStatus = Literal["unvalidated", "pass", "warn", "fail"]
EvalStatus = Literal["pass", "warn", "fail", "unknown"]


class ToolchainVersions(BaseModel):
    model_config = ConfigDict(frozen=True)

    llama_cpp_commit: str = "unknown"
    python_version: str
    cuda_arch: str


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
