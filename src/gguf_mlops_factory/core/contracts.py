from datetime import UTC, datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

ArtifactRole = Literal["weights", "mmproj", "imatrix"]
ValidationStatus = Literal["unvalidated", "pass", "warn", "fail"]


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
    """Functional capability descriptor for the future Model Capability Catalog."""

    model_config = ConfigDict(frozen=True)

    model_id: str
    architecture: str
    modalities: tuple[Literal["text", "image", "audio", "video"], ...] = ("text",)
    max_context: int
    tool_calling: bool = False
    structured_output: bool = False
    embeddings: bool = False
    available_quants: tuple[str, ...] = ()
    estimated_vram_mb: dict[str, int] = Field(default_factory=dict)
    eval_id: str | None = None
    validation_status: ValidationStatus = "unvalidated"