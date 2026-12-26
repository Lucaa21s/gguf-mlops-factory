import hashlib
import json
import ntpath
import re
from datetime import UTC, datetime
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from gguf_mlops_factory.core.fs import validate_slug

ArtifactRole = Literal["weights", "mmproj", "imatrix"]
ValidationStatus = Literal["unvalidated", "pass", "warn", "fail"]
EvalStatus = Literal["pass", "warn", "fail", "unknown"]


class UpstreamFileDigest(BaseModel):
    """Verified local bytes and corresponding Hub evidence for one repository file."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    path: str
    size_bytes: int = Field(ge=0)
    sha256: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
    remote_digest_type: Literal["git-blob-sha1", "lfs-sha256"]
    remote_digest: Annotated[str, Field(pattern=r"^(?:[0-9a-f]{40}|[0-9a-f]{64})$")]

    @model_validator(mode="after")
    def validate_remote_digest(self) -> Self:
        if self.remote_digest_type == "lfs-sha256":
            if self.remote_digest != self.sha256:
                raise ValueError("LFS SHA-256 does not match the verified local SHA-256.")
        elif len(self.remote_digest) != 40:
            raise ValueError("Git blob SHA-1 must contain 40 hexadecimal characters.")
        return self


class UpstreamSnapshotIdentity(BaseModel):
    """Content-addressed evidence for all files of one pinned Hugging Face snapshot."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: Literal[1] = 1
    repo_id: str
    revision: Annotated[str, Field(pattern=r"^[0-9a-f]{40}$")]
    files: tuple[UpstreamFileDigest, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_file_inventory(self) -> Self:
        if len({item.path.casefold() for item in self.files}) != len(self.files):
            raise ValueError("Upstream snapshot contains duplicate or case-colliding file paths.")
        return self

    @property
    def snapshot_id(self) -> str:
        payload = self.model_dump(mode="json")
        payload["files"] = [
            item.model_dump(mode="json") for item in sorted(self.files, key=lambda x: x.path)
        ]
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()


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
    model_slug: str | None = None
    model_revision: str = "unknown"
    build_id: str
    run_fingerprint: str = "unknown"
    build_parameters_hash: str
    parent_artifacts: tuple[ParentArtifactRef, ...] = ()
    toolchain_versions: ToolchainVersions
    validation_status: ValidationStatus = "unvalidated"
    calibration: CalibrationIdentity | None = None
    upstream_snapshot_id: str | None = None
    upstream_snapshot: UpstreamSnapshotIdentity | None = None
    files: tuple[ArtifactFileRecord, ...] = ()

    @model_validator(mode="after")
    def validate_upstream_identity(self) -> Self:
        snapshot = self.upstream_snapshot
        if snapshot is None:
            if self.upstream_snapshot_id is not None:
                raise ValueError("Upstream snapshot ID has no corresponding snapshot evidence.")
        elif (
            self.upstream_snapshot_id != snapshot.snapshot_id
            or self.model_id != snapshot.repo_id
            or self.model_revision != snapshot.revision
        ):
            raise ValueError("Upstream snapshot evidence does not match the artifact manifest.")
        if self.schema_version not in {"1.0", "2.0"}:
            raise ValueError("Unsupported artifact manifest schema version.")
        if self.schema_version == "2.0":
            if self.model_slug is None or validate_slug(self.model_slug) != self.model_slug:
                raise ValueError("Versioned manifest requires a valid model slug.")
            if not self.files or (
                len({f.filename.casefold() for f in self.files}) != len(self.files)
            ):
                raise ValueError("Release inventory is empty or contains duplicate filenames.")
            if len({f.artifact_id for f in self.files}) != len(self.files):
                raise ValueError("Release inventory contains duplicate artifact IDs.")
            if len({(p.role, p.filename) for p in self.parent_artifacts}) != len(
                self.parent_artifacts
            ):
                raise ValueError("Release inventory contains duplicate parent artifacts.")
            toolchain = self.toolchain_versions
            if toolchain.llama_cpp_build is not None and (
                toolchain.llama_cpp_build_id != toolchain.llama_cpp_build.build_id
                or toolchain.llama_cpp_commit != toolchain.llama_cpp_build.llama_cpp_commit
            ):
                raise ValueError("Release toolchain identity does not match its evidence.")
            for item in self.files:
                validate_release_filename(item.filename)
                if (
                    not re.fullmatch(r"[0-9a-f]{64}", item.sha256)
                    or item.size_bytes <= 0
                    or item.delivery_mode != "copy"
                ):
                    raise ValueError("Invalid versioned release artifact record.")
            digest = self.release_digest()
            if (
                self.build_id != f"build-{digest}"
                or self.manifest_id != f"manifest-{digest}"
                or self.build_parameters_hash != digest
            ):
                raise ValueError("Release identity does not match manifest content.")
        return self

    def release_digest(self) -> str:
        """Hash all immutable provenance and inventory fields, excluding creation time."""
        payload = self.model_dump(
            mode="json",
            exclude={"build_id", "manifest_id", "build_parameters_hash", "created_at"},
        )
        payload["schema_version"] = "2.0"
        payload["files"] = sorted(payload["files"], key=lambda item: item["filename"])
        payload["parent_artifacts"] = sorted(
            payload["parent_artifacts"], key=lambda item: (item["role"], item["filename"])
        )
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def as_versioned(self) -> Self:
        """Create a validated, content-addressed release manifest."""
        digest = self.release_digest()
        return type(self).model_validate(
            self.model_dump() | {
                "schema_version": "2.0",
                "build_id": f"build-{digest}",
                "manifest_id": f"manifest-{digest}",
                "build_parameters_hash": digest,
            }
        )


def validate_release_filename(name: str) -> None:
    """Require a portable, flat GGUF filename."""
    if (
        not name.lower().endswith(".gguf")
        or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,254}", name)
        or ntpath.isreserved(name)
    ):
        raise ValueError(f"Invalid release artifact filename: {name!r}")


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
    gpu_name: str | None = None
    require_registered_artifact: bool = False
    build_id: str | None = None
    model_revision: str | None = None
    build_validation_status: ValidationStatus | None = None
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
