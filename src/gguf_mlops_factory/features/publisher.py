import hashlib
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

from gguf_mlops_factory.adapters.hf_hub import HfHubAdapter
from gguf_mlops_factory.core.config import settings
from gguf_mlops_factory.core.contracts import (
    ArtifactFileRecord,
    ArtifactManifest,
    ArtifactRole,
    CalibrationIdentity,
    ParentArtifactRef,
    ToolchainBuildIdentity,
    ToolchainVersions,
    UpstreamSnapshotIdentity,
    ValidationStatus,
    validate_release_filename,
)
from gguf_mlops_factory.core.exceptions import PipelineError
from gguf_mlops_factory.core.fs import (
    atomic_write_bytes,
    compute_file_sha256,
    validate_slug,
)
from gguf_mlops_factory.core.logging import logger
from gguf_mlops_factory.core.release import release_checksums, verify_release_bundle
from gguf_mlops_factory.registry import RegistryStore


def _infer_role_and_quant(filename: str) -> tuple[ArtifactRole, str | None]:
    lower = filename.lower()
    if lower.startswith("mmproj"):
        return "mmproj", None
    if lower.endswith(".imatrix.gguf"):
        return "imatrix", None
    stem = Path(filename).stem
    quant = stem.rsplit("-", 1)[-1] if "-" in stem else None
    return "weights", quant


def _prepare_directory(path: Path) -> None:
    if path.is_symlink() or path.is_junction():
        raise PipelineError(f"Linked release directory is not allowed: {path}")
    path.mkdir(parents=True, exist_ok=True)


def _promote_bundle(
    bundle_dir: Path, manifest: ArtifactManifest, sources: dict[str, Path]
) -> ArtifactManifest:
    """Stage outside the delivery directory and atomically promote a verified bundle."""
    if not bundle_dir.exists() and not bundle_dir.is_symlink():
        staging_root = settings.data_dir / "release-staging"
        _prepare_directory(staging_root)
        with tempfile.TemporaryDirectory(prefix="release-", dir=staging_root) as temporary:
            staging = Path(temporary)
            try:
                for filename, source in sources.items():
                    shutil.copyfile(source, staging / filename)
                atomic_write_bytes(
                    staging / "MANIFEST.json", manifest.model_dump_json(indent=2).encode("utf-8")
                )
                atomic_write_bytes(
                    staging / "SHA256SUMS.json",
                    json.dumps(release_checksums(manifest), indent=2).encode("utf-8"),
                )
                verify_release_bundle(staging)
                if not bundle_dir.exists() and not bundle_dir.is_symlink():
                    try:
                        os.rename(staging, bundle_dir)
                    except OSError:
                        if not bundle_dir.exists():
                            raise
            except OSError as exc:
                raise PipelineError(f"Release staging or promotion failed: {exc}") from exc

    existing = verify_release_bundle(bundle_dir)
    if existing.build_id != manifest.build_id:
        raise PipelineError("Existing release does not match the requested immutable build.")
    return existing


def package_and_publish(
    model_slug: str,
    artifacts: list[Path],
    mmproj_gguf: Path | None = None,
    hf_repo_id: str | None = None,
    private: bool = True,
    repo_id: str | None = None,
    model_revision: str = "unknown",
    run_fingerprint: str = "unknown",
    llama_cpp_commit: str | None = None,
    parent_artifacts: list[ParentArtifactRef] | None = None,
    validation_status: ValidationStatus = "unvalidated",
    *,
    toolchain_build: ToolchainBuildIdentity | None = None,
    calibration: CalibrationIdentity | None = None,
    upstream_snapshot: UpstreamSnapshotIdentity | None = None,
    expected_file_hashes: dict[str, str] | None = None,
) -> Path:
    try:
        model_slug = validate_slug(model_slug, label="model_slug")
    except ValueError as exc:
        raise PipelineError(str(exc)) from exc
    if not artifacts:
        raise PipelineError("No quantized GGUF artifacts provided for packaging.")

    if upstream_snapshot is not None:
        if (
            (repo_id is not None and repo_id != upstream_snapshot.repo_id)
            or (model_revision != "unknown" and model_revision != upstream_snapshot.revision)
        ):
            raise PipelineError(
                "Upstream snapshot identity does not match the repository or revision."
            )
        repo_id = upstream_snapshot.repo_id
        model_revision = upstream_snapshot.revision

    cuda_arch = settings.CUDA_ARCHITECTURES
    if toolchain_build is not None:
        if llama_cpp_commit is not None and llama_cpp_commit != toolchain_build.llama_cpp_commit:
            raise PipelineError("Toolchain build identity does not match the llama.cpp revision.")
        llama_cpp_commit = toolchain_build.llama_cpp_commit
        recorded_arch = dict(toolchain_build.cmake_definitions).get("CMAKE_CUDA_ARCHITECTURES")
        if not recorded_arch:
            raise PipelineError("Toolchain build identity does not specify CUDA architectures.")
        cuda_arch = recorded_arch

    sources: dict[str, Path] = {}
    file_records: list[ArtifactFileRecord] = []
    all_files = list(artifacts)
    if mmproj_gguf is not None:
        all_files.append(mmproj_gguf)
    try:
        folded: set[str] = set()
        for src_path in sorted(all_files, key=lambda path: path.name):
            validate_release_filename(src_path.name)
            if src_path.name.casefold() in folded:
                raise ValueError(f"Duplicate release filename: {src_path.name}")
            folded.add(src_path.name.casefold())
            if src_path.is_symlink() or src_path.is_junction() or not src_path.is_file():
                raise ValueError(f"Expected regular artifact does not exist: {src_path}")
            size = src_path.stat().st_size
            if size <= 0:
                raise ValueError(f"Release artifact must not be empty: {src_path}")
            digest = compute_file_sha256(src_path)
            if (
                expected_file_hashes is not None
                and expected_file_hashes.get(src_path.name) != digest
            ):
                raise ValueError(f"Artifact differs from verified pipeline state: {src_path.name}")
            role, quant_type = _infer_role_and_quant(src_path.name)
            artifact_key = hashlib.sha256(f"{src_path.name}:{digest}".encode()).hexdigest()
            sources[src_path.name] = src_path
            file_records.append(
                ArtifactFileRecord(
                    artifact_id=f"{model_slug}:{artifact_key}",
                    filename=src_path.name,
                    role=role,
                    quant_type=quant_type,
                    sha256=digest,
                    size_bytes=size,
                    delivery_mode="copy",
                )
            )
        if expected_file_hashes is not None and set(expected_file_hashes) != set(sources):
            raise ValueError("Release inventory differs from verified pipeline state.")
    except (ValueError, OSError) as exc:
        raise PipelineError(str(exc)) from exc

    manifest = ArtifactManifest(
        manifest_id="pending",
        model_id=repo_id or model_slug,
        model_slug=model_slug,
        model_revision=model_revision,
        build_id="pending",
        run_fingerprint=run_fingerprint,
        build_parameters_hash="pending",
        parent_artifacts=tuple(parent_artifacts or ()),
        toolchain_versions=ToolchainVersions(
            llama_cpp_commit=llama_cpp_commit or "unknown",
            python_version=sys.version.split()[0],
            cuda_arch=cuda_arch,
            llama_cpp_build_id=toolchain_build.build_id if toolchain_build is not None else None,
            llama_cpp_build=toolchain_build,
        ),
        validation_status=validation_status,
        calibration=calibration,
        upstream_snapshot_id=upstream_snapshot.snapshot_id if upstream_snapshot else None,
        upstream_snapshot=upstream_snapshot,
        files=tuple(file_records),
    )

    manifest = manifest.as_versioned()
    release_root = settings.outputs_dir / f"{model_slug}-release"
    _prepare_directory(release_root)
    bundle_dir = release_root / manifest.build_id
    manifest = _promote_bundle(bundle_dir, manifest, sources)
    RegistryStore(settings.data_dir / "registry.sqlite3").register_manifest(manifest)

    logger.info(
        "release_bundle_packaged",
        bundle_dir=str(bundle_dir),
        file_count=len(manifest.files),
        manifest_id=manifest.manifest_id,
    )

    if hf_repo_id:
        repo_url = HfHubAdapter().upload_bundle(
            bundle_dir=bundle_dir, repo_id=hf_repo_id, private=private
        )
        logger.info("release_bundle_published", repo_url=repo_url)

    return bundle_dir
