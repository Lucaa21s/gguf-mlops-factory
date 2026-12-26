import hashlib
import json
import os
import shutil
import sys
import uuid
from datetime import UTC, datetime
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
)
from gguf_mlops_factory.core.exceptions import PipelineError
from gguf_mlops_factory.core.fs import (
    atomic_write_json,
    atomic_write_text,
    compute_file_sha256,
    validate_slug,
)
from gguf_mlops_factory.core.logging import logger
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


def _materialize_artifact(
    src_path: Path,
    dest_path: Path,
    src_sha256: str,
    hub: HfHubAdapter,
) -> str:
    """Place artifact atomically using hardlink with cross-volume copy fallback.

    Refuses to silently overwrite an existing file with a different SHA-256.
    """
    if src_path.resolve() == dest_path.resolve():
        return "existing"

    if dest_path.exists():
        existing_sha = hub.compute_sha256(dest_path)
        if existing_sha == src_sha256:
            return "existing"
        raise PipelineError(
            f"Refusing to overwrite immutable artifact '{dest_path}' with different content "
            f"(existing={existing_sha[:12]}, new={src_sha256[:12]})."
        )

    try:
        os.link(src_path, dest_path)
        return "hardlink"
    except OSError:
        tmp_path = dest_path.with_name(f".{dest_path.name}.{uuid.uuid4().hex}.tmp")
        try:
            shutil.copy2(src_path, tmp_path)
            os.replace(tmp_path, dest_path)
        except OSError as exc:
            tmp_path.unlink(missing_ok=True)
            raise PipelineError(f"Failed to materialize artifact '{dest_path}': {exc}") from exc
        return "copy"


def _compute_build_params_hash(
    model_id: str,
    model_revision: str,
    run_fingerprint: str,
    file_hashes: dict[str, str],
    toolchain_build_id: str | None = None,
    calibration: CalibrationIdentity | None = None,
    upstream_snapshot_id: str | None = None,
) -> str:
    payload = json.dumps(
        {
            "model_id": model_id,
            "model_revision": model_revision,
            "run_fingerprint": run_fingerprint,
            "files": dict(sorted(file_hashes.items())),
            **({"llama_cpp_build_id": toolchain_build_id} if toolchain_build_id else {}),
            **({"calibration": calibration.model_dump(mode="json")} if calibration else {}),
            **({"upstream_snapshot_id": upstream_snapshot_id} if upstream_snapshot_id else {}),
        },
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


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

    bundle_dir = settings.outputs_dir / f"{model_slug}-release"
    bundle_dir.mkdir(parents=True, exist_ok=True)

    hub = HfHubAdapter()
    checksums: dict[str, dict[str, str | int]] = {}
    file_records: list[ArtifactFileRecord] = []
    file_hashes: dict[str, str] = {}

    all_files = list(artifacts)
    if mmproj_gguf is not None and mmproj_gguf.exists():
        all_files.append(mmproj_gguf)

    for src_path in all_files:
        if not src_path.exists():
            raise PipelineError(f"Expected artifact does not exist: {src_path}")

        src_sha256 = hub.compute_sha256(src_path)
        dest_path = bundle_dir / src_path.name
        delivery_mode = _materialize_artifact(
            src_path=src_path,
            dest_path=dest_path,
            src_sha256=src_sha256,
            hub=hub,
        )

        # Verify integrity when copied; hardlink/existing refer to identical content
        final_sha256 = (
            compute_file_sha256(dest_path) if delivery_mode == "copy" else src_sha256
        )
        if final_sha256 != src_sha256:
            raise PipelineError(
                f"SHA-256 mismatch after materializing '{dest_path}': "
                f"expected {src_sha256}, got {final_sha256}."
            )

        size_bytes = dest_path.stat().st_size
        role, quant_type = _infer_role_and_quant(dest_path.name)
        checksums[dest_path.name] = {
            "sha256": final_sha256,
            "size_bytes": size_bytes,
        }
        file_hashes[dest_path.name] = final_sha256
        file_records.append(
            ArtifactFileRecord(
                artifact_id=f"{model_slug}:{final_sha256[:12]}",
                filename=dest_path.name,
                role=role,
                quant_type=quant_type,
                sha256=final_sha256,
                size_bytes=size_bytes,
                delivery_mode=delivery_mode,  # type: ignore[arg-type]
            )
        )

    model_id = repo_id or model_slug
    params_hash = _compute_build_params_hash(
        model_id=model_id,
        model_revision=model_revision,
        run_fingerprint=run_fingerprint,
        file_hashes=file_hashes,
        toolchain_build_id=toolchain_build.build_id if toolchain_build is not None else None,
        calibration=calibration,
        upstream_snapshot_id=upstream_snapshot.snapshot_id if upstream_snapshot else None,
    )
    build_id = (
        f"build-{run_fingerprint}" if run_fingerprint != "unknown" else f"build-{params_hash[:12]}"
    )
    manifest_id = f"manifest-{params_hash}"

    manifest = ArtifactManifest(
        manifest_id=manifest_id,
        model_id=model_id,
        model_revision=model_revision,
        build_id=build_id,
        run_fingerprint=run_fingerprint,
        build_parameters_hash=params_hash,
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

    manifest_path = bundle_dir / "MANIFEST.json"
    if manifest_path.exists():
        existing_raw = json.loads(manifest_path.read_text(encoding="utf-8"))
        if existing_raw.get("manifest_id") != manifest.manifest_id:
            raise PipelineError(
                f"Refusing to overwrite immutable MANIFEST.json in '{bundle_dir}' "
                f"(existing={existing_raw.get('manifest_id')}, new={manifest.manifest_id})."
            )
    else:
        atomic_write_text(manifest_path, manifest.model_dump_json(indent=2))

    legacy_manifest = {
        "model_slug": model_slug,
        "generated_at": datetime.now(UTC).isoformat(),
        "files": checksums,
    }
    legacy_path = bundle_dir / "SHA256SUMS.json"
    atomic_write_json(legacy_path, legacy_manifest)

    RegistryStore(settings.data_dir / "registry.sqlite3").register_manifest(manifest)

    logger.info(
        "release_bundle_packaged",
        bundle_dir=str(bundle_dir),
        file_count=len(checksums),
        manifest_id=manifest.manifest_id,
    )

    if hf_repo_id:
        repo_url = hub.upload_bundle(bundle_dir=bundle_dir, repo_id=hf_repo_id, private=private)
        logger.info("release_bundle_published", repo_url=repo_url)

    return bundle_dir