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
    ParentArtifactRef,
    ToolchainVersions,
    ValidationStatus,
)
from gguf_mlops_factory.core.exceptions import PipelineError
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
) -> str:
    payload = json.dumps(
        {
            "model_id": model_id,
            "model_revision": model_revision,
            "run_fingerprint": run_fingerprint,
            "files": dict(sorted(file_hashes.items())),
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
) -> Path:
    if not artifacts:
        raise PipelineError("No quantized GGUF artifacts provided for packaging.")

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

        # Verify integrity when copied or linked from a different path
        final_sha256 = hub.compute_sha256(dest_path)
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

    legacy_manifest = {
        "model_slug": model_slug,
        "generated_at": datetime.now(UTC).isoformat(),
        "files": checksums,
    }
    legacy_path = bundle_dir / "SHA256SUMS.json"
    legacy_path.write_text(json.dumps(legacy_manifest, indent=2), encoding="utf-8")

    model_id = repo_id or model_slug
    params_hash = _compute_build_params_hash(
        model_id=model_id,
        model_revision=model_revision,
        run_fingerprint=run_fingerprint,
        file_hashes=file_hashes,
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
            cuda_arch=settings.CUDA_ARCHITECTURES,
        ),
        validation_status=validation_status,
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
        tmp_manifest = bundle_dir / f".MANIFEST.{uuid.uuid4().hex}.tmp"
        tmp_manifest.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
        os.replace(tmp_manifest, manifest_path)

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