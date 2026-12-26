"""Verification shared by the publisher, Hub adapter, and registry ingestion."""

import json
from pathlib import Path
from typing import Any

from gguf_mlops_factory.core.contracts import ArtifactManifest
from gguf_mlops_factory.core.exceptions import PipelineError
from gguf_mlops_factory.core.fs import compute_file_sha256


def release_checksums(manifest: ArtifactManifest) -> dict[str, Any]:
    return {
        "model_slug": manifest.model_slug,
        "generated_at": manifest.created_at,
        "files": {
            item.filename: {"sha256": item.sha256, "size_bytes": item.size_bytes}
            for item in manifest.files
        },
    }


def verify_release_bundle(directory: Path) -> ArtifactManifest:
    """Require a complete flat v2 bundle with matching manifest, inventory and hashes."""
    try:
        if directory.is_symlink() or directory.is_junction() or not directory.is_dir():
            raise ValueError("Unsafe or missing release directory.")
        entries = {entry.name: entry for entry in directory.iterdir()}
        for entry in entries.values():
            if entry.is_symlink() or entry.is_junction() or not entry.is_file():
                raise ValueError(f"Non-regular release entry: {entry.name}")
        manifest = ArtifactManifest.model_validate_json(
            entries["MANIFEST.json"].read_bytes()
        )
        if manifest.schema_version != "2.0":
            raise ValueError("Expected a versioned release manifest.")
        expected = {"MANIFEST.json", "SHA256SUMS.json"} | {f.filename for f in manifest.files}
        if set(entries) != expected:
            raise ValueError("Release file inventory does not match its manifest.")
        if json.loads(entries["SHA256SUMS.json"].read_bytes()) != release_checksums(manifest):
            raise ValueError("Release checksum index does not match its manifest.")
        for item in manifest.files:
            entry = entries[item.filename]
            if entry.stat().st_size != item.size_bytes or compute_file_sha256(entry) != item.sha256:
                raise ValueError(f"Release file integrity mismatch: {item.filename}")
    except (OSError, KeyError, ValueError) as exc:
        raise PipelineError(f"Release verification failed for '{directory}': {exc}") from exc
    return manifest
