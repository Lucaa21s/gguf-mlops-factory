"""Import immutable release manifests into the local registry."""

import json
from pathlib import Path

from gguf_mlops_factory.core.contracts import ArtifactManifest
from gguf_mlops_factory.registry.store import RegistryStore


def ingest_manifest(manifest_path: Path, store: RegistryStore) -> ArtifactManifest:
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest = ArtifactManifest.model_validate(raw)
    store.register_manifest(manifest)
    return manifest
