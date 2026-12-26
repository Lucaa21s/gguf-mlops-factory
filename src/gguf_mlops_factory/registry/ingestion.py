"""Import immutable release manifests into the local registry."""

import hashlib
import json
from pathlib import Path, PureWindowsPath

from gguf_mlops_factory.core.contracts import ArtifactManifest
from gguf_mlops_factory.core.fs import compute_file_sha256
from gguf_mlops_factory.core.release import verify_release_bundle
from gguf_mlops_factory.registry.store import RegistryStore


def ingest_manifest(manifest_path: Path, store: RegistryStore) -> ArtifactManifest:
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest = ArtifactManifest.model_validate(raw)
    if manifest.schema_version == "2.0":
        if manifest_path.name != "MANIFEST.json":
            raise ValueError("Versioned manifest must be named MANIFEST.json.")
        manifest = verify_release_bundle(manifest_path.parent)
    store.register_manifest(manifest)
    return manifest



def _normalize_legacy_path(raw_path: str) -> Path:
    if "\\" in raw_path:
        win_path = PureWindowsPath(raw_path)
        return Path(*win_path.parts)
    return Path(raw_path)


def _derive_legacy_fingerprint(entry: dict[str, object], artifact_sha256: str) -> str:
    payload = "|".join(
        [
            "legacy",
            str(entry.get("timestamp", "")),
            str(entry.get("model_name", "")),
            str(entry.get("quant_type", "")),
            str(entry.get("mean_kld", "")),
            str(entry.get("same_top_p_pct", "")),
            artifact_sha256,
        ]
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]


def migrate_legacy_history(evals_dir: Path, store: RegistryStore) -> dict[str, int]:
    """Import JSON history when an artifact can be resolved without guessing."""
    imported = {"quality": 0, "benchmarks": 0, "skipped": 0}
    quality_path = evals_dir / "quality.json"
    if quality_path.exists():
        try:
            quality_entries = json.loads(quality_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            quality_entries = []
            imported["skipped"] += 1
        if isinstance(quality_entries, list):
            for entry in quality_entries:
                if not isinstance(entry, dict):
                    imported["skipped"] += 1
                    continue
                if isinstance(entry.get("protocol"), dict) and entry["protocol"].get(
                    "schema_version"
                ) == 2:
                    # Modern evidence is registered at evaluation time; never relabel it
                    # as legacy evidence based on the current contents of a mutable path.
                    imported["skipped"] += 1
                    continue
                raw_model_path = str(entry.get("model_path", ""))
                model_path = _normalize_legacy_path(raw_model_path)
                if not model_path.is_file():
                    imported["skipped"] += 1
                    continue
                artifact_sha256 = compute_file_sha256(model_path, chunk_size=65536)
                artifact_id = store.resolve_artifact_id(model_path, artifact_sha256)
                if artifact_id is None:
                    imported["skipped"] += 1
                    continue
                fingerprint = str(entry.get("eval_fingerprint") or "").strip()
                if not fingerprint:
                    fingerprint = _derive_legacy_fingerprint(entry, artifact_sha256)
                eval_id = hashlib.sha256(
                    f"{artifact_id}:{fingerprint}".encode()
                ).hexdigest()
                store.add_evaluation(
                    eval_id=eval_id,
                    artifact_id=artifact_id,
                    eval_fingerprint=fingerprint,
                    ppl=entry.get("ppl"),
                    mean_kld=entry.get("mean_kld"),
                    same_top_p_pct=entry.get("same_top_p_pct"),
                    status=str(entry.get("status", "unvalidated")),
                    protocol={"legacy_import": True},
                    created_at=str(entry.get("timestamp", "")),
                )
                imported["quality"] += 1

    benchmark_path = evals_dir / "benchmarks.json"
    if benchmark_path.exists():
        try:
            benchmark_entries = json.loads(benchmark_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            benchmark_entries = []
            imported["skipped"] += 1
        if isinstance(benchmark_entries, list):
            for entry in benchmark_entries:
                if not isinstance(entry, dict):
                    imported["skipped"] += 1
                    continue
                if isinstance(entry.get("protocol"), dict) and entry["protocol"].get(
                    "schema_version"
                ) == 2:
                    imported["skipped"] += 1
                    continue
                artifact_id = store.find_unique_artifact_id(
                    str(entry.get("model_name", "")),
                    str(entry.get("quant_type", "")),
                )
                if artifact_id is None:
                    imported["skipped"] += 1
                    continue
                store.add_benchmark(
                    artifact_id=artifact_id,
                    depth=int(entry.get("depth", 0)),
                    pp_tok_s=float(entry.get("pp_tok_s", 0.0)),
                    tg_tok_s=float(entry.get("tg_tok_s", 0.0)),
                    created_at=str(entry.get("timestamp", "")),
                )
                imported["benchmarks"] += 1
    return imported
