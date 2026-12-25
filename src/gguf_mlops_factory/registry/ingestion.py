"""Import immutable release manifests into the local registry."""

import hashlib
import json
from pathlib import Path

from gguf_mlops_factory.core.contracts import ArtifactManifest
from gguf_mlops_factory.registry.store import RegistryStore


def ingest_manifest(manifest_path: Path, store: RegistryStore) -> ArtifactManifest:
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest = ArtifactManifest.model_validate(raw)
    store.register_manifest(manifest)
    return manifest



def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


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
                model_path = Path(str(entry.get("model_path", "")))
                if not model_path.is_file():
                    imported["skipped"] += 1
                    continue
                artifact_id = store.find_artifact_id_by_sha256(_sha256(model_path))
                fingerprint = str(entry.get("eval_fingerprint", ""))
                if artifact_id is None or not fingerprint:
                    imported["skipped"] += 1
                    continue
                eval_id = hashlib.sha256(
                    f"{artifact_id}:{fingerprint}".encode("utf-8")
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
