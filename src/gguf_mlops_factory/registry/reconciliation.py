"""Audit physical versioned releases and recover missing registry records explicitly."""

import re
from pathlib import Path

from gguf_mlops_factory.core.exceptions import PipelineError
from gguf_mlops_factory.core.release import verify_release_bundle
from gguf_mlops_factory.registry.store import RegistryStore

_BUILD = re.compile(r"build-[0-9a-f]{64}")


def reconcile_releases(
    outputs_dir: Path, store: RegistryStore, *, repair: bool = False
) -> list[dict[str, str]]:
    """Verify local bundles, report discrepancies, and optionally register verified evidence."""
    results: list[dict[str, str]] = []
    inspected: set[Path] = set()
    recovered: set[str] = set()

    def report(status: str, path: Path | None, build_id: str, detail: str) -> None:
        results.append({
            "status": status, "path": str(path) if path is not None else "",
            "build_id": build_id, "detail": detail,
        })

    if outputs_dir.is_symlink() or outputs_dir.is_junction():
        raise PipelineError("Linked outputs directory is not supported for reconciliation.")
    if outputs_dir.exists():
        for parent in sorted(outputs_dir.iterdir()):
            if not parent.name.endswith("-release"):
                continue
            if parent.is_symlink() or parent.is_junction() or not parent.is_dir():
                report("invalid", parent, "", "Unsafe release root.")
                continue
            for directory in sorted(parent.iterdir()):
                if _BUILD.fullmatch(directory.name) is None:
                    continue  # Legacy root files and unrelated entries are not migrated.
                inspected.add(directory)
                try:
                    manifest = verify_release_bundle(directory)
                    if (
                        manifest.build_id != directory.name
                        or parent.name != f"{manifest.model_slug}-release"
                    ):
                        raise PipelineError("Release directory does not match manifest identity.")
                except PipelineError as exc:
                    report("invalid", directory, directory.name, str(exc))
                    continue
                try:
                    status = store.inspect_manifest(manifest)
                    if repair and status != "registered":
                        store.register_manifest(manifest)
                        recovered.add(manifest.build_id)
                        report(
                            "repaired", directory, manifest.build_id, "Verified evidence restored."
                        )
                    else:
                        report(status, directory, manifest.build_id, "Bundle integrity verified.")
                except ValueError as exc:
                    report("conflict", directory, manifest.build_id, str(exc))

    for build_id, registered_manifest in store.list_manifest_evidence():
        if registered_manifest is None:
            # Earlier schemas may not contain a slug or a complete manifest.
            if build_id not in recovered and not any(p.name == build_id for p in inspected):
                report(
                    "unknown_location", None, build_id, "Complete manifest evidence unavailable."
                )
            continue
        if registered_manifest.schema_version != "2.0":
            continue
        expected = outputs_dir / f"{registered_manifest.model_slug}-release" / build_id
        if expected not in inspected:
            report("missing", expected, build_id, "Registered v2 bundle not found in outputs.")
    return results
