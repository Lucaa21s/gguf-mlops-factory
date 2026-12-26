"""Verify release inventory without guessing, overwriting, or deleting artifacts."""

import sqlite3
from pathlib import Path

import pytest

from gguf_mlops_factory.core.config import settings
from gguf_mlops_factory.core.release import verify_release_bundle
from gguf_mlops_factory.features.publisher import package_and_publish
from gguf_mlops_factory.registry import RegistryStore
from gguf_mlops_factory.registry.reconciliation import reconcile_releases


@pytest.fixture
def release(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(settings, "GGUF_FACTORY_ROOT", tmp_path)
    artifact = tmp_path / "demo-Q8_0.gguf"
    artifact.write_bytes(b"GGUF-verified")
    return package_and_publish("demo", [artifact])


def test_recover_unregistered_release_only_with_explicit_repair(
    release: Path, tmp_path: Path
) -> None:
    store = RegistryStore(tmp_path / "new-registry.sqlite3")
    manifest = verify_release_bundle(release)
    results = reconcile_releases(settings.outputs_dir, store)
    assert [r["status"] for r in results] == ["unregistered"]
    assert store.get_manifest(manifest.build_id) is None
    repaired = reconcile_releases(settings.outputs_dir, store, repair=True)
    assert [r["status"] for r in repaired] == ["repaired"]
    assert store.get_manifest(manifest.build_id) == manifest
    assert [r["status"] for r in reconcile_releases(settings.outputs_dir, store)] == ["registered"]


def test_missing_and_corrupt_bundles_are_never_repaired(
    release: Path, tmp_path: Path
) -> None:
    store = RegistryStore(settings.data_dir / "registry.sqlite3")
    artifact = release / "demo-Q8_0.gguf"
    artifact.write_bytes(b"corrupted")
    result = reconcile_releases(settings.outputs_dir, store, repair=True)
    assert [r["status"] for r in result] == ["invalid"]
    assert artifact.read_bytes() == b"corrupted"
    moved = tmp_path / "moved"
    release.rename(moved)
    result = reconcile_releases(settings.outputs_dir, store, repair=True)
    assert [r["status"] for r in result] == ["missing"]
    assert moved.exists()
    assert not release.exists()


def test_conflicting_registry_rows_are_not_overwritten(release: Path) -> None:
    store = RegistryStore(settings.data_dir / "registry.sqlite3")
    with sqlite3.connect(store.database_path) as connection:
        connection.execute("UPDATE artifacts SET sha256=?", ("0" * 64,))
    report = reconcile_releases(settings.outputs_dir, store, repair=True)
    assert [r["status"] for r in report] == ["conflict"]
    with sqlite3.connect(store.database_path) as connection:
        assert connection.execute("SELECT sha256 FROM artifacts").fetchone()[0] == "0" * 64
    assert verify_release_bundle(release).build_id == release.name
