"""Exercise immutable release publication without native binaries or network access."""

import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from gguf_mlops_factory.adapters.hf_hub import HfHubAdapter
from gguf_mlops_factory.core.config import settings
from gguf_mlops_factory.core.contracts import ArtifactManifest, ParentArtifactRef
from gguf_mlops_factory.core.exceptions import AdapterError, PipelineError
from gguf_mlops_factory.core.release import verify_release_bundle
from gguf_mlops_factory.features.publisher import package_and_publish
from gguf_mlops_factory.registry import RegistryStore
from gguf_mlops_factory.registry.ingestion import ingest_manifest


@pytest.fixture
def artifact(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(settings, "GGUF_FACTORY_ROOT", tmp_path)
    path = tmp_path / "demo-Q8_0.gguf"
    path.write_bytes(b"GGUF-original")
    return path


def test_versions_coexist_and_retries_do_not_rewrite(artifact: Path) -> None:
    first = package_and_publish("demo", [artifact], run_fingerprint="same")
    first_files = {p.name: p.read_bytes() for p in first.iterdir()}
    manifest = verify_release_bundle(first)
    assert first.name == manifest.build_id
    assert len(manifest.build_parameters_hash) == 64
    assert not artifact.samefile(first / artifact.name)
    assert package_and_publish("demo", [artifact], run_fingerprint="same") == first
    assert {p.name: p.read_bytes() for p in first.iterdir()} == first_files

    artifact.write_bytes(b"GGUF-modified")
    second = package_and_publish("demo", [artifact], run_fingerprint="same")
    assert first != second
    assert {p.name: p.read_bytes() for p in first.iterdir()} == first_files
    assert (second / artifact.name).read_bytes() == artifact.read_bytes()


def test_legacy_release_is_not_changed(artifact: Path) -> None:
    legacy = settings.outputs_dir / "demo-release"
    legacy.mkdir(parents=True)
    (legacy / artifact.name).write_bytes(b"legacy")
    (legacy / "MANIFEST.json").write_text("legacy", encoding="utf-8")
    release = package_and_publish("demo", [artifact])
    assert release.parent == legacy
    assert (legacy / artifact.name).read_bytes() == b"legacy"
    assert (legacy / "MANIFEST.json").read_text(encoding="utf-8") == "legacy"


@pytest.mark.parametrize("damage", ["artifact", "checksum", "manifest", "missing", "extra"])
def test_damaged_release_is_not_repaired_or_registered(
    artifact: Path, damage: str, tmp_path: Path
) -> None:
    release = package_and_publish("demo", [artifact])
    if damage == "artifact":
        (release / artifact.name).write_bytes(b"GGUF-corrupt!")
    elif damage == "checksum":
        (release / "SHA256SUMS.json").write_text("{}", encoding="utf-8")
    elif damage == "manifest":
        manifest_path = release / "MANIFEST.json"
        manifest = ArtifactManifest.model_validate_json(manifest_path.read_bytes())
        changed = manifest.model_copy(update={"model_revision": "tampered"})
        manifest_path.write_bytes(changed.model_dump_json().encode())
    elif damage == "missing":
        (release / artifact.name).unlink()
    else:
        (release / "extra.gguf").write_bytes(b"GGUF")
    before = {p.name: p.read_bytes() for p in release.iterdir()}
    with pytest.raises(PipelineError, match="Release verification failed"):
        package_and_publish("demo", [artifact])
    with pytest.raises((PipelineError, ValueError)):
        ingest_manifest(release / "MANIFEST.json", RegistryStore(tmp_path / "import.sqlite"))
    assert {p.name: p.read_bytes() for p in release.iterdir()} == before


def test_copy_failure_leaves_no_visible_build(
    artifact: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken_copy(source: Path, destination: Path) -> None:
        destination.write_bytes(b"partial")
        raise OSError("simulated disk failure")

    monkeypatch.setattr(
        "gguf_mlops_factory.features.publisher.shutil.copyfile", broken_copy
    )
    with pytest.raises(PipelineError, match="staging or promotion failed"):
        package_and_publish("demo", [artifact])
    assert not list((settings.outputs_dir / "demo-release").iterdir())
    assert not list((settings.data_dir / "release-staging").iterdir())


def test_retry_recovers_registry_failure(
    artifact: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with monkeypatch.context() as patch:
        patch.setattr(
            RegistryStore, "register_manifest", MagicMock(side_effect=RuntimeError("offline"))
        )
        with pytest.raises(RuntimeError, match="offline"):
            package_and_publish("demo", [artifact])
    release, = (settings.outputs_dir / "demo-release").iterdir()
    manifest = verify_release_bundle(release)
    assert package_and_publish("demo", [artifact]) == release
    assert verify_release_bundle(release) == manifest
    store = RegistryStore(settings.data_dir / "registry.sqlite3")
    assert store.resolve_artifact_id(release / artifact.name, manifest.files[0].sha256)


def test_duplicate_content_is_scoped_to_exact_artifact(
    artifact: Path, tmp_path: Path
) -> None:
    other = tmp_path / "demo-Q4_K_M.gguf"
    other.write_bytes(artifact.read_bytes())
    first = package_and_publish("demo", [artifact, other])
    assert package_and_publish("demo", [other, artifact]) == first
    second = package_and_publish(
        "demo", [artifact, other], parent_artifacts=[
            ParentArtifactRef(role="base_gguf", filename="base.gguf", sha256="a" * 64)
        ],
    )
    store = RegistryStore(settings.data_dir / "registry.sqlite3")
    digest = hashlib.sha256(artifact.read_bytes()).hexdigest()
    assert store.find_artifact_id_by_sha256(digest) is None
    ids = {
        store.resolve_artifact_id(bundle / source.name, digest)
        for bundle in (first, second) for source in (artifact, other)
    }
    assert len(ids) == 4
    assert None not in ids
    assert store.resolve_artifact_id(artifact, digest) is None


def test_invalid_inventory_rejected_before_publication(artifact: Path, tmp_path: Path) -> None:
    subdir = tmp_path / "other"
    subdir.mkdir()
    duplicate = subdir / artifact.name.upper()
    duplicate.write_bytes(b"GGUF")
    with pytest.raises(PipelineError, match="Duplicate release filename"):
        package_and_publish("demo", [artifact, duplicate])
    with pytest.raises(PipelineError, match="Expected regular artifact"):
        package_and_publish("demo", [artifact], mmproj_gguf=tmp_path / "mmproj.gguf")
    with pytest.raises(PipelineError, match="differs from verified pipeline state"):
        package_and_publish("demo", [artifact], expected_file_hashes={artifact.name: "0" * 64})
    assert not (settings.outputs_dir / "demo-release").exists()


def test_concurrent_identical_publications(artifact: Path) -> None:
    # Exercise concurrent promotion and registry initialization on a fresh root.
    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [executor.submit(package_and_publish, "demo", [artifact]) for _ in range(2)]
        first, second = [future.result() for future in futures]
    assert first == second
    assert list(first.parent.iterdir()) == [first]
    assert verify_release_bundle(first).build_id == first.name


def test_remote_commit_is_pinned_and_reused(
    artifact: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    release = package_and_publish("demo", [artifact])
    manifest = verify_release_bundle(release)
    prefix = f"builds/{manifest.build_id}/"
    siblings = [
        SimpleNamespace(
            rfilename=prefix + path.name, size=path.stat().st_size,
            blob_id=hashlib.sha1(
                f"blob {path.stat().st_size}\0".encode() + path.read_bytes(),
                usedforsecurity=False,
            ).hexdigest(),
            lfs=None,
        )
        for path in release.iterdir()
    ]
    before = SimpleNamespace(sha="a" * 40, siblings=[])
    after = SimpleNamespace(sha="b" * 40, siblings=siblings)
    adapter = HfHubAdapter()
    api = MagicMock()
    api.model_info.side_effect = [before, after, after]
    api.create_commit.return_value = SimpleNamespace(oid=after.sha)
    monkeypatch.setattr(adapter, "api", api)
    monkeypatch.setattr("gguf_mlops_factory.adapters.hf_hub.create_repo", MagicMock())
    url = adapter.upload_bundle(release, "org/demo")
    assert url == f"https://huggingface.co/org/demo/tree/{after.sha}/{prefix.rstrip('/')}"
    assert api.create_commit.call_args.kwargs["parent_commit"] == before.sha
    assert {
        operation.path_in_repo for operation in api.create_commit.call_args.kwargs["operations"]
    } == {prefix + path.name for path in release.iterdir()}
    assert adapter.upload_bundle(release, "org/demo") == url
    api.create_commit.assert_called_once()


def test_remote_partial_build_is_never_overwritten(
    artifact: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    release = package_and_publish("demo", [artifact])
    adapter = HfHubAdapter()
    api = MagicMock()
    api.model_info.return_value = SimpleNamespace(
        sha="a" * 40,
        siblings=[
            SimpleNamespace(
                rfilename=f"builds/{release.name}/{artifact.name}",
                size=artifact.stat().st_size, blob_id="b" * 40, lfs=None,
            )
        ],
    )
    monkeypatch.setattr(adapter, "api", api)
    monkeypatch.setattr("gguf_mlops_factory.adapters.hf_hub.create_repo", MagicMock())
    with pytest.raises(AdapterError, match="Failed to publish immutable bundle"):
        adapter.upload_bundle(release, "org/demo")
    api.create_commit.assert_not_called()
