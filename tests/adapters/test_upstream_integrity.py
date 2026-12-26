import hashlib
import os
import stat
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from gguf_mlops_factory.adapters.hf_hub import HfHubAdapter
from gguf_mlops_factory.adapters.upstream_integrity import (
    SnapshotFileMismatch,
    parse_hub_files,
    revalidate_snapshot,
    verify_downloaded_snapshot,
)
from gguf_mlops_factory.core.config import settings
from gguf_mlops_factory.core.exceptions import AdapterError

REVISION = "a" * 40
REPO = "org/model"


def _sibling(path: str, content: bytes, *, lfs: bool = False) -> SimpleNamespace:
    git_oid = hashlib.sha1(
        f"blob {len(content)}\0".encode() + content, usedforsecurity=False
    ).hexdigest()
    return SimpleNamespace(
        rfilename=path,
        size=len(content),
        blob_id=git_oid,
        lfs=(
            SimpleNamespace(size=len(content), sha256=hashlib.sha256(content).hexdigest())
            if lfs else None
        ),
    )


def test_snapshot_verifies_every_file_and_excludes_only_sdk_metadata(tmp_path: Path) -> None:
    files = {
        "config.json": b'{"model_type":"test"}\r\n',
        "model-00001.safetensors": b"weights",
        "tokenizer/tokenizer.json": b"tokenizer",
        "empty.txt": b"",
    }
    siblings = [_sibling(path, data, lfs=path.endswith(".safetensors"))
                for path, data in files.items()]
    for path, content in files.items():
        target = tmp_path / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
    metadata = tmp_path / ".cache" / "huggingface" / "download"
    metadata.mkdir(parents=True)
    (metadata / "config.json.metadata").write_bytes(b"untrusted cache metadata")

    first = verify_downloaded_snapshot(tmp_path, REPO, REVISION, parse_hub_files(siblings))
    second = verify_downloaded_snapshot(
        tmp_path, REPO, REVISION, parse_hub_files(list(reversed(siblings)))
    )
    assert first == second
    assert first.snapshot_id == second.snapshot_id
    assert len(first.snapshot_id) == 64
    assert [file.path for file in first.files] == sorted(files)
    for item in first.files:
        assert item.sha256 == hashlib.sha256(files[item.path]).hexdigest()
        assert item.size_bytes == len(files[item.path])
        assert item.remote_digest_type == (
            "lfs-sha256" if item.path.endswith(".safetensors") else "git-blob-sha1"
        )
    revalidate_snapshot(tmp_path, first)


@pytest.mark.parametrize(
    "bad_path", [
        "../outside", "/absolute", "C:/outside", "a\\b", "a:b", "a//b",
        "a/./b", "a/../b", "CON.txt", "trailing. ", ".cache/huggingface/file",
        ".git/config",
    ],
)
def test_invalid_remote_path_rejected(bad_path: str) -> None:
    with pytest.raises(AdapterError, match="path"):
        parse_hub_files([_sibling(bad_path, b"data")])


@pytest.mark.parametrize(
    "paths", [
        ["model", "model"],
        ["TOKENIZER.json", "tokenizer.json"],
        ["Dir/a", "dir/b"],
        ["a", "a/b"],
    ],
)
def test_conflicting_remote_paths_rejected(paths: list[str]) -> None:
    with pytest.raises(AdapterError, match="Duplicate|collision"):
        parse_hub_files([_sibling(path, b"data") for path in paths])


@pytest.mark.parametrize("bad_metadata", ["size", "blob", "lfs_digest", "lfs_size", "empty"])
def test_incomplete_remote_metadata_fails_closed(bad_metadata: str) -> None:
    sibling = _sibling("model.safetensors", b"data", lfs=bad_metadata.startswith("lfs"))
    if bad_metadata == "size":
        sibling.size = None
    elif bad_metadata == "blob":
        sibling.blob_id = "invalid"
    elif bad_metadata == "lfs_digest":
        sibling.lfs.sha256 = "invalid"
    elif bad_metadata == "lfs_size":
        sibling.lfs.size = 999
    with pytest.raises(AdapterError, match="inventory|metadata|size"):
        parse_hub_files([] if bad_metadata == "empty" else [sibling])


@pytest.mark.parametrize("lfs", [False, True])
def test_same_size_corruption_rejected_for_git_and_lfs(tmp_path: Path, lfs: bool) -> None:
    (tmp_path / "file").write_bytes(b"wrong")
    expected = parse_hub_files([_sibling("file", b"right", lfs=lfs)])
    with pytest.raises(SnapshotFileMismatch, match="digest mismatch"):
        verify_downloaded_snapshot(tmp_path, REPO, REVISION, expected)


def test_snapshot_revalidation_detects_extra_missing_and_modified_files(tmp_path: Path) -> None:
    file = tmp_path / "config.json"
    file.write_bytes(b"source")
    identity = verify_downloaded_snapshot(
        tmp_path, REPO, REVISION, parse_hub_files([_sibling(file.name, b"source")])
    )
    extra = tmp_path / "extra.safetensors"
    extra.write_bytes(b"unexpected")
    with pytest.raises(AdapterError, match="Unexpected"):
        revalidate_snapshot(tmp_path, identity)
    extra.unlink()
    file.write_bytes(b"tamper")
    with pytest.raises(SnapshotFileMismatch, match="changed after acquisition"):
        revalidate_snapshot(tmp_path, identity)
    file.unlink()
    with pytest.raises(AdapterError, match="missing"):
        revalidate_snapshot(tmp_path, identity)


def test_linked_entries_rejected_without_reading_target(tmp_path: Path) -> None:
    root = tmp_path / "snapshot"
    root.mkdir()
    outside = tmp_path / "outside"
    outside.write_bytes(b"secret")
    try:
        (root / "config.json").symlink_to(outside)
    except OSError:
        pytest.skip("Symbolic links require additional privileges on this host.")
    with pytest.raises(AdapterError, match="Linked"):
        verify_downloaded_snapshot(
            root, REPO, REVISION, parse_hub_files([_sibling("config.json", b"secret")])
        )
    assert outside.read_bytes() == b"secret"


def _mock_hub(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[HfHubAdapter, MagicMock, MagicMock]:
    monkeypatch.setattr(settings, "GGUF_FACTORY_ROOT", tmp_path)
    hub = HfHubAdapter()
    files = [
        _sibling("config.json", b"{}"),
        _sibling("model.safetensors", b"weights", lfs=True),
        _sibling("nested/tokenizer.json", b"tokens"),
    ]
    model_info = MagicMock(return_value=SimpleNamespace(sha=REVISION, siblings=files))
    monkeypatch.setattr(hub.api, "model_info", model_info)

    def snapshot_download(*, local_dir: Path, **_kwargs: object) -> str:
        (local_dir / "config.json").write_bytes(b"{}")
        # A stale Hub cache returns corrupted weights; the nested file is missing.
        (local_dir / "model.safetensors").write_bytes(b"corrupt")
        meta = local_dir / ".cache" / "huggingface"
        meta.mkdir(parents=True, exist_ok=True)
        (meta / "metadata").write_bytes(b"SDK metadata")
        return str(local_dir)

    def repair(*, local_dir: Path, filename: str, **_kwargs: object) -> str:
        path = local_dir / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes({"model.safetensors": b"weights", "nested/tokenizer.json": b"tokens"}[
            filename
        ])
        return str(path)

    download = MagicMock(side_effect=snapshot_download)
    repair_download = MagicMock(side_effect=repair)
    monkeypatch.setattr("gguf_mlops_factory.adapters.hf_hub.snapshot_download", download)
    monkeypatch.setattr("gguf_mlops_factory.adapters.hf_hub.hf_hub_download", repair_download)
    return hub, download, repair_download


def test_hub_repairs_only_missing_or_corrupted_files_at_pinned_revision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hub, download, repair = _mock_hub(tmp_path, monkeypatch)
    snapshot = hub.download_verified_model(REPO, REVISION)
    assert snapshot.identity.revision == REVISION
    assert snapshot.identity.repo_id == REPO
    assert len(snapshot.identity.files) == 3
    assert (snapshot.directory / "model.safetensors").read_bytes() == b"weights"
    assert [call.kwargs["filename"] for call in repair.call_args_list] == [
        "model.safetensors", "nested/tokenizer.json",
    ]
    for call in repair.call_args_list:
        assert call.kwargs["force_download"] is True
        assert call.kwargs["revision"] == REVISION
        assert call.kwargs["repo_id"] == REPO
    assert download.call_args.kwargs["revision"] == REVISION
    revalidate_snapshot(snapshot.directory, snapshot.identity)


def test_failed_targeted_repair_does_not_return_verified_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hub, _, repair = _mock_hub(tmp_path, monkeypatch)

    def bad_repair(*, local_dir: Path, filename: str, **_kwargs: object) -> str:
        return str(local_dir / filename)

    repair.side_effect = bad_repair
    with pytest.raises(SnapshotFileMismatch, match="digest mismatch"):
        hub.download_verified_model(REPO, REVISION)
    repair.assert_called_once()


def test_changed_revision_metadata_rejected_before_download(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hub, download, repair = _mock_hub(tmp_path, monkeypatch)
    monkeypatch.setattr(
        hub.api, "model_info", MagicMock(return_value=SimpleNamespace(sha="b" * 40))
    )
    with pytest.raises(AdapterError, match="unexpected revision"):
        hub.download_verified_model(REPO, REVISION)
    download.assert_not_called()
    repair.assert_not_called()
    assert not settings.data_dir.exists()


def test_extra_local_file_rejected_without_deleting_or_downloading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hub, download, repair = _mock_hub(tmp_path, monkeypatch)
    key = hashlib.sha256(REPO.encode()).hexdigest()
    target = settings.data_dir / "upstream" / "v2" / key / REVISION
    target.mkdir(parents=True)
    extra = target / "unexpected.safetensors"
    extra.write_bytes(b"stale or user-owned")
    with pytest.raises(AdapterError, match="Unexpected"):
        hub.download_verified_model(REPO, REVISION)
    assert extra.read_bytes() == b"stale or user-owned"
    download.assert_not_called()
    repair.assert_not_called()


def test_linked_cache_directory_is_rejected_before_download(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hub, download, repair = _mock_hub(tmp_path, monkeypatch)
    outside = tmp_path / "outside"
    outside.mkdir()
    settings.data_dir.mkdir()
    try:
        (settings.data_dir / "upstream").symlink_to(outside, target_is_directory=True)
    except OSError:
        pytest.skip("Symbolic links require additional privileges on this host.")
    with pytest.raises(AdapterError, match="Unsafe upstream cache"):
        hub.download_verified_model(REPO, REVISION)
    assert not list(outside.iterdir())
    download.assert_not_called()
    repair.assert_not_called()



def test_handle_mutation_during_hash_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    content = b"source"
    (tmp_path / "config.json").write_bytes(content)
    expected = parse_hub_files([_sibling("config.json", content)])
    real_fstat = os.fstat
    calls = 0

    def changing_fstat(fd: int) -> os.stat_result:
        nonlocal calls
        value = real_fstat(fd)
        calls += 1
        if calls == 2:
            # Simulate an observed size change while the file descriptor is open.
            fields = list(value)
            fields[stat.ST_SIZE] += 1
            return os.stat_result(fields)
        return value

    monkeypatch.setattr(os, "fstat", changing_fstat)
    with pytest.raises(AdapterError, match="changed while hashing"):
        verify_downloaded_snapshot(tmp_path, REPO, REVISION, expected)
