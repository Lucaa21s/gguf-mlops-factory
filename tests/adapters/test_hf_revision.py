import hashlib
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from gguf_mlops_factory.adapters.hf_hub import HfHubAdapter
from gguf_mlops_factory.core.config import settings
from gguf_mlops_factory.core.exceptions import AdapterError


def _git_sibling(path: str, content: bytes) -> SimpleNamespace:
    oid = hashlib.sha1(f"blob {len(content)}\0".encode() + content, usedforsecurity=False)
    return SimpleNamespace(rfilename=path, size=len(content), blob_id=oid.hexdigest(), lfs=None)


def _download(*, local_dir: Path, **_kwargs: object) -> str:
    (local_dir / "config.json").write_bytes(b"{}")
    return str(local_dir)


def test_download_resolves_moving_ref_and_isolates_revisions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "GGUF_FACTORY_ROOT", tmp_path)
    hub = HfHubAdapter()
    model_info = MagicMock(
        side_effect=[
            SimpleNamespace(sha="a" * 40),
            SimpleNamespace(sha="a" * 40, siblings=[_git_sibling("config.json", b"{}")]),
            SimpleNamespace(sha="b" * 40),
            SimpleNamespace(sha="b" * 40, siblings=[_git_sibling("config.json", b"{}")]),
        ]
    )
    download = MagicMock(side_effect=_download)
    monkeypatch.setattr(hub.api, "model_info", model_info)
    monkeypatch.setattr("gguf_mlops_factory.adapters.hf_hub.snapshot_download", download)

    first = hub.download_model("owner/model")
    second = hub.download_model("owner/model")

    assert first.parent == second.parent
    assert first.name == "a" * 40
    assert second.name == "b" * 40
    assert first != second
    assert model_info.call_count == 4
    assert model_info.call_args_list[1].kwargs["files_metadata"] is True
    assert model_info.call_args_list[3].kwargs["revision"] == "b" * 40
    assert [call.kwargs["revision"] for call in download.call_args_list] == [
        "a" * 40,
        "b" * 40,
    ]


def test_snapshot_paths_do_not_collide_for_distinct_repository_ids(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "GGUF_FACTORY_ROOT", tmp_path)
    hub = HfHubAdapter()
    model_info = MagicMock(
        return_value=SimpleNamespace(sha="a" * 40, siblings=[_git_sibling("config.json", b"{}")])
    )
    monkeypatch.setattr(hub.api, "model_info", model_info)
    monkeypatch.setattr("gguf_mlops_factory.adapters.hf_hub.snapshot_download", _download)

    paths = [
        hub.download_model(repo_id, "a" * 40)
        for repo_id in ("owner/model", "owner__model", "OWNER/model")
    ]
    assert len(set(paths)) == 3
    assert model_info.call_count == 3
    assert all(call.kwargs["files_metadata"] for call in model_info.call_args_list)


@pytest.mark.parametrize("sha", [None, "", "main", "../../outside"])
def test_invalid_hub_revision_fails_before_snapshot_download(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sha: str | None
) -> None:
    monkeypatch.setattr(settings, "GGUF_FACTORY_ROOT", tmp_path)
    hub = HfHubAdapter()
    monkeypatch.setattr(hub.api, "model_info", MagicMock(return_value=SimpleNamespace(sha=sha)))
    download = MagicMock()
    monkeypatch.setattr("gguf_mlops_factory.adapters.hf_hub.snapshot_download", download)

    with pytest.raises(AdapterError, match="SHA"):
        hub.download_model("owner/model", "main")

    download.assert_not_called()
    assert not (tmp_path / "data" / "upstream").exists()
