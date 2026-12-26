from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from gguf_mlops_factory.adapters.hf_hub import HfHubAdapter
from gguf_mlops_factory.core.config import settings
from gguf_mlops_factory.core.exceptions import AdapterError


def test_download_resolves_moving_ref_and_isolates_revisions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "GGUF_FACTORY_ROOT", tmp_path)
    hub = HfHubAdapter()
    model_info = MagicMock(
        side_effect=[SimpleNamespace(sha="a" * 40), SimpleNamespace(sha="b" * 40)]
    )
    download = MagicMock(side_effect=lambda **kwargs: str(kwargs["local_dir"]))
    monkeypatch.setattr(hub.api, "model_info", model_info)
    monkeypatch.setattr("gguf_mlops_factory.adapters.hf_hub.snapshot_download", download)

    first = hub.download_model("owner/model")
    second = hub.download_model("owner/model")

    assert first.parent == second.parent
    assert first.name == "a" * 40
    assert second.name == "b" * 40
    assert first != second
    assert model_info.call_count == 2
    assert [call.kwargs["revision"] for call in download.call_args_list] == [
        "a" * 40,
        "b" * 40,
    ]


def test_snapshot_paths_do_not_collide_for_distinct_repository_ids(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "GGUF_FACTORY_ROOT", tmp_path)
    hub = HfHubAdapter()
    model_info = MagicMock()
    monkeypatch.setattr(hub.api, "model_info", model_info)
    monkeypatch.setattr(
        "gguf_mlops_factory.adapters.hf_hub.snapshot_download",
        lambda **kwargs: str(kwargs["local_dir"]),
    )

    paths = [
        hub.download_model(repo_id, "a" * 40)
        for repo_id in ("owner/model", "owner__model", "OWNER/model")
    ]
    assert len(set(paths)) == 3
    model_info.assert_not_called()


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
