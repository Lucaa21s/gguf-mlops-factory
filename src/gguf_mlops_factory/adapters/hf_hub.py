import hashlib
import os
from pathlib import Path

from huggingface_hub import HfApi, create_repo, snapshot_download

from gguf_mlops_factory.core.config import settings
from gguf_mlops_factory.core.exceptions import AdapterError
from gguf_mlops_factory.core.fs import compute_file_sha256, validate_commit_sha, validate_repo_id
from gguf_mlops_factory.core.logging import logger


class HfHubAdapter:
    def __init__(self) -> None:
        os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
        self.api = HfApi(token=settings.HF_TOKEN)

    def resolve_revision(self, repo_id: str, revision: str = "main") -> str:
        """Resolve a model ref to an immutable full commit SHA."""
        safe_repo_id = validate_repo_id(repo_id)
        if not revision.strip():
            raise AdapterError("Model revision must not be empty.")
        try:
            return validate_commit_sha(revision, label="model revision")
        except ValueError:
            pass

        try:
            sha = self.api.model_info(repo_id=safe_repo_id, revision=revision).sha
        except Exception as exc:
            raise AdapterError(
                f"Failed to resolve Hugging Face revision '{revision}' for '{safe_repo_id}'."
            ) from exc
        if not isinstance(sha, str):
            raise AdapterError("Hugging Face did not return a model commit SHA.")
        try:
            return validate_commit_sha(sha, label="model revision")
        except ValueError as exc:
            raise AdapterError(str(exc)) from exc

    def download_model(self, repo_id: str, revision: str = "main") -> Path:
        safe_repo_id = validate_repo_id(repo_id)
        resolved_revision = self.resolve_revision(safe_repo_id, revision)
        # A digest avoids ambiguous owner/name encodings and case-insensitive path collisions.
        repo_key = hashlib.sha256(safe_repo_id.encode("utf-8")).hexdigest()
        target_dir = settings.data_dir / "upstream" / "v2" / repo_key / resolved_revision
        target_dir.mkdir(parents=True, exist_ok=True)

        logger.info(
            "hf_download_start",
            repo_id=safe_repo_id,
            revision=resolved_revision,
            target=str(target_dir),
        )
        try:
            downloaded_path = snapshot_download(
                repo_id=safe_repo_id,
                revision=resolved_revision,
                local_dir=target_dir,
                token=settings.HF_TOKEN,
            )
        except Exception as exc:
            raise AdapterError(
                f"Failed to download Hugging Face repo '{safe_repo_id}' at '{resolved_revision}'."
            ) from exc

        if Path(downloaded_path).resolve() != target_dir.resolve():
            raise AdapterError("Hugging Face returned an unexpected snapshot directory.")
        return target_dir

    def compute_sha256(self, file_path: Path) -> str:
        return compute_file_sha256(file_path)

    def upload_bundle(self, bundle_dir: Path, repo_id: str, private: bool = True) -> str:
        repo_id = validate_repo_id(repo_id)
        if not bundle_dir.exists() or not bundle_dir.is_dir():
            raise AdapterError(f"Bundle directory does not exist: {bundle_dir}")

        logger.info("hf_upload_start", repo_id=repo_id, bundle_dir=str(bundle_dir))
        try:
            create_repo(
                repo_id=repo_id,
                repo_type="model",
                private=private,
                exist_ok=True,
                token=settings.HF_TOKEN,
            )
            self.api.upload_folder(
                repo_id=repo_id,
                folder_path=str(bundle_dir),
                repo_type="model",
                token=settings.HF_TOKEN,
            )
        except Exception as exc:
            raise AdapterError(f"Failed to upload bundle to '{repo_id}': {exc}") from exc

        return f"https://huggingface.co/{repo_id.lstrip('/')}"