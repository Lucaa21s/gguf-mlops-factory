import os
from pathlib import Path

from huggingface_hub import HfApi, create_repo, snapshot_download

from gguf_mlops_factory.core.config import settings
from gguf_mlops_factory.core.exceptions import AdapterError
from gguf_mlops_factory.core.fs import compute_file_sha256, validate_repo_id
from gguf_mlops_factory.core.logging import logger


class HfHubAdapter:
    def __init__(self) -> None:
        os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
        self.api = HfApi(token=settings.HF_TOKEN)

    def download_model(self, repo_id: str, revision: str = "main") -> Path:
        safe_repo_id = validate_repo_id(repo_id)
        sanitized = safe_repo_id.replace("/", "__")
        target_dir = settings.data_dir / "upstream" / sanitized
        repo_id = safe_repo_id
        target_dir.mkdir(parents=True, exist_ok=True)

        logger.info("hf_download_start", repo_id=repo_id, revision=revision, target=str(target_dir))
        try:
            downloaded_path = snapshot_download(
                repo_id=repo_id,
                revision=revision,
                local_dir=target_dir,
                token=settings.HF_TOKEN,
            )
        except Exception as exc:
            raise AdapterError(f"Failed to download Hugging Face repo '{repo_id}': {exc}") from exc

        return Path(downloaded_path)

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