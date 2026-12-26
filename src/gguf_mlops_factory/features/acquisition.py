from pathlib import Path

from gguf_mlops_factory.adapters.hf_hub import HfHubAdapter
from gguf_mlops_factory.adapters.upstream_integrity import VerifiedSnapshot
from gguf_mlops_factory.core.exceptions import PipelineError
from gguf_mlops_factory.core.logging import logger


def resolve_model_revision(repo_id: str, revision: str = "main") -> str:
    """Return the immutable source revision used by the pipeline."""
    return HfHubAdapter().resolve_revision(repo_id=repo_id, revision=revision)


def acquire_model(repo_id: str, revision: str = "main") -> Path:
    return acquire_verified_model(repo_id, revision).directory


def acquire_verified_model(repo_id: str, revision: str = "main") -> VerifiedSnapshot:
    """Return the verified model directory and its immutable source identity."""
    snapshot = HfHubAdapter().download_verified_model(repo_id=repo_id, revision=revision)
    local_dir = snapshot.directory

    safetensors_files = list(local_dir.glob("*.safetensors"))
    config_file = local_dir / "config.json"
    if not config_file.is_file() or not any(path.is_file() for path in safetensors_files):
        raise PipelineError(
            f"Downloaded repo '{repo_id}' at '{local_dir}' is missing config.json or safetensors."
        )

    logger.info(
        "acquisition_verified",
        repo_id=repo_id,
        safetensors_count=len(safetensors_files),
        local_dir=str(local_dir),
        snapshot_id=snapshot.identity.snapshot_id,
    )
    return snapshot