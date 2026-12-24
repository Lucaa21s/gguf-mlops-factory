import json
import shutil
from datetime import UTC, datetime
from pathlib import Path

from gguf_mlops_factory.adapters.hf_hub import HfHubAdapter
from gguf_mlops_factory.core.config import settings
from gguf_mlops_factory.core.exceptions import PipelineError
from gguf_mlops_factory.core.logging import logger


def package_and_publish(
    model_slug: str,
    artifacts: list[Path],
    mmproj_gguf: Path | None = None,
    hf_repo_id: str | None = None,
    private: bool = True,
) -> Path:
    if not artifacts:
        raise PipelineError("No quantized GGUF artifacts provided for packaging.")

    bundle_dir = settings.outputs_dir / f"{model_slug}-release"
    bundle_dir.mkdir(parents=True, exist_ok=True)

    hub = HfHubAdapter()
    checksums: dict[str, dict[str, str | int]] = {}

    all_files = list(artifacts)
    if mmproj_gguf is not None and mmproj_gguf.exists():
        all_files.append(mmproj_gguf)

    for src_path in all_files:
        if not src_path.exists():
            raise PipelineError(f"Expected artifact does not exist: {src_path}")
        dest_path = bundle_dir / src_path.name
        if src_path.resolve() != dest_path.resolve():
            shutil.copy2(src_path, dest_path)

        sha256_hex = hub.compute_sha256(dest_path)
        checksums[dest_path.name] = {
            "sha256": sha256_hex,
            "size_bytes": dest_path.stat().st_size,
        }

    manifest = {
        "model_slug": model_slug,
        "generated_at": datetime.now(UTC).isoformat(),
        "files": checksums,
    }
    manifest_path = bundle_dir / "SHA256SUMS.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    logger.info("release_bundle_packaged", bundle_dir=str(bundle_dir), file_count=len(checksums))

    if hf_repo_id:
        repo_url = hub.upload_bundle(bundle_dir=bundle_dir, repo_id=hf_repo_id, private=private)
        logger.info("release_bundle_published", repo_url=repo_url)

    return bundle_dir
