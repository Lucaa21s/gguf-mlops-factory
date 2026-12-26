"""Admission policy for HTTP builds and credentials, independent of transport."""

import hmac
import re
from pathlib import Path
from typing import Any

from gguf_mlops_factory.api.jobs import BuildJob
from gguf_mlops_factory.core.exceptions import PipelineError
from gguf_mlops_factory.core.fs import validate_contained_file, validate_repo_id, validate_slug
from gguf_mlops_factory.features.quantizer import SUPPORTED_QUANTS, normalize_quant_types

_MAX_CORPUS_BYTES = 64 * 1024 * 1024
_OUTTYPES = frozenset({"f32", "f16", "bf16", "q8_0", "tq1_0", "tq2_0", "auto"})
_REVISION = re.compile(r"[A-Za-z0-9][A-Za-z0-9._/-]{0,199}")
_BUILD_FIELDS = {
    "repo_id", "model_slug", "quant_types", "outtype", "use_imatrix",
    "external_corpus_path", "enforce_ram_guard", "revision",
}


def validate_key(key: str | None) -> None:
    """Reject configured empty, non-ASCII, whitespace, and control-character keys."""
    if key is not None and (
        not key or len(key) > 512 or any(not 33 <= ord(char) <= 126 for char in key)
    ):
        raise ValueError("API keys must contain 1 to 512 visible ASCII characters.")


def key_matches(provided: str, expected: str | None) -> bool:
    # Compare bytes: compare_digest on non-ASCII str raises TypeError.
    return expected is not None and hmac.compare_digest(
        provided.encode("utf-8"), expected.encode("ascii")
    )


def validate_build(job: BuildJob, corpus_dir: Path) -> None:
    """Check both new requests and persisted retry inputs against current policy."""
    try:
        validate_repo_id(job.repo_id)
        validate_slug(job.model_slug, label="model_slug")
    except ValueError as exc:
        raise ValueError("Invalid model repository or slug.") from exc
    if job.model_slug.endswith(".") or job.model_slug.split(".")[0].upper() in {
        "CON", "PRN", "AUX", "NUL",
        *(f"COM{i}" for i in range(1, 10)), *(f"LPT{i}" for i in range(1, 10)),
    }:
        raise ValueError("Model slug is not portable to Windows.")
    if not _REVISION.fullmatch(job.revision) or ".." in job.revision:
        raise ValueError("Invalid model revision.")
    if job.outtype.lower() not in _OUTTYPES:
        raise ValueError("Unsupported conversion outtype.")
    if job.quant_types is not None:
        if len(job.quant_types) > len(SUPPORTED_QUANTS) or any(
            not q.strip() or len(q) > 32 for q in job.quant_types
        ):
            raise ValueError("Invalid quantization targets.")
        try:
            normalize_quant_types(job.quant_types)
        except PipelineError as exc:
            raise ValueError("Unsupported quantization targets.") from exc
    if not job.enforce_ram_guard:
        raise ValueError("HTTP builds cannot disable the RAM guard.")
    if job.external_corpus_path is not None:
        try:
            # A configured corpus directory is an operator-provisioned trust boundary.
            # Untrusted clients cannot select factory secrets or arbitrary local files.
            raw = Path(job.external_corpus_path)
            candidate = validate_contained_file(
                raw if raw.is_absolute() else corpus_dir / raw,
                (corpus_dir,), label="external_corpus_path",
            )
            if candidate.suffix.lower() != ".txt" or not 0 < candidate.stat().st_size <= (
                _MAX_CORPUS_BYTES
            ):
                raise ValueError("Invalid corpus file.")
        except (OSError, ValueError, RuntimeError) as exc:
            raise ValueError(
                "External corpus must be a non-empty .txt file (max 64 MiB) "
                "inside the API corpus directory."
            ) from exc
        job.external_corpus_path = str(candidate)


def parse_build(body: dict[str, Any], corpus_dir: Path) -> BuildJob:
    """Validate before any job is persisted or submitted to a worker."""
    if body.keys() - _BUILD_FIELDS:
        raise ValueError("Unknown build request field.")
    repo, slug = body.get("repo_id"), body.get("model_slug")
    revision, outtype = body.get("revision", "main"), body.get("outtype", "bf16")
    corpus, quants = body.get("external_corpus_path"), body.get("quant_types")
    imatrix, ram_guard = body.get("use_imatrix", True), body.get("enforce_ram_guard", True)
    if not isinstance(repo, str) or not isinstance(slug, str):
        raise ValueError("'repo_id' and 'model_slug' must be strings.")
    if not isinstance(revision, str) or not isinstance(outtype, str):
        raise ValueError("'revision' and 'outtype' must be strings.")
    if corpus is not None and (not isinstance(corpus, str) or not corpus.strip()):
        raise ValueError("'external_corpus_path' must be a non-empty string.")
    if quants is not None and (
        not isinstance(quants, list) or not all(isinstance(q, str) for q in quants)
    ):
        raise ValueError("'quant_types' must be a list of strings.")
    if not isinstance(imatrix, bool) or not isinstance(ram_guard, bool):
        raise ValueError("Expected boolean build options.")
    job = BuildJob(
        job_id="", repo_id=repo.strip(), model_slug=slug.strip(),
        revision=revision, outtype=outtype.strip().lower(), quant_types=quants,
        external_corpus_path=corpus, use_imatrix=imatrix, enforce_ram_guard=ram_guard,
    )
    validate_build(job, corpus_dir)
    return job
