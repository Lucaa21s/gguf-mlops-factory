"""Shared filesystem, path/slug validation, atomic write, and hashing helpers."""

import hashlib
import json
import os
import re
import uuid
from pathlib import Path
from typing import Any

_SAFE_SLUG_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_SAFE_REPO_SEGMENT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,95}$")
_WINDOWS_DRIVE_RE = re.compile(r"^[A-Za-z]:")


def validate_slug(value: str, label: str = "slug") -> str:
    """Validate a single path-safe slug (no traversal, separators, or drive prefixes)."""
    cleaned = value.strip()
    if not cleaned:
        raise ValueError(f"Invalid {label}: value must not be empty.")
    if (
        ".." in cleaned
        or "/" in cleaned
        or "\\" in cleaned
        or "\x00" in cleaned
        or _WINDOWS_DRIVE_RE.match(cleaned)
    ):
        raise ValueError(f"Invalid {label} '{value}': path traversal characters are not allowed.")
    if not _SAFE_SLUG_RE.match(cleaned):
        raise ValueError(
            f"Invalid {label} '{value}': only alphanumeric characters, '.', '_', and '-' "
            "are allowed."
        )
    return cleaned


def validate_repo_id(repo_id: str) -> str:
    """Validate a Hugging Face repo ID ('name' or 'owner/name') against path traversal."""
    cleaned = repo_id.strip()
    if not cleaned:
        raise ValueError("Invalid repo_id: value must not be empty.")
    if (
        ".." in cleaned
        or "\\" in cleaned
        or "\x00" in cleaned
        or cleaned.startswith("/")
        or cleaned.endswith("/")
        or _WINDOWS_DRIVE_RE.match(cleaned)
    ):
        raise ValueError(f"Invalid repo_id '{repo_id}': path traversal characters are not allowed.")
    parts = cleaned.split("/")
    if len(parts) > 2 or any(not _SAFE_REPO_SEGMENT_RE.match(part) for part in parts):
        raise ValueError(
            f"Invalid repo_id '{repo_id}': expected 'model' or 'owner/model' with safe characters."
        )
    return cleaned


def validate_commit_sha(value: str, label: str = "commit SHA") -> str:
    """Validate and normalize a full Git commit SHA, not a mutable ref."""
    if not re.fullmatch(r"[0-9a-fA-F]{40}", value):
        raise ValueError(f"Invalid {label}: expected a full 40-character hexadecimal SHA.")
    return value.lower()


def validate_contained_file(
    file_path: Path | str,
    allowed_roots: tuple[Path, ...],
    label: str = "path",
) -> Path:
    """Resolve a file path and ensure it exists as a regular file inside allowed_roots."""
    raw = str(file_path).strip()
    if not raw or "\x00" in raw:
        raise ValueError(f"Invalid {label}: path must not be empty.")

    candidate = Path(raw).expanduser().resolve()
    resolved_roots = [root.expanduser().resolve() for root in allowed_roots]
    if not any(candidate.is_relative_to(root) for root in resolved_roots):
        raise ValueError(
            f"Invalid {label} '{file_path}': path must stay within an allowed directory."
        )
    if not candidate.exists() or not candidate.is_file():
        raise ValueError(f"Invalid {label} '{file_path}': file does not exist.")
    return candidate


def atomic_write_text(target_path: Path, content: str, encoding: str = "utf-8") -> None:
    """Atomically write text using a sibling temporary file and os.replace."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_name(f".{target_path.name}.{uuid.uuid4().hex}.tmp")
    try:
        tmp_path.write_text(content, encoding=encoding)
        os.replace(tmp_path, target_path)
    except OSError:
        tmp_path.unlink(missing_ok=True)
        raise


def atomic_write_bytes(target_path: Path, content: bytes) -> None:
    """Atomically write exact bytes without platform-specific newline translation."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_name(f".{target_path.name}.{uuid.uuid4().hex}.tmp")
    try:
        tmp_path.write_bytes(content)
        os.replace(tmp_path, target_path)
    except OSError:
        tmp_path.unlink(missing_ok=True)
        raise


def atomic_write_json(target_path: Path, payload: Any, indent: int = 2) -> None:
    """Atomically serialize JSON payload to target_path."""
    atomic_write_text(target_path, json.dumps(payload, indent=indent), encoding="utf-8")


def compute_file_sha256(file_path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Stream-compute the full lowercase hex SHA-256 digest of a file."""
    hasher = hashlib.sha256()
    with file_path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(chunk_size), b""):
            hasher.update(chunk)
    return hasher.hexdigest()
