"""Verify complete local model snapshots against immutable Hub file metadata."""

import hashlib
import ntpath
import os
import re
import stat
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from gguf_mlops_factory.core.contracts import UpstreamFileDigest, UpstreamSnapshotIdentity
from gguf_mlops_factory.core.exceptions import AdapterError

DigestType = Literal["git-blob-sha1", "lfs-sha256"]


@dataclass(frozen=True)
class ExpectedSnapshotFile:
    path: str
    size_bytes: int
    digest_type: DigestType
    digest: str


@dataclass(frozen=True)
class VerifiedSnapshot:
    directory: Path
    identity: UpstreamSnapshotIdentity


class SnapshotFileMismatch(AdapterError):
    """A missing or invalid regular file that may be repaired from the pinned revision."""


def _safe_relative_path(value: object) -> str:
    if not isinstance(value, str) or not value:
        raise AdapterError("Missing upstream file path in Hub metadata.")
    parts = value.split("/")
    if any(
        part in {"", ".", ".."} or "\\" in part or ":" in part or ntpath.isreserved(part)
        for part in parts
    ):
        raise AdapterError(f"Unsafe or non-portable upstream file path: {value!r}")
    folded = tuple(part.casefold() for part in parts)
    if folded[0] == ".git" or folded[:2] == (".cache", "huggingface"):
        raise AdapterError(f"Reserved upstream file path: {value!r}")
    # A file named .cache would collide with the local SDK metadata directory.
    if folded == (".cache",):
        raise AdapterError(f"Reserved upstream file path: {value!r}")
    return value


def _check_path_inventory(paths: Iterable[str]) -> None:
    """Reject duplicate paths, case-insensitive directory aliases and file/directory conflicts."""
    files: set[str] = set()
    prefixes: dict[str, str] = {}
    for path in paths:
        safe = _safe_relative_path(path)
        if safe in files:
            raise AdapterError(f"Duplicate upstream file path: {safe!r}")
        files.add(safe)
        parts = safe.split("/")
        for length in range(1, len(parts) + 1):
            prefix = "/".join(parts[:length])
            previous = prefixes.setdefault(prefix.casefold(), prefix)
            if previous != prefix:
                raise AdapterError(
                    f"Case-insensitive upstream path collision: {previous!r}, {prefix!r}"
                )
    for path in files:
        parts = path.split("/")
        if any("/".join(parts[:length]) in files for length in range(1, len(parts))):
            raise AdapterError(f"Upstream file/directory path collision: {path!r}")


def parse_hub_files(siblings: object) -> tuple[ExpectedSnapshotFile, ...]:
    """Require complete size and Git/LFS digest metadata; never trust an unverified download."""
    if not isinstance(siblings, (list, tuple)) or not siblings:
        raise AdapterError("Hugging Face did not return a non-empty file inventory.")
    expected: list[ExpectedSnapshotFile] = []
    for sibling in siblings:
        path = _safe_relative_path(getattr(sibling, "rfilename", None))
        size = getattr(sibling, "size", None)
        if type(size) is not int or size < 0:
            raise AdapterError(f"Missing or invalid upstream size for {path!r}.")
        lfs = getattr(sibling, "lfs", None)
        kind: DigestType = "git-blob-sha1"
        digest = getattr(sibling, "blob_id", None)
        if lfs is not None:
            kind = "lfs-sha256"
            digest = getattr(lfs, "sha256", None)
            lfs_size = getattr(lfs, "size", None)
            if type(lfs_size) is not int or lfs_size != size:
                raise AdapterError(f"Inconsistent LFS size metadata for {path!r}.")
        pattern = r"[0-9a-fA-F]{64}" if kind == "lfs-sha256" else r"[0-9a-fA-F]{40}"
        if not isinstance(digest, str) or re.fullmatch(pattern, digest) is None:
            raise AdapterError(f"Missing or invalid {kind} metadata for {path!r}.")
        expected.append(ExpectedSnapshotFile(path, size, kind, digest.lower()))

    _check_path_inventory(item.path for item in expected)
    return tuple(sorted(expected, key=lambda item: item.path))


def _is_link(path: Path) -> bool:
    return path.is_symlink() or path.is_junction()


def ensure_cache_directory(root: Path, target: Path) -> None:
    """Reject linked cache components before creating or writing a download directory."""
    try:
        relative = target.relative_to(root)
        current = root
        for part in relative.parts:
            current = current / part
            if _is_link(current) or (current.exists() and not current.is_dir()):
                raise AdapterError(f"Unsafe upstream cache directory: {current}")
        target.mkdir(parents=True, exist_ok=True)
        if not target.resolve().is_relative_to(root.resolve()):
            raise AdapterError("Upstream cache directory escapes the configured data directory.")
    except (OSError, ValueError) as exc:
        raise AdapterError(f"Could not prepare upstream cache directory: {exc}") from exc


def _scan_files(root: Path) -> dict[str, Path]:
    """Enumerate regular files without following links, excluding only Hub SDK metadata."""
    if _is_link(root) or not root.is_dir():
        raise AdapterError(f"Unsafe or missing upstream snapshot directory: {root}")
    files: dict[str, Path] = {}
    pending = [root]
    try:
        while pending:
            directory = pending.pop()
            for entry in directory.iterdir():
                relative = entry.relative_to(root).as_posix()
                if _is_link(entry):
                    raise AdapterError(f"Linked upstream snapshot entry is not allowed: {relative}")
                mode = entry.lstat().st_mode
                if stat.S_ISDIR(mode):
                    pending.append(entry)
                elif stat.S_ISREG(mode):
                    if not relative.startswith(".cache/huggingface/"):
                        _safe_relative_path(relative)
                        files[relative] = entry
                else:
                    raise AdapterError(f"Non-regular upstream snapshot entry: {relative}")
    except OSError as exc:
        raise AdapterError(f"Could not enumerate upstream snapshot: {exc}") from exc
    _check_path_inventory(files)
    return files


def check_snapshot_layout(root: Path, expected_paths: set[str]) -> dict[str, Path]:
    """Reject unknown files rather than deleting them or exposing them to model conversion."""
    actual = _scan_files(root)
    extra = sorted(actual.keys() - expected_paths)
    if extra:
        raise AdapterError(f"Unexpected upstream snapshot files: {extra!r}")
    return actual


def _stat_signature(value: os.stat_result) -> tuple[int, int, int, int, int]:
    return value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns, value.st_ctime_ns


def _hash_file(root: Path, relative: str, expected_size: int, *, git_blob: bool) -> tuple[str, str]:
    """Read a regular file once for both SHA-256 and optional Git blob SHA-1."""
    path = root.joinpath(*relative.split("/"))
    sha256 = hashlib.sha256()
    git_sha1 = hashlib.sha1(usedforsecurity=False) if git_blob else None
    if git_sha1 is not None:
        git_sha1.update(f"blob {expected_size}\0".encode())
    try:
        if _is_link(path) or not path.resolve().is_relative_to(root.resolve()):
            raise AdapterError(f"Unsafe upstream snapshot file: {relative}")
        before = path.lstat()
        if not stat.S_ISREG(before.st_mode):
            raise AdapterError(f"Non-regular upstream snapshot file: {relative}")
        if before.st_size != expected_size:
            raise SnapshotFileMismatch(f"Upstream file size mismatch: {relative}")
        with path.open("rb") as stream:
            opened = os.fstat(stream.fileno())
            path_opened = path.lstat()
            # Windows path and handle stat APIs can report different timestamp precision
            # or file identifiers. Compare each source against itself across the read.
            if (
                not stat.S_ISREG(opened.st_mode)
                or not stat.S_ISREG(path_opened.st_mode)
                or opened.st_size != expected_size
                or path_opened.st_size != expected_size
                or not os.path.samestat(before, path_opened)
                or (os.name != "nt" and _stat_signature(opened) != _stat_signature(before))
            ):
                raise AdapterError(f"Upstream file changed before hashing: {relative}")
            total = 0
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                sha256.update(chunk)
                if git_sha1 is not None:
                    git_sha1.update(chunk)
                total += len(chunk)
            after = os.fstat(stream.fileno())
        if (
            total != expected_size
            or _stat_signature(after) != _stat_signature(opened)
            or _stat_signature(path.lstat()) != _stat_signature(path_opened)
            or _is_link(path)
        ):
            raise AdapterError(f"Upstream file changed while hashing: {relative}")
    except FileNotFoundError as exc:
        raise SnapshotFileMismatch(f"Missing upstream snapshot file: {relative}") from exc
    except OSError as exc:
        raise AdapterError(f"Could not read upstream file {relative!r}: {exc}") from exc
    return sha256.hexdigest(), git_sha1.hexdigest() if git_sha1 is not None else ""


def _verify_file(root: Path, expected: ExpectedSnapshotFile) -> UpstreamFileDigest:
    sha256, git_sha1 = _hash_file(
        root, expected.path, expected.size_bytes, git_blob=expected.digest_type == "git-blob-sha1"
    )
    remote = git_sha1 if expected.digest_type == "git-blob-sha1" else sha256
    if remote != expected.digest:
        raise SnapshotFileMismatch(f"Upstream file digest mismatch: {expected.path}")
    return UpstreamFileDigest(
        path=expected.path,
        size_bytes=expected.size_bytes,
        sha256=sha256,
        remote_digest_type=expected.digest_type,
        remote_digest=expected.digest,
    )


def verify_downloaded_snapshot(
    root: Path,
    repo_id: str,
    revision: str,
    expected: tuple[ExpectedSnapshotFile, ...],
    *,
    repair: Callable[[str], None] | None = None,
) -> UpstreamSnapshotIdentity:
    """Verify every expected file, allowing one targeted re-download per content mismatch."""
    if not expected:
        raise AdapterError("Cannot verify an empty upstream file inventory.")
    _check_path_inventory(item.path for item in expected)
    expected_paths = {item.path for item in expected}
    check_snapshot_layout(root, expected_paths)
    records: list[UpstreamFileDigest] = []
    for item in expected:
        try:
            record = _verify_file(root, item)
        except SnapshotFileMismatch:
            if repair is None:
                raise
            check_snapshot_layout(root, expected_paths)
            repair(item.path)
            record = _verify_file(root, item)
        records.append(record)

    actual = check_snapshot_layout(root, expected_paths)
    if actual.keys() != expected_paths:
        raise AdapterError("Upstream snapshot file inventory changed during verification.")
    return UpstreamSnapshotIdentity(repo_id=repo_id, revision=revision, files=tuple(records))


def revalidate_snapshot(root: Path, identity: UpstreamSnapshotIdentity) -> None:
    """Recheck captured source bytes without trusting SDK cache metadata or making network calls."""
    _check_path_inventory(item.path for item in identity.files)
    expected_paths = {item.path for item in identity.files}
    actual = check_snapshot_layout(root, expected_paths)
    if actual.keys() != expected_paths:
        raise AdapterError("Upstream snapshot is missing files from its verified identity.")
    for item in identity.files:
        sha256, _ = _hash_file(root, item.path, item.size_bytes, git_blob=False)
        if sha256 != item.sha256:
            raise SnapshotFileMismatch(f"Upstream snapshot changed after acquisition: {item.path}")
    if check_snapshot_layout(root, expected_paths).keys() != expected_paths:
        raise AdapterError("Upstream snapshot file inventory changed during revalidation.")
