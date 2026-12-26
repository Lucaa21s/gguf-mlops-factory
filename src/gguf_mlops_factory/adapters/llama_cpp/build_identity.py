"""Collect and verify local evidence from a completed native CMake build."""

import platform
import re
import sys
from pathlib import Path

from gguf_mlops_factory.core.contracts import NativeFileDigest, ToolchainBuildIdentity
from gguf_mlops_factory.core.exceptions import AdapterError
from gguf_mlops_factory.core.fs import compute_file_sha256, validate_contained_file

REQUIRED_BINARIES: tuple[str, ...] = (
    "llama-server",
    "llama-quantize",
    "llama-imatrix",
    "llama-perplexity",
    "llama-bench",
)

EXTRA_TOOL_BINARIES: tuple[str, ...] = (
    "llama-fit-params",
    "llama-batched-bench",
    "llama-gguf-split",
    "llama-cli",
    "llama-completion",
    "llama-export-lora",
    "llama-cvector-generator",
)


def binary_candidates(build_dir: Path, name: str) -> tuple[Path, ...]:
    filename = f"{name}.exe" if sys.platform == "win32" else name
    return (
        build_dir / "bin" / "Release" / filename,
        build_dir / "bin" / filename,
        build_dir / "Release" / filename,
        build_dir / filename,
    )


def find_native_binary(build_dir: Path, name: str) -> Path:
    for candidate in binary_candidates(build_dir, name):
        if candidate.is_file():
            return candidate
    raise AdapterError(f"Native llama.cpp binary '{name}' not found in {build_dir}")


def _read_cache(build_dir: Path) -> dict[str, str]:
    cache: dict[str, str] = {}
    cache_path = validate_contained_file(
        build_dir / "CMakeCache.txt", allowed_roots=(build_dir,), label="CMake cache"
    )
    for line in cache_path.read_text(encoding="utf-8").splitlines():
        if not line or line.startswith(("#", "//")):
            continue
        key_type, sep, value = line.partition("=")
        key, colon, _ = key_type.partition(":")
        if sep and colon:
            cache[key] = value
    return cache


def _compiler_metadata(build_dir: Path, version: str, language: str) -> tuple[str, str]:
    path = build_dir / "CMakeFiles" / version / f"CMake{language}Compiler.cmake"
    checked = validate_contained_file(path, allowed_roots=(build_dir,), label="CMake compiler")
    text = checked.read_text(encoding="utf-8")
    compiler_id = re.search(rf'set\(CMAKE_{language}_COMPILER_ID "([^"]+)"\)', text)
    compiler_version = re.search(rf'set\(CMAKE_{language}_COMPILER_VERSION "([^"]+)"\)', text)
    if compiler_id is None or compiler_version is None:
        raise AdapterError(f"Missing CMake {language} compiler identity.")
    return compiler_id.group(1), compiler_version.group(1)


def _digest_file(path: Path, build_dir: Path) -> NativeFileDigest:
    # Resolve symlinks for hashing, but preserve the runtime path in the identity.
    checked = validate_contained_file(path, allowed_roots=(build_dir,), label="native build file")
    return NativeFileDigest(
        path=path.relative_to(build_dir).as_posix(),
        sha256=compute_file_sha256(checked),
        size_bytes=checked.stat().st_size,
    )


def _runtime_files(build_dir: Path) -> tuple[NativeFileDigest, ...]:
    paths: set[Path] = set()
    for name in REQUIRED_BINARIES:
        find_native_binary(build_dir, name)
    for name in REQUIRED_BINARIES + EXTRA_TOOL_BINARIES:
        paths.update(path for path in binary_candidates(build_dir, name) if path.is_file())
    # Also bind bundled shared libraries, including versioned Linux sonames.
    for path in build_dir.rglob("*"):
        lower = path.name.lower()
        if (
            lower.endswith((".dll", ".so", ".dylib")) or ".so." in lower
        ) and path.is_file():
            paths.add(path)
    return tuple(_digest_file(path, build_dir) for path in sorted(paths))


def collect_build_identity(
    build_dir: Path,
    commit: str,
    definitions: tuple[tuple[str, str], ...],
    requested_generator: str | None,
    build_environment_sha256: str,
) -> ToolchainBuildIdentity:
    """Read effective CMake configuration and hash the actual runtime files."""
    try:
        cache = _read_cache(build_dir)
        for key, value in definitions:
            if cache.get(key) != value:
                raise AdapterError(f"CMake cache does not match requested option '{key}'.")
        generator = cache["CMAKE_GENERATOR"]
        if not generator or (requested_generator is not None and generator != requested_generator):
            raise AdapterError("CMake cache does not match the requested generator.")
        version = ".".join(
            cache[f"CMAKE_CACHE_{part}_VERSION"] for part in ("MAJOR", "MINOR", "PATCH")
        )
        if not re.fullmatch(r"\d+\.\d+\.\d+", version):
            raise AdapterError("Invalid CMake version in the build cache.")
        cxx_id, cxx_version = _compiler_metadata(build_dir, version, "CXX")
        cuda_id, cuda_version = _compiler_metadata(build_dir, version, "CUDA")
        return ToolchainBuildIdentity(
            llama_cpp_commit=commit,
            platform=sys.platform,
            machine=platform.machine(),
            requested_generator=requested_generator,
            generator=generator,
            cmake_definitions=definitions,
            cmake_version=version,
            cxx_compiler_id=cxx_id,
            cxx_compiler_version=cxx_version,
            cuda_compiler_id=cuda_id,
            cuda_compiler_version=cuda_version,
            cmake_cache_sha256=compute_file_sha256(build_dir / "CMakeCache.txt"),
            build_environment_sha256=build_environment_sha256,
            files=_runtime_files(build_dir),
        )
    except (OSError, KeyError, ValueError) as exc:
        raise AdapterError(f"Could not verify native build evidence: {exc}") from exc
