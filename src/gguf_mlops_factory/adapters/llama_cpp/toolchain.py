import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from contextlib import suppress
from pathlib import Path

from gguf_mlops_factory.adapters.llama_cpp.build_identity import (
    EXTRA_TOOL_BINARIES,
    REQUIRED_BINARIES,
    collect_build_identity,
    find_native_binary,
)
from gguf_mlops_factory.core.config import settings
from gguf_mlops_factory.core.contracts import ToolchainBuildIdentity
from gguf_mlops_factory.core.exceptions import AdapterError
from gguf_mlops_factory.core.fs import atomic_write_json, validate_commit_sha
from gguf_mlops_factory.core.logging import logger

_DEFAULT_FA_QUANTS = "f16,q8_0,q4_0"
_STAMP_NAME = ".factory-toolchain.json"


def _build_definitions(fa_quants: str) -> tuple[tuple[str, str], ...]:
    return (
        ("GGML_CUDA", "ON"),
        ("CMAKE_CUDA_ARCHITECTURES", settings.CUDA_ARCHITECTURES),
        ("GGML_NATIVE", "ON"),
        ("GGML_CUDA_FA_QUANTS", fa_quants),
        ("LLAMA_BUILD_TESTS", "OFF"),
        ("LLAMA_BUILD_EXAMPLES", "OFF"),
        ("LLAMA_BUILD_TOOLS", "ON"),
        ("LLAMA_BUILD_SERVER", "ON"),
        ("LLAMA_CURL", "OFF"),
        ("CMAKE_BUILD_TYPE", "Release"),
    )


def _build_environment_digest() -> str:
    keys = (
        "CC", "CXX", "CUDACXX", "CUDAHOSTCXX", "CFLAGS", "CXXFLAGS", "CUDAFLAGS", "LDFLAGS",
        "CMAKE_GENERATOR_PLATFORM", "CMAKE_GENERATOR_TOOLSET", "CMAKE_TOOLCHAIN_FILE",
    )
    env = {key: os.environ[key] for key in keys if key in os.environ}
    encoded = json.dumps(env, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def _normalize_pin(pin: str | None) -> str | None:
    if pin is None:
        return None
    if not re.fullmatch(r"[0-9a-fA-F]{7,40}", pin):
        raise AdapterError("llama.cpp pin must contain 7 to 40 hexadecimal characters.")
    return pin.lower()


class ToolchainMixin:
    repo_url: str
    repo_dir: Path
    build_dir: Path
    _expected_build_id: str | None = None

    @property
    def _stamp_path(self) -> Path:
        return self.build_dir / _STAMP_NAME

    def _check_build_directory(self) -> None:
        if (
            self.build_dir.is_symlink()
            or self.build_dir.is_junction()
            or self.build_dir.resolve() != self.repo_dir.resolve() / "build"
        ):
            raise AdapterError("Refusing to use a redirected llama.cpp build directory.")

    def _git_output(self, *args: str) -> str:
        result = subprocess.run(
            ["git", "-C", str(self.repo_dir), *args],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=True,
            timeout=30,
        )
        return result.stdout.strip()

    def get_repo_commit(self) -> str | None:
        if not (self.repo_dir / ".git").exists() or shutil.which("git") is None:
            return None
        try:
            return validate_commit_sha(self._git_output("rev-parse", "HEAD"))
        except (subprocess.SubprocessError, OSError, ValueError):
            return None

    def _require_clean_checkout(self) -> str:
        commit = self.get_repo_commit()
        if commit is None:
            raise AdapterError("Cannot identify the full llama.cpp checkout commit.")
        try:
            if Path(self._git_output("rev-parse", "--show-toplevel")).resolve() != (
                self.repo_dir.resolve()
            ):
                raise AdapterError("The llama.cpp checkout is not a repository root.")
            if self._git_output("ls-files", "--", "build"):
                raise AdapterError("Refusing to use a build directory containing tracked files.")
            status = self._git_output(
                "status", "--porcelain", "--untracked-files=all", "--", ".", ":(exclude)build"
            )
        except (subprocess.SubprocessError, OSError) as exc:
            raise AdapterError("Could not verify the llama.cpp source checkout.") from exc
        if status:
            raise AdapterError(
                "llama.cpp source checkout is dirty; commit or remove changes first."
            )
        return commit

    def _read_stamp(self) -> ToolchainBuildIdentity:
        try:
            data = json.loads(self._stamp_path.read_text(encoding="utf-8"))
            identity = ToolchainBuildIdentity.model_validate(data["identity"])
            if data["build_id"] != identity.build_id:
                raise ValueError("Build identity digest mismatch.")
            return identity
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise AdapterError(
                "Missing or invalid native build stamp; run build-toolchain."
            ) from exc

    def _verify_stamp(self, commit: str) -> ToolchainBuildIdentity:
        self._check_build_directory()
        recorded = self._read_stamp()
        if recorded.llama_cpp_commit != commit:
            raise AdapterError("Native build stamp belongs to a different llama.cpp commit.")
        actual = collect_build_identity(
            self.build_dir,
            commit,
            recorded.cmake_definitions,
            recorded.requested_generator,
            recorded.build_environment_sha256,
        )
        if actual != recorded:
            raise AdapterError("Native build evidence changed; run build-toolchain.")
        return recorded

    def get_build_identity(self) -> ToolchainBuildIdentity:
        """Verify the build stamp, current source checkout, and native runtime hashes."""
        identity = self._verify_stamp(self._require_clean_checkout())
        if self._expected_build_id is not None and identity.build_id != self._expected_build_id:
            raise AdapterError("Native toolchain identity changed during use.")
        pin = _normalize_pin(settings.LLAMA_CPP_COMMIT)
        if (
            self._expected_build_id is None
            and pin
            and not identity.llama_cpp_commit.startswith(pin)
        ):
            raise AdapterError("Native build revision does not match the configured llama.cpp pin.")
        recorded_fa = dict(identity.cmake_definitions).get("GGML_CUDA_FA_QUANTS", "")
        if identity.cmake_definitions != _build_definitions(recorded_fa):
            raise AdapterError("Native build configuration no longer matches factory settings.")
        return identity

    def _find_binary(self, name: str) -> Path:
        if name not in REQUIRED_BINARIES + EXTRA_TOOL_BINARIES:
            raise AdapterError(f"Unknown native llama.cpp binary '{name}'.")
        identity = self.get_build_identity()
        path = find_native_binary(self.build_dir, name)
        recorded_paths = {item.path for item in identity.files}
        if path.relative_to(self.build_dir).as_posix() not in recorded_paths:
            raise AdapterError(f"Native llama.cpp binary '{name}' is not in the build identity.")
        return path

    def _checkout_pin(self, commit: str, pin: str) -> str:
        if commit.startswith(pin):
            return commit
        try:
            target = self._git_output("rev-parse", "--verify", f"{pin}^{{commit}}")
        except (subprocess.SubprocessError, OSError):
            if len(pin) != 40:
                raise AdapterError(
                    "Commit prefix is not available locally; provide the full llama.cpp SHA."
                ) from None
            try:
                subprocess.run(
                    ["git", "-C", str(self.repo_dir), "fetch", "--depth", "1", "origin", pin],
                    check=True,
                )
                target = self._git_output("rev-parse", "--verify", f"{pin}^{{commit}}")
            except (subprocess.SubprocessError, OSError) as exc:
                raise AdapterError(f"Failed to fetch llama.cpp commit '{pin}'.") from exc
        try:
            target = validate_commit_sha(target)
            if not target.startswith(pin):
                raise AdapterError("Resolved llama.cpp commit does not match the requested pin.")
            subprocess.run(
                ["git", "-C", str(self.repo_dir), "checkout", "--detach", target],
                check=True,
            )
        except (subprocess.SubprocessError, OSError, ValueError) as exc:
            raise AdapterError(f"Failed to checkout llama.cpp commit '{pin}'.") from exc
        checked_out = self._require_clean_checkout()
        if checked_out != target:
            raise AdapterError("Checked-out llama.cpp commit does not match the resolved pin.")
        return checked_out

    def ensure_built(
        self,
        force_rebuild: bool = False,
        update: bool = False,
        fa_all_quants: bool = False,
        fa_quants: str | None = None,
        pin_commit: str | None = None,
    ) -> Path:
        pin = _normalize_pin(pin_commit if pin_commit is not None else settings.LLAMA_CPP_COMMIT)
        if fa_all_quants and fa_quants is not None:
            raise AdapterError("Choose either all FlashAttention quants or an explicit list.")
        for tool in ("git", "cmake"):
            if shutil.which(tool) is None:
                raise AdapterError(f"Required native build tool missing from PATH: {tool}")
        self._check_build_directory()
        settings.external_dir.mkdir(parents=True, exist_ok=True)

        if not self.repo_dir.exists():
            try:
                subprocess.run(
                    ["git", "clone", "--depth", "1", self.repo_url, str(self.repo_dir)],
                    check=True,
                )
            except (subprocess.SubprocessError, OSError) as exc:
                raise AdapterError(f"Failed to clone llama.cpp repository: {exc}") from exc

        commit = self._require_clean_checkout()
        if update and pin is None:
            try:
                subprocess.run(
                    ["git", "-C", str(self.repo_dir), "pull", "--ff-only"],
                    check=True,
                )
            except (subprocess.SubprocessError, OSError) as exc:
                raise AdapterError(f"Failed to update llama.cpp repository: {exc}") from exc
            commit = self._require_clean_checkout()
        if pin is not None:
            commit = self._checkout_pin(commit, pin)

        # Inherit the last requested FA recipe unless the caller explicitly selects another.
        previous_fa = _DEFAULT_FA_QUANTS
        with suppress(AdapterError):
            previous_fa = dict(self._read_stamp().cmake_definitions).get(
                "GGML_CUDA_FA_QUANTS", _DEFAULT_FA_QUANTS
            )
        resolved_fa = "all" if fa_all_quants else (fa_quants or previous_fa)
        definitions = _build_definitions(resolved_fa)
        generator = (
            "Ninja"
            if shutil.which("ninja") is not None
            else os.environ.get("CMAKE_GENERATOR") or None
        )
        build_environment = _build_environment_digest()
        if not force_rebuild and not update:
            try:
                identity = self._verify_stamp(commit)
                if (
                    identity.cmake_definitions == definitions
                    and identity.requested_generator == generator
                    and identity.build_environment_sha256 == build_environment
                ):
                    self._expected_build_id = identity.build_id
                    return self.build_dir
                logger.info("llama_cpp_build_invalidated", reason="configuration changed")
            except AdapterError as exc:
                logger.info("llama_cpp_build_invalidated", reason=str(exc))

        if shutil.which("nvcc") is None:
            raise AdapterError("CUDA compiler 'nvcc' not found in PATH.")
        if generator == "Ninja" and sys.platform == "win32" and shutil.which("cl") is None:
            raise AdapterError(
                "MSVC compiler 'cl.exe' not found in PATH. "
                "Open a Developer Command Prompt or run VsDevCmd.bat -arch=x64 -host_arch=x64."
            )

        # Never certify old outputs or an incomplete attempt. Only the generated build tree
        # is removed; the source checkout and model files remain untouched.
        self._expected_build_id = None
        configure_cmd = ["cmake", "-B", str(self.build_dir), "-S", str(self.repo_dir)]
        configure_cmd.extend(f"-D{key}={value}" for key, value in definitions)
        if generator is not None:
            configure_cmd.extend(["-G", generator])
        build_cmd = [
            "cmake",
            "--build",
            str(self.build_dir),
            "--config",
            "Release",
            "-j",
            str(settings.CPU_THREADS),
        ]
        try:
            self._check_build_directory()
            if self.build_dir.exists():
                self._stamp_path.unlink(missing_ok=True)
                shutil.rmtree(self.build_dir)
            subprocess.run(configure_cmd, check=True)
            subprocess.run(build_cmd, check=True)
            if self._require_clean_checkout() != commit:
                raise AdapterError("llama.cpp source revision changed during compilation.")
            if _build_environment_digest() != build_environment:
                raise AdapterError("Native build environment changed during compilation.")
            identity = collect_build_identity(
                self.build_dir, commit, definitions, generator, build_environment
            )
            atomic_write_json(
                self._stamp_path,
                {"build_id": identity.build_id, "identity": identity.model_dump(mode="json")},
            )
        except (subprocess.SubprocessError, OSError) as exc:
            raise AdapterError(f"Failed to compile llama.cpp with CUDA: {exc}") from exc

        self._expected_build_id = identity.build_id
        logger.info("llama_cpp_build_verified", build_id=identity.build_id, commit=commit)
        return self.build_dir
