import shutil
import subprocess
import sys
from pathlib import Path

from gguf_mlops_factory.core.config import settings
from gguf_mlops_factory.core.exceptions import AdapterError
from gguf_mlops_factory.core.logging import logger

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


class ToolchainMixin:
    repo_url: str
    repo_dir: Path
    build_dir: Path

    def _find_binary(self, name: str) -> Path:
        candidates = [
            self.build_dir / "bin" / "Release" / f"{name}.exe",
            self.build_dir / "bin" / f"{name}.exe",
            self.build_dir / "Release" / f"{name}.exe",
            self.build_dir / f"{name}.exe",
        ]
        for candidate in candidates:
            if candidate.exists():
                return candidate
        raise AdapterError(f"Native llama.cpp binary '{name}.exe' not found in {self.build_dir}")

    def _has_all_required_binaries(self) -> bool:
        for name in REQUIRED_BINARIES:
            try:
                self._find_binary(name)
            except AdapterError:
                return False
        return True

    def get_repo_commit(self) -> str | None:
        if not self.repo_dir.exists() or shutil.which("git") is None:
            return None
        try:
            proc = subprocess.run(
                ["git", "-C", str(self.repo_dir), "rev-parse", "HEAD"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=True,
                timeout=10,
            )
            sha = proc.stdout.strip()
            return sha or None
        except (subprocess.SubprocessError, OSError):
            return None

    def ensure_built(
        self,
        force_rebuild: bool = False,
        update: bool = False,
        fa_all_quants: bool = False,
        fa_quants: str | None = None,
        pin_commit: str | None = None,
    ) -> Path:
        for tool in ("git", "cmake"):
            if shutil.which(tool) is None:
                raise AdapterError(f"Required native build tool missing from PATH: {tool}")

        checkout_changed = False
        settings.external_dir.mkdir(parents=True, exist_ok=True)
        if not self.repo_dir.exists():
            logger.info(
                "llama_cpp_clone",
                repo_url=self.repo_url,
                target=str(self.repo_dir),
                pin_commit=pin_commit,
            )
            try:
                subprocess.run(
                    ["git", "clone", "--depth", "1", self.repo_url, str(self.repo_dir)],
                    check=True,
                )
            except (subprocess.SubprocessError, OSError) as exc:
                raise AdapterError(f"Failed to clone llama.cpp repository: {exc}") from exc
            checkout_changed = True
        elif update and pin_commit is None:
            logger.info("llama_cpp_git_pull", target=str(self.repo_dir))
            try:
                subprocess.run(
                    ["git", "-C", str(self.repo_dir), "pull", "--ff-only"],
                    check=True,
                )
            except (subprocess.SubprocessError, OSError) as exc:
                raise AdapterError(f"Failed to update llama.cpp repository: {exc}") from exc

        if pin_commit is not None:
            current = self.get_repo_commit()
            if current is None or not current.startswith(pin_commit):
                logger.info("llama_cpp_checkout_commit", pin_commit=pin_commit)
                try:
                    subprocess.run(
                        [
                            "git",
                            "-C",
                            str(self.repo_dir),
                            "fetch",
                            "--depth",
                            "1",
                            "origin",
                            pin_commit,
                        ],
                        check=True,
                    )
                    subprocess.run(
                        ["git", "-C", str(self.repo_dir), "checkout", "--detach", pin_commit],
                        check=True,
                    )
                except (subprocess.SubprocessError, OSError) as exc:
                    raise AdapterError(
                        f"Failed to checkout llama.cpp commit '{pin_commit}': {exc}"
                    ) from exc
                checkout_changed = True

        if (
            self._has_all_required_binaries()
            and not force_rebuild
            and not update
            and not checkout_changed
        ):
            return self.build_dir

        if shutil.which("nvcc") is None:
            raise AdapterError("CUDA compiler 'nvcc' not found in PATH.")

        use_ninja = shutil.which("ninja") is not None
        if use_ninja and sys.platform == "win32" and shutil.which("cl") is None:
            raise AdapterError(
                "MSVC compiler 'cl.exe' not found in PATH. "
                "Open a Developer Command Prompt or run VsDevCmd.bat -arch=x64 -host_arch=x64."
            )

        if force_rebuild and self.build_dir.exists():
            shutil.rmtree(self.build_dir)

        resolved_fa_quants = "all" if fa_all_quants else (fa_quants or "f16,q8_0,q4_0")
        logger.info(
            "llama_cpp_cmake_configure",
            cuda_arch=settings.CUDA_ARCHITECTURES,
            fa_quants=resolved_fa_quants,
        )
        configure_cmd = [
            "cmake",
            "-B",
            str(self.build_dir),
            "-S",
            str(self.repo_dir),
            "-DGGML_CUDA=ON",
            f"-DCMAKE_CUDA_ARCHITECTURES={settings.CUDA_ARCHITECTURES}",
            "-DGGML_NATIVE=ON",
            f"-DGGML_CUDA_FA_QUANTS={resolved_fa_quants}",
            "-DLLAMA_BUILD_TESTS=OFF",
            "-DLLAMA_BUILD_EXAMPLES=OFF",
            "-DLLAMA_BUILD_TOOLS=ON",
            "-DLLAMA_BUILD_SERVER=ON",
            "-DLLAMA_CURL=OFF",
        ]
        if use_ninja:
            configure_cmd.extend(["-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release"])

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
            subprocess.run(configure_cmd, check=True)
            subprocess.run(build_cmd, check=True)
        except (subprocess.SubprocessError, OSError) as exc:
            raise AdapterError(f"Failed to compile llama.cpp with CUDA: {exc}") from exc

        return self.build_dir