import shutil
import subprocess
import sys
from pathlib import Path

from gguf_mlops_factory.core.config import settings
from gguf_mlops_factory.core.exceptions import AdapterError
from gguf_mlops_factory.core.logging import logger


class LlamaCppAdapter:
    def __init__(self, repo_url: str = "https://github.com" + "/ggml-org/llama.cpp") -> None:
        self.repo_url = repo_url
        self.repo_dir = settings.external_dir / "llama.cpp"
        self.build_dir = self.repo_dir / "build"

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

    def ensure_built(self, force_rebuild: bool = False) -> Path:
        for tool in ("git", "cmake"):
            if shutil.which(tool) is None:
                raise AdapterError(f"Required native build tool missing from PATH: {tool}")

        settings.external_dir.mkdir(parents=True, exist_ok=True)
        if not self.repo_dir.exists():
            logger.info("llama_cpp_clone", repo_url=self.repo_url, target=str(self.repo_dir))
            subprocess.run(
                ["git", "clone", "--depth", "1", self.repo_url, str(self.repo_dir)],
                check=True,
            )

        existing_bins = [
            self.build_dir / "bin" / "llama-quantize.exe",
            self.build_dir / "bin" / "Release" / "llama-quantize.exe",
        ]
        if any(p.exists() for p in existing_bins) and not force_rebuild:
            return self.build_dir

        if force_rebuild and self.build_dir.exists():
            shutil.rmtree(self.build_dir)

        logger.info("llama_cpp_cmake_configure", cuda_arch=settings.CUDA_ARCHITECTURES)
        configure_cmd = [
            "cmake",
            "-B",
            str(self.build_dir),
            "-S",
            str(self.repo_dir),
            "-DGGML_CUDA=ON",
            f"-DCMAKE_CUDA_ARCHITECTURES={settings.CUDA_ARCHITECTURES}",
            "-DLLAMA_BUILD_TESTS=OFF",
            "-DLLAMA_CURL=OFF",
        ]
        if shutil.which("ninja") is not None:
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
        except subprocess.SubprocessError as exc:
            raise AdapterError(f"Failed to compile llama.cpp with CUDA: {exc}") from exc

        return self.build_dir

    def convert_to_gguf(self, model_dir: Path, out_file: Path, outtype: str = "bf16") -> Path:
        converter = self.repo_dir / "convert_hf_to_gguf.py"
        if not converter.exists():
            raise AdapterError(f"Converter script not found: {converter}")

        out_file.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            sys.executable,
            str(converter),
            str(model_dir),
            "--outfile",
            str(out_file),
            "--outtype",
            outtype,
        ]
        logger.info("llama_cpp_convert_start", model_dir=str(model_dir), out_file=str(out_file))
        try:
            subprocess.run(cmd, check=True)
        except subprocess.SubprocessError as exc:
            raise AdapterError(f"GGUF conversion failed: {exc}") from exc
        return out_file

    def convert_mmproj(self, model_dir: Path, out_file: Path, outtype: str = "f16") -> Path:
        converter = self.repo_dir / "convert_hf_to_gguf.py"
        if not converter.exists():
            raise AdapterError(f"Converter script not found: {converter}")

        out_file.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            sys.executable,
            str(converter),
            str(model_dir),
            "--mmproj",
            "--outfile",
            str(out_file),
            "--outtype",
            outtype,
        ]
        logger.info("llama_cpp_mmproj_start", model_dir=str(model_dir), out_file=str(out_file))
        try:
            subprocess.run(cmd, check=True)
        except subprocess.SubprocessError as exc:
            raise AdapterError(f"Multimodal projector conversion failed: {exc}") from exc
        return out_file

    def compute_imatrix(
        self,
        model_gguf: Path,
        calibration_file: Path,
        out_imatrix: Path,
        ctx_size: int = 512,
        n_gpu_layers: int = 99,
    ) -> Path:
        imatrix_bin = self._find_binary("llama-imatrix")
        out_imatrix.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            str(imatrix_bin),
            "-m",
            str(model_gguf),
            "-f",
            str(calibration_file),
            "-o",
            str(out_imatrix),
            "-c",
            str(ctx_size),
            "-ngl",
            str(n_gpu_layers),
            "-t",
            str(settings.CPU_THREADS),
        ]
        logger.info("llama_cpp_imatrix_start", model=str(model_gguf), ctx_size=ctx_size)
        try:
            subprocess.run(cmd, check=True)
        except subprocess.SubprocessError as exc:
            raise AdapterError(f"Importance matrix calculation failed: {exc}") from exc
        return out_imatrix

    def quantize(
        self,
        input_gguf: Path,
        output_gguf: Path,
        quant_type: str,
        imatrix_path: Path | None = None,
    ) -> Path:
        quantize_bin = self._find_binary("llama-quantize")
        output_gguf.parent.mkdir(parents=True, exist_ok=True)
        cmd: list[str] = [str(quantize_bin)]
        if imatrix_path is not None:
            cmd.extend(["--imatrix", str(imatrix_path)])
        cmd.extend([str(input_gguf), str(output_gguf), quant_type, str(settings.CPU_THREADS)])

        logger.info("llama_cpp_quantize_start", quant_type=quant_type, output=str(output_gguf))
        try:
            subprocess.run(cmd, check=True)
        except subprocess.SubprocessError as exc:
            raise AdapterError(f"Quantization to {quant_type} failed: {exc}") from exc
        return output_gguf

    def run_bench(self, model_gguf: Path, depths: tuple[int, ...] = (0, 4096, 16384)) -> str:
        bench_bin = self._find_binary("llama-bench")
        depth_arg = ",".join(str(d) for d in depths)
        cmd = [
            str(bench_bin),
            "-m",
            str(model_gguf),
            "-d",
            depth_arg,
            "-ngl",
            "99",
            "-t",
            str(settings.CPU_THREADS),
            "-o",
            "json",
        ]
        logger.info("llama_cpp_bench_start", model=str(model_gguf), depths=depth_arg)
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
        except subprocess.SubprocessError as exc:
            raise AdapterError(f"llama-bench execution failed: {exc}") from exc
        return proc.stdout
