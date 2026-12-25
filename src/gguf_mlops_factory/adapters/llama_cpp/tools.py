import subprocess
from pathlib import Path

from gguf_mlops_factory.core.config import settings
from gguf_mlops_factory.core.exceptions import AdapterError
from gguf_mlops_factory.core.logging import logger


class ToolsMixin:
    def _find_binary(self, name: str) -> Path:
        raise NotImplementedError

    def fit_params(
        self,
        model_gguf: Path,
        ctx_size: int = 0,
        fit_target: int = 512,
        fit_ctx: int = 4096,
        flash_attn: str = "on",
        kv_cache_type: str = "q8_0",
    ) -> str:
        bin_path = self._find_binary("llama-fit-params")
        cmd = [
            str(bin_path),
            "-m",
            str(model_gguf),
            "-c",
            str(ctx_size),
            "--fit-target",
            str(fit_target),
            "--fit-ctx",
            str(fit_ctx),
            "-fa",
            flash_attn,
            "-ctk",
            kv_cache_type,
            "-ctv",
            kv_cache_type,
        ]
        logger.info("llama_cpp_fit_params_start", model=str(model_gguf), ctx_size=ctx_size)
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=True,
            )
        except (subprocess.SubprocessError, OSError) as exc:
            raise AdapterError(f"llama-fit-params failed: {exc}") from exc
        return f"{proc.stdout}\n{proc.stderr}".strip()

    def run_batched_bench(
        self,
        model_gguf: Path,
        n_pp: int = 512,
        n_tg: int = 128,
        n_pl: str = "1,2,4",
        n_gpu_layers: int = -1,
    ) -> str:
        bin_path = self._find_binary("llama-batched-bench")
        cmd = [
            str(bin_path),
            "-m",
            str(model_gguf),
            "-npp",
            str(n_pp),
            "-ntg",
            str(n_tg),
            "-npl",
            n_pl,
            "-ngl",
            str(n_gpu_layers),
            "-t",
            str(settings.CPU_THREADS),
        ]
        logger.info("llama_cpp_batched_bench_start", model=str(model_gguf), n_pl=n_pl)
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=True,
            )
        except (subprocess.SubprocessError, OSError) as exc:
            raise AdapterError(f"llama-batched-bench failed: {exc}") from exc
        return proc.stdout

    def split_gguf(
        self,
        input_gguf: Path,
        output_prefix: Path,
        split_max_size: str = "4G",
        no_tensor_first_split: bool = False,
    ) -> Path:
        bin_path = self._find_binary("llama-gguf-split")
        output_prefix.parent.mkdir(parents=True, exist_ok=True)
        cmd = [str(bin_path), "--split", "--split-max-size", split_max_size]
        if no_tensor_first_split:
            cmd.append("--no-tensor-first-split")
        cmd.extend([str(input_gguf), str(output_prefix)])
        logger.info("llama_cpp_gguf_split_start", input=str(input_gguf), size=split_max_size)
        try:
            subprocess.run(cmd, check=True)
        except (subprocess.SubprocessError, OSError) as exc:
            raise AdapterError(f"llama-gguf-split (--split) failed: {exc}") from exc
        return output_prefix

    def merge_gguf(self, first_shard: Path, output_gguf: Path) -> Path:
        bin_path = self._find_binary("llama-gguf-split")
        output_gguf.parent.mkdir(parents=True, exist_ok=True)
        cmd = [str(bin_path), "--merge", str(first_shard), str(output_gguf)]
        logger.info("llama_cpp_gguf_merge_start", first_shard=str(first_shard))
        try:
            subprocess.run(cmd, check=True)
        except (subprocess.SubprocessError, OSError) as exc:
            raise AdapterError(f"llama-gguf-split (--merge) failed: {exc}") from exc
        return output_gguf

    def run_cli(
        self,
        model_gguf: Path,
        prompt: str | None = None,
        ctx_size: int = 0,
        flash_attn: str = "on",
        kv_cache_type: str = "q8_0",
        n_predict: int = 256,
    ) -> None:
        bin_path = self._find_binary("llama-cli")
        cmd = [
            str(bin_path),
            "-m",
            str(model_gguf),
            "-c",
            str(ctx_size),
            "-ngl",
            "-1",
            "-fa",
            flash_attn,
            "-ctk",
            kv_cache_type,
            "-ctv",
            kv_cache_type,
            "-n",
            str(n_predict),
            "-t",
            str(settings.CPU_THREADS),
        ]
        if prompt is not None:
            cmd.extend(["-p", prompt, "-st"])
        logger.info("llama_cpp_cli_start", model=str(model_gguf), single_turn=prompt is not None)
        try:
            subprocess.run(cmd, check=True)
        except (subprocess.SubprocessError, OSError) as exc:
            raise AdapterError(f"llama-cli failed: {exc}") from exc

    def run_completion(
        self,
        model_gguf: Path,
        prompt: str,
        ctx_size: int = 0,
        n_predict: int = 256,
        flash_attn: str = "on",
        kv_cache_type: str = "q8_0",
    ) -> str:
        bin_path = self._find_binary("llama-completion")
        cmd = [
            str(bin_path),
            "-m",
            str(model_gguf),
            "-p",
            prompt,
            "-c",
            str(ctx_size),
            "-ngl",
            "-1",
            "-fa",
            flash_attn,
            "-ctk",
            kv_cache_type,
            "-ctv",
            kv_cache_type,
            "-n",
            str(n_predict),
            "-t",
            str(settings.CPU_THREADS),
            "--no-conversation",
        ]
        logger.info("llama_cpp_completion_start", model=str(model_gguf), n_predict=n_predict)
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=True,
            )
        except (subprocess.SubprocessError, OSError) as exc:
            raise AdapterError(f"llama-completion failed: {exc}") from exc
        return proc.stdout

    def export_lora(
        self,
        base_gguf: Path,
        lora_adapters: list[tuple[Path, float]],
        output_gguf: Path,
    ) -> Path:
        if not lora_adapters:
            raise AdapterError("At least one (lora_path, scale) adapter is required.")
        bin_path = self._find_binary("llama-export-lora")
        output_gguf.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            str(bin_path),
            "-m",
            str(base_gguf),
            "-o",
            str(output_gguf),
            "-t",
            str(settings.CPU_THREADS),
        ]
        for lora_path, scale in lora_adapters:
            cmd.extend(["--lora-scaled", str(lora_path), str(scale)])
        logger.info(
            "llama_cpp_export_lora_start",
            base=str(base_gguf),
            adapters=len(lora_adapters),
            output=str(output_gguf),
        )
        try:
            subprocess.run(cmd, check=True)
        except (subprocess.SubprocessError, OSError) as exc:
            raise AdapterError(f"llama-export-lora failed: {exc}") from exc
        return output_gguf

    def generate_cvector(
        self,
        model_gguf: Path,
        positive_file: Path,
        negative_file: Path,
        output_gguf: Path,
        ctx_size: int = 512,
        n_gpu_layers: int = -1,
    ) -> Path:
        bin_path = self._find_binary("llama-cvector-generator")
        output_gguf.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            str(bin_path),
            "-m",
            str(model_gguf),
            "--positive-file",
            str(positive_file),
            "--negative-file",
            str(negative_file),
            "-o",
            str(output_gguf),
            "-c",
            str(ctx_size),
            "-ngl",
            str(n_gpu_layers),
            "-t",
            str(settings.CPU_THREADS),
        ]
        logger.info("llama_cpp_cvector_start", model=str(model_gguf), output=str(output_gguf))
        try:
            subprocess.run(cmd, check=True)
        except (subprocess.SubprocessError, OSError) as exc:
            raise AdapterError(f"llama-cvector-generator failed: {exc}") from exc
        return output_gguf