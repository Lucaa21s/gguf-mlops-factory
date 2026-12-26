import subprocess
from pathlib import Path

from gguf_mlops_factory.core.config import settings
from gguf_mlops_factory.core.exceptions import AdapterError
from gguf_mlops_factory.core.logging import logger


class CalibrateMixin:
    def _find_binary(self, name: str) -> Path:
        raise NotImplementedError

    def compute_imatrix(
        self,
        model_gguf: Path,
        calibration_file: Path,
        out_imatrix: Path,
        ctx_size: int = 512,
        n_gpu_layers: int | None = None,
        dkl_probe: bool = False,
        probe_chunks: int | None = None,
        parse_special: bool = True,
        output_format: str = "gguf",
        no_ppl: bool = False,
        chunks: int | None = None,
        from_chunk: int | None = None,
        output_frequency: int | None = None,
        save_frequency: int | None = None,
        in_files: list[Path] | None = None,
        nextn: bool = False,
        show_statistics: bool = False,
        *,
        cpu_threads: int | None = None,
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
            "--output-format",
            output_format,
            "-c",
            str(ctx_size),
            "-t",
            str(settings.CPU_THREADS if cpu_threads is None else cpu_threads),
        ]
        if n_gpu_layers is not None:
            cmd.extend(["-ngl", str(n_gpu_layers)])
        if parse_special:
            cmd.append("--parse-special")
        if no_ppl:
            cmd.append("--no-ppl")
        if chunks is not None:
            cmd.extend(["--chunks", str(chunks)])
        if from_chunk is not None:
            cmd.extend(["--from-chunk", str(from_chunk)])
        if output_frequency is not None:
            cmd.extend(["--output-frequency", str(output_frequency)])
        if save_frequency is not None:
            cmd.extend(["--save-frequency", str(save_frequency)])
        if in_files:
            cmd.extend(["--in-file", ",".join(str(p) for p in in_files)])
        if nextn:
            cmd.append("--nextn")
        if show_statistics:
            cmd.append("--show-statistics")
        if dkl_probe:
            cmd.append("--dkl-probe")
            if probe_chunks is not None:
                cmd.extend(["--probe-chunks", str(probe_chunks)])

        logger.info(
            "llama_cpp_imatrix_start",
            model=str(model_gguf),
            ctx_size=ctx_size,
            output_format=output_format,
            parse_special=parse_special,
            dkl_probe=dkl_probe,
            probe_chunks=probe_chunks,
        )
        try:
            subprocess.run(cmd, check=True)
        except (subprocess.SubprocessError, OSError) as exc:
            raise AdapterError(f"Importance matrix calculation failed: {exc}") from exc
        return out_imatrix

    def quantize(
        self,
        input_gguf: Path,
        output_gguf: Path,
        quant_type: str,
        imatrix_path: Path | None = None,
        tensor_types: list[str] | None = None,
        tensor_type_file: Path | None = None,
        token_embedding_type: str | None = None,
        output_tensor_type: str | None = None,
        target_bpw: float | None = None,
        target_size: str | None = None,
        target_scoring: str | None = None,
        target_exclude: list[str] | None = None,
        state_file: Path | None = None,
        max_buffer_size_mib: int | None = None,
        leave_output_tensor: bool = False,
        pure: bool = False,
        dry_run: bool = False,
    ) -> Path:
        if target_bpw is not None and target_size is not None:
            raise AdapterError("--target-bpw and --target-size cannot be used together.")

        quantize_bin = self._find_binary("llama-quantize")
        output_gguf.parent.mkdir(parents=True, exist_ok=True)
        cmd: list[str] = [str(quantize_bin)]

        if imatrix_path is not None:
            cmd.extend(["--imatrix", str(imatrix_path)])
        if token_embedding_type is not None:
            cmd.extend(["--token-embedding-type", token_embedding_type])
        if output_tensor_type is not None:
            cmd.extend(["--output-tensor-type", output_tensor_type])
        if tensor_types:
            for spec in tensor_types:
                cmd.extend(["--tensor-type", spec])
        if tensor_type_file is not None:
            cmd.extend(["--tensor-type-file", str(tensor_type_file)])
        if target_bpw is not None:
            cmd.extend(["--target-bpw", str(target_bpw)])
        if target_size is not None:
            cmd.extend(["--target-size", target_size])
        if target_exclude:
            for item in target_exclude:
                cmd.extend(["--target-exclude", item])
        if target_scoring is not None:
            cmd.extend(["--target-scoring", target_scoring])
        if state_file is not None:
            cmd.extend(["--state-file", str(state_file)])
        if max_buffer_size_mib is not None:
            cmd.extend(["--max-buffer-size", str(max_buffer_size_mib)])
        if leave_output_tensor:
            cmd.append("--leave-output-tensor")
        if pure:
            cmd.append("--pure")
        if dry_run:
            cmd.append("--dry-run")

        cmd.extend([str(input_gguf), str(output_gguf), quant_type, str(settings.CPU_THREADS)])

        logger.info(
            "llama_cpp_quantize_start",
            quant_type=quant_type,
            output=str(output_gguf),
            target_bpw=target_bpw,
            target_size=target_size,
            target_scoring=target_scoring,
            dry_run=dry_run,
        )
        try:
            subprocess.run(cmd, check=True)
        except (subprocess.SubprocessError, OSError) as exc:
            raise AdapterError(f"Quantization to {quant_type} failed: {exc}") from exc
        return output_gguf

    def run_perplexity(
        self,
        model_gguf: Path,
        eval_file: Path,
        ctx_size: int = 512,
        n_gpu_layers: int | None = None,
        save_all_logits: Path | None = None,
        kl_divergence_base: Path | None = None,
        chunks: int | None = None,
    ) -> str:
        if save_all_logits is not None and kl_divergence_base is not None:
            raise AdapterError("Cannot combine save_all_logits with kl_divergence_base.")

        ppl_bin = self._find_binary("llama-perplexity")
        cmd: list[str] = [
            str(ppl_bin),
            "-m",
            str(model_gguf),
            "-f",
            str(eval_file),
            "-c",
            str(ctx_size),
            "-t",
            str(settings.CPU_THREADS),
        ]
        if n_gpu_layers is not None:
            cmd.extend(["-ngl", str(n_gpu_layers)])
        if chunks is not None:
            cmd.extend(["--chunks", str(chunks)])
        if save_all_logits is not None:
            save_all_logits.parent.mkdir(parents=True, exist_ok=True)
            cmd.extend(["--save-all-logits", str(save_all_logits)])
        if kl_divergence_base is not None:
            cmd.extend(["--kl-divergence", "--kl-divergence-base", str(kl_divergence_base)])

        logger.info(
            "llama_cpp_perplexity_start",
            model=str(model_gguf),
            save_all_logits=str(save_all_logits) if save_all_logits else None,
            kl_divergence_base=str(kl_divergence_base) if kl_divergence_base else None,
        )
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=True,
                timeout=settings.NATIVE_EVAL_TIMEOUT_SECONDS,
            )
        except (subprocess.SubprocessError, OSError) as exc:
            raise AdapterError(f"llama-perplexity execution failed: {exc}") from exc
        return f"{proc.stdout}\n{proc.stderr}".strip()