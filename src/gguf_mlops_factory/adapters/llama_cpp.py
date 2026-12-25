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

        settings.external_dir.mkdir(parents=True, exist_ok=True)
        if not self.repo_dir.exists():
            logger.info(
                "llama_cpp_clone",
                repo_url=self.repo_url,
                target=str(self.repo_dir),
                pin_commit=pin_commit,
            )
            subprocess.run(
                ["git", "clone", "--depth", "1", self.repo_url, str(self.repo_dir)],
                check=True,
            )
        elif update and pin_commit is None:
            logger.info("llama_cpp_git_pull", target=str(self.repo_dir))
            try:
                subprocess.run(
                    ["git", "-C", str(self.repo_dir), "pull", "--ff-only"],
                    check=True,
                )
            except subprocess.SubprocessError as exc:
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
                except subprocess.SubprocessError as exc:
                    raise AdapterError(
                        f"Failed to checkout llama.cpp commit '{pin_commit}': {exc}"
                    ) from exc

        if self._has_all_required_binaries() and not force_rebuild and not update:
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
        except subprocess.SubprocessError as exc:
            raise AdapterError(f"Failed to compile llama.cpp with CUDA: {exc}") from exc

        return self.build_dir

    def convert_to_gguf(
        self,
        model_dir: Path | str,
        out_file: Path,
        outtype: str = "bf16",
        use_temp_file: bool = False,
        fp8_as_q8: bool = False,
        fuse_qkv: bool = False,
        fuse_gate_up_exps: bool = False,
        target_model_dir: Path | None = None,
        sentence_transformers_dense: bool = False,
        split_max_size: str | None = None,
        metadata_path: Path | None = None,
        no_mtp: bool = False,
        no_ple: bool = False,
        remote: bool = False,
        dry_run: bool = False,
    ) -> Path:
        converter = self.repo_dir / "convert_hf_to_gguf.py"
        if not converter.exists():
            raise AdapterError(f"Converter script not found: {converter}")

        out_file.parent.mkdir(parents=True, exist_ok=True)
        cmd: list[str] = [
            sys.executable,
            str(converter),
            str(model_dir),
            "--outfile",
            str(out_file),
            "--outtype",
            outtype,
        ]
        if use_temp_file:
            cmd.append("--use-temp-file")
        if fp8_as_q8:
            cmd.append("--fp8-as-q8")
        if fuse_qkv:
            cmd.append("--fuse-qkv")
        if fuse_gate_up_exps:
            cmd.append("--fuse-gate-up-exps")
        if target_model_dir is not None:
            cmd.extend(["--target-model-dir", str(target_model_dir)])
        if sentence_transformers_dense:
            cmd.append("--sentence-transformers-dense-modules")
        if split_max_size is not None:
            cmd.extend(["--split-max-size", split_max_size])
        if metadata_path is not None:
            cmd.extend(["--metadata", str(metadata_path)])
        if no_mtp:
            cmd.append("--no-mtp")
        if no_ple:
            cmd.append("--no-ple")
        if remote:
            cmd.append("--remote")
        if dry_run:
            cmd.append("--dry-run")

        logger.info(
            "llama_cpp_convert_start",
            model_dir=str(model_dir),
            out_file=str(out_file),
            outtype=outtype,
            use_temp_file=use_temp_file,
            remote=remote,
            dry_run=dry_run,
        )
        try:
            subprocess.run(cmd, check=True)
        except subprocess.SubprocessError as exc:
            raise AdapterError(f"GGUF conversion failed: {exc}") from exc
        return out_file

    def convert_mmproj(
        self,
        model_dir: Path,
        out_file: Path,
        outtype: str = "f16",
        use_temp_file: bool = False,
        dry_run: bool = False,
    ) -> Path:
        converter = self.repo_dir / "convert_hf_to_gguf.py"
        if not converter.exists():
            raise AdapterError(f"Converter script not found: {converter}")

        out_file.parent.mkdir(parents=True, exist_ok=True)
        cmd: list[str] = [
            sys.executable,
            str(converter),
            str(model_dir),
            "--mmproj",
            "--outfile",
            str(out_file),
            "--outtype",
            outtype,
        ]
        if use_temp_file:
            cmd.append("--use-temp-file")
        if dry_run:
            cmd.append("--dry-run")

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
            str(settings.CPU_THREADS),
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
        except subprocess.SubprocessError as exc:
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
        except subprocess.SubprocessError as exc:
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
            proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
        except subprocess.SubprocessError as exc:
            raise AdapterError(f"llama-perplexity execution failed: {exc}") from exc
        return f"{proc.stdout}\n{proc.stderr}".strip()

    def run_bench(
        self,
        model_gguf: Path,
        depths: tuple[int, ...] = (0, 4096, 16384),
        flash_attn: str = "on",
        kv_cache_type: str = "q8_0",
    ) -> str:
        bench_bin = self._find_binary("llama-bench")
        depth_arg = ",".join(str(d) for d in depths)
        cmd = [
            str(bench_bin),
            "-m",
            str(model_gguf),
            "-d",
            depth_arg,
            "-ngl",
            "-1",
            "-fa",
            flash_attn,
            "-ctk",
            kv_cache_type,
            "-ctv",
            kv_cache_type,
            "-t",
            str(settings.CPU_THREADS),
            "-o",
            "json",
        ]
        logger.info(
            "llama_cpp_bench_start",
            model=str(model_gguf),
            depths=depth_arg,
            flash_attn=flash_attn,
            kv_cache_type=kv_cache_type,
        )
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
        except subprocess.SubprocessError as exc:
            raise AdapterError(f"llama-bench execution failed: {exc}") from exc
        return proc.stdout

    def build_serve_command(
        self,
        model_gguf: Path | None = None,
        models_dir: Path | None = None,
        models_memory_margin: int = 512,
        host: str = "127.0.0.1",
        port: int = 0,
        ctx_size: int = 0,
        fit_vram: bool = True,
        fit_target: int = 512,
        fit_ctx: int = 4096,
        flash_attn: str = "on",
        kv_cache_type: str = "q8_0",
        parallel: int = -1,
        cors_origins: str = "localhost",
        tensor_override: str | None = None,
        spec_type: str = "ngram-mod",
        draft_model: Path | None = None,
        draft_max: int = 8,
        draft_min: int = 2,
        mmproj: Path | None = None,
        image_min_tokens: int | None = None,
        image_max_tokens: int | None = None,
        chat_template_file: Path | None = None,
        api_key: str | None = None,
        disk_cache_dir: Path | None = None,
        disk_cache_max_size: int = 4096,
    ) -> list[str]:
        server_bin = self._find_binary("llama-server")
        cmd: list[str] = [str(server_bin)]

        if model_gguf is None:
            resolved_models_dir = models_dir if models_dir is not None else settings.outputs_dir
            cmd.extend(
                [
                    "--models-dir",
                    str(resolved_models_dir),
                    "--models-autoload",
                    "--models-memory-margin",
                    str(models_memory_margin),
                ]
            )
        else:
            cmd.extend(["-m", str(model_gguf)])

        cmd.extend(["--host", host, "--port", str(port), "-c", str(ctx_size)])

        if fit_vram:
            cmd.extend(
                [
                    "-fit",
                    "on",
                    "--fit-target",
                    str(fit_target),
                    "--fit-ctx",
                    str(fit_ctx),
                ]
            )

        cmd.extend(
            [
                "-fa",
                flash_attn,
                "-ctk",
                kv_cache_type,
                "-ctv",
                kv_cache_type,
                "-np",
                str(parallel),
                "--cors-origins",
                cors_origins,
            ]
        )

        if tensor_override is not None:
            cmd.extend(["-ot", tensor_override])

        if draft_model is not None:
            cmd.extend(
                [
                    "-md",
                    str(draft_model),
                    "--spec-draft-n-max",
                    str(draft_max),
                    "--spec-draft-n-min",
                    str(draft_min),
                ]
            )
        elif spec_type.lower() != "none":
            cmd.extend(
                [
                    "--spec-type",
                    spec_type,
                    "--spec-ngram-mod-n-max",
                    str(draft_max),
                    "--spec-ngram-mod-n-min",
                    str(draft_min),
                ]
            )

        if mmproj is not None:
            cmd.extend(["--mmproj", str(mmproj)])

        if image_min_tokens is not None:
            cmd.extend(["--image-min-tokens", str(image_min_tokens)])

        if image_max_tokens is not None:
            cmd.extend(["--image-max-tokens", str(image_max_tokens)])

        if chat_template_file is not None:
            cmd.extend(["--chat-template-file", str(chat_template_file)])

        if api_key:
            cmd.extend(["--api-key", api_key])

        if disk_cache_dir is not None:
            cmd.extend(
                [
                    "-cdisk",
                    str(disk_cache_dir),
                    "--cache-disk-max-size",
                    str(disk_cache_max_size),
                ]
            )

        return cmd

    def serve(
        self,
        model_gguf: Path | None = None,
        models_dir: Path | None = None,
        models_memory_margin: int = 512,
        host: str = "127.0.0.1",
        port: int = 0,
        ctx_size: int = 0,
        fit_vram: bool = True,
        fit_target: int = 512,
        fit_ctx: int = 4096,
        flash_attn: str = "on",
        kv_cache_type: str = "q8_0",
        parallel: int = -1,
        cors_origins: str = "localhost",
        tensor_override: str | None = None,
        spec_type: str = "ngram-mod",
        draft_model: Path | None = None,
        draft_max: int = 8,
        draft_min: int = 2,
        mmproj: Path | None = None,
        image_min_tokens: int | None = None,
        image_max_tokens: int | None = None,
        chat_template_file: Path | None = None,
        api_key: str | None = None,
        disk_cache_dir: Path | None = None,
        disk_cache_max_size: int = 4096,
    ) -> None:
        resolved_cache_dir = (
            disk_cache_dir if disk_cache_dir is not None else settings.data_dir / "prompt-cache"
        )
        resolved_cache_dir.mkdir(parents=True, exist_ok=True)

        cmd = self.build_serve_command(
            model_gguf=model_gguf,
            models_dir=models_dir,
            models_memory_margin=models_memory_margin,
            host=host,
            port=port,
            ctx_size=ctx_size,
            fit_vram=fit_vram,
            fit_target=fit_target,
            fit_ctx=fit_ctx,
            flash_attn=flash_attn,
            kv_cache_type=kv_cache_type,
            parallel=parallel,
            cors_origins=cors_origins,
            tensor_override=tensor_override,
            spec_type=spec_type,
            draft_model=draft_model,
            draft_max=draft_max,
            draft_min=draft_min,
            mmproj=mmproj,
            image_min_tokens=image_min_tokens,
            image_max_tokens=image_max_tokens,
            chat_template_file=chat_template_file,
            api_key=api_key,
            disk_cache_dir=resolved_cache_dir,
            disk_cache_max_size=disk_cache_max_size,
        )
        if host not in {"127.0.0.1", "localhost", "::1"} and not api_key:
            logger.warning(
                "llama_cpp_serve_unauthenticated_bind",
                host=host,
                hint="Pass --api-key before exposing llama-server beyond localhost.",
            )
        logger.info(
            "llama_cpp_serve_start",
            router_mode=model_gguf is None,
            host=host,
            port=port,
            ctx_size=ctx_size,
            disk_cache_dir=str(resolved_cache_dir),
        )
        try:
            subprocess.run(cmd, check=True)
        except subprocess.SubprocessError as exc:
            raise AdapterError(f"llama-server execution failed: {exc}") from exc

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
            proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
        except subprocess.SubprocessError as exc:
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
            proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
        except subprocess.SubprocessError as exc:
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
        except subprocess.SubprocessError as exc:
            raise AdapterError(f"llama-gguf-split (--split) failed: {exc}") from exc
        return output_prefix

    def merge_gguf(self, first_shard: Path, output_gguf: Path) -> Path:
        bin_path = self._find_binary("llama-gguf-split")
        output_gguf.parent.mkdir(parents=True, exist_ok=True)
        cmd = [str(bin_path), "--merge", str(first_shard), str(output_gguf)]
        logger.info("llama_cpp_gguf_merge_start", first_shard=str(first_shard))
        try:
            subprocess.run(cmd, check=True)
        except subprocess.SubprocessError as exc:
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
        except subprocess.SubprocessError as exc:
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
            proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
        except subprocess.SubprocessError as exc:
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
        except subprocess.SubprocessError as exc:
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
        except subprocess.SubprocessError as exc:
            raise AdapterError(f"llama-cvector-generator failed: {exc}") from exc
        return output_gguf