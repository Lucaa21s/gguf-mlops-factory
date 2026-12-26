import os
import subprocess
from pathlib import Path

from gguf_mlops_factory.core.config import settings
from gguf_mlops_factory.core.exceptions import AdapterError
from gguf_mlops_factory.core.logging import logger


BENCH_PROMPT_TOKENS = 512
BENCH_GENERATION_TOKENS = 128
BENCH_REPETITIONS = 5


class ServeMixin:
    def _find_binary(self, name: str) -> Path:
        raise NotImplementedError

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
            "-p",
            str(BENCH_PROMPT_TOKENS),
            "-n",
            str(BENCH_GENERATION_TOKENS),
            "-r",
            str(BENCH_REPETITIONS),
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

        # API keys are injected via the LLAMA_API_KEY env var in serve() to avoid argv leaks.
        _ = api_key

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
        child_env = os.environ.copy()
        if api_key:
            child_env["LLAMA_API_KEY"] = api_key
        try:
            subprocess.run(cmd, env=child_env, check=True)
        except (subprocess.SubprocessError, OSError) as exc:
            raise AdapterError(f"llama-server execution failed: {exc}") from exc