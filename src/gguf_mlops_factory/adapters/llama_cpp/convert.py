import subprocess
import sys
from pathlib import Path

from gguf_mlops_factory.core.exceptions import AdapterError
from gguf_mlops_factory.core.logging import logger


class ConvertMixin:
    repo_dir: Path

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
        except (subprocess.SubprocessError, OSError) as exc:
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
        except (subprocess.SubprocessError, OSError) as exc:
            raise AdapterError(f"Multimodal projector conversion failed: {exc}") from exc
        return out_file