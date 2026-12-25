import hashlib
import os
import shutil
import subprocess
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from gguf_mlops_factory.adapters.hf_hub import HfHubAdapter
from gguf_mlops_factory.adapters.llama_cpp import REQUIRED_BINARIES, LlamaCppAdapter
from gguf_mlops_factory.core.config import settings
from gguf_mlops_factory.core.exceptions import AdapterError
from gguf_mlops_factory.features.quality import parse_perplexity_output
from gguf_mlops_factory.features.quantizer import SUPPORTED_QUANTS, QuantRecipe, quantize_model


def test_toolchain_discovery_real() -> None:
    adapter = LlamaCppAdapter()
    assert adapter.repo_url.endswith("ggml-org/llama.cpp")
    assert shutil.which("git") is not None
    assert shutil.which("cmake") is not None


def test_real_file_sha256(tmp_path: Path) -> None:
    hub = HfHubAdapter()
    payload = b"dummy_gguf_data"
    test_file = tmp_path / "sample_artifact.gguf"
    test_file.write_bytes(payload)

    digest = hub.compute_sha256(test_file)
    assert digest == hashlib.sha256(payload).hexdigest()


def test_hf_hub_env_real() -> None:
    hub = HfHubAdapter()
    assert hub.api is not None
    assert os.environ.get("HF_HUB_ENABLE_HF_TRANSFER") == "1"


def test_build_serve_command_router_defaults(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    adapter = LlamaCppAdapter()
    server_bin = tmp_path / "llama-server.exe"
    server_bin.write_bytes(b"")
    cache_dir = tmp_path / "prompt-cache"

    monkeypatch.setattr(adapter, "_find_binary", lambda name: server_bin)

    cmd = adapter.build_serve_command(disk_cache_dir=cache_dir)

    assert cmd[0] == str(server_bin)
    assert "--models-dir" in cmd
    assert cmd[cmd.index("--models-dir") + 1] == str(settings.outputs_dir)
    assert "--models-autoload" in cmd
    assert "--models-memory-margin" in cmd
    assert cmd[cmd.index("--models-memory-margin") + 1] == "512"
    assert "--models-max" not in cmd
    assert cmd[cmd.index("--port") + 1] == "0"
    assert cmd[cmd.index("-c") + 1] == "0"
    assert "-fit" in cmd and cmd[cmd.index("-fit") + 1] == "on"
    assert cmd[cmd.index("--fit-target") + 1] == "512"
    assert cmd[cmd.index("--fit-ctx") + 1] == "4096"
    assert cmd[cmd.index("-fa") + 1] == "on"
    assert cmd[cmd.index("-ctk") + 1] == "q8_0"
    assert cmd[cmd.index("-ctv") + 1] == "q8_0"
    assert cmd[cmd.index("-np") + 1] == "-1"
    assert cmd[cmd.index("--cors-origins") + 1] == "localhost"
    assert cmd[cmd.index("--spec-type") + 1] == "ngram-mod"
    assert cmd[cmd.index("--spec-ngram-mod-n-max") + 1] == "8"
    assert cmd[cmd.index("--spec-ngram-mod-n-min") + 1] == "2"
    assert cmd[cmd.index("-cdisk") + 1] == str(cache_dir)
    assert cmd[cmd.index("--cache-disk-max-size") + 1] == "4096"


def test_build_serve_command_draft_model_and_overrides(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    adapter = LlamaCppAdapter()
    server_bin = tmp_path / "llama-server.exe"
    server_bin.write_bytes(b"")
    model_path = tmp_path / "model.gguf"
    draft_path = tmp_path / "draft.gguf"
    mmproj_path = tmp_path / "mmproj.gguf"
    template_path = tmp_path / "template.jinja"

    monkeypatch.setattr(adapter, "_find_binary", lambda name: server_bin)

    cmd = adapter.build_serve_command(
        model_gguf=model_path,
        fit_vram=False,
        tensor_override="ffn_up=CPU",
        draft_model=draft_path,
        draft_max=6,
        draft_min=1,
        mmproj=mmproj_path,
        image_min_tokens=1024,
        image_max_tokens=4096,
        chat_template_file=template_path,
    )

    assert cmd[cmd.index("-m") + 1] == str(model_path)
    assert "--models-dir" not in cmd
    assert "-fit" not in cmd
    assert cmd[cmd.index("-ot") + 1] == "ffn_up=CPU"
    assert cmd[cmd.index("-md") + 1] == str(draft_path)
    assert cmd[cmd.index("--spec-draft-n-max") + 1] == "6"
    assert cmd[cmd.index("--spec-draft-n-min") + 1] == "1"
    assert "--spec-type" not in cmd
    assert cmd[cmd.index("--mmproj") + 1] == str(mmproj_path)
    assert cmd[cmd.index("--image-min-tokens") + 1] == "1024"
    assert cmd[cmd.index("--image-max-tokens") + 1] == "4096"
    assert cmd[cmd.index("--chat-template-file") + 1] == str(template_path)


def test_serve_enables_default_disk_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    adapter = LlamaCppAdapter()
    server_bin = tmp_path / "llama-server.exe"
    server_bin.write_bytes(b"")

    monkeypatch.setattr(settings, "GGUF_FACTORY_ROOT", tmp_path)
    monkeypatch.setattr(adapter, "_find_binary", lambda name: server_bin)
    mock_run = MagicMock(return_value=subprocess.CompletedProcess(args=[], returncode=0))
    monkeypatch.setattr(subprocess, "run", mock_run)

    adapter.serve()

    called_cmd: list[str] = mock_run.call_args.args[0]
    expected_cache = tmp_path / "data" / "prompt-cache"
    assert expected_cache.exists()
    assert called_cmd[called_cmd.index("-cdisk") + 1] == str(expected_cache)
    assert called_cmd[called_cmd.index("--cache-disk-max-size") + 1] == "4096"


def test_run_bench_modern_flags(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    adapter = LlamaCppAdapter()
    bench_bin = tmp_path / "llama-bench.exe"
    bench_bin.write_bytes(b"")
    model_path = tmp_path / "model.gguf"

    monkeypatch.setattr(adapter, "_find_binary", lambda name: bench_bin)
    mock_run = MagicMock(
        return_value=subprocess.CompletedProcess(args=[], returncode=0, stdout="[]")
    )
    monkeypatch.setattr(subprocess, "run", mock_run)

    output = adapter.run_bench(model_gguf=model_path)

    assert output == "[]"
    called_cmd: list[str] = mock_run.call_args.args[0]
    assert called_cmd[0] == str(bench_bin)
    assert called_cmd[called_cmd.index("-m") + 1] == str(model_path)
    assert called_cmd[called_cmd.index("-ngl") + 1] == "-1"
    assert called_cmd[called_cmd.index("-fa") + 1] == "on"
    assert called_cmd[called_cmd.index("-ctk") + 1] == "q8_0"
    assert called_cmd[called_cmd.index("-ctv") + 1] == "q8_0"
    assert called_cmd[called_cmd.index("-t") + 1] == str(settings.CPU_THREADS)
    assert called_cmd[called_cmd.index("-o") + 1] == "json"


def test_compute_imatrix_dkl_probe_flags(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    adapter = LlamaCppAdapter()
    imatrix_bin = tmp_path / "llama-imatrix.exe"
    imatrix_bin.write_bytes(b"")
    monkeypatch.setattr(adapter, "_find_binary", lambda name: imatrix_bin)
    mock_run = MagicMock(return_value=subprocess.CompletedProcess(args=[], returncode=0))
    monkeypatch.setattr(subprocess, "run", mock_run)

    adapter.compute_imatrix(
        model_gguf=tmp_path / "base.gguf",
        calibration_file=tmp_path / "cal.txt",
        out_imatrix=tmp_path / "out.imatrix",
        dkl_probe=True,
        probe_chunks=3,
    )

    called_cmd: list[str] = mock_run.call_args.args[0]
    assert "--dkl-probe" in called_cmd
    assert called_cmd[called_cmd.index("--probe-chunks") + 1] == "3"


def test_quantize_modern_flags_and_conflict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    adapter = LlamaCppAdapter()
    quant_bin = tmp_path / "llama-quantize.exe"
    quant_bin.write_bytes(b"")
    monkeypatch.setattr(adapter, "_find_binary", lambda name: quant_bin)
    mock_run = MagicMock(return_value=subprocess.CompletedProcess(args=[], returncode=0))
    monkeypatch.setattr(subprocess, "run", mock_run)

    with pytest.raises(AdapterError, match="cannot be used together"):
        adapter.quantize(
            input_gguf=tmp_path / "base.gguf",
            output_gguf=tmp_path / "out.gguf",
            quant_type="Q4_K_M",
            target_bpw=4.5,
            target_size="4G",
        )

    adapter.quantize(
        input_gguf=tmp_path / "base.gguf",
        output_gguf=tmp_path / "out.gguf",
        quant_type="IQ4_XS",
        imatrix_path=tmp_path / "model.imatrix",
        tensor_types=["attn_q=q8_0"],
        tensor_type_file=tmp_path / "types.txt",
        token_embedding_type="Q6_K",
        output_tensor_type="Q8_0",
        target_bpw=4.6,
        target_scoring="measured",
        target_exclude=["IQ1_S"],
        state_file=tmp_path / "run.bpw_state",
        max_buffer_size_mib=4096,
        dry_run=True,
    )

    cmd: list[str] = mock_run.call_args.args[0]
    assert cmd[cmd.index("--tensor-type") + 1] == "attn_q=q8_0"
    assert cmd[cmd.index("--tensor-type-file") + 1] == str(tmp_path / "types.txt")
    assert cmd[cmd.index("--token-embedding-type") + 1] == "Q6_K"
    assert cmd[cmd.index("--output-tensor-type") + 1] == "Q8_0"
    assert cmd[cmd.index("--target-bpw") + 1] == "4.6"
    assert cmd[cmd.index("--target-scoring") + 1] == "measured"
    assert cmd[cmd.index("--target-exclude") + 1] == "IQ1_S"
    assert cmd[cmd.index("--state-file") + 1] == str(tmp_path / "run.bpw_state")
    assert cmd[cmd.index("--max-buffer-size") + 1] == "4096"
    assert "--dry-run" in cmd


def test_run_perplexity_and_parser(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    adapter = LlamaCppAdapter()
    ppl_bin = tmp_path / "llama-perplexity.exe"
    ppl_bin.write_bytes(b"")
    monkeypatch.setattr(adapter, "_find_binary", lambda name: ppl_bin)
    sample = "Final estimate: PPL = 7.4321 +/- 0.1\nMean KLD: 0.02345\nSame top p: 96.81 %\n"
    mock_run = MagicMock(
        return_value=subprocess.CompletedProcess(args=[], returncode=0, stdout=sample, stderr="")
    )
    monkeypatch.setattr(subprocess, "run", mock_run)

    logits = tmp_path / "base.logits"
    adapter.run_perplexity(
        model_gguf=tmp_path / "base.gguf",
        eval_file=tmp_path / "eval.txt",
        save_all_logits=logits,
    )
    base_cmd: list[str] = mock_run.call_args.args[0]
    assert base_cmd[base_cmd.index("--save-all-logits") + 1] == str(logits)

    out = adapter.run_perplexity(
        model_gguf=tmp_path / "q4.gguf",
        eval_file=tmp_path / "eval.txt",
        kl_divergence_base=logits,
    )
    kld_cmd: list[str] = mock_run.call_args.args[0]
    assert "--kl-divergence" in kld_cmd
    assert kld_cmd[kld_cmd.index("--kl-divergence-base") + 1] == str(logits)

    ppl, mean_kld, same_top_p = parse_perplexity_output(out)
    assert ppl == pytest.approx(7.4321)
    assert mean_kld == pytest.approx(0.02345)
    assert same_top_p == pytest.approx(96.81)


def test_quantizer_supports_modern_iquants_and_recipe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert "IQ3_XS" in SUPPORTED_QUANTS
    assert "IQ4_NL" in SUPPORTED_QUANTS

    base_gguf = tmp_path / "base.gguf"
    base_gguf.write_bytes(b"bf16")
    monkeypatch.setattr(settings, "GGUF_FACTORY_ROOT", tmp_path)

    captured: dict[str, object] = {}

    def fake_quantize(self: LlamaCppAdapter, **kwargs: object) -> Path:
        captured.update(kwargs)
        return Path(str(kwargs["output_gguf"]))

    monkeypatch.setattr(LlamaCppAdapter, "ensure_built", lambda self: tmp_path)
    monkeypatch.setattr(LlamaCppAdapter, "quantize", fake_quantize)

    recipe = QuantRecipe(target_bpw=4.5, target_scoring="auto", max_buffer_size_mib=2048)
    quantize_model(base_gguf=base_gguf, model_slug="demo", quant_types=["IQ4_NL"], recipe=recipe)

    assert captured["target_bpw"] == 4.5
    assert captured["target_scoring"] == "auto"
    assert captured["max_buffer_size_mib"] == 2048
    assert str(captured["state_file"]).endswith("demo-IQ4_NL.bpw_state")
def test_ensure_built_checks_all_required_binaries_and_updates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "GGUF_FACTORY_ROOT", tmp_path)
    adapter = LlamaCppAdapter()
    adapter.repo_dir.mkdir(parents=True)
    bin_dir = adapter.build_dir / "bin"
    bin_dir.mkdir(parents=True)

    # Create only 4 of 5 binaries (missing llama-server.exe)
    for name in REQUIRED_BINARIES:
        if name != "llama-server":
            (bin_dir / f"{name}.exe").write_bytes(b"")

    monkeypatch.setattr(shutil, "which", lambda tool: f"/fake/{tool}")
    mock_run = MagicMock(return_value=subprocess.CompletedProcess(args=[], returncode=0))
    monkeypatch.setattr(subprocess, "run", mock_run)

    adapter.ensure_built(update=True, fa_quants="f16,q8_0,q4_0")

    calls = [c.args[0] for c in mock_run.call_args_list]
    assert calls[0] == ["git", "-C", str(adapter.repo_dir), "pull", "--ff-only"]
    cfg_cmd = calls[1]
    assert "-DGGML_NATIVE=ON" in cfg_cmd
    assert "-DGGML_CUDA_FA_QUANTS=f16,q8_0,q4_0" in cfg_cmd
    assert "-DLLAMA_BUILD_EXAMPLES=OFF" in cfg_cmd
    assert "-DLLAMA_BUILD_TOOLS=ON" in cfg_cmd
    assert "-DLLAMA_BUILD_SERVER=ON" in cfg_cmd
    assert "-DLLAMA_BUILD_TESTS=OFF" in cfg_cmd
    assert "-DLLAMA_CURL=OFF" in cfg_cmd


def test_ensure_built_skips_when_all_binaries_present(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "GGUF_FACTORY_ROOT", tmp_path)
    adapter = LlamaCppAdapter()
    adapter.repo_dir.mkdir(parents=True)
    bin_dir = adapter.build_dir / "bin"
    bin_dir.mkdir(parents=True)

    for name in REQUIRED_BINARIES:
        (bin_dir / f"{name}.exe").write_bytes(b"")

    monkeypatch.setattr(shutil, "which", lambda tool: f"/fake/{tool}")
    mock_run = MagicMock(return_value=subprocess.CompletedProcess(args=[], returncode=0))
    monkeypatch.setattr(subprocess, "run", mock_run)

    result = adapter.ensure_built()
    assert result == adapter.build_dir
    mock_run.assert_not_called()
def test_convert_to_gguf_and_mmproj_modern_flags(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "GGUF_FACTORY_ROOT", tmp_path)
    adapter = LlamaCppAdapter()
    adapter.repo_dir.mkdir(parents=True)
    (adapter.repo_dir / "convert_hf_to_gguf.py").write_text("# stub\n", encoding="utf-8")

    mock_run = MagicMock(return_value=subprocess.CompletedProcess(args=[], returncode=0))
    monkeypatch.setattr(subprocess, "run", mock_run)

    adapter.convert_to_gguf(
        model_dir="org/model-fp8",
        out_file=tmp_path / "out.gguf",
        outtype="bf16",
        use_temp_file=True,
        fp8_as_q8=True,
        fuse_qkv=True,
        fuse_gate_up_exps=True,
        target_model_dir=tmp_path / "target",
        sentence_transformers_dense=True,
        split_max_size="4G",
        metadata_path=tmp_path / "meta.json",
        no_mtp=True,
        no_ple=True,
        remote=True,
        dry_run=True,
    )
    cmd: list[str] = mock_run.call_args.args[0]
    assert "org/model-fp8" in cmd
    assert "--use-temp-file" in cmd
    assert "--fp8-as-q8" in cmd
    assert "--fuse-qkv" in cmd
    assert "--fuse-gate-up-exps" in cmd
    assert cmd[cmd.index("--target-model-dir") + 1] == str(tmp_path / "target")
    assert "--sentence-transformers-dense-modules" in cmd
    assert cmd[cmd.index("--split-max-size") + 1] == "4G"
    assert cmd[cmd.index("--metadata") + 1] == str(tmp_path / "meta.json")
    assert "--no-mtp" in cmd
    assert "--no-ple" in cmd
    assert "--remote" in cmd
    assert "--dry-run" in cmd

    adapter.convert_mmproj(
        model_dir=tmp_path / "vl",
        out_file=tmp_path / "mmproj.gguf",
        use_temp_file=True,
        dry_run=True,
    )
    mm_cmd: list[str] = mock_run.call_args.args[0]
    assert "--mmproj" in mm_cmd
    assert "--use-temp-file" in mm_cmd
    assert "--dry-run" in mm_cmd
def test_compute_imatrix_modern_flags(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    adapter = LlamaCppAdapter()
    imatrix_bin = tmp_path / "llama-imatrix.exe"
    imatrix_bin.write_bytes(b"")
    monkeypatch.setattr(adapter, "_find_binary", lambda name: imatrix_bin)
    mock_run = MagicMock(return_value=subprocess.CompletedProcess(args=[], returncode=0))
    monkeypatch.setattr(subprocess, "run", mock_run)

    prev_a = tmp_path / "a.imatrix.gguf"
    prev_b = tmp_path / "b.imatrix.gguf"
    adapter.compute_imatrix(
        model_gguf=tmp_path / "base.gguf",
        calibration_file=tmp_path / "cal.txt",
        out_imatrix=tmp_path / "out.imatrix.gguf",
        parse_special=True,
        output_format="gguf",
        no_ppl=True,
        chunks=16,
        from_chunk=2,
        output_frequency=5,
        save_frequency=10,
        in_files=[prev_a, prev_b],
        nextn=True,
        show_statistics=True,
    )

    cmd: list[str] = mock_run.call_args.args[0]
    assert cmd[cmd.index("--output-format") + 1] == "gguf"
    assert "--parse-special" in cmd
    assert "--no-ppl" in cmd
    assert cmd[cmd.index("--chunks") + 1] == "16"
    assert cmd[cmd.index("--from-chunk") + 1] == "2"
    assert cmd[cmd.index("--output-frequency") + 1] == "5"
    assert cmd[cmd.index("--save-frequency") + 1] == "10"
    assert cmd[cmd.index("--in-file") + 1] == f"{prev_a},{prev_b}"
    assert "--nextn" in cmd
    assert "--show-statistics" in cmd
def test_extra_official_tool_wrappers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    adapter = LlamaCppAdapter()
    fake_bin = tmp_path / "tool.exe"
    fake_bin.write_bytes(b"")
    monkeypatch.setattr(adapter, "_find_binary", lambda name: fake_bin)
    mock_run = MagicMock(
        return_value=subprocess.CompletedProcess(args=[], returncode=0, stdout="ok", stderr="")
    )
    monkeypatch.setattr(subprocess, "run", mock_run)

    model = tmp_path / "m.gguf"
    adapter.fit_params(model, ctx_size=0, fit_target=512, fit_ctx=4096)
    assert "--fit-target" in mock_run.call_args.args[0]

    adapter.run_batched_bench(model, n_pp=256, n_tg=64, n_pl="1,2")
    assert mock_run.call_args.args[0][mock_run.call_args.args[0].index("-npl") + 1] == "1,2"

    adapter.split_gguf(model, tmp_path / "shard", split_max_size="2G", no_tensor_first_split=True)
    assert "--split" in mock_run.call_args.args[0]
    assert "--no-tensor-first-split" in mock_run.call_args.args[0]

    adapter.merge_gguf(tmp_path / "shard-00001.gguf", tmp_path / "merged.gguf")
    assert "--merge" in mock_run.call_args.args[0]

    adapter.run_cli(model, prompt="hi")
    assert "-st" in mock_run.call_args.args[0]

    adapter.run_completion(model, prompt="hi")
    assert "--no-conversation" in mock_run.call_args.args[0]

    lora = tmp_path / "a.gguf"
    adapter.export_lora(model, [(lora, 0.75)], tmp_path / "out.gguf")
    lcmd: list[str] = mock_run.call_args.args[0]
    assert "--lora-scaled" in lcmd
    assert lcmd[lcmd.index("--lora-scaled") + 2] == "0.75"

    adapter.generate_cvector(
        model, tmp_path / "pos.txt", tmp_path / "neg.txt", tmp_path / "cv.gguf"
    )
    assert "--positive-file" in mock_run.call_args.args[0]
    assert "--negative-file" in mock_run.call_args.args[0]