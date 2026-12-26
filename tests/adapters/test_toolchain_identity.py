import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from gguf_mlops_factory.adapters.llama_cpp import REQUIRED_BINARIES, LlamaCppAdapter
from gguf_mlops_factory.core.config import settings
from gguf_mlops_factory.core.exceptions import AdapterError


def _git(repo: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()


def _commit_source(repo: Path, content: str) -> str:
    (repo / "source.cpp").write_text(content, encoding="utf-8")
    _git(repo, "add", "source.cpp")
    _git(repo, "commit", "-m", "Update source")
    return _git(repo, "rev-parse", "HEAD")


class NativeBuildHarness:
    """Use real local Git and simulate only the CMake/compiler process boundary."""

    def __init__(self, adapter: LlamaCppAdapter, monkeypatch: pytest.MonkeyPatch) -> None:
        self.adapter = adapter
        self.fail_build = False
        self.omit_binary: str | None = None
        self.cache_override: tuple[str, str] | None = None
        real_run = subprocess.run
        real_which = shutil.which

        def which(tool: str) -> str | None:
            return real_which(tool) if tool == "git" else f"/fake/{tool}"

        def run(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[Any]:
            if command[0] != "cmake":
                return real_run(command, **kwargs)
            if "-B" in command:
                self.configure(command)
            else:
                self.build(command)
            return subprocess.CompletedProcess(command, 0)

        monkeypatch.setattr(shutil, "which", which)
        self.run = MagicMock(side_effect=run)
        monkeypatch.setattr(subprocess, "run", self.run)

    @property
    def stamp(self) -> Path:
        return self.adapter.build_dir / ".factory-toolchain.json"

    @property
    def configure_calls(self) -> list[list[str]]:
        return [
            call.args[0]
            for call in self.run.call_args_list
            if call.args[0][0] == "cmake" and "-B" in call.args[0]
        ]

    def binary(self, name: str) -> Path:
        suffix = ".exe" if sys.platform == "win32" else ""
        return self.adapter.build_dir / "bin" / f"{name}{suffix}"

    def configure(self, command: list[str]) -> None:
        build_dir = Path(command[command.index("-B") + 1])
        build_dir.mkdir(parents=True)
        values = dict(arg[2:].split("=", 1) for arg in command if arg.startswith("-D"))
        if self.cache_override is not None:
            key, value = self.cache_override
            values[key] = value
        values.update(
            CMAKE_GENERATOR=command[command.index("-G") + 1] if "-G" in command else "Default",
            CMAKE_CACHE_MAJOR_VERSION="4",
            CMAKE_CACHE_MINOR_VERSION="1",
            CMAKE_CACHE_PATCH_VERSION="0",
        )
        (build_dir / "CMakeCache.txt").write_text(
            "\n".join(f"{key}:STRING={value}" for key, value in values.items()),
            encoding="utf-8",
        )
        metadata = build_dir / "CMakeFiles" / "4.1.0"
        metadata.mkdir(parents=True)
        for language, compiler, version in (("CXX", "GNU", "14.1"), ("CUDA", "NVIDIA", "12.8")):
            (metadata / f"CMake{language}Compiler.cmake").write_text(
                f'set(CMAKE_{language}_COMPILER_ID "{compiler}")\n'
                f'set(CMAKE_{language}_COMPILER_VERSION "{version}")\n',
                encoding="utf-8",
            )

    def build(self, command: list[str]) -> None:
        if self.fail_build:
            raise subprocess.CalledProcessError(1, command)
        for name in REQUIRED_BINARIES:
            if name != self.omit_binary:
                binary = self.binary(name)
                binary.parent.mkdir(parents=True, exist_ok=True)
                binary.write_bytes(f"native-{name}".encode())
        (self.adapter.build_dir / "bin" / "ggml.dll").write_bytes(b"shared-library")
        self.binary("llama-cli").write_bytes(b"optional-tool")


@pytest.fixture
def native(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> NativeBuildHarness:
    monkeypatch.setattr(settings, "GGUF_FACTORY_ROOT", tmp_path)
    monkeypatch.setattr(settings, "LLAMA_CPP_COMMIT", None)
    monkeypatch.setattr(settings, "CUDA_ARCHITECTURES", "86")
    adapter = LlamaCppAdapter()
    adapter.repo_dir.mkdir(parents=True)
    _git(adapter.repo_dir, "init", "-b", "main")
    _git(adapter.repo_dir, "config", "user.email", "test@example.invalid")
    _git(adapter.repo_dir, "config", "user.name", "Test User")
    _git(adapter.repo_dir, "config", "core.autocrlf", "false")
    _commit_source(adapter.repo_dir, "first")
    return NativeBuildHarness(adapter, monkeypatch)


def test_verified_build_reuses_identity_and_records_effective_flags(
    native: NativeBuildHarness,
) -> None:
    adapter = native.adapter
    adapter.ensure_built(fa_all_quants=True)
    identity = adapter.get_build_identity()
    assert identity.llama_cpp_commit == _git(adapter.repo_dir, "rev-parse", "HEAD")
    assert dict(identity.cmake_definitions)["GGML_CUDA_FA_QUANTS"] == "all"
    assert dict(identity.cmake_definitions)["CMAKE_CUDA_ARCHITECTURES"] == "86"
    assert identity.cmake_version == "4.1.0"
    assert identity.cxx_compiler_version == "14.1"
    assert identity.cuda_compiler_version == "12.8"
    assert len(identity.files) == len(REQUIRED_BINARIES) + 2
    assert adapter._find_binary("llama-cli") == native.binary("llama-cli")
    assert json.loads(native.stamp.read_text(encoding="utf-8"))["build_id"] == identity.build_id
    command = native.configure_calls[0]
    assert "-DGGML_NATIVE=ON" in command
    assert "-DLLAMA_BUILD_TESTS=OFF" in command
    assert "-DLLAMA_BUILD_EXAMPLES=OFF" in command
    assert "-DLLAMA_BUILD_TOOLS=ON" in command
    assert "-DLLAMA_BUILD_SERVER=ON" in command
    assert "-DLLAMA_CURL=OFF" in command

    # A new adapter with no explicit FA option inherits the verified recipe.
    another = LlamaCppAdapter()
    assert another.ensure_built() == adapter.build_dir
    assert another.get_build_identity() == identity
    assert len(native.configure_calls) == 1


def test_legacy_build_without_stamp_is_rebuilt(native: NativeBuildHarness) -> None:
    for name in REQUIRED_BINARIES:
        binary = native.binary(name)
        binary.parent.mkdir(parents=True, exist_ok=True)
        binary.write_bytes(b"legacy")
    with pytest.raises(AdapterError, match="build stamp"):
        native.adapter._find_binary("llama-server")
    native.adapter.ensure_built()
    assert native.stamp.is_file()
    assert native.binary("llama-server").read_bytes() != b"legacy"
    assert len(native.configure_calls) == 1


def test_pin_change_rebuilds_even_when_executables_exist(native: NativeBuildHarness) -> None:
    adapter = native.adapter
    first = _git(adapter.repo_dir, "rev-parse", "HEAD")
    second = _commit_source(adapter.repo_dir, "second")
    adapter.ensure_built(pin_commit=first[:12])
    old_identity = adapter.get_build_identity()
    assert old_identity.llama_cpp_commit == first
    adapter.ensure_built(pin_commit=second)
    assert adapter.get_build_identity().llama_cpp_commit == second
    assert adapter.get_build_identity().build_id != old_identity.build_id
    adapter.ensure_built(pin_commit=second)
    assert len(native.configure_calls) == 2


def test_config_and_environment_changes_rebuild(
    native: NativeBuildHarness, monkeypatch: pytest.MonkeyPatch
) -> None:
    adapter = native.adapter
    adapter.ensure_built()
    first = adapter.get_build_identity().build_id
    monkeypatch.setattr(settings, "CUDA_ARCHITECTURES", "89")
    adapter.ensure_built()
    second = adapter.get_build_identity().build_id
    assert first != second
    adapter.ensure_built(fa_quants="q8_0")
    third = adapter.get_build_identity()
    assert third.build_id != second
    assert dict(third.cmake_definitions)["GGML_CUDA_FA_QUANTS"] == "q8_0"
    monkeypatch.setenv("CXXFLAGS", "-DIDENTITY_TEST=1")
    adapter.ensure_built()
    assert adapter.get_build_identity().build_id != third.build_id
    assert len(native.configure_calls) == 4


@pytest.mark.parametrize("modified", ["binary", "library", "cache", "compiler", "new_binary"])
def test_runtime_or_configuration_mutation_is_rejected_and_rebuilt(
    native: NativeBuildHarness, modified: str
) -> None:
    adapter = native.adapter
    adapter.ensure_built()
    if modified == "binary":
        native.binary("llama-quantize").write_bytes(b"tampered")
    elif modified == "library":
        (adapter.build_dir / "bin" / "ggml.dll").write_bytes(b"tampered")
    elif modified == "cache":
        cache = adapter.build_dir / "CMakeCache.txt"
        cache.write_text(
            cache.read_text(encoding="utf-8") + "\nEXTRA:STRING=value",
            encoding="utf-8",
        )
    elif modified == "compiler":
        metadata = adapter.build_dir / "CMakeFiles" / "4.1.0" / "CMakeCUDACompiler.cmake"
        metadata.write_text(
            'set(CMAKE_CUDA_COMPILER_ID "NVIDIA")\n'
            'set(CMAKE_CUDA_COMPILER_VERSION "13.0")\n',
            encoding="utf-8",
        )
    else:
        native.binary("llama-batched-bench").write_bytes(b"unrecorded")
    with pytest.raises(AdapterError, match="evidence changed"):
        adapter._find_binary("llama-quantize")
    adapter.ensure_built()
    assert len(native.configure_calls) == 2
    assert adapter._find_binary("llama-quantize") == native.binary("llama-quantize")


def test_dirty_checkout_is_not_compiled(native: NativeBuildHarness) -> None:
    native.adapter.ensure_built()
    stamp = native.stamp.read_bytes()
    (native.adapter.repo_dir / "source.cpp").write_text("dirty", encoding="utf-8")
    with pytest.raises(AdapterError, match="checkout is dirty"):
        native.adapter.ensure_built()
    with pytest.raises(AdapterError, match="checkout is dirty"):
        native.adapter.get_build_identity()
    assert native.stamp.read_bytes() == stamp
    assert len(native.configure_calls) == 1


def test_failed_rebuild_does_not_keep_a_valid_stamp(native: NativeBuildHarness) -> None:
    native.adapter.ensure_built()
    native.fail_build = True
    with pytest.raises(AdapterError, match="Failed to compile"):
        native.adapter.ensure_built(force_rebuild=True)
    assert not native.stamp.exists()
    with pytest.raises(AdapterError, match="build stamp"):
        native.adapter.get_build_identity()


def test_missing_binary_never_gets_certified(native: NativeBuildHarness) -> None:
    native.omit_binary = "llama-server"
    with pytest.raises(AdapterError, match="llama-server"):
        native.adapter.ensure_built()
    assert not native.stamp.exists()


def test_cmake_configuration_mismatch_never_gets_certified(native: NativeBuildHarness) -> None:
    native.cache_override = ("GGML_CUDA", "OFF")
    with pytest.raises(AdapterError, match="GGML_CUDA"):
        native.adapter.ensure_built()
    assert not native.stamp.exists()


def test_invalid_pin_is_rejected_before_any_git_operation(native: NativeBuildHarness) -> None:
    with pytest.raises(AdapterError, match="hexadecimal"):
        native.adapter.ensure_built(pin_commit="--force")
    native.run.assert_not_called()


def test_configured_pin_used_when_not_explicitly_overridden(
    native: NativeBuildHarness, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = _git(native.adapter.repo_dir, "rev-parse", "HEAD")
    _commit_source(native.adapter.repo_dir, "second")
    monkeypatch.setattr(settings, "LLAMA_CPP_COMMIT", first[:12])
    native.adapter.ensure_built()
    assert native.adapter.get_build_identity().llama_cpp_commit == first


def test_update_rebuilds_from_local_remote(
    native: NativeBuildHarness, tmp_path: Path
) -> None:
    repo = native.adapter.repo_dir
    upstream = tmp_path / "upstream.git"
    subprocess.run(["git", "init", "--bare", str(upstream)], check=True)
    _git(repo, "remote", "add", "origin", str(upstream))
    _git(repo, "push", "-u", "origin", "main")
    native.adapter.ensure_built()
    native.adapter.ensure_built(update=True)
    assert len(native.configure_calls) == 2
    assert ["git", "-C", str(repo), "pull", "--ff-only"] in [
        call.args[0] for call in native.run.call_args_list
    ]


def test_tampered_stamp_is_rejected(native: NativeBuildHarness) -> None:
    native.adapter.ensure_built()
    stamp = json.loads(native.stamp.read_text(encoding="utf-8"))
    stamp["build_id"] = "0" * 64
    native.stamp.write_text(json.dumps(stamp), encoding="utf-8")
    with pytest.raises(AdapterError, match="build stamp"):
        native.adapter.get_build_identity()
    native.adapter.ensure_built()
    assert len(native.configure_calls) == 2


def test_existing_adapter_rejects_replaced_verified_build(native: NativeBuildHarness) -> None:
    native.adapter.ensure_built()
    replacement = LlamaCppAdapter()
    replacement.ensure_built(fa_quants="q8_0")
    assert replacement.get_build_identity().llama_cpp_commit == (
        _git(native.adapter.repo_dir, "rev-parse", "HEAD")
    )
    with pytest.raises(AdapterError, match="identity changed"):
        native.adapter.get_build_identity()


def test_source_revision_change_during_compile_never_gets_certified(
    native: NativeBuildHarness, monkeypatch: pytest.MonkeyPatch
) -> None:
    original_build = native.build

    def build_and_change_source(command: list[str]) -> None:
        original_build(command)
        _commit_source(native.adapter.repo_dir, "changed during compilation")

    monkeypatch.setattr(native, "build", build_and_change_source)
    with pytest.raises(AdapterError, match="revision changed during compilation"):
        native.adapter.ensure_built()
    assert not native.stamp.exists()
