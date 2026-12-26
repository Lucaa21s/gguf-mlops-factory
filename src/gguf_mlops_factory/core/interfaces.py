from pathlib import Path
from typing import Any, NotRequired, Protocol, TypedDict, runtime_checkable


class GpuMetrics(TypedDict):
    name: str
    total_vram_mb: int
    free_vram_mb: int
    used_vram_mb: int
    driver_version: str


class HostMetrics(TypedDict):
    total_memory_gb: float
    free_memory_gb: float
    os_build: str


class StageResult(TypedDict):
    stage: str
    success: bool
    artifact_path: str
    details: str


class BenchmarkEntry(TypedDict):
    timestamp: str
    model_name: str
    quant_type: str
    depth: int
    pp_tok_s: float
    tg_tok_s: float
    llama_cpp_build_id: NotRequired[str]
    protocol: NotRequired[dict[str, Any]]
    protocol_fingerprint: NotRequired[str]


@runtime_checkable
class HardwareAdapter(Protocol):
    def get_gpu_info(self) -> GpuMetrics: ...

    def get_memory_info(self) -> HostMetrics: ...


@runtime_checkable
class ToolchainAdapter(Protocol):
    def ensure_built(self) -> Path: ...

    def convert_to_gguf(self, model_dir: Path, out_file: Path, outtype: str = "bf16") -> Path: ...

    def quantize(
        self,
        input_gguf: Path,
        output_gguf: Path,
        quant_type: str,
        imatrix_path: Path | None = None,
    ) -> Path: ...
