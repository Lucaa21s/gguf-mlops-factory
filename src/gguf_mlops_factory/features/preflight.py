import shutil
from dataclasses import dataclass

from gguf_mlops_factory.adapters.telemetry import SystemTelemetryAdapter
from gguf_mlops_factory.core.config import settings
from gguf_mlops_factory.core.exceptions import AdapterError
from gguf_mlops_factory.core.interfaces import GpuMetrics, HostMetrics
from gguf_mlops_factory.core.logging import logger


@dataclass(frozen=True)
class PreflightReport:
    gpu: GpuMetrics
    host: HostMetrics
    toolchain_ready: bool
    missing_tools: list[str]
    workspace_root: str


def run_preflight(enforce_ram_guard: bool = True) -> PreflightReport:
    telemetry = SystemTelemetryAdapter()
    gpu, host = telemetry.verify_headroom(enforce_ram_guard=enforce_ram_guard)

    required_tools = ("git", "cmake")
    missing = [tool for tool in required_tools if shutil.which(tool) is None]
    if missing:
        raise AdapterError(f"Missing required native build tools in PATH: {', '.join(missing)}")

    settings.external_dir.mkdir(parents=True, exist_ok=True)
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    settings.outputs_dir.mkdir(parents=True, exist_ok=True)
    settings.evals_dir.mkdir(parents=True, exist_ok=True)

    report = PreflightReport(
        gpu=gpu,
        host=host,
        toolchain_ready=True,
        missing_tools=missing,
        workspace_root=str(settings.GGUF_FACTORY_ROOT),
    )
    logger.info("preflight_passed", workspace=report.workspace_root, gpu=gpu["name"])
    return report
