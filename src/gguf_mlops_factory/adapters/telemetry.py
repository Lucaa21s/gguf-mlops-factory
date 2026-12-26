import json
import platform
import shutil
import subprocess
from pathlib import Path

from gguf_mlops_factory.core.config import settings
from gguf_mlops_factory.core.exceptions import AdapterError, ResourceConstraintError
from gguf_mlops_factory.core.interfaces import GpuMetrics, HostMetrics
from gguf_mlops_factory.core.logging import logger


class SystemTelemetryAdapter:
    def get_gpu_info(self) -> GpuMetrics:
        cmd = [
            "nvidia-smi",
            "--query-gpu=name,memory.total,memory.free,memory.used,driver_version",
            "--format=csv,noheader,nounits",
        ]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=10)
        except (subprocess.SubprocessError, FileNotFoundError) as exc:
            raise AdapterError(f"Failed to query NVIDIA GPU via nvidia-smi: {exc}") from exc

        line = proc.stdout.strip().splitlines()[0]
        parts = [p.strip() for p in line.split(",")]
        return GpuMetrics(
            name=parts[0],
            total_vram_mb=int(data_val) if (data_val := parts[1]).isdigit() else 0,
            free_vram_mb=int(data_val) if (data_val := parts[2]).isdigit() else 0,
            used_vram_mb=int(data_val) if (data_val := parts[3]).isdigit() else 0,
            driver_version=parts[4],
        )

    def get_memory_info(self) -> HostMetrics:
        if platform.system() == "Linux":
            try:
                values: dict[str, int] = {}
                for line in Path("/proc/meminfo").read_text(encoding="ascii").splitlines():
                    key, _, raw = line.partition(":")
                    if key in {"MemTotal", "MemAvailable"}:
                        count, unit = raw.split()
                        if unit != "kB":
                            raise ValueError("Unexpected Linux memory unit.")
                        values[key] = int(count)
                total, available = values["MemTotal"], values["MemAvailable"]
                if not 0 <= available <= total or total <= 0:
                    raise ValueError("Invalid Linux memory totals.")
                return HostMetrics(
                    total_memory_gb=round(total / 1024**2, 2),
                    free_memory_gb=round(available / 1024**2, 2),
                    os_build=platform.release(),
                )
            except (OSError, KeyError, ValueError) as exc:
                raise AdapterError("Failed to query Linux host RAM via /proc/meminfo.") from exc
        shell_bin = shutil.which("pwsh") or shutil.which("powershell")
        if shell_bin is None:
            raise AdapterError("Neither 'pwsh' nor 'powershell' was found in PATH.")

        ps_script = (
            "$os = Get-CimInstance Win32_OperatingSystem; "
            "@{total=[math]::Round($os.TotalVisibleMemorySize/1MB,2); "
            "free=[math]::Round($os.FreePhysicalMemory/1MB,2); "
            "build=$os.BuildNumber} | ConvertTo-Json -Compress"
        )
        cmd = [shell_bin, "-NoProfile", "-Command", ps_script]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=10)
            data = json.loads(proc.stdout.strip())
        except (subprocess.SubprocessError, FileNotFoundError, json.JSONDecodeError) as exc:
            raise AdapterError(f"Failed to query Windows host RAM via CIM: {exc}") from exc

        return HostMetrics(
            total_memory_gb=float(data["total"]),
            free_memory_gb=float(data["free"]),
            os_build=str(data["build"]),
        )

    def get_disk_free_gb(self, path: Path | None = None) -> float:
        target = path if path is not None else settings.GGUF_FACTORY_ROOT
        probe = target if target.exists() else target.parent
        usage = shutil.disk_usage(probe)
        return round(usage.free / (1024**3), 2)

    def verify_headroom(
        self,
        enforce_ram_guard: bool = True,
        enforce_vram_guard: bool = True,
        enforce_disk_guard: bool = True,
    ) -> tuple[GpuMetrics, HostMetrics]:
        gpu = self.get_gpu_info()
        host = self.get_memory_info()
        disk_free_gb = self.get_disk_free_gb()
        logger.info("telemetry_snapshot", gpu=gpu, host=host, disk_free_gb=disk_free_gb)

        if enforce_ram_guard and host["free_memory_gb"] < settings.MIN_FREE_RAM_GB:
            raise ResourceConstraintError(
                f"Insufficient system RAM: {host['free_memory_gb']} GB free "
                f"(minimum required: {settings.MIN_FREE_RAM_GB} GB)."
            )
        if enforce_vram_guard and gpu["free_vram_mb"] < settings.MIN_FREE_VRAM_MB:
            raise ResourceConstraintError(
                f"Insufficient GPU VRAM: {gpu['free_vram_mb']} MiB free "
                f"(minimum required: {settings.MIN_FREE_VRAM_MB} MiB)."
            )
        if enforce_disk_guard and disk_free_gb < settings.MIN_FREE_DISK_GB:
            raise ResourceConstraintError(
                f"Insufficient disk space: {disk_free_gb} GB free "
                f"(minimum required: {settings.MIN_FREE_DISK_GB} GB)."
            )
        return gpu, host