from pathlib import Path
from typing import Any

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    APP_NAME: str = "gguf-mlops-factory"
    LOG_LEVEL: str = "INFO"
    LOG_FORMAT: str = "console"
    GGUF_FACTORY_ROOT: Path = Field(default_factory=lambda: Path.cwd().resolve())
    HF_TOKEN: str | None = Field(default=None, repr=False)
    CUDA_ARCHITECTURES: str = "86"
    CPU_THREADS: int = 14
    NATIVE_EVAL_TIMEOUT_SECONDS: int = Field(default=7200, ge=1)
    MIN_FREE_RAM_GB: float = 8.0
    MIN_FREE_VRAM_MB: int = 4096
    MIN_FREE_DISK_GB: float = 20.0
    LLAMA_CPP_COMMIT: str | None = None
    LLAMA_API_KEY: str | None = Field(default=None, repr=False)
    API_HOST: str = "127.0.0.1"
    API_PORT: int = 8088
    API_KEY: str | None = Field(default=None, repr=False)
    API_READ_KEY: str | None = Field(default=None, repr=False)
    API_MAX_PENDING_JOBS: int = Field(default=32, ge=1, le=1024)
    API_MAX_RETAINED_JOBS: int = Field(default=10_000, ge=1)
    API_MAX_CONNECTIONS: int = Field(default=16, ge=1, le=256)


    @field_validator("LOG_FORMAT")
    @classmethod
    def _validate_log_format(cls, value: str) -> str:
        if value not in {"console", "json"}:
            raise ValueError("LOG_FORMAT must be console or json.")
        return value

    @field_validator("GGUF_FACTORY_ROOT", mode="before")
    @classmethod
    def _resolve_root(cls, value: Any) -> Path:
        if value is None or (isinstance(value, str) and not value.strip()):
            return Path.cwd().resolve()
        return Path(str(value)).expanduser().resolve()

    @property
    def external_dir(self) -> Path:
        return self.GGUF_FACTORY_ROOT / "external"

    @property
    def data_dir(self) -> Path:
        return self.GGUF_FACTORY_ROOT / "data"

    @property
    def outputs_dir(self) -> Path:
        return self.GGUF_FACTORY_ROOT / "outputs"

    @property
    def evals_dir(self) -> Path:
        return self.GGUF_FACTORY_ROOT / "evals"


settings = Settings()