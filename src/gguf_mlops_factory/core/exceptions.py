class AppError(Exception):
    """Base exception for all gguf-mlops-factory domain and infrastructure errors."""


class ResourceConstraintError(AppError):
    """Raised when host RAM, GPU VRAM, or disk headroom is below safety thresholds."""


class AdapterError(AppError):
    """Raised when an external tool, binary, or network adapter fails."""


class PipelineError(AppError):
    """Raised when a pipeline stage fails or produces invalid artifacts."""
