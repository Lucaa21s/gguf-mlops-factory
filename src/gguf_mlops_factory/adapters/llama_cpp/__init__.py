from gguf_mlops_factory.adapters.llama_cpp.build_identity import (
    EXTRA_TOOL_BINARIES,
    REQUIRED_BINARIES,
)
from gguf_mlops_factory.adapters.llama_cpp.calibrate import CalibrateMixin
from gguf_mlops_factory.adapters.llama_cpp.convert import ConvertMixin
from gguf_mlops_factory.adapters.llama_cpp.serve import ServeMixin
from gguf_mlops_factory.adapters.llama_cpp.toolchain import ToolchainMixin
from gguf_mlops_factory.adapters.llama_cpp.tools import ToolsMixin
from gguf_mlops_factory.core.config import settings


class LlamaCppAdapter(
    ToolchainMixin,
    ConvertMixin,
    CalibrateMixin,
    ServeMixin,
    ToolsMixin,
):
    """Facade composing modular llama.cpp adapter mixins.

    Preserves 100% backwards compatibility with existing imports and tests.
    """

    def __init__(self, repo_url: str = "https://github.com/ggml-org/llama.cpp") -> None:
        self.repo_url = repo_url
        self.repo_dir = settings.external_dir / "llama.cpp"
        self.build_dir = self.repo_dir / "build"


__all__ = [
    "EXTRA_TOOL_BINARIES",
    "REQUIRED_BINARIES",
    "LlamaCppAdapter",
]
