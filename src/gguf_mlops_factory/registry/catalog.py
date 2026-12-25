"""Query facade for the model capability catalog."""

from gguf_mlops_factory.core.contracts import RegistryQuery
from gguf_mlops_factory.registry.store import RegistryStore


class ModelCapabilityCatalog:
    def __init__(self, store: RegistryStore) -> None:
        self.store = store

    def search(self, query: RegistryQuery) -> list[dict[str, object]]:
        return self.store.query_capabilities(query)
