"""Keep the v4.2.0 worker's custom registry lookup within the requested modality."""

from __future__ import annotations

from importlib import import_module


_REGISTRY_CLASSES = {
    "audio": "AudioModelRegistry",
    "embedding": "EmbeddingModelRegistry",
    "flexible": "FlexibleModelRegistry",
    "image": "ImageModelRegistry",
    "llm": "LLMModelRegistry",
    "rerank": "RerankModelRegistry",
}


def install_lazy_registry_lookup() -> None:
    from xinference.model.custom import RegistryManager

    def get_registry(cls, model_type):
        registry = cls._instances.get(model_type)
        if registry is not None:
            return registry

        class_name = _REGISTRY_CLASSES.get(model_type)
        if class_name is None:
            raise ValueError(f"Unknown model type: {model_type}")

        module = import_module(f"xinference.model.{model_type}.custom")
        registry = cls._instances.get(model_type)
        if registry is None:
            registry = cls._instances.setdefault(model_type, getattr(module, class_name)())
        return registry

    RegistryManager.get_registry = classmethod(get_registry)
