"""Register one bundled PyTorch embedding family with its requested engine."""

from pathlib import Path


def register_single_embedding_family(model_name: str | None, engine: str | None) -> bool:
    if not model_name or any(char in model_name for char in "/\\:\0"):
        return False
    if engine not in (None, "sentence_transformers"):
        return False

    from xinference import __version__

    if __version__ != "4.2.0":
        return False

    from xinference.constants import XINFERENCE_MODEL_DIR
    from xinference.engine_hooks import MODEL_TYPE_EMBEDDING, _ENGINE_REGISTRATION_HOOKS

    if _ENGINE_REGISTRATION_HOOKS.get(MODEL_TYPE_EMBEDDING):
        return False

    import xinference.model.embedding as embedding

    root = Path(XINFERENCE_MODEL_DIR)
    if (
        embedding.SUPPORTED_ENGINES
        or embedding.get_user_defined_embeddings()
        or embedding.has_downloaded_models()
        or (root / "embedding").exists()
        or (root / "v2" / "embedding").exists()
    ):
        return False

    catalog = Path(embedding.__file__).parent / "models"
    if catalog.is_symlink():
        return False
    catalog_file = catalog / f"{model_name}.json"
    if not catalog_file.is_file():
        return False

    candidates = {}
    embedding.load_model_family_from_json(str(catalog_file), candidates)
    families = candidates.get(model_name)
    if not families or any(
        not family.model_specs
        or any(spec.model_format != "pytorch" for spec in family.model_specs)
        for family in families
    ):
        return False

    from xinference.model.embedding.embeddinggemma2 import (
        SentenceTransformerEmbeddingGemma2Model,
    )
    from xinference.model.embedding.sentence_transformers.core import (
        SentenceTransformerEmbeddingModel,
    )

    classes = embedding.SENTENCE_TRANSFORMER_CLASSES
    # Keep the upstream precedence, including the modality-aware Gemma 2 class.
    embedding.extend_classes_once(classes, [SentenceTransformerEmbeddingModel])
    if SentenceTransformerEmbeddingGemma2Model not in classes:
        classes.insert(0, SentenceTransformerEmbeddingGemma2Model)
    embedding.SUPPORTED_ENGINES["sentence_transformers"] = classes

    for family in families:
        family.is_builtin = True
        if model_name not in embedding.EMBEDDING_MODEL_DESCRIPTIONS:
            embedding.EMBEDDING_MODEL_DESCRIPTIONS.update(
                embedding.generate_embedding_description(family)
            )
        embedding.generate_engine_config_by_model_name(family)
    embedding.BUILTIN_EMBEDDING_MODELS[model_name] = families
    return True
