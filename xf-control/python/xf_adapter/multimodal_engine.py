"""Resolve the v4.2.0 media engines before provisioning and model creation."""

from typing import Any


def normalize_model_engine(model_type: str, engine: str | None) -> str | None:
    if engine is None:
        return None
    engine = engine.strip()
    if model_type.lower() in {"audio", "image", "video", "world"} and engine.lower() == "default":
        return None
    return engine or None


def resolve_multimodal_engine(payload: dict[str, Any]) -> str | None:
    model_type = payload["model_type"]
    model_name = payload["model_name"]
    requested = normalize_model_engine(model_type, payload.get("model_engine"))

    if model_type == "image":
        from xinference.model.image.core import resolve_image_model_engine

        return resolve_image_model_engine(
            model_name, requested, payload.get("model_format"),
            payload.get("gguf_quantization"), payload.get("gguf_model_path"),
        ) or "diffusers"
    if model_type == "audio":
        from xinference.model.audio.core import resolve_audio_model_name_and_engine

        return resolve_audio_model_name_and_engine(model_name, requested, use_default_engine=True)[1]
    if model_type == "video":
        from xinference.model.video.core import resolve_video_model_name_and_engine

        return resolve_video_model_name_and_engine(model_name, requested, use_default_engine=True)[1] or "diffusers"
    if model_type == "world":
        from xinference.model.world.core import resolve_world_model_engine

        return resolve_world_model_engine(model_name, requested)
    return requested
