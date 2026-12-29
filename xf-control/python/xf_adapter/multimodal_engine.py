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


def resolve_visual_family(payload: dict[str, Any], download_hub: str | None) -> Any:
    """Use the launch selector for both dependency planning and cache-only jobs."""
    model_type = payload["model_type"]
    model_name = payload["model_name"]
    if model_type == "image":
        from xinference.model.image.core import match_diffusion

        family = match_diffusion(model_name, download_hub=download_hub)
        if "ocr" not in (family.model_ability or []):
            return family

        from xinference.model.image.core import _is_ocr_gguf, _select_ocr_model_family

        model_format = payload.get("model_format")
        gguf_quant = payload.get("gguf_quantization")
        gguf = _is_ocr_gguf(model_format, gguf_quant, payload.get("gguf_model_path"))
        engine = normalize_model_engine(model_type, payload.get("model_engine"))
        return _select_ocr_model_family(
            model_name, engine or ("llama.cpp" if gguf else "transformers"), download_hub,
            model_format=model_format or ("ggufv2" if gguf else None),
            quantization=payload.get("quantization") or gguf_quant,
        )
    if model_type == "video":
        from xinference.model.video.core import match_diffusion  # type: ignore

        return match_diffusion(
            model_name, download_hub=download_hub, model_engine=resolve_multimodal_engine(payload)
        )
    if model_type == "world":
        from xinference.model.world.core import match_world_model  # type: ignore

        return match_world_model(model_name, download_hub=download_hub)
    raise ValueError(f"Unsupported visual model type: {model_type}")
