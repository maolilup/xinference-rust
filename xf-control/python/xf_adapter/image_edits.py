"""Normalize uploaded edit images before dispatch, including masked edits."""

_RGBA_MODELS = {
    "qwen-image-2.1", "qwen-image-2.1-turbo",
    "ming-image-0.1-design", "ming-image-0.1-design-layer",
}


def edit_arguments(images, params, options):
    from PIL import Image

    preserve = (params.get("model_name") or "").lower() in _RGBA_MODELS

    def convert(image):
        if preserve:
            return image.convert("RGBA")
        if image.mode == "RGBA":
            rgb = Image.new("RGB", image.size, "white")
            rgb.paste(image, mask=image.getchannel("A"))
            return rgb
        return image.convert("RGB")

    primary, *references = map(convert, images)
    for key in ("image", "mask_image", "num_images_per_prompt", "prompt",
                "n", "size", "response_format", "reference_images"):
        options.pop(key, None)
    options.setdefault("denoising_strength", 0.75)
    if references:
        options["reference_images"] = references
    return primary, options.pop("negative_prompt", " ")
