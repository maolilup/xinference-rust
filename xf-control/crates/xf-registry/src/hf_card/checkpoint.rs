use std::collections::HashSet;

use serde_json::{Map, Value};

use super::invalid;
use crate::RegistryError;

const CHECKPOINT_NAMES: [(&str, &str, &str); 2] = [
    (
        "model.safetensors",
        "model.safetensors.index.json",
        ".safetensors",
    ),
    ("pytorch_model.bin", "pytorch_model.bin.index.json", ".bin"),
];

enum TextCheckpoint {
    Single,
    Sharded(&'static str),
}

fn text_checkpoint(files: &[String]) -> Option<TextCheckpoint> {
    for (single, index, _) in CHECKPOINT_NAMES {
        if files.iter().any(|path| path == single) {
            return Some(TextCheckpoint::Single);
        }
        if files.iter().any(|path| path == index) {
            return Some(TextCheckpoint::Sharded(index));
        }
    }
    None
}

pub fn has_text_checkpoint(files: &[String]) -> bool {
    text_checkpoint(files).is_some()
}

pub fn text_checkpoint_index(files: &[String]) -> Option<&'static str> {
    match text_checkpoint(files) {
        Some(TextCheckpoint::Sharded(index)) => Some(index),
        _ => None,
    }
}

pub fn validate_text_checkpoint<'a>(
    config: &'a Value,
    files: &[String],
) -> Result<&'a Map<String, Value>, RegistryError> {
    let config = config
        .as_object()
        .ok_or_else(|| invalid("This repository has no root Transformers config.json. Open the repository to check how the model is packaged."))?;
    if config
        .get("audio_config")
        .is_some_and(|value| !value.is_null())
    {
        return Err(invalid("This repository uses a dedicated audio architecture. Open the source for its runtime instructions, or launch an existing compatible audio card."));
    }
    if config
        .get("vision_config")
        .is_some_and(|value| !value.is_null())
    {
        return Err(invalid("This repository uses a vision architecture. Use an existing compatible catalog card, or open the source for its runtime instructions."));
    }
    if !has_text_checkpoint(files) {
        return Err(invalid("No standard Transformers weight file or weight index was found at the repository root. Open the source to check the available formats."));
    }
    Ok(config)
}

pub fn validate_checkpoint_index(
    name: &str,
    index: &Value,
    files: &[String],
) -> Result<(), RegistryError> {
    let Some((_, _, extension)) = CHECKPOINT_NAMES
        .iter()
        .find(|(_, index_name, _)| *index_name == name)
    else {
        return Err(invalid("Unsupported Transformers weight index"));
    };
    let weights = index["weight_map"]
        .as_object()
        .filter(|weights| !weights.is_empty())
        .ok_or_else(|| {
            invalid(format!(
                "The Transformers weight index {name} needs a nonempty weight_map."
            ))
        })?;
    let inventory: HashSet<_> = files.iter().map(String::as_str).collect();
    for shard in weights.values() {
        let path = shard
            .as_str()
            .filter(|path| {
                path.len() <= 1024
                    && path.ends_with(*extension)
                    && path.split('/').all(super::reference::file_segment)
            })
            .ok_or_else(|| {
                invalid(format!(
                    "The Transformers index {name} refers to an invalid shard path."
                ))
            })?;
        if !inventory.contains(path) {
            return Err(invalid(format!(
                "The Transformers index {name} refers to missing shard {path}. Choose a complete revision."
            )));
        }
    }
    Ok(())
}
