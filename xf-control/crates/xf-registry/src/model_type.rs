use std::fmt;

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum ModelType {
    Llm,
    Embedding,
    Rerank,
    Image,
    Audio,
    Video,
    World,
    Flexible,
}

impl ModelType {
    pub const ALL: [ModelType; 8] = [
        ModelType::Llm,
        ModelType::Embedding,
        ModelType::Rerank,
        ModelType::Image,
        ModelType::Audio,
        ModelType::Video,
        ModelType::World,
        ModelType::Flexible,
    ];

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "llm" => Some(Self::Llm),
            "embedding" => Some(Self::Embedding),
            "rerank" => Some(Self::Rerank),
            "image" => Some(Self::Image),
            "audio" => Some(Self::Audio),
            "video" => Some(Self::Video),
            "world" => Some(Self::World),
            "flexible" => Some(Self::Flexible),
            _ => None,
        }
    }

    pub fn as_api_str(self) -> &'static str {
        match self {
            Self::Llm => "LLM",
            Self::Embedding => "embedding",
            Self::Rerank => "rerank",
            Self::Image => "image",
            Self::Audio => "audio",
            Self::Video => "video",
            Self::World => "world",
            Self::Flexible => "flexible",
        }
    }

    pub fn dir_name(self) -> &'static str {
        match self {
            Self::Llm => "llm",
            Self::Embedding => "embedding",
            Self::Rerank => "rerank",
            Self::Image => "image",
            Self::Audio => "audio",
            Self::Video => "video",
            Self::World => "world",
            Self::Flexible => "flexible",
        }
    }
}

impl fmt::Display for ModelType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_api_str())
    }
}
