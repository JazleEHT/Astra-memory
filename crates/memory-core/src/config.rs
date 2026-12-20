//! Typed configuration for the memory engine.
//!
//! One struct, defaults equal to the measured values, loaded from a JSON file.
//! Every subsystem reads its knobs from here; nothing is hardcoded twice.
//! The same shape can back the Astra plugin's `[config]` JSON Schema later.

use serde::{Deserialize, Serialize};
use std::path::Path;

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Config {
    pub recall: crate::recall::RecallOptions,
    pub vector: VectorConfig,
    pub classify: ClassifyConfig,
    pub assoc: AssocConfig,
    pub brief: crate::recall::BriefOptions,
    pub media: MediaConfig,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct VectorConfig {
    /// Use the ANN index when the build provides it.
    pub ann: bool,
    /// ANN search width. Measured on 57k chunks: 512 → recall 0.985.
    pub ef: usize,
    /// ANN candidates fetched per requested hit before the exact rerank.
    pub rerank_oversample: usize,
    /// Below this many embeddings the exact scan is used even with `ann`:
    /// it is measured faster on small collections.
    pub ann_min_atoms: usize,
}

impl Default for VectorConfig {
    fn default() -> Self {
        Self {
            ann: false,
            ef: 512,
            rerank_oversample: 4,
            ann_min_atoms: 50_000,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct MediaConfig {
    /// Where original media bytes are archived (content-addressed files).
    /// `None` keeps text-only memory: transcripts and captions without originals.
    pub archive: Option<std::path::PathBuf>,
}

impl Default for MediaConfig {
    fn default() -> Self {
        Self { archive: None }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ClassifyConfig {
    /// Similar neighbours considered per atom.
    pub k: usize,
    /// Similarity from which an atom gets a `similar` edge.
    pub similar: f32,
    /// Similarity from which it refines another atom.
    pub refines: f32,
    /// Similarity from which it is a near-duplicate.
    pub same_as: f32,
}

impl Default for ClassifyConfig {
    fn default() -> Self {
        Self {
            k: 3,
            similar: 0.70,
            refines: 0.85,
            same_as: 0.95,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct AssocConfig {
    /// Following atoms each atom links to.
    pub window: usize,
}

impl Default for AssocConfig {
    fn default() -> Self {
        Self { window: 3 }
    }
}

#[derive(Debug, thiserror::Error)]
pub enum ConfigError {
    #[error("config io: {0}")]
    Io(#[from] std::io::Error),
    #[error("config json: {0}")]
    Json(#[from] serde_json::Error),
}

pub type ConfigResult<T> = std::result::Result<T, ConfigError>;

impl Config {
    /// Load a config file. Unknown keys are an error, not silently ignored.
    pub fn load(path: impl AsRef<Path>) -> ConfigResult<Self> {
        let text = std::fs::read_to_string(path)?;
        Self::from_json(&text)
    }

    pub fn from_json(text: &str) -> ConfigResult<Self> {
        Ok(serde_json::from_str(text)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_survive_a_roundtrip() {
        let json = serde_json::to_string(&Config::default()).unwrap();
        let parsed = Config::from_json(&json).unwrap();
        assert_eq!(parsed.vector.ef, 512);
        assert_eq!(parsed.vector.ann_min_atoms, 50_000);
        assert_eq!(parsed.classify.same_as, 0.95);
        assert_eq!(parsed.assoc.window, 3);
    }

    #[test]
    fn partial_file_keeps_defaults_and_unknown_keys_are_rejected() {
        let parsed = Config::from_json(r#"{"vector": {"ef": 128}}"#).unwrap();
        assert_eq!(parsed.vector.ef, 128);
        assert!(!parsed.vector.ann, "missing keys fall back to defaults");
        assert!(Config::from_json(r#"{"nope": 1}"#).is_err());
        assert!(Config::from_json(r#"{"vector": {"nope": 1}}"#).is_err());
    }
}
