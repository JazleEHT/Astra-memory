//! Astra memory core.
//!
//! Design principles:
//! - Lossless by default: raw memories are never rewritten or deleted by
//!   any automatic process. Summaries are derived views linked to sources.
//! - Multi-level: raw -> exchange -> episode -> topic -> profile.
//! - Isolation is a hard retrieval filter, not a prompt instruction.
//! - Every recall is accounted: tokens, candidates, latency.
//! - Providers are pluggable traits, so the expensive brain prompt never
//!   leaks into cheap memory calls.

pub mod config;
pub mod consolidate;
pub mod document;
pub mod embed;
#[cfg(feature = "epub")]
pub mod epub;
pub mod import;
pub mod lang;
#[cfg(feature = "media")]
pub mod media;
pub mod model;
pub mod neuro;
pub mod pipeline;
pub mod providers;
pub mod recall;
pub mod store;
pub mod timeutil;
pub mod tokens;
pub mod vector;
pub mod voice;

pub use model::*;
pub use recall::RecallEngine;
pub use store::{Clock, ConsolidationRun, Store, StoreError};
