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

pub mod consolidate;
pub mod embed;
pub mod model;
pub mod pipeline;
pub mod providers;
pub mod recall;
pub mod store;
pub mod timeutil;
pub mod tokens;
pub mod voice;

pub use model::*;
pub use recall::RecallEngine;
pub use store::{Clock, ConsolidationRun, Store, StoreError};
