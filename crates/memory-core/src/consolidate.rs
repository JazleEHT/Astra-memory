use crate::model::*;
use crate::store::{Result, Store};

/// Non-negotiable invariants of consolidation. The point of this module is
/// that a small model can be wrong without anything being lost.
pub const INVARIANTS: &[&str] = &[
    "Consolidation only INSERTs derived atoms and links.",
    "Raw atoms are never rewritten or deleted.",
    "Every derived atom must have at least one source link.",
    "Decay changes ranking, never existence.",
    "Deletion is a separate explicit user action ('forget'), never automatic.",
];

/// A candidate group for L1 exchange summarization: consecutive raw atoms
/// from the same source within `gap_ms` of each other.
#[derive(Debug, Clone)]
pub struct ExchangeGroup {
    pub ids: Vec<i64>,
    pub context: String,
    pub started_at: i64,
    pub ended_at: i64,
}

/// Deterministic planning step. It does not summarize anything by itself:
/// it proposes safe groups, and a summarizer (LLM provider) fills them in
/// later as *new* derived atoms linked to every source.
pub fn plan_exchange_groups(
    store: &Store,
    gap_ms: i64,
    min_atoms: usize,
) -> Result<Vec<ExchangeGroup>> {
    let atoms = store.list_atoms(10_000, 0)?;
    let mut raw: Vec<Atom> = atoms.into_iter().filter(|a| a.level == LEVEL_RAW).collect();
    raw.sort_by_key(|a| (a.created_at, a.id));

    let mut groups: Vec<ExchangeGroup> = Vec::new();
    for a in raw {
        let fits = groups.last().is_some_and(|g| {
            g.context == a.context && a.created_at - g.ended_at <= gap_ms
        });
        if fits {
            let g = groups.last_mut().expect("checked above");
            g.ids.push(a.id);
            g.ended_at = a.created_at;
        } else {
            groups.push(ExchangeGroup {
                ids: vec![a.id],
                context: a.context.clone(),
                started_at: a.created_at,
                ended_at: a.created_at,
            });
        }
    }
    groups.retain(|g| g.ids.len() >= min_atoms);
    Ok(groups)
}

/// How much of the archive is already represented at each level.
#[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize)]
pub struct Coverage {
    pub raw_atoms: i64,
    pub summarized_sources: i64,
    pub derived_atoms: i64,
}

pub fn coverage(store: &Store) -> Result<Coverage> {
    let stats = store.stats()?;
    let mut summarized = 0i64;
    for a in store.list_atoms(10_000, 0)? {
        if a.level > 0 {
            summarized += store.sources_of(a.id)?.len() as i64;
        }
    }
    Ok(Coverage {
        raw_atoms: stats.atoms - stats.derived,
        summarized_sources: summarized,
        derived_atoms: stats.derived,
    })
}
