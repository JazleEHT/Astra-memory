//! Consolidation: turn raw memories into derived atoms without ever losing
//! the raw ones.
//!
//! Planning is deterministic and scope-safe (one context, one sensitivity per
//! group). Execution goes through [`MemoryPipeline::summarize`], so every
//! derived atom is linked to all its sources with relation `summarizes`.
//! Idempotent by construction: a group whose exact source set is already
//! covered at the same level is skipped.
//!
//! Decay is *ranking only*: see [`crate::recall::decay_factor`]. Nothing here
//! ever deletes or rewrites a memory.

use crate::embed::EmbeddingProvider;
use crate::model::*;
use crate::pipeline::MemoryPipeline;
use crate::providers::LlmProvider;
use crate::store::{Result, Store, StoreError};
use crate::timeutil;
use crate::tokens::estimate_tokens;
use std::collections::{HashMap, HashSet};

/// Non-negotiable invariants of consolidation. The point of this module is
/// that a small model can be wrong without anything being lost.
pub const INVARIANTS: &[&str] = &[
    "Consolidation only INSERTs derived atoms and links.",
    "Raw atoms are never rewritten or deleted.",
    "Every derived atom must have at least one source link.",
    "Decay changes ranking, never existence.",
    "Deletion is a separate explicit user action ('forget'), never automatic.",
];

/// Default gap between raw atoms that still belong to one exchange.
pub const DEFAULT_GAP_MS: i64 = 600_000;
/// Two atoms are the minimum for a meaningful summary.
pub const DEFAULT_MIN_ATOMS: usize = 2;

/// Settings keys in the `meta` table for AFK/auto mode.
pub const META_ENABLED: &str = "consolidate.enabled";
pub const META_MAX_GROUPS: &str = "consolidate.max_groups";
pub const META_BUDGET_TOKENS: &str = "consolidate.budget_tokens";
pub const META_MIN_GAP: &str = "consolidate.min_gap";

fn event_time(a: &Atom) -> i64 {
    a.occurred_at.unwrap_or(a.created_at)
}

fn raw_atoms(store: &Store) -> Result<Vec<Atom>> {
    let mut raw: Vec<Atom> = store
        .list_atoms(10_000, 0)?
        .into_iter()
        .filter(|a| a.level == LEVEL_RAW)
        .collect();
    raw.sort_by_key(|a| (event_time(a), a.id));
    Ok(raw)
}

/// A candidate group for summarization: atoms that share one context and one
/// sensitivity.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct ExchangeGroup {
    pub ids: Vec<i64>,
    pub context: String,
    pub sensitivity: Sensitivity,
    pub started_at: i64,
    pub ended_at: i64,
}

/// A group tagged with the level it will be summarized at.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct PlannedGroup {
    pub level: u8,
    pub ids: Vec<i64>,
    pub context: String,
    pub sensitivity: Sensitivity,
    pub started_at: i64,
    pub ended_at: i64,
}

/// L1 planning: consecutive raw atoms of the same context *and* sensitivity
/// within `gap_ms` of each other.
pub fn plan_exchange_groups(
    store: &Store,
    gap_ms: i64,
    min_atoms: usize,
) -> Result<Vec<ExchangeGroup>> {
    let raw = raw_atoms(store)?;
    let mut groups: Vec<ExchangeGroup> = Vec::new();
    for a in raw {
        let at = event_time(&a);
        let fits = groups.last().is_some_and(|g| {
            g.context == a.context
                && g.sensitivity == a.sensitivity
                && at - g.ended_at <= gap_ms
        });
        if fits {
            let g = groups.last_mut().expect("checked above");
            g.ids.push(a.id);
            g.ended_at = g.ended_at.max(at);
        } else {
            groups.push(ExchangeGroup {
                ids: vec![a.id],
                context: a.context.clone(),
                sensitivity: a.sensitivity,
                started_at: at,
                ended_at: at,
            });
        }
    }
    groups.retain(|g| g.ids.len() >= min_atoms);
    Ok(groups)
}

/// L2 planning: raw atoms bucketed by context + sensitivity + event day.
pub fn plan_episode_groups(store: &Store, min_atoms: usize) -> Result<Vec<ExchangeGroup>> {
    let raw = raw_atoms(store)?;
    let mut buckets: HashMap<(String, Sensitivity, i64), ExchangeGroup> = HashMap::new();
    for a in raw {
        let at = event_time(&a);
        let day = at.div_euclid(86_400_000);
        let g = buckets
            .entry((a.context.clone(), a.sensitivity, day))
            .or_insert_with(|| ExchangeGroup {
                ids: Vec::new(),
                context: a.context.clone(),
                sensitivity: a.sensitivity,
                started_at: at,
                ended_at: at,
            });
        g.ids.push(a.id);
        g.started_at = g.started_at.min(at);
        g.ended_at = g.ended_at.max(at);
    }
    let mut groups: Vec<ExchangeGroup> = buckets.into_values().collect();
    groups.sort_by_key(|g| (g.started_at, g.context.clone(), g.ids.first().copied()));
    groups.retain(|g| g.ids.len() >= min_atoms);
    Ok(groups)
}

/// L3 planning: atoms that share at least one significant token, inside the
/// same context + sensitivity. Union-find keeps it near-linear and stable.
pub fn plan_topic_groups(store: &Store, min_atoms: usize) -> Result<Vec<ExchangeGroup>> {
    let raw = raw_atoms(store)?;
    let n = raw.len();
    let mut parent: Vec<usize> = (0..n).collect();
    let token_sets: Vec<HashSet<String>> = raw
        .iter()
        .map(|a| significant_tokens(&a.content))
        .collect();

    // token -> first atom that had it, but only within one scope
    let mut first: HashMap<(String, String, Sensitivity), usize> = HashMap::new();
    for (i, tokens) in token_sets.iter().enumerate() {
        for t in tokens {
            let key = (t.clone(), raw[i].context.clone(), raw[i].sensitivity);
            match first.get(&key) {
                Some(&j) => union(&mut parent, i, j),
                None => {
                    first.insert(key, i);
                }
            }
        }
    }

    let mut by_root: HashMap<usize, ExchangeGroup> = HashMap::new();
    for (i, a) in raw.iter().enumerate() {
        let root = find(&mut parent, i);
        let at = event_time(a);
        let g = by_root.entry(root).or_insert_with(|| ExchangeGroup {
            ids: Vec::new(),
            context: a.context.clone(),
            sensitivity: a.sensitivity,
            started_at: at,
            ended_at: at,
        });
        g.ids.push(a.id);
        g.started_at = g.started_at.min(at);
        g.ended_at = g.ended_at.max(at);
    }
    let mut groups: Vec<ExchangeGroup> = by_root.into_values().collect();
    groups.sort_by_key(|g| (g.started_at, g.context.clone(), g.ids.first().copied()));
    groups.retain(|g| g.ids.len() >= min_atoms);
    Ok(groups)
}

fn find(parent: &mut [usize], mut i: usize) -> usize {
    while parent[i] != i {
        parent[i] = parent[parent[i]];
        i = parent[i];
    }
    i
}

fn union(parent: &mut [usize], a: usize, b: usize) {
    let (ra, rb) = (find(parent, a), find(parent, b));
    if ra != rb {
        // smaller index wins: deterministic regardless of iteration order
        let (lo, hi) = if ra < rb { (ra, rb) } else { (rb, ra) };
        parent[hi] = lo;
    }
}

const STOPWORDS: &[&str] = &[
    "that", "this", "with", "from", "have", "what", "when", "where", "which", "their",
    "there", "about", "into", "over", "just", "they", "them", "then", "than", "been", "were",
    "will", "would", "could", "should", "user", "memory", "summary", "этот", "эта", "это",
    "эти", "который", "которая", "которые", "которого", "что", "чтобы", "как", "для", "или",
    "при", "над", "под", "без", "через", "тоже", "уже", "ещё", "еще", "всё", "все", "они",
    "она", "оно", "его", "её", "ее", "их", "мы", "вы", "ты", "пользователь", "память",
];

fn significant_tokens(text: &str) -> HashSet<String> {
    text.split(|c: char| !c.is_alphanumeric())
        .map(|t| t.to_lowercase())
        .filter(|t| t.chars().count() >= 4 && !STOPWORDS.contains(&t.as_str()))
        .collect()
}

/// Deterministic planning for the requested level (1 exchange, 2 episode,
/// 3 topic).
pub fn plan_groups(
    store: &Store,
    level: u8,
    gap_ms: i64,
    min_atoms: usize,
) -> Result<Vec<PlannedGroup>> {
    let groups = match level {
        LEVEL_EXCHANGE => plan_exchange_groups(store, gap_ms, min_atoms)?,
        LEVEL_EPISODE => plan_episode_groups(store, min_atoms)?,
        LEVEL_TOPIC => plan_topic_groups(store, min_atoms)?,
        other => {
            return Err(StoreError::Invalid(format!(
                "consolidation level must be 1..=3, got {other}"
            )))
        }
    };
    Ok(groups
        .into_iter()
        .map(|g| PlannedGroup {
            level,
            ids: g.ids,
            context: g.context,
            sensitivity: g.sensitivity,
            started_at: g.started_at,
            ended_at: g.ended_at,
        })
        .collect())
}

/// Knobs for one consolidation run.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct ConsolidateOptions {
    pub level: u8,
    pub gap_ms: i64,
    pub min_atoms: usize,
    pub max_groups: Option<usize>,
    pub budget_tokens: Option<usize>,
}

impl Default for ConsolidateOptions {
    fn default() -> Self {
        Self {
            level: LEVEL_EXCHANGE,
            gap_ms: DEFAULT_GAP_MS,
            min_atoms: DEFAULT_MIN_ATOMS,
            max_groups: None,
            budget_tokens: None,
        }
    }
}

/// What happened to one planned group.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct GroupOutcome {
    pub ids: Vec<i64>,
    pub context: String,
    pub sensitivity: Sensitivity,
    pub tokens: usize,
    pub status: String,
    pub summary_id: Option<i64>,
}

/// Result of one consolidation run.
#[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize)]
pub struct ConsolidateReport {
    pub level: u8,
    pub planned: usize,
    pub created: usize,
    pub duplicates: usize,
    pub skipped: usize,
    /// Estimated prompt tokens actually spent on LLM calls.
    pub tokens: usize,
    pub status: String,
    pub outcomes: Vec<GroupOutcome>,
}

impl ConsolidateReport {
    fn new(level: u8, planned: usize) -> Self {
        Self {
            level,
            planned,
            status: "ok".into(),
            ..Default::default()
        }
    }
}

fn group_key(ids: &[i64]) -> Vec<i64> {
    let mut v = ids.to_vec();
    v.sort_unstable();
    v.dedup();
    v
}

fn group_tokens(store: &Store, ids: &[i64]) -> Result<usize> {
    let atoms = store.atom_map(ids)?;
    let total: usize = ids
        .iter()
        .filter_map(|id| atoms.get(id))
        .map(|a| estimate_tokens(&a.content) + 8)
        .sum();
    Ok(total.max(1))
}

/// Exact source sets already represented by derived atoms at `level`.
fn covered_sets(store: &Store, level: u8) -> Result<HashSet<Vec<i64>>> {
    let mut set = HashSet::new();
    for a in store.list_atoms(10_000, 0)? {
        if a.level == level {
            let sources = store.sources_of(a.id)?;
            if !sources.is_empty() {
                set.insert(group_key(&sources));
            }
        }
    }
    Ok(set)
}

/// One context + one sensitivity, or `None` if the group mixes scopes.
fn group_scope(store: &Store, ids: &[i64]) -> Result<Option<(String, Sensitivity)>> {
    let atoms = store.atom_map(ids)?;
    let mut scope: Option<(String, Sensitivity)> = None;
    for id in ids {
        let Some(a) = atoms.get(id) else { continue };
        match &scope {
            None => scope = Some((a.context.clone(), a.sensitivity)),
            Some((c, s)) if c == &a.context && s == &a.sensitivity => {}
            Some(_) => return Ok(None),
        }
    }
    Ok(scope)
}

fn outcome(g: &PlannedGroup, tokens: usize, status: &str, summary_id: Option<i64>) -> GroupOutcome {
    GroupOutcome {
        ids: g.ids.clone(),
        context: g.context.clone(),
        sensitivity: g.sensitivity,
        tokens,
        status: status.to_string(),
        summary_id,
    }
}

fn mark_rest(
    report: &mut ConsolidateReport,
    groups: &[PlannedGroup],
    store: &Store,
    status: &str,
) -> Result<()> {
    for g in groups {
        let tokens = group_tokens(store, &g.ids)?;
        report.skipped += 1;
        report.outcomes.push(outcome(g, tokens, status, None));
    }
    Ok(())
}

/// Execute consolidation. Only inserts derived atoms + links; raw atoms are
/// never touched. Bounded by `max_groups` (new summaries) and
/// `budget_tokens` (estimated prompt tokens).
pub fn consolidate(
    store: &mut Store,
    provider: &dyn LlmProvider,
    embedder: &dyn EmbeddingProvider,
    opts: &ConsolidateOptions,
) -> Result<ConsolidateReport> {
    let planned = plan_groups(store, opts.level, opts.gap_ms, opts.min_atoms)?;
    let mut report = ConsolidateReport::new(opts.level, planned.len());
    let mut covered = covered_sets(store, opts.level)?;
    let mut stopped: Option<&str> = None;

    for (idx, g) in planned.iter().enumerate() {
        let key = group_key(&g.ids);

        // Defensive: never mix contexts or sensitivities, whatever the caller.
        let Some(_scope) = group_scope(store, &g.ids)? else {
            report.skipped += 1;
            report
                .outcomes
                .push(outcome(g, 0, "skipped:mixed-scope", None));
            continue;
        };

        if covered.contains(&key) {
            report.duplicates += 1;
            report.skipped += 1;
            report.outcomes.push(outcome(g, 0, "duplicate", None));
            continue;
        }

        if let Some(max) = opts.max_groups {
            if report.created >= max {
                stopped = Some("max-groups");
                mark_rest(&mut report, &planned[idx..], store, "skipped:max-groups")?;
                break;
            }
        }

        let tokens = group_tokens(store, &g.ids)?;
        if let Some(budget) = opts.budget_tokens {
            if report.tokens + tokens > budget {
                stopped = Some("budget");
                mark_rest(&mut report, &planned[idx..], store, "skipped:budget")?;
                break;
            }
        }

        let result = MemoryPipeline::new(&mut *store, provider, embedder)
            .summarize(&g.ids, opts.level);
        match result {
            Ok(Some(o)) => {
                report.tokens += tokens;
                if o.reinforced {
                    // Same generated text already existed: never duplicate.
                    report.duplicates += 1;
                    report.skipped += 1;
                    report
                        .outcomes
                        .push(outcome(g, tokens, "duplicate", Some(o.id)));
                } else {
                    report.created += 1;
                    covered.insert(key);
                    report
                        .outcomes
                        .push(outcome(g, tokens, "created", Some(o.id)));
                }
            }
            Ok(None) => {
                report.tokens += tokens;
                report.skipped += 1;
                report.outcomes.push(outcome(g, tokens, "empty", None));
            }
            Err(e) => {
                report.skipped += 1;
                report.status = format!("error: {e}");
                report
                    .outcomes
                    .push(outcome(g, tokens, &format!("error: {e}"), None));
                mark_rest(&mut report, &planned[idx + 1..], store, "skipped:error")?;
                return Ok(report);
            }
        }
    }

    if let Some(s) = stopped {
        report.status = s.to_string();
    }
    Ok(report)
}

/// Projection of what a run would do, without writing or calling the LLM.
/// `created` means "would be created" here.
pub fn plan_report(store: &Store, opts: &ConsolidateOptions) -> Result<ConsolidateReport> {
    let planned = plan_groups(store, opts.level, opts.gap_ms, opts.min_atoms)?;
    let covered = covered_sets(store, opts.level)?;
    let mut report = ConsolidateReport::new(opts.level, planned.len());
    report.status = "dry-run".into();
    for g in &planned {
        let tokens = group_tokens(store, &g.ids)?;
        let key = group_key(&g.ids);
        let scope = group_scope(store, &g.ids)?;
        let status = if scope.is_none() {
            "skipped:mixed-scope"
        } else if covered.contains(&key) {
            report.duplicates += 1;
            report.skipped += 1;
            "duplicate"
        } else if opts.max_groups.is_some_and(|m| report.created >= m) {
            report.skipped += 1;
            "skipped:max-groups"
        } else if opts
            .budget_tokens
            .is_some_and(|b| report.tokens + tokens > b)
        {
            report.skipped += 1;
            "skipped:budget"
        } else {
            report.created += 1;
            report.tokens += tokens;
            "planned"
        };
        report.outcomes.push(outcome(g, tokens, status, None));
    }
    Ok(report)
}

/// Auto/AFK settings, read from the meta table.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct AutoConfig {
    pub enabled: bool,
    pub max_groups: usize,
    pub budget_tokens: usize,
    pub min_gap_ms: i64,
}

impl Default for AutoConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            max_groups: 10,
            budget_tokens: 4_000,
            min_gap_ms: DEFAULT_GAP_MS,
        }
    }
}

fn parse_bool(s: &str) -> bool {
    matches!(
        s.trim().to_ascii_lowercase().as_str(),
        "1" | "true" | "yes" | "on"
    )
}

/// First present key wins, so `consolidate.max_groups`,
/// `consolidation.max_groups` and plain `max_groups` all work.
fn meta_value(store: &Store, keys: &[&str]) -> Result<Option<String>> {
    for key in keys {
        if let Some(v) = store.get_meta(key)? {
            return Ok(Some(v));
        }
    }
    Ok(None)
}

pub fn auto_config(store: &Store) -> Result<AutoConfig> {
    let mut cfg = AutoConfig::default();
    if let Some(v) = meta_value(store, &[META_ENABLED, "consolidation.enabled", "enabled"])? {
        cfg.enabled = parse_bool(&v);
    }
    if let Some(v) = meta_value(
        store,
        &[META_MAX_GROUPS, "consolidation.max_groups", "max_groups"],
    )? {
        cfg.max_groups = v.trim().parse().map_err(|_| {
            StoreError::Invalid(format!("{META_MAX_GROUPS} must be an integer, got '{v}'"))
        })?;
    }
    if let Some(v) = meta_value(
        store,
        &[
            META_BUDGET_TOKENS,
            "consolidation.budget_tokens",
            "budget_tokens",
        ],
    )? {
        cfg.budget_tokens = v.trim().parse().map_err(|_| {
            StoreError::Invalid(format!(
                "{META_BUDGET_TOKENS} must be an integer, got '{v}'"
            ))
        })?;
    }
    if let Some(v) = meta_value(
        store,
        &[META_MIN_GAP, "consolidation.min_gap", "min_gap"],
    )? {
        cfg.min_gap_ms = timeutil::parse_duration_ms(&v).map_err(StoreError::Invalid)?;
    }
    Ok(cfg)
}

/// AFK mode: bounded consolidation from meta settings, then one audit row in
/// `consolidation_log`. Never exceeds the configured group/token limits.
pub fn auto_consolidate(
    store: &mut Store,
    provider: &dyn LlmProvider,
    embedder: &dyn EmbeddingProvider,
    level: u8,
) -> Result<ConsolidateReport> {
    let cfg = auto_config(store)?;
    if !cfg.enabled {
        return Ok(ConsolidateReport {
            level,
            status: "disabled".into(),
            ..Default::default()
        });
    }
    let opts = ConsolidateOptions {
        level,
        gap_ms: cfg.min_gap_ms,
        min_atoms: DEFAULT_MIN_ATOMS,
        max_groups: Some(cfg.max_groups),
        budget_tokens: Some(cfg.budget_tokens),
    };
    let report = consolidate(store, provider, embedder, &opts)?;
    store.log_consolidation(
        report.planned as i64,
        report.created as i64,
        report.skipped as i64,
        report.tokens as i64,
        &report.status,
    )?;
    Ok(report)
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

/// Timestamps around one atom.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct WhenInfo {
    pub occurred_at: i64,
    pub occurred_at_text: String,
    pub created_at: i64,
    pub created_at_text: String,
    pub updated_at: i64,
    pub updated_at_text: String,
    pub last_used_at: Option<i64>,
    pub use_count: i64,
}

/// "What, how, why and when" for one atom, with its sources recursively.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct Explanation {
    pub atom: Atom,
    pub what: String,
    pub how: String,
    pub why: String,
    pub when: WhenInfo,
    pub tokens: usize,
    pub summarizer: Option<String>,
    pub model: Option<String>,
    pub parents: Vec<i64>,
    pub sources: Vec<Explanation>,
}

pub fn explain(store: &Store, id: i64) -> Result<Option<Explanation>> {
    let Some(atom) = store.get_atom(id)? else {
        return Ok(None);
    };
    let mut visited = HashSet::new();
    Ok(Some(explain_inner(store, atom, 0, &mut visited)?))
}

fn explain_inner(
    store: &Store,
    atom: Atom,
    depth: usize,
    visited: &mut HashSet<i64>,
) -> Result<Explanation> {
    let summarizer = atom
        .meta
        .as_ref()
        .and_then(|m| m.get("summarizer"))
        .and_then(|v| v.as_str())
        .map(str::to_string);
    let model = atom
        .meta
        .as_ref()
        .and_then(|m| m.get("model"))
        .and_then(|v| v.as_str())
        .map(str::to_string);
    let meta_sources: Vec<i64> = atom
        .meta
        .as_ref()
        .and_then(|m| m.get("sources"))
        .and_then(|v| v.as_array())
        .map(|a| a.iter().filter_map(|x| x.as_i64()).collect())
        .unwrap_or_default();
    let parents = store.parents_of(atom.id)?;
    let occurred_at = event_time(&atom);

    let what = format!(
        "L{} {} atom in context '{}' with sensitivity '{}'",
        atom.level,
        atom.kind.as_str(),
        atom.context,
        atom.sensitivity.as_str()
    );
    let how = if atom.level == LEVEL_RAW {
        "written directly as a raw memory; nothing derives it".to_string()
    } else {
        format!(
            "derived by summarizer '{}' (model '{}') via atom_links relation 'summarizes'",
            summarizer.as_deref().unwrap_or("unknown"),
            model.as_deref().unwrap_or("unknown"),
        )
    };

    let mut sources = Vec::new();
    if depth < 8 && visited.insert(atom.id) {
        for src in store.sources_of(atom.id)? {
            if let Some(a) = store.get_atom(src)? {
                sources.push(explain_inner(store, a, depth + 1, visited)?);
            }
        }
    }

    let why = if atom.level == LEVEL_RAW && sources.is_empty() {
        "raw memory: primary evidence, never rewritten or deleted".to_string()
    } else {
        let mut w = format!("derived from {} source(s)", sources.len());
        if !meta_sources.is_empty() {
            w.push_str(&format!("; meta records sources {meta_sources:?}"));
        }
        if !parents.is_empty() {
            w.push_str(&format!(
                "; feeds {} higher-level atom(s) {parents:?}",
                parents.len()
            ));
        }
        w
    };

    Ok(Explanation {
        tokens: estimate_tokens(&atom.content),
        when: WhenInfo {
            occurred_at,
            occurred_at_text: timeutil::format_point(occurred_at),
            created_at: atom.created_at,
            created_at_text: timeutil::format_point(atom.created_at),
            updated_at: atom.updated_at,
            updated_at_text: timeutil::format_point(atom.updated_at),
            last_used_at: atom.last_used_at,
            use_count: atom.use_count,
        },
        atom,
        what,
        how,
        why,
        summarizer,
        model,
        parents,
        sources,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::embed::HashEmbedding;
    use crate::providers::{ChatRequest, ChatResponse};
    use crate::recall::{decay_factor, RecallEngine};
    use crate::store::Clock;
    use std::sync::atomic::{AtomicI64, AtomicUsize, Ordering};
    use std::sync::Arc;

    const YEAR_MS: i64 = 365 * 86_400_000;

    fn manual_clock(start: i64) -> (Clock, Arc<AtomicI64>) {
        let now = Arc::new(AtomicI64::new(start));
        let handle = Arc::clone(&now);
        (Arc::new(move || handle.load(Ordering::SeqCst)), now)
    }

    fn write(
        s: &mut Store,
        content: &str,
        context: &str,
        sens: Sensitivity,
        at: i64,
    ) -> i64 {
        s.insert_atom(
            &NewAtom {
                kind: Kind::Fact,
                context: context.into(),
                sensitivity: sens,
                content: content.into(),
                level: LEVEL_RAW,
                occurred_at: Some(at),
                subject: None,
                source: None,
                meta: None,
                importance: None,
                confidence: None,
                sources: vec![],
            },
            None,
        )
        .unwrap()
        .id
    }

    /// Deterministic LLM whose every reply is unique, so summaries do not
    /// collapse into each other through the content dedupe.
    struct UniqueProvider {
        model: String,
        calls: AtomicUsize,
    }

    impl UniqueProvider {
        fn new() -> Self {
            Self {
                model: "test-model".into(),
                calls: AtomicUsize::new(0),
            }
        }
    }

    impl LlmProvider for UniqueProvider {
        fn name(&self) -> &str {
            "test-llm"
        }
        fn model(&self) -> &str {
            &self.model
        }
        fn chat(&self, req: &ChatRequest) -> crate::providers::Result<ChatResponse> {
            let n = self.calls.fetch_add(1, Ordering::SeqCst);
            let chars: usize = req.messages.iter().map(|m| m.content.len()).sum();
            Ok(ChatResponse {
                content: format!("derived summary #{n} over {chars} chars"),
                tokens_in: 12,
                tokens_out: 4,
            })
        }
    }

    fn opts(level: u8) -> ConsolidateOptions {
        ConsolidateOptions {
            level,
            gap_ms: DEFAULT_GAP_MS,
            min_atoms: DEFAULT_MIN_ATOMS,
            max_groups: None,
            budget_tokens: None,
        }
    }

    #[test]
    fn time_travel_keeps_raw_memories_and_provenance() {
        let t0 = timeutil::parse_point("2020-01-01", 0).unwrap();
        let (clock, now) = manual_clock(t0);
        let mut s = Store::open_in_memory_with_clock(clock).unwrap();
        let a = write(&mut s, "Анна любит чай с мятой", "personal", Sensitivity::Normal, t0);
        let b = write(
            &mut s,
            "Анна попросила купить мяту",
            "personal",
            Sensitivity::Normal,
            t0 + 60_000,
        );
        let c = write(
            &mut s,
            "поток: сегодня стрим про Rust",
            "stream",
            Sensitivity::Normal,
            t0 + 120_000,
        );

        // +10 years instantly
        now.store(t0 + 10 * YEAR_MS, Ordering::SeqCst);

        let provider = UniqueProvider::new();
        let embedder = HashEmbedding::default();
        let report = consolidate(&mut s, &provider, &embedder, &opts(LEVEL_EXCHANGE)).unwrap();
        assert!(report.created >= 1, "report: {report:?}");

        // Raw atoms still exist, verbatim, at level 0.
        for (id, content) in [
            (a, "Анна любит чай с мятой"),
            (b, "Анна попросила купить мяту"),
            (c, "поток: сегодня стрим про Rust"),
        ] {
            let stored = s.get_atom(id).unwrap().unwrap();
            assert_eq!(stored.content, content);
            assert_eq!(stored.level, LEVEL_RAW);
        }

        // Derived atom is linked to ALL sources, inherits earliest event time.
        let summary_id = report
            .outcomes
            .iter()
            .find(|o| o.status == "created" && o.ids.contains(&a))
            .and_then(|o| o.summary_id)
            .unwrap();
        let summary = s.get_atom(summary_id).unwrap().unwrap();
        assert_eq!(summary.level, LEVEL_EXCHANGE);
        assert_eq!(summary.occurred_at, Some(t0));
        assert_eq!(summary.created_at, t0 + 10 * YEAR_MS);
        let mut sources = s.sources_of(summary_id).unwrap();
        sources.sort_unstable();
        assert_eq!(sources, vec![a, b]);

        // Recall still returns raw details after the jump.
        {
            let mut engine = RecallEngine::new(&mut s, &embedder);
            let r = engine
                .recall("Анна мята", &RecallPolicy::everything(), 500, 10)
                .unwrap();
            assert!(r.hits.iter().any(|h| h.atom.id == a));
            assert!(r.hits.iter().any(|h| h.atom.id == b));
        }

        // Decay is ranking-only: old atoms score lower, but all still exist.
        assert_eq!(decay_factor(0), 1.0);
        assert!(decay_factor(10 * YEAR_MS) < 1e-20);
        assert_eq!(s.stats().unwrap().atoms, 4); // 3 raw + 1 derived

        // Explain shows what/how/why/when with recursive provenance.
        let ex = explain(&s, summary_id).unwrap().unwrap();
        assert_eq!(ex.sources.len(), 2);
        assert_eq!(ex.summarizer.as_deref(), Some("test-llm"));
        assert_eq!(ex.model.as_deref(), Some("test-model"));
        assert!(ex.how.contains("summarizes"));
        assert!(ex.why.contains("2 source"));
        assert_eq!(ex.when.occurred_at, t0);
        assert!(ex.sources.iter().all(|s| s.atom.level == LEVEL_RAW));
    }

    #[test]
    fn second_run_is_idempotent() {
        let t0 = timeutil::parse_point("2026-01-01", 0).unwrap();
        let (clock, _now) = manual_clock(t0);
        let mut s = Store::open_in_memory_with_clock(clock).unwrap();
        write(&mut s, "первое сообщение", "personal", Sensitivity::Normal, t0);
        write(
            &mut s,
            "второе сообщение",
            "personal",
            Sensitivity::Normal,
            t0 + 60_000,
        );
        let provider = UniqueProvider::new();
        let embedder = HashEmbedding::default();

        let r1 = consolidate(&mut s, &provider, &embedder, &opts(LEVEL_EXCHANGE)).unwrap();
        assert_eq!(r1.created, 1);
        let atoms_after_first = s.stats().unwrap().atoms;

        let r2 = consolidate(&mut s, &provider, &embedder, &opts(LEVEL_EXCHANGE)).unwrap();
        assert_eq!(r2.created, 0);
        assert_eq!(r2.duplicates, 1);
        assert_eq!(s.stats().unwrap().atoms, atoms_after_first);
        // the LLM was called exactly once across both runs
        assert_eq!(provider.calls.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn isolation_never_mixes_contexts_or_sensitivities() {
        let t0 = timeutil::parse_point("2026-02-01", 0).unwrap();
        let (clock, _now) = manual_clock(t0);
        let mut s = Store::open_in_memory_with_clock(clock).unwrap();
        let s1 = write(&mut s, "публичный факт про стрим", "stream", Sensitivity::Normal, t0);
        let s2 = write(
            &mut s,
            "ещё один публичный факт",
            "stream",
            Sensitivity::Normal,
            t0 + 60_000,
        );
        let p1 = write(
            &mut s,
            "секрет: пароль от банка",
            "personal",
            Sensitivity::Secret,
            t0 + 120_000,
        );
        let p2 = write(
            &mut s,
            "секрет: код от сейфа",
            "personal",
            Sensitivity::Secret,
            t0 + 180_000,
        );

        let provider = UniqueProvider::new();
        let embedder = HashEmbedding::default();
        let report = consolidate(&mut s, &provider, &embedder, &opts(LEVEL_EXCHANGE)).unwrap();
        assert_eq!(report.created, 2, "report: {report:?}");

        let mut stream_summary = None;
        let mut secret_summary = None;
        for o in &report.outcomes {
            if o.status != "created" {
                continue;
            }
            let id = o.summary_id.unwrap();
            let a = s.get_atom(id).unwrap().unwrap();
            let sources = s.sources_of(id).unwrap();
            for src in &sources {
                let sa = s.get_atom(*src).unwrap().unwrap();
                assert_eq!(sa.context, a.context, "mixed context in one group");
                assert_eq!(sa.sensitivity, a.sensitivity, "mixed sensitivity");
            }
            if a.context == "stream" {
                stream_summary = Some(id);
            } else if a.context == "personal" && a.sensitivity == Sensitivity::Secret {
                secret_summary = Some(id);
            }
        }
        let stream_summary = stream_summary.expect("stream group summarized");
        let secret_summary = secret_summary.expect("secret group summarized");
        let stream_sources = s.sources_of(stream_summary).unwrap();
        assert!(!stream_sources.contains(&p1) && !stream_sources.contains(&p2));
        assert!(stream_sources.contains(&s1) && stream_sources.contains(&s2));

        // A stream surface cannot read the personal/secret summary.
        let stream_policy = RecallPolicy {
            allowed_contexts: vec!["stream".into()],
            max_sensitivity: Sensitivity::Normal,
            ..Default::default()
        };
        let mut engine = RecallEngine::new(&mut s, &embedder);
        let r = engine
            .recall("derived summary", &stream_policy, 500, 10)
            .unwrap();
        assert!(r.hits.iter().all(|h| h.atom.id != secret_summary));
        assert!(r.hits.iter().any(|h| h.atom.id == stream_summary));
    }

    #[test]
    fn budget_stops_the_run_and_reports_skips() {
        let t0 = timeutil::parse_point("2026-03-01", 0).unwrap();
        let (clock, _now) = manual_clock(t0);
        let mut s = Store::open_in_memory_with_clock(clock).unwrap();
        let long = "очень длинная запись о чём-то важном ".repeat(12);
        for i in 0..4 {
            let base = t0 + i as i64 * 86_400_000;
            write(&mut s, &format!("{long} {i}a"), "personal", Sensitivity::Normal, base);
            write(
                &mut s,
                &format!("{long} {i}b"),
                "personal",
                Sensitivity::Normal,
                base + 60_000,
            );
        }
        let provider = UniqueProvider::new();
        let embedder = HashEmbedding::default();
        let one_group = {
            let planned = plan_groups(&s, LEVEL_EXCHANGE, DEFAULT_GAP_MS, 2).unwrap();
            assert_eq!(planned.len(), 4);
            group_tokens(&s, &planned[0].ids).unwrap()
        };
        let mut o = opts(LEVEL_EXCHANGE);
        o.budget_tokens = Some(one_group + one_group / 2);

        let report = consolidate(&mut s, &provider, &embedder, &o).unwrap();
        assert_eq!(report.created, 1, "report: {report:?}");
        assert_eq!(report.status, "budget");
        assert!(report.tokens <= o.budget_tokens.unwrap());
        assert_eq!(report.skipped, 3);
        assert!(report
            .outcomes
            .iter()
            .filter(|x| x.status == "skipped:budget")
            .count()
            >= 3);
    }

    #[test]
    fn auto_mode_respects_meta_config_and_writes_log() {
        let t0 = timeutil::parse_point("2026-04-01", 0).unwrap();
        let (clock, _now) = manual_clock(t0);
        let mut s = Store::open_in_memory_with_clock(clock).unwrap();
        s.set_meta(META_ENABLED, "true").unwrap();
        s.set_meta(META_MAX_GROUPS, "1").unwrap();
        s.set_meta(META_BUDGET_TOKENS, "100000").unwrap();
        s.set_meta(META_MIN_GAP, "10m").unwrap();
        for i in 0..2 {
            let base = t0 + i as i64 * 86_400_000;
            write(&mut s, &format!("группа {i} первое"), "personal", Sensitivity::Normal, base);
            write(
                &mut s,
                &format!("группа {i} второе"),
                "personal",
                Sensitivity::Normal,
                base + 60_000,
            );
        }

        let cfg = auto_config(&s).unwrap();
        assert!(cfg.enabled);
        assert_eq!(cfg.max_groups, 1);
        assert_eq!(cfg.budget_tokens, 100_000);
        assert_eq!(cfg.min_gap_ms, 600_000);

        let provider = UniqueProvider::new();
        let embedder = HashEmbedding::default();
        let r = auto_consolidate(&mut s, &provider, &embedder, LEVEL_EXCHANGE).unwrap();
        assert_eq!(r.created, 1);
        assert_eq!(r.status, "max-groups");

        let runs = s.consolidation_runs(10).unwrap();
        assert_eq!(runs.len(), 1);
        assert_eq!(runs[0].groups, 2);
        assert_eq!(runs[0].created, 1);
        assert_eq!(runs[0].skipped, 1);
        assert_eq!(runs[0].status, "max-groups");
        assert_eq!(runs[0].ts, t0);

        // Disabled means no work and no new log row.
        s.set_meta(META_ENABLED, "false").unwrap();
        let r = auto_consolidate(&mut s, &provider, &embedder, LEVEL_EXCHANGE).unwrap();
        assert_eq!(r.status, "disabled");
        assert_eq!(s.consolidation_runs(10).unwrap().len(), 1);
    }

    #[test]
    fn planning_never_mixes_scope() {
        let t0 = timeutil::parse_point("2026-05-01", 0).unwrap();
        let (clock, _now) = manual_clock(t0);
        let mut s = Store::open_in_memory_with_clock(clock).unwrap();
        write(&mut s, "стрим раз", "stream", Sensitivity::Normal, t0);
        write(&mut s, "личное раз", "personal", Sensitivity::Normal, t0 + 1);
        write(&mut s, "стрим два", "stream", Sensitivity::Normal, t0 + 2);
        write(&mut s, "секрет раз", "stream", Sensitivity::Secret, t0 + 3);
        let groups = plan_exchange_groups(&s, 60_000, 1).unwrap();
        assert_eq!(groups.len(), 4);
        assert!(groups.iter().all(|g| g.ids.len() == 1));
        for g in &groups {
            for id in &g.ids {
                let a = s.get_atom(*id).unwrap().unwrap();
                assert_eq!(a.context, g.context);
                assert_eq!(a.sensitivity, g.sensitivity);
            }
        }
    }
}
