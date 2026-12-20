use crate::embed::EmbeddingProvider;
use crate::model::*;
use crate::store::{Result, Store};
use crate::tokens::estimate_tokens;
use std::collections::{HashMap, HashSet};
use std::time::Instant;

const POOL: usize = 50;
const RRF_K: f64 = 60.0;

/// Ranking knobs for one recall call. Defaults preserve the pure hybrid
/// search: the graph is an opt-in index, not a hidden side effect.
///
/// Nothing here can lower a score over time: `freshness_boost` is additive
/// and capped, and zero by default. Memory never decays.
#[derive(Debug, Clone, Copy, serde::Serialize, serde::Deserialize)]
pub struct RecallOptions {
    /// Hops to walk over `atom_links` after the direct search.
    pub graph_hops: u8,
    /// Score multiplier per hop (spreading activation decays).
    pub graph_decay: f64,
    /// Max extra atoms pulled from the graph.
    pub graph_limit: usize,
    /// Hops of associative activation from the direct candidates (0 = off).
    pub assoc_hops: u8,
    /// Activation damping per hop.
    pub assoc_damping: f64,
    /// Max extra atoms pulled by activation.
    pub assoc_limit: usize,
    /// Below this many strict shelf candidates the shelf set is widened to
    /// related shelves and shelves of named entities. Never a hard filter.
    pub shelf_min_candidates: usize,
    /// Skip the vector scan (and the query embedding) when the BM25 top-1
    /// outranks the second hit by this margin (top1/top2). 0 disables it.
    /// Measured on the book corpus: margin ≥ 3 skipped 37% of scans with no
    /// chapter-recall loss.
    pub early_exit_margin: f64,
    /// Weight of an atom's importance in the rerank.
    pub importance_weight: f64,
    /// Weight of novelty (1 − nearest-neighbour similarity).
    pub novelty_weight: f64,
    /// Bonus when the atom's language matches the query's language.
    pub language_weight: f64,
    /// Weight of log usage in the rerank.
    pub usage_weight: f64,
    /// Additive bonus for recent atoms; 0 disables it. Never a penalty.
    pub freshness_boost: f64,
    /// Age at which the freshness bonus reaches zero.
    pub freshness_horizon_ms: i64,
}

impl Default for RecallOptions {
    fn default() -> Self {
        Self {
            graph_hops: 0,
            graph_decay: 0.5,
            graph_limit: 50,
            assoc_hops: 0,
            assoc_damping: 0.5,
            assoc_limit: 50,
            shelf_min_candidates: 20,
            early_exit_margin: 0.0,
            importance_weight: 1.0,
            novelty_weight: 0.5,
            language_weight: 0.1,
            usage_weight: 0.1,
            freshness_boost: 0.0,
            freshness_horizon_ms: 7 * 86_400_000,
        }
    }
}

/// Thresholds for the librarian's three-state answer, from the measured
/// calibration (≥ 1.2 → chapter precision 1.000, ≥ 1.05 → 0.826).
#[derive(Debug, Clone, Copy, serde::Serialize, serde::Deserialize)]
pub struct BriefOptions {
    /// At or above this margin the answer is asserted.
    pub assert_margin: f64,
    /// At or above this margin the librarian asks instead of staying silent.
    pub clarify_margin: f64,
}

impl Default for BriefOptions {
    fn default() -> Self {
        Self {
            assert_margin: 1.2,
            clarify_margin: 1.05,
        }
    }
}

/// The three-state decision, pure and testable: no I/O, no thresholds hidden.
fn decide_brief(confidence: f64, candidates: &[(i64, String)], options: &BriefOptions) -> Brief {
    if candidates.is_empty() {
        return Brief::Silent;
    }
    let ids: Vec<i64> = candidates.iter().map(|(id, _)| *id).collect();
    if confidence >= options.assert_margin {
        Brief::Assert {
            answer: ids.iter().take(3).copied().collect(),
            evidence: ids,
        }
    } else if confidence >= options.clarify_margin {
        let choices = candidates
            .iter()
            .take(2)
            .map(|(_, snippet)| snippet.as_str())
            .collect::<Vec<_>>()
            .join("  |  ");
        Brief::Clarify {
            question: format!("Уточни: {choices}?"),
            options: ids.iter().take(2).copied().collect(),
        }
    } else {
        Brief::Silent
    }
}

/// Hybrid retriever: BM25 + vector candidates, RRF merge, scope filter,
/// importance/novelty rerank, token-budgeted packing with summary coverage.
pub struct RecallEngine<'a> {
    store: &'a mut Store,
    embedder: &'a dyn EmbeddingProvider,
}

impl<'a> RecallEngine<'a> {
    pub fn new(store: &'a mut Store, embedder: &'a dyn EmbeddingProvider) -> Self {
        Self { store, embedder }
    }

    pub fn recall(
        &mut self,
        query: &str,
        policy: &RecallPolicy,
        budget: usize,
        limit: usize,
    ) -> Result<RecallResult> {
        self.recall_with(query, policy, budget, limit, RecallOptions::default())
    }

    pub fn recall_with(
        &mut self,
        query: &str,
        policy: &RecallPolicy,
        budget: usize,
        limit: usize,
        opts: RecallOptions,
    ) -> Result<RecallResult> {
        let started = Instant::now();

        // Always-on user card, capped so it can never eat the whole budget.
        let profile = {
            let card = self.store.render_profile(policy, None, 200)?;
            crate::tokens::truncate_to_tokens(&card, (budget / 3).max(8))
        };
        let profile_tokens = if profile.is_empty() {
            0
        } else {
            estimate_tokens(&profile)
        };
        let hits_budget = budget.saturating_sub(profile_tokens);

        let bm25_scored = self.store.search_fts_scored(query, POOL)?;
        let bm25: Vec<i64> = bm25_scored.iter().map(|(id, _)| *id).collect();
        let query_lang = crate::lang::detect(query);
        // Cheap first: a confident BM25 answer skips the vector scan - and
        // the query embedding, which is the expensive part with a real model.
        let margin = match bm25_scored.as_slice() {
            [(_, first), (_, second), ..] => *first / second.max(1e-9),
            [(_, _)] => f64::INFINITY,
            [] => 0.0,
        };
        let vector: Vec<(i64, f32)> = if opts.early_exit_margin > 0.0
            && margin >= opts.early_exit_margin
        {
            Vec::new()
        } else {
            let qv = self.embedder.embed(query);
            self.store.vector_search(&qv, POOL)?
        };
        // How sure the vector side is: the gap between the two best
        // candidates. Calibrated on the book corpus (≥ 1.2 → precision 1.0).
        let confidence = match vector.as_slice() {
            [(_, first), (_, second), ..] => *first as f64 / (*second).max(1e-9) as f64,
            _ => 1.0,
        };

        let bm25_rank: HashMap<i64, usize> =
            bm25.iter().enumerate().map(|(i, id)| (*id, i)).collect();
        let vector_rank: HashMap<i64, usize> = vector
            .iter()
            .enumerate()
            .map(|(i, (id, _))| (*id, i))
            .collect();
        // Entity graph as a third candidate source: a query that names a known
        // entity pulls every atom mentioning it, even without word overlap.
        let entity_ids = self.store.entities_in_text(query)?;
        let entity_atoms = self.store.atoms_for_entities(&entity_ids, POOL)?;
        let entity_rank: HashMap<i64, usize> = entity_atoms
            .iter()
            .enumerate()
            .map(|(i, id)| (*id, i))
            .collect();
        // Library catalog: the query's shelves pull their most confident
        // atoms. When the strict shelf set is thin, widen one step to related
        // shelves and to shelves of the entities the query names - never a
        // hard filter, so a wrong guess only adds candidates.
        let mut facet_ids = self.store.facets_in_text(query)?;
        let mut shelf_atoms = self.store.atoms_for_facets(&facet_ids, POOL)?;
        if shelf_atoms.len() < opts.shelf_min_candidates {
            let related = self.store.related_facets(&facet_ids)?;
            let entity_shelves = self.store.facets_for_entities(&entity_ids)?;
            facet_ids.extend(related);
            facet_ids.extend(entity_shelves);
            facet_ids.sort_unstable();
            facet_ids.dedup();
            // Only re-query when the shelf set actually grew.
            shelf_atoms = self.store.atoms_for_facets(&facet_ids, POOL)?;
        }
        let facet_rank: HashMap<i64, usize> = shelf_atoms
            .iter()
            .enumerate()
            .map(|(i, id)| (*id, i))
            .collect();
        // Associative activation: the strongest direct candidates light up
        // their neighbours, like following the librarian's cross-references.
        let assoc_rank: HashMap<i64, usize> = if opts.assoc_hops > 0 {
            let mut seeds: Vec<i64> = bm25.iter().take(5).copied().collect();
            seeds.extend(vector.iter().take(5).map(|(id, _)| *id));
            seeds.extend(entity_atoms.iter().take(5));
            seeds.sort_unstable();
            seeds.dedup();
            self.store
                .activate(&seeds, opts.assoc_hops, opts.assoc_damping, opts.assoc_limit)?
                .iter()
                .enumerate()
                .map(|(i, (id, _))| (*id, i))
                .collect()
        } else {
            HashMap::new()
        };

        let mut ids: Vec<i64> = bm25_rank
            .keys()
            .chain(vector_rank.keys())
            .chain(entity_rank.keys())
            .chain(facet_rank.keys())
            .chain(assoc_rank.keys())
            .copied()
            .collect();
        ids.sort_unstable();
        ids.dedup();
        let mut atoms = self.store.atom_map(&ids)?;
        let now = self.store.now();

        let mut scored: Vec<RecallHit> = Vec::new();
        for id in ids {
            // Take, don't clone: each id is visited once and the map is local.
            let Some(atom) = atoms.remove(&id) else {
                continue;
            };
            // Profile claims are delivered through the always-on card.
            if atom.level >= LEVEL_PROFILE {
                continue;
            }
            // The only visibility gate in the whole system.
            let at = atom.occurred_at.unwrap_or(atom.created_at);
            if !policy.allows_at(&atom.context, atom.sensitivity, at) {
                continue;
            }
            let rrf = |rank: Option<usize>| match rank {
                Some(r) => 1.0 / (RRF_K + r as f64 + 1.0),
                None => 0.0,
            };
            let base = rrf(bm25_rank.get(&id).copied())
                + rrf(vector_rank.get(&id).copied())
                + rrf(entity_rank.get(&id).copied())
                + rrf(facet_rank.get(&id).copied())
                + rrf(assoc_rank.get(&id).copied());
            let usage = ((1 + atom.use_count) as f64).ln();
            let freshness = if opts.freshness_boost > 0.0 {
                let age = (now - atom.updated_at).max(0) as f64;
                let left = 1.0 - age / opts.freshness_horizon_ms.max(1) as f64;
                opts.freshness_boost * left.clamp(0.0, 1.0)
            } else {
                0.0
            };
            let language = if atom.lang == query_lang {
                opts.language_weight
            } else {
                0.0
            };
            let score = base
                * (1.0
                    + opts.importance_weight * atom.importance
                    + opts.novelty_weight * atom.novelty
                    + opts.usage_weight * usage
                    + language
                    + freshness);
            scored.push(RecallHit {
                tokens: estimate_tokens(&atom.content),
                atom,
                score,
                bm25_rank: bm25_rank.get(&id).copied(),
                vector_rank: vector_rank.get(&id).copied(),
                covered: false,
                graph_hop: None,
                entity_rank: entity_rank.get(&id).copied(),
            });
        }
        scored.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(std::cmp::Ordering::Equal));
        scored.truncate(limit.max(1) * 3);
        if opts.graph_hops > 0 {
            expand_graph(self.store, &mut scored, policy, &opts)?;
        }

        let candidates = scored.len();
        let mut covered: HashSet<i64> = HashSet::new();
        let mut hits: Vec<RecallHit> = Vec::new();
        let mut tokens = 0usize;
        for mut hit in scored {
            // A summary already packed covers this raw atom: keep it in the
            // report for transparency, but spend no budget on it.
            if hit.atom.level == LEVEL_RAW && covered.contains(&hit.atom.id) {
                hit.covered = true;
                hits.push(hit);
                continue;
            }
            if tokens + hit.tokens > hits_budget {
                if hits.is_empty() {
                    // Always return something useful, but never blow the
                    // budget: truncate the best hit to what is left.
                    let left = hits_budget.saturating_sub(tokens);
                    if left < 8 {
                        break;
                    }
                    hit.atom.content = crate::tokens::truncate_to_tokens(&hit.atom.content, left);
                    hit.tokens = estimate_tokens(&hit.atom.content);
                } else {
                    continue;
                }
            }
            if hit.atom.level > 0 {
                for child in self.store.sources_of(hit.atom.id)? {
                    covered.insert(child);
                }
            }
            tokens += hit.tokens;
            hits.push(hit);
            if hits.iter().filter(|h| !h.covered).count() >= limit {
                break;
            }
        }

        let mut result = RecallResult {
            query: query.to_string(),
            profile,
            hits,
            tokens: tokens + profile_tokens,
            budget,
            candidates,
            latency_ms: 0,
            confidence,
        };
        result.latency_ms = started.elapsed().as_millis() as u64;
        // Usage feedback: only atoms actually delivered to the agent count.
        let used: Vec<i64> = result
            .hits
            .iter()
            .filter(|h| !h.covered)
            .map(|h| h.atom.id)
            .collect();
        self.store.mark_used(&used)?;
        self.store.log_recall(&result, policy)?;
        Ok(result)
    }

    /// The librarian's three-state answer: assert when confident, ask when
    /// close, stay silent when weak. The clerk always keeps the request.
    pub fn brief_with(
        &mut self,
        query: &str,
        policy: &RecallPolicy,
        budget: usize,
        limit: usize,
        recall_options: RecallOptions,
        options: &BriefOptions,
    ) -> Result<Brief> {
        let result = self.recall_with(query, policy, budget, limit, recall_options)?;
        let candidates: Vec<(i64, String)> = result
            .hits
            .iter()
            .filter(|hit| !hit.covered)
            .map(|hit| {
                let snippet: String = hit.atom.content.chars().take(80).collect();
                (hit.atom.id, snippet)
            })
            .collect();
        Ok(decide_brief(result.confidence, &candidates, options))
    }

    pub fn brief(
        &mut self,
        query: &str,
        policy: &RecallPolicy,
        budget: usize,
        limit: usize,
    ) -> Result<Brief> {
        self.brief_with(
            query,
            policy,
            budget,
            limit,
            RecallOptions::default(),
            &BriefOptions::default(),
        )
    }
}

/// Spreading activation over the memory graph: pull neighbours of the best
/// direct hits, decaying the score per hop. The policy gate applies to every
/// expanded atom exactly as it does to direct hits.
fn expand_graph(
    store: &mut Store,
    scored: &mut Vec<RecallHit>,
    policy: &RecallPolicy,
    opts: &RecallOptions,
) -> Result<()> {
    let mut seen: HashSet<i64> = scored.iter().map(|h| h.atom.id).collect();
    let seeds: Vec<(i64, f64)> = scored
        .iter()
        .take(20)
        .map(|h| (h.atom.id, h.score))
        .collect();
    let mut frontier: Vec<(i64, f64, u8)> = seeds.into_iter().map(|(id, s)| (id, s, 0)).collect();
    let mut added = 0usize;
    while let Some((id, score, hop)) = frontier.pop() {
        if hop >= opts.graph_hops || added >= opts.graph_limit {
            continue;
        }
        // One IN query for all new neighbours of this node, not one per edge.
        let neighbours: Vec<i64> = store
            .neighbors(id)?
            .into_iter()
            .map(|(other, _relation)| other)
            .filter(|other| seen.insert(*other))
            .collect();
        let mut atoms = store.atom_map(&neighbours)?;
        for other in neighbours {
            let Some(atom) = atoms.remove(&other) else {
                continue;
            };            if atom.level >= LEVEL_PROFILE {
                continue;
            }
            let at = atom.occurred_at.unwrap_or(atom.created_at);
            if !policy.allows_at(&atom.context, atom.sensitivity, at) {
                continue;
            }
            let s = score * opts.graph_decay;
            frontier.push((other, s, hop + 1));
            added += 1;
            scored.push(RecallHit {
                tokens: estimate_tokens(&atom.content),
                atom,
                score: s,
                bm25_rank: None,
                vector_rank: None,
                covered: false,
                graph_hop: Some(hop + 1),
                entity_rank: None,
            });
            if added >= opts.graph_limit {
                break;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::embed::HashEmbedding;

    fn write(s: &mut Store, content: &str, context: &str, sens: Sensitivity) -> i64 {
        let e = HashEmbedding::default();
        let emb = e.embed(content);
        s.insert_atom(
            &NewAtom {
                kind: Kind::Fact,
                context: context.into(),
                sensitivity: sens,
                content: content.into(),
                level: 0,
                occurred_at: None,
                subject: None,
                source: None,
                meta: None,
                importance: None,
                confidence: None,
                sources: vec![],
            },
            Some(&emb),
        )
        .unwrap()
        .id
    }

    fn write_no_embed(s: &mut Store, content: &str, context: &str, sens: Sensitivity) -> i64 {
        s.insert_atom(
            &NewAtom {
                kind: Kind::Fact,
                context: context.into(),
                sensitivity: sens,
                content: content.into(),
                level: 0,
                occurred_at: None,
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

    #[test]
    fn oversized_first_hit_is_truncated_to_budget() {
        let mut s = Store::open_in_memory().unwrap();
        let long = "длинный текст про память и графы знаний ".repeat(200);
        write(&mut s, &long, "personal", Sensitivity::Normal);
        let e = HashEmbedding::default();
        let mut engine = RecallEngine::new(&mut s, &e);
        let r = engine
            .recall("память", &RecallPolicy::everything(), 60, 5)
            .unwrap();
        assert!(r.tokens <= 60, "tokens={} budget=60", r.tokens);
        assert!(!r.hits.is_empty());
    }

    #[test]
    fn graph_expansion_reaches_linked_atoms_and_respects_policy() {
        let mut s = Store::open_in_memory().unwrap();
        let e = HashEmbedding::default();
        let seed = write(
            &mut s,
            "Postgres chosen for the project database",
            "personal",
            Sensitivity::Normal,
        );
        // No embedding and no query words: only the graph can find these.
        let linked = write_no_embed(&mut s, "хранилище проекта утверждено", "personal", Sensitivity::Normal);
        let hidden = write_no_embed(&mut s, "секретное хранилище", "secret-zone", Sensitivity::Normal);
        s.link(linked, seed, "similar").unwrap();
        s.link(hidden, seed, "similar").unwrap();

        let policy = RecallPolicy {
            allowed_contexts: vec!["personal".into()],
            ..Default::default()
        };
        let mut engine = RecallEngine::new(&mut s, &e);
        let off = engine
            .recall_with("Postgres", &policy, 500, 10, RecallOptions::default())
            .unwrap();
        assert!(off.hits.iter().all(|h| h.atom.id != linked && h.atom.id != hidden));
        let on = engine
            .recall_with(
                "Postgres",
                &policy,
                500,
                10,
                RecallOptions {
                    graph_hops: 1,
                    ..Default::default()
                },
            )
            .unwrap();
        assert!(on
            .hits
            .iter()
            .any(|h| h.atom.id == linked && h.graph_hop == Some(1)));
        // The graph never bypasses the visibility policy.
        assert!(on.hits.iter().all(|h| h.atom.id != hidden));
    }

    #[test]
    fn score_does_not_change_with_time() {
        use std::sync::atomic::{AtomicI64, Ordering};
        use std::sync::Arc;
        const YEAR_MS: i64 = 365 * 86_400_000;
        let t0 = 1_700_000_000_000i64;
        let now = Arc::new(AtomicI64::new(t0));
        let handle = Arc::clone(&now);
        let clock = Arc::new(move || handle.load(Ordering::SeqCst));

        let mut s = Store::open_in_memory_with_clock(clock).unwrap();
        write(&mut s, "донаты за неделю от Ивана", "personal", Sensitivity::Normal);
        let e = HashEmbedding::default();
        let mut engine = RecallEngine::new(&mut s, &e);

        let before = engine
            .recall("донаты", &RecallPolicy::everything(), 500, 10)
            .unwrap();
        now.store(t0 + 10 * YEAR_MS, Ordering::SeqCst);
        let after = engine
            .recall("донаты", &RecallPolicy::everything(), 500, 10)
            .unwrap();

        assert_eq!(before.hits.len(), after.hits.len(), "memory never fades away");
        // Ten years pass, but the recall itself is the only change: use
        // reinforcement can only raise the score. Time never lowers it.
        assert!(after.hits[0].score >= before.hits[0].score, "no time decay");
    }

    #[test]
    fn freshness_boost_only_adds() {
        let mut s = Store::open_in_memory().unwrap();
        write(&mut s, "свежая заметка про граф", "personal", Sensitivity::Normal);
        let e = HashEmbedding::default();
        let mut engine = RecallEngine::new(&mut s, &e);
        let plain = engine
            .recall("граф", &RecallPolicy::everything(), 500, 10)
            .unwrap();
        let boosted = engine
            .recall_with(
                "граф",
                &RecallPolicy::everything(),
                500,
                10,
                RecallOptions {
                    freshness_boost: 1.0,
                    ..Default::default()
                },
            )
            .unwrap();
        assert!(boosted.hits[0].score >= plain.hits[0].score);
    }

    #[test]
    fn canary_secret_never_leaks_into_restricted_surface() {
        let mut s = Store::open_in_memory().unwrap();
        write(
            &mut s,
            "secret: the API key is hunter2",
            "personal",
            Sensitivity::Secret,
        );
        write(&mut s, "public fact about the stream", "stream", Sensitivity::Normal);

        let embedder = HashEmbedding::default();
        let mut engine = RecallEngine::new(&mut s, &embedder);

        let stream_policy = RecallPolicy {
            allowed_contexts: vec!["stream".into()],
            max_sensitivity: Sensitivity::Normal,
            ..Default::default()
        };
        let r = engine.recall("API key", &stream_policy, 500, 10).unwrap();
        assert!(r.hits.iter().all(|h| !h.atom.content.contains("hunter2")));

        let personal = RecallPolicy::everything();
        let r = engine.recall("API key", &personal, 500, 10).unwrap();
        assert!(r.hits.iter().any(|h| h.atom.content.contains("hunter2")));
    }

    #[test]
    fn recall_stays_within_budget() {
        let mut s = Store::open_in_memory().unwrap();
        for i in 0..40 {
            write(
                &mut s,
                &format!("memory number {i} about the memory system and rust code"),
                "personal",
                Sensitivity::Normal,
            );
        }
        let embedder = HashEmbedding::default();
        let mut engine = RecallEngine::new(&mut s, &embedder);
        let r = engine
            .recall("memory system rust", &RecallPolicy::everything(), 100, 10)
            .unwrap();
        assert!(r.tokens <= 100, "tokens={} budget=100", r.tokens);
        assert!(!r.hits.is_empty());
        assert_eq!(s.stats().unwrap().recall_calls, 1);
    }

    #[test]
    fn recall_includes_profile_card_but_not_profile_hits() {
        let mut s = Store::open_in_memory().unwrap();
        s.insert_atom(
            &NewAtom {
                kind: Kind::Profile,
                context: "personal".into(),
                sensitivity: Sensitivity::Normal,
                content: "пользователь: разработчик Astra".into(),
                level: LEVEL_PROFILE,
                occurred_at: None,
                subject: None,
                source: None,
                meta: None,
                importance: None,
                confidence: None,
                sources: vec![],
            },
            None,
        )
        .unwrap();
        write(&mut s, "some ordinary memory", "personal", Sensitivity::Normal);
        let embedder = HashEmbedding::default();
        let mut engine = RecallEngine::new(&mut s, &embedder);
        let r = engine
            .recall("memory", &RecallPolicy::everything(), 500, 10)
            .unwrap();
        assert!(r.profile.contains("Astra"));
        assert!(r.hits.iter().all(|h| h.atom.level < LEVEL_PROFILE));
    }

    #[test]
    fn brief_decides_by_margin_and_never_invents_candidates() {
        let options = BriefOptions::default();
        let candidates = [(1, "первый".to_string()), (2, "второй".to_string())];
        assert_eq!(
            decide_brief(2.0, &candidates, &options),
            Brief::Assert {
                answer: vec![1, 2],
                evidence: vec![1, 2]
            }
        );
        match decide_brief(1.1, &candidates, &options) {
            Brief::Clarify { question, options } => {
                assert_eq!(options, vec![1, 2]);
                assert!(question.contains("первый"));
            }
            other => panic!("expected clarify, got {other:?}"),
        }
        assert_eq!(decide_brief(1.01, &candidates, &options), Brief::Silent);
        assert_eq!(
            decide_brief(9.0, &[], &options),
            Brief::Silent,
            "no candidates, no claim"
        );
    }

    #[test]
    fn brief_is_silent_on_a_query_memory_knows_nothing_about() {
        let mut s = Store::open_in_memory().unwrap();
        write(&mut s, "заметка про графики", "personal", Sensitivity::Normal);
        let e = HashEmbedding::default();
        let mut engine = RecallEngine::new(&mut s, &e);
        let brief = engine
            .brief(
                "совершенно посторонний запрос zzzz",
                &RecallPolicy::everything(),
                200,
                5,
            )
            .unwrap();
        assert_eq!(brief, Brief::Silent);
    }

    #[test]
    fn confident_bm25_skips_the_vector_scan() {
        let mut s = Store::open_in_memory().unwrap();
        write(&mut s, "редкоеслово про память", "personal", Sensitivity::Normal);
        write(&mut s, "совсем другое про погоду", "personal", Sensitivity::Normal);
        let e = HashEmbedding::default();
        let mut engine = RecallEngine::new(&mut s, &e);
        let opts = RecallOptions {
            early_exit_margin: 2.0,
            ..Default::default()
        };

        // One bm25 match: margin is infinite, the vector scan is skipped.
        let r = engine
            .recall_with("редкоеслово", &RecallPolicy::everything(), 500, 10, opts)
            .unwrap();
        assert!(!r.hits.is_empty());
        assert!(
            r.hits.iter().all(|h| h.vector_rank.is_none()),
            "vector scan skipped"
        );

        // No bm25 match at all: margin is 0, the vector scan still runs.
        let r = engine
            .recall_with("погод", &RecallPolicy::everything(), 500, 10, opts)
            .unwrap();
        assert!(r.hits.iter().any(|h| h.vector_rank.is_some()));
    }

    #[test]
    fn summary_covers_children_in_packing() {
        let mut s = Store::open_in_memory().unwrap();
        let e = HashEmbedding::default();
        let raw = write(
            &mut s,
            "user said hello and asked about the weather",
            "personal",
            Sensitivity::Normal,
        );
        let summary_text = "exchange: greeting + weather question";
        let emb = e.embed(summary_text);
        let sum = s
            .insert_atom(
                &NewAtom {
                    kind: Kind::Exchange,
                    context: "personal".into(),
                    sensitivity: Sensitivity::Normal,
                    content: summary_text.into(),
                    level: LEVEL_EXCHANGE,
                    occurred_at: None,
                    subject: None,
                    source: None,
                    meta: None,
                    // force the summary above the raw atom
                    importance: Some(1.0),
                    confidence: None,
                    sources: vec![raw],
                },
                Some(&emb),
            )
            .unwrap()
            .id;
        assert_eq!(s.sources_of(sum).unwrap(), vec![raw]);

        let mut engine = RecallEngine::new(&mut s, &e);
        let r = engine
            .recall("greeting weather", &RecallPolicy::everything(), 500, 10)
            .unwrap();
        let raw_hit = r.hits.iter().find(|h| h.atom.id == raw);
        if let Some(h) = raw_hit {
            assert!(h.covered, "raw atom should be covered by its summary");
        }
    }
}
