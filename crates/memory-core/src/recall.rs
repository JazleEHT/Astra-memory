use crate::embed::{cosine, EmbeddingProvider};
use crate::model::*;
use crate::store::{Result, Store};
use crate::tokens::estimate_tokens;
use std::collections::{HashMap, HashSet};
use std::time::Instant;

const POOL: usize = 50;
const RRF_K: f64 = 60.0;
/// Recency e-fold in days for ranking.
const RECENCY_DAYS: f64 = 45.0;

/// Ranking-only freshness weight, recomputed at query time. It is never
/// stored and never affects existence: old memories still exist and are
/// still retrievable, they just rank lower.
pub fn decay_factor(age_ms: i64) -> f64 {
    let age_days = (age_ms.max(0) as f64) / 86_400_000.0;
    (-age_days / RECENCY_DAYS).exp()
}

/// Hybrid retriever: BM25 + vector candidates, RRF merge, scope filter,
/// importance/recency rerank, token-budgeted packing with summary coverage.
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

        let bm25 = self.store.search_fts(query, POOL)?;
        let qv = self.embedder.embed(query);
        let mut vector: Vec<(i64, f32)> = self
            .store
            .all_embeddings()?
            .into_iter()
            .map(|(id, e)| (id, cosine(&qv, &e)))
            .filter(|(_, s)| *s > 0.0)
            .collect();
        vector.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        vector.truncate(POOL);

        let bm25_rank: HashMap<i64, usize> =
            bm25.iter().enumerate().map(|(i, id)| (*id, i)).collect();
        let vector_rank: HashMap<i64, usize> = vector
            .iter()
            .enumerate()
            .map(|(i, (id, _))| (*id, i))
            .collect();

        let mut ids: Vec<i64> = bm25_rank.keys().chain(vector_rank.keys()).copied().collect();
        ids.sort_unstable();
        ids.dedup();
        let atoms = self.store.atom_map(&ids)?;
        let now = self.store.now();

        let mut scored: Vec<RecallHit> = Vec::new();
        for id in ids {
            let Some(atom) = atoms.get(&id).cloned() else {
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
            let base =
                rrf(bm25_rank.get(&id).copied()) + rrf(vector_rank.get(&id).copied());
            let recency = decay_factor(now - atom.updated_at);
            let usage = 1.0 + 0.1 * ((1 + atom.use_count) as f64).ln();
            let score = base * (0.5 + atom.importance) * recency * usage;
            scored.push(RecallHit {
                tokens: estimate_tokens(&atom.content),
                atom,
                score,
                bm25_rank: bm25_rank.get(&id).copied(),
                vector_rank: vector_rank.get(&id).copied(),
                covered: false,
            });
        }
        scored.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(std::cmp::Ordering::Equal));
        scored.truncate(limit.max(1) * 3);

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
            if tokens + hit.tokens > hits_budget && !hits.is_empty() {
                continue;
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
