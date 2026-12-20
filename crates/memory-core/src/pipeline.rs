//! Smart ingestion and summarization.
//!
//! LLM-backed steps that only ever *create derived atoms* linked to their
//! sources. They cannot rewrite or delete raw memories - that is enforced by
//! the API surface they have (insert + link only).

use crate::embed::EmbeddingProvider;
use crate::model::*;
use crate::providers::{ChatMessage, ChatRequest, LlmProvider};
use crate::store::{Result, Store, StoreError};
use crate::timeutil::format_point;

const MAX_EXCERPT_CHARS: usize = 6000;

const SYSTEM_SUMMARY: &str = "You compress memory fragments into a short, faithful summary. \
Keep names, numbers, dates, amounts, decisions and promises. Never invent. \
Write in the same language as the source. Reply with the summary text only.";

const SYSTEM_EXTRACT: &str = "You are the memory extraction subsystem of a personal assistant. \
From the conversation fragment, extract durable memory atoms.\n\
Rules:\n\
- One atom = one self-contained fact, preference, event, request, correction or decision.\n\
- Resolve pronouns to names when possible.\n\
- Keep exact numbers, dates, amounts and names.\n\
- context is a short namespace like \"personal\", \"work\", \"stream\".\n\
- sensitivity: \"normal\" | \"private\" | \"secret\" (secrets: keys, passwords, health, intimate details).\n\
- importance is 0..1.\n\
- Do not invent. Do not merge unrelated things.\n\
Reply with ONLY a JSON array, no prose:\n\
[{\"kind\":\"fact\",\"context\":\"personal\",\"sensitivity\":\"normal\",\"content\":\"...\",\"importance\":0.6}]";

pub struct MemoryPipeline<'a> {
    store: &'a mut Store,
    provider: &'a dyn LlmProvider,
    embedder: &'a dyn EmbeddingProvider,
}

impl<'a> MemoryPipeline<'a> {
    pub fn new(
        store: &'a mut Store,
        provider: &'a dyn LlmProvider,
        embedder: &'a dyn EmbeddingProvider,
    ) -> Self {
        Self {
            store,
            provider,
            embedder,
        }
    }

    /// Summarize atoms `ids` into one derived atom at `level`.
    pub fn summarize(&mut self, ids: &[i64], level: u8) -> Result<Option<InsertOutcome>> {
        // One IN query, then the requested order is restored.
        let map = self.store.atom_map(ids)?;
        let atoms: Vec<Atom> = ids.iter().filter_map(|id| map.get(id).cloned()).collect();
        if atoms.is_empty() {
            return Ok(None);
        }
        let context = most_common(&atoms, |a| a.context.as_str())
            .unwrap_or("default")
            .to_string();
        let sensitivity = atoms
            .iter()
            .map(|a| a.sensitivity)
            .max()
            .unwrap_or(Sensitivity::Normal);
        let occurred_at = atoms
            .iter()
            .map(|a| a.occurred_at.unwrap_or(a.created_at))
            .min();
        let subjects: std::collections::HashSet<&str> =
            atoms.iter().filter_map(|a| a.subject.as_deref()).collect();
        let subject = if subjects.len() == 1 {
            subjects.into_iter().next().map(str::to_string)
        } else {
            None
        };

        let excerpt = render_excerpt(&atoms);
        let cap = if level >= LEVEL_PROFILE {
            Some(200usize)
        } else {
            None
        };
        let cap_line = match cap {
            Some(c) => format!(
                "This is the user profile card: one compact description of the user, at most {c} characters."
            ),
            None => String::new(),
        };
        let prompt = format!(
            "Summarize this fragment at level {level} (0 raw, 1 exchange, 2 episode, 3 topic, 4 profile).\n\
             Be compact: level 1 - a couple of sentences, level 2 - a paragraph, level 3+ - the durable essence.\n\
             {cap_line}\n\nFragment:\n{excerpt}"
        );
        let resp = self.chat(SYSTEM_SUMMARY, &prompt, 600)?;
        let mut content = resp.trim().to_string();
        if let Some(c) = cap {
            content = content.chars().take(c).collect();
        }
        if content.is_empty() {
            return Ok(None);
        }
        let embedding = self.embedder.embed(&content);
        let kind = if level <= LEVEL_EXCHANGE {
            Kind::Exchange
        } else {
            Kind::Summary
        };
        // Promotion for repeated/reinforced material: a summary of atoms that
        // were used (or already important) is itself more important. Only the
        // derived atom is touched - sources are never rewritten.
        let avg_importance =
            atoms.iter().map(|a| a.importance).sum::<f64>() / atoms.len() as f64;
        let reinforcement: i64 = atoms.iter().map(|a| a.use_count).sum();
        let importance = (kind.base_importance()
            + 0.3 * avg_importance
            + 0.02 * reinforcement.min(10) as f64)
            .min(1.0);
        let outcome = self.store.insert_atom(
            &NewAtom {
                kind,
                context,
                sensitivity,
                content,
                level,
                occurred_at,
                subject,
                source: Some(format!("summary:{}", self.provider.name())),
                meta: Some(serde_json::json!({
                    "summarizer": self.provider.name(),
                    "model": self.provider.model(),
                    "sources": ids,
                })),
                importance: Some(importance),
                confidence: None,
                sources: atoms.iter().map(|a| a.id).collect(),
            },
            Some(&embedding),
        )?;
        Ok(Some(outcome))
    }

    /// Extract memory atoms from free text and store them.
    pub fn extract(
        &mut self,
        text: &str,
        context_hint: &str,
        sensitivity_cap: Sensitivity,
    ) -> Result<Vec<InsertOutcome>> {
        let prompt = format!(
            "Context hint: {context_hint}\nFragment:\n{text}"
        );
        let reply = self.chat(SYSTEM_EXTRACT, &prompt, 1200)?;
        let items: Vec<ExtractedAtom> = parse_json_array(&reply)?;

        let mut outcomes = Vec::new();
        for item in items {
            let content = item.content.trim().to_string();
            if content.is_empty() {
                continue;
            }
            let kind = item
                .kind
                .as_deref()
                .and_then(Kind::parse)
                .unwrap_or(Kind::Fact);
            let context = item.context.unwrap_or_else(|| context_hint.to_string());
            let mut sensitivity = item
                .sensitivity
                .as_deref()
                .and_then(Sensitivity::parse)
                .unwrap_or(Sensitivity::Normal);
            if sensitivity > sensitivity_cap {
                sensitivity = sensitivity_cap;
            }
            let embedding = self.embedder.embed(&content);
            outcomes.push(self.store.insert_atom(
                &NewAtom {
                    kind,
                    context,
                    sensitivity,
                    content,
                    level: LEVEL_RAW,
                    occurred_at: None,
                    subject: None,
                    source: Some(format!("extract:{}", self.provider.name())),
                    meta: Some(serde_json::json!({
                        "extracted": true,
                        "model": self.provider.model(),
                    })),
                    importance: item.importance,
                    confidence: None,
                    sources: vec![],
                },
                Some(&embedding),
            )?);
        }
        Ok(outcomes)
    }

    fn chat(&mut self, system: &str, user: &str, max_tokens: u32) -> Result<String> {
        let req = ChatRequest {
            model: self.provider.model().to_string(),
            messages: vec![ChatMessage::system(system), ChatMessage::user(user)],
            temperature: Some(0.2),
            max_tokens: Some(max_tokens),
        };
        let resp = self
            .provider
            .chat(&req)
            .map_err(|e| StoreError::Invalid(format!("provider {}: {e}", self.provider.name())))?;
        self.store.log_usage(
            "memory.llm",
            self.provider.name(),
            self.provider.model(),
            resp.tokens_in,
            resp.tokens_out,
            Some("memory pipeline"),
        )?;
        Ok(resp.content)
    }
}

#[derive(Debug, serde::Deserialize)]
struct ExtractedAtom {
    kind: Option<String>,
    context: Option<String>,
    sensitivity: Option<String>,
    content: String,
    importance: Option<f64>,
}

fn render_excerpt(atoms: &[Atom]) -> String {
    let mut out = String::new();
    for a in atoms {
        let ts = format_point(a.occurred_at.unwrap_or(a.created_at));
        let line = format!(
            "[{ts}] (L{} {}/{}) {}\n",
            a.level,
            a.kind.as_str(),
            a.context,
            a.content
        );
        if out.len() + line.len() > MAX_EXCERPT_CHARS {
            out.push_str("…\n");
            break;
        }
        out.push_str(&line);
    }
    out
}

/// Most frequent value of `key`; ties break alphabetically so the choice is
/// deterministic (HashMap order is not).
fn most_common<'a>(atoms: &'a [Atom], key: impl Fn(&'a Atom) -> &'a str) -> Option<&'a str> {
    let mut counts: std::collections::HashMap<&'a str, usize> = std::collections::HashMap::new();
    for a in atoms {
        *counts.entry(key(a)).or_default() += 1;
    }
    let mut entries: Vec<(&str, usize)> = counts.into_iter().collect();
    entries.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(b.0)));
    entries.first().map(|(k, _)| *k)
}

/// Tolerates models wrapping JSON in prose or code fences.
fn parse_json_array(text: &str) -> Result<Vec<ExtractedAtom>> {
    let start = text
        .find('[')
        .ok_or_else(|| StoreError::Invalid(format!("no JSON array in reply: {text}")))?;
    let end = text
        .rfind(']')
        .ok_or_else(|| StoreError::Invalid(format!("no JSON array in reply: {text}")))?;
    let slice = &text[start..=end];
    serde_json::from_str(slice)
        .map_err(|e| StoreError::Invalid(format!("bad extraction JSON: {e}: {slice}")))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::embed::HashEmbedding;
    use crate::providers::MockProvider;

    fn write_raw(s: &mut Store, content: &str) -> i64 {
        s.insert_atom(
            &NewAtom {
                kind: Kind::Fact,
                context: "personal".into(),
                sensitivity: Sensitivity::Normal,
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
    fn summarize_creates_derived_atom_without_touching_sources() {
        let mut s = Store::open_in_memory().unwrap();
        let a = write_raw(&mut s, "Саша сказал, что переезжает в Москву в марте");
        let b = write_raw(&mut s, "Саша просил напомнить про переезд");
        let provider = MockProvider::new("Саша переезжает в Москву в марте; просил напомнить.");
        let embedder = HashEmbedding::default();

        let out = MemoryPipeline::new(&mut s, &provider, &embedder)
            .summarize(&[a, b], LEVEL_EXCHANGE)
            .unwrap()
            .unwrap();

        assert!(!out.reinforced);
        let summary = s.get_atom(out.id).unwrap().unwrap();
        assert_eq!(summary.level, LEVEL_EXCHANGE);
        assert_eq!(s.sources_of(out.id).unwrap().len(), 2);
        // raw atoms untouched
        assert_eq!(
            s.get_atom(a).unwrap().unwrap().content,
            "Саша сказал, что переезжает в Москву в марте"
        );
    }

    #[test]
    fn summary_importance_is_promoted_for_reinforced_sources() {
        let provider = MockProvider::new("сводка");
        let embedder = HashEmbedding::default();

        let mut repeated = Store::open_in_memory().unwrap();
        let id = write_raw(&mut repeated, "повторяемый факт");
        write_raw(&mut repeated, "повторяемый факт"); // reinforces: use_count + 1
        let a = MemoryPipeline::new(&mut repeated, &provider, &embedder)
            .summarize(&[id], LEVEL_EXCHANGE)
            .unwrap()
            .unwrap();
        let repeated_importance = repeated.get_atom(a.id).unwrap().unwrap().importance;

        let mut once = Store::open_in_memory().unwrap();
        let id = write_raw(&mut once, "одиночный факт");
        let b = MemoryPipeline::new(&mut once, &provider, &embedder)
            .summarize(&[id], LEVEL_EXCHANGE)
            .unwrap()
            .unwrap();
        let once_importance = once.get_atom(b.id).unwrap().unwrap().importance;

        assert!(
            repeated_importance > once_importance,
            "{repeated_importance} vs {once_importance}"
        );
    }

    #[test]
    fn extract_inserts_atoms_and_caps_sensitivity() {
        let mut s = Store::open_in_memory().unwrap();
        let reply = r#"Вот результат:
[{"kind":"fact","context":"personal","sensitivity":"secret","content":"У пользователя аллергия на кошек","importance":0.8},
 {"kind":"preference","sensitivity":"normal","content":"Любит тёмную тему"}]"#;
        let provider = MockProvider::new(reply);
        let embedder = HashEmbedding::default();
        let outcomes = MemoryPipeline::new(&mut s, &provider, &embedder)
            .extract("...", "personal", Sensitivity::Private)
            .unwrap();
        assert_eq!(outcomes.len(), 2);
        let first = s.get_atom(outcomes[0].id).unwrap().unwrap();
        // model said secret, cap was private
        assert_eq!(first.sensitivity, Sensitivity::Private);
        assert_eq!(first.content, "У пользователя аллергия на кошек");
    }

    #[test]
    fn rejects_reply_without_json() {
        let mut s = Store::open_in_memory().unwrap();
        let provider = MockProvider::new("я не умею в json");
        let embedder = HashEmbedding::default();
        let err = MemoryPipeline::new(&mut s, &provider, &embedder)
            .extract("...", "personal", Sensitivity::Normal)
            .unwrap_err();
        assert!(err.to_string().contains("no JSON array"));
    }
}
