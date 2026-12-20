//! Document import: one chapter tree becomes chunks, sentences and inventories.
//!
//! Raw text at every level is append-only. Chapter and book atoms are derived
//! inventories linked to their children (`summarizes` edges), so they can be
//! rebuilt from the raw atoms at any time. Sentences share no vector of their
//! own by default: they inherit their chapter's embedding through the chunk
//! they belong to and are found by text inside that subtree.

use crate::document::{split_sentences, split_text};
use crate::embed::EmbeddingProvider;
use crate::model::{Kind, NewAtom, Sensitivity, LEVEL_EPISODE, LEVEL_EXCHANGE};
use crate::store::{Result, Store, StoreError};

/// What one document import produced.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct DocumentImport {
    pub chunks: usize,
    pub sentences: usize,
    pub chapters: usize,
    pub books: usize,
    /// Existing atoms the import reinforced instead of duplicating.
    pub reinforced: usize,
}

/// Extractive inventory of one chapter: its opening, whitespace-normalized
/// and capped. Derived and rebuildable - the raw chapter is never replaced.
fn chapter_inventory(text: &str) -> String {
    let normalized = text.split_whitespace().collect::<Vec<_>>().join(" ");
    normalized.chars().take(400).collect()
}

/// Normalized mean of the chunk vectors: the chapter's center of meaning.
/// `None` when there is nothing to average, so an empty chapter gets no
/// inventory vector instead of a zero one.
fn centroid(vectors: &[Vec<f32>]) -> Option<Vec<f32>> {
    let dim = vectors.first()?.len();
    let mut mean = vec![0f32; dim];
    for vector in vectors {
        if vector.len() != dim {
            continue;
        }
        for (slot, value) in mean.iter_mut().zip(vector) {
            *slot += value;
        }
    }
    let norm = mean.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm <= f32::EPSILON {
        return None;
    }
    for slot in &mut mean {
        *slot /= norm;
    }
    Some(mean)
}

/// Location suffix of a chapter inventory: it lives inside the chapter's
/// subtree but is its own identity - an inventory is not the chapter text.
pub const INVENTORY_SUFFIX: &str = ":inv";

impl Store {
    /// Import one document: each chapter's text becomes chunk atoms, every
    /// chunk is split into sentence atoms, and chapter/book inventory atoms
    /// link the tree. Re-importing the same document adds nothing.
    ///
    /// One transaction for the whole document: thousands of atoms commit
    /// once or not at all. An already open transaction is respected (the
    /// caller owns it), never nested.
    pub fn import_document(
        &mut self,
        doc_id: &str,
        chapters: &[(String, String)],
        context: &str,
        sensitivity: Sensitivity,
        max_tokens: usize,
        embedder: &dyn EmbeddingProvider,
    ) -> Result<DocumentImport> {
        let own_tx = !self.in_transaction();
        if own_tx {
            self.begin_bulk()?;
        }
        let outcome =
            self.import_rows(doc_id, chapters, context, sensitivity, max_tokens, embedder);
        match outcome {
            Ok(report) => {
                if own_tx {
                    self.commit_bulk()?;
                }
                Ok(report)
            }
            Err(error) => {
                if own_tx {
                    if let Err(rollback) = self.rollback_bulk() {
                        return Err(StoreError::Invalid(format!(
                            "import failed ({error}) and rollback failed ({rollback})"
                        )));
                    }
                }
                Err(error)
            }
        }
    }

    fn import_rows(
        &mut self,
        doc_id: &str,
        chapters: &[(String, String)],
        context: &str,
        sensitivity: Sensitivity,
        max_tokens: usize,
        embedder: &dyn EmbeddingProvider,
    ) -> Result<DocumentImport> {
        let mut report = DocumentImport::default();
        let mut chapter_ids: Vec<i64> = Vec::new();
        for (chapter, text) in chapters {
            let source = format!("doc:{doc_id}:{chapter}");
            let mut chunk_ids: Vec<i64> = Vec::new();
            let mut chapter_vectors: Vec<Vec<f32>> = Vec::new();
            for (seq, chunk) in split_text(text, max_tokens).into_iter().enumerate() {
                let embedding = embedder.embed(chunk);
                chapter_vectors.push(embedding.clone());
                let outcome = self.insert_atom(
                    &NewAtom {
                        kind: Kind::Document,
                        context: context.into(),
                        sensitivity,
                        content: chunk.to_string(),
                        level: 0,
                        occurred_at: None,
                        subject: None,
                        source: Some(source.clone()),
                        meta: Some(serde_json::json!({
                            "doc": doc_id,
                            "chapter": chapter,
                            "seq": seq,
                        })),
                        importance: None,
                        confidence: None,
                        sources: vec![],
                    },
                    Some(&embedding),
                )?;
                if outcome.reinforced {
                    report.reinforced += 1;
                } else {
                    report.chunks += 1;
                }
                chunk_ids.push(outcome.id);

                // Sentences are located by chapter + chunk, so a phrase that
                // repeats elsewhere in the book stays a separate place.
                for (sentence_seq, sentence) in split_sentences(chunk).into_iter().enumerate() {
                    let outcome = self.insert_atom(
                        &NewAtom {
                            kind: Kind::Document,
                            context: context.into(),
                            sensitivity,
                            content: sentence.to_string(),
                            level: 0,
                            occurred_at: None,
                            subject: None,
                            source: Some(format!("{source}:{seq}")),
                            meta: Some(serde_json::json!({
                                "doc": doc_id,
                                "chapter": chapter,
                                "seq": seq,
                                "sentence": sentence_seq,
                            })),
                            importance: None,
                            confidence: None,
                            sources: vec![],
                        },
                        None,
                    )?;
                    if outcome.reinforced {
                        report.reinforced += 1;
                    } else {
                        report.sentences += 1;
                    }
                }
            }

            // The chapter inventory ("опись") sits behind its chunks. Its
            // vector is the normalized centroid of the chunk vectors: the
            // chapter's whole meaning, not just its opening. Derived and
            // rebuildable from the chunks.
            let inventory = chapter_inventory(text);
            let inventory_embedding = centroid(&chapter_vectors);
            let outcome = self.insert_atom(
                &NewAtom {
                    kind: Kind::Document,
                    context: context.into(),
                    sensitivity,
                    content: inventory,
                    level: LEVEL_EXCHANGE,
                    occurred_at: None,
                    subject: None,
                    source: Some(format!("{source}{INVENTORY_SUFFIX}")),
                    meta: Some(serde_json::json!({
                        "doc": doc_id,
                        "chapter": chapter,
                        "inventory": true,
                    })),
                    importance: None,
                    confidence: None,
                    sources: chunk_ids,
                },
                inventory_embedding.as_deref(),
            )?;
            if outcome.reinforced {
                report.reinforced += 1;
            } else {
                report.chapters += 1;
            }
            chapter_ids.push(outcome.id);
        }

        let outcome = self.insert_atom(
            &NewAtom {
                kind: Kind::Document,
                context: context.into(),
                sensitivity,
                content: format!("doc:{doc_id}"),
                level: LEVEL_EPISODE,
                occurred_at: None,
                subject: None,
                source: Some(format!("doc:{doc_id}")),
                meta: Some(serde_json::json!({"doc": doc_id, "inventory": true})),
                importance: None,
                confidence: None,
                sources: chapter_ids,
            },
            None,
        )?;
        if outcome.reinforced {
            report.reinforced += 1;
        } else {
            report.books += 1;
        }
        Ok(report)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::embed::HashEmbedding;

    fn chapters() -> Vec<(String, String)> {
        vec![
            (
                "1:a".into(),
                "Первое предложение. Второе предложение про Париж.".into(),
            ),
            ("2:b".into(), "Первое предложение. Третье про Лондон.".into()),
        ]
    }

    #[test]
    fn centroid_is_the_normalized_mean() {
        let c = centroid(&[vec![1.0, 0.0], vec![1.0, 0.5]]).unwrap();
        let norm = (c[0] * c[0] + c[1] * c[1]).sqrt();
        assert!((norm - 1.0).abs() < 1e-6, "unit length");
        assert!(c[0] > c[1], "pulled toward the common direction");
        assert_eq!(centroid(&[]), None);
        assert_eq!(centroid(&[vec![0.0, 0.0]]), None, "no zero vectors");
    }

    #[test]
    fn import_builds_the_tree_and_is_idempotent() {
        let mut s = Store::open_in_memory().unwrap();
        let e = HashEmbedding::default();
        let report = s
            .import_document("book", &chapters(), "books", Sensitivity::Normal, 400, &e)
            .unwrap();
        assert_eq!(report.chapters, 2);
        assert_eq!(report.books, 1);
        assert!(report.chunks >= 1);
        assert!(report.sentences >= 4);
        assert_eq!(report.reinforced, 0);

        let again = s
            .import_document("book", &chapters(), "books", Sensitivity::Normal, 400, &e)
            .unwrap();
        assert_eq!(
            (again.chunks, again.sentences, again.chapters, again.books),
            (0, 0, 0, 0),
            "re-import duplicates nothing"
        );
        assert!(again.reinforced > 0);

        // The chapter inventory is linked to its chunks, the book to chapters.
        let atoms = s.list_atoms(100_000, 0).unwrap();
        let chapter = atoms
            .iter()
            .find(|a| {
                a.level == LEVEL_EXCHANGE
                    && a.meta
                        .as_ref()
                        .and_then(|m| m.get("chapter"))
                        .and_then(|c| c.as_str())
                        == Some("1:a")
            })
            .expect("chapter inventory");
        assert!(chapter.content.starts_with("Первое предложение"));
        assert!(!s.sources_of(chapter.id).unwrap().is_empty());
        // The inventory itself is searchable by meaning, not just by id.
        let hits = s.vector_search(&e.embed("Первое предложение"), 5).unwrap();
        assert!(
            hits.iter().any(|(id, _)| *id == chapter.id),
            "inventory must be a vector hit"
        );
        let book = atoms
            .iter()
            .find(|a| a.content == "doc:book")
            .expect("book inventory");
        assert_eq!(book.level, LEVEL_EPISODE);
        assert_eq!(s.sources_of(book.id).unwrap().len(), 2);
    }

    #[test]
    fn repeated_sentence_in_two_chapters_is_two_places() {
        let mut s = Store::open_in_memory().unwrap();
        let e = HashEmbedding::default();
        s.import_document("book", &chapters(), "books", Sensitivity::Normal, 400, &e)
            .unwrap();
        let repeats = s
            .list_atoms(100_000, 0)
            .unwrap()
            .into_iter()
            .filter(|a| a.content.trim() == "Первое предложение.")
            .count();
        assert_eq!(repeats, 2, "same phrase, different chapters = different atoms");
    }
}
