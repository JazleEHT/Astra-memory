//! Vector index seam.
//!
//! Retrieval talks to this trait, never to a concrete index. Today the only
//! implementation is the exact in-memory scan; an ANN index (HNSW) plugs in
//! later behind the same API, chosen by benchmark, not by taste.

use crate::embed::cosine;
use crate::store::Result;
use std::cmp::{Ordering, Reverse};
use std::collections::BinaryHeap;

/// Best-first nearest-neighbour index over atom embeddings.
///
/// Contract: [`VectorIndex::search`] returns at most `k` hits, nearest first,
/// and never drops a hit silently on error - errors are returned.
pub trait VectorIndex: Send + Sync {
    /// Insert or replace one vector.
    fn upsert(&mut self, id: i64, vector: Vec<f32>) -> Result<()>;

    /// Nearest neighbours of `query`, best first.
    fn search(&self, query: &[f32], k: usize) -> Result<Vec<(i64, f32)>>;

    /// Number of indexed vectors.
    fn len(&self) -> usize;

    /// True when search is approximate and may miss neighbours. Callers use
    /// this to add an exact rerank on top of the candidate set.
    fn approximate(&self) -> bool {
        false
    }

    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Persist pending writes. Exact indexes are in-memory snapshots of the
    /// database and have nothing to persist.
    fn flush(&mut self) -> Result<()> {
        Ok(())
    }
}

/// One scored vector, ordered so a min-heap keeps the worst hit on top.
/// "Better" means a higher score; on a tie the smaller id is better, matching
/// the full-sort order (score descending, id ascending).
#[derive(Debug, Clone, Copy, PartialEq)]
struct Scored {
    score: f32,
    id: i64,
}

impl Eq for Scored {}

impl Ord for Scored {
    fn cmp(&self, other: &Self) -> Ordering {
        self.score
            .total_cmp(&other.score)
            .then(other.id.cmp(&self.id))
    }
}

impl PartialOrd for Scored {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Below this many vectors, one thread beats the spawn overhead.
const PARALLEL_MIN_VECTORS: usize = 8_192;

/// Bounded top-k scan of one slice: O(n log k), no per-vector allocation.
fn topk(vectors: &[(i64, Vec<f32>)], query: &[f32], k: usize) -> BinaryHeap<Reverse<Scored>> {
    let mut heap: BinaryHeap<Reverse<Scored>> = BinaryHeap::with_capacity(k + 1);
    for (id, vector) in vectors {
        let score = cosine(query, vector);
        if score <= 0.0 {
            continue;
        }
        let item = Reverse(Scored { score, id: *id });
        if heap.len() < k {
            heap.push(item);
        } else if let Some(Reverse(worst)) = heap.peek() {
            if item.0 > *worst {
                heap.pop();
                heap.push(item);
            }
        }
    }
    heap
}

/// Merge one partial heap into the running top-k. `Scored` has a total order,
/// so the result is identical to a single-threaded scan.
fn merge_topk(
    merged: &mut BinaryHeap<Reverse<Scored>>,
    heap: BinaryHeap<Reverse<Scored>>,
    k: usize,
) {
    for item in heap {
        if merged.len() < k {
            merged.push(item);
        } else if let Some(Reverse(worst)) = merged.peek() {
            if item.0 > *worst {
                merged.pop();
                merged.push(item);
            }
        }
    }
}

/// Exact reordering of ANN candidates: the approximate index decides who is
/// a candidate, the true cosine decides the order and the cut to `k`.
/// Candidates without a stored vector are skipped, never guessed.
pub fn rerank(
    query: &[f32],
    candidates: &[(i64, f32)],
    vectors: &std::collections::HashMap<i64, Vec<f32>>,
    k: usize,
) -> Vec<(i64, f32)> {
    let mut exact: Vec<(i64, f32)> = candidates
        .iter()
        .filter_map(|(id, _)| vectors.get(id).map(|vector| (*id, cosine(query, vector))))
        .collect();
    exact.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(Ordering::Equal)
            .then(a.0.cmp(&b.0))
    });
    exact.truncate(k);
    exact
}

/// Exact brute-force index: the reference implementation and the default.
///
/// Vectors are kept sorted by id so upserts are deterministic and cheap to
/// find; search is a linear cosine scan, which is the fastest option at the
/// corpus sizes measured in `crates/memory-bench/reports/`.
#[derive(Default)]
pub struct ExactIndex {
    vectors: Vec<(i64, Vec<f32>)>,
}

impl ExactIndex {
    pub fn from_embeddings(mut embeddings: Vec<(i64, Vec<f32>)>) -> Self {
        embeddings.sort_by_key(|(id, _)| *id);
        Self {
            vectors: embeddings,
        }
    }
}

impl VectorIndex for ExactIndex {
    fn upsert(&mut self, id: i64, vector: Vec<f32>) -> Result<()> {
        match self.vectors.binary_search_by_key(&id, |(other, _)| *other) {
            Ok(pos) => self.vectors[pos].1 = vector,
            Err(pos) => self.vectors.insert(pos, (id, vector)),
        }
        Ok(())
    }

    fn search(&self, query: &[f32], k: usize) -> Result<Vec<(i64, f32)>> {
        if k == 0 {
            return Ok(Vec::new());
        }
        let threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);
        // Past a few thousand vectors the scan is memory-bandwidth bound and
        // splitting it over cores pays for the spawn; below that, one thread.
        let heap = if self.vectors.len() >= PARALLEL_MIN_VECTORS && threads > 1 {
            let chunk = self.vectors.len().div_ceil(threads);
            let mut merged: BinaryHeap<Reverse<Scored>> = BinaryHeap::with_capacity(k + 1);
            std::thread::scope(|scope| {
                let handles: Vec<_> = self
                    .vectors
                    .chunks(chunk)
                    .map(|part| scope.spawn(move || topk(part, query, k)))
                    .collect();
                for handle in handles {
                    merge_topk(&mut merged, handle.join().expect("search worker"), k);
                }
            });
            merged
        } else {
            topk(&self.vectors, query, k)
        };
        let mut out: Vec<(i64, f32)> = heap
            .into_iter()
            .map(|Reverse(scored)| (scored.id, scored.score))
            .collect();
        out.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(Ordering::Equal)
                .then(a.0.cmp(&b.0))
        });
        Ok(out)
    }

    fn len(&self) -> usize {
        self.vectors.len()
    }
}

/// HNSW index backed by `recern-vector`, a single-file embedded vector DB.
///
/// Built only with the `ann` feature: exact stays the default because it is
/// faster at the corpus sizes we measured, and ANN is an opt-in for growth.
/// The index is derived state - [`crate::Store::open_with_ann`] syncs it from
/// the atoms, which remain the source of truth.
#[cfg(feature = "ann")]
pub struct RecernIndex {
    db: recern_vector::Database,
    /// Search width (`ef_search`): bigger is more accurate and slower.
    ef: usize,
}

#[cfg(feature = "ann")]
impl RecernIndex {
    const COLLECTION: &'static str = "atoms";

    /// Open or create the index file. The collection is created on the first
    /// upsert, when the vector dimension is known.
    pub fn open(path: &std::path::Path, ef: usize) -> Result<Self> {
        let db = recern_vector::Database::open_or_create(path).map_err(ann_err)?;
        Ok(Self { db, ef })
    }

    /// Drop every indexed vector: the next upsert recreates the collection.
    pub fn reset(&mut self) -> Result<()> {
        if self.db.collection(Self::COLLECTION).is_ok() {
            self.db.drop_collection(Self::COLLECTION).map_err(ann_err)?;
        }
        Ok(())
    }
}

#[cfg(feature = "ann")]
fn ann_err(error: recern_vector::Error) -> crate::store::StoreError {
    crate::store::StoreError::Invalid(format!("ann: {error}"))
}

#[cfg(feature = "ann")]
impl VectorIndex for RecernIndex {
    fn upsert(&mut self, id: i64, vector: Vec<f32>) -> Result<()> {
        if self.db.collection(Self::COLLECTION).is_err() {
            self.db
                .create_collection(
                    Self::COLLECTION,
                    recern_vector::CollectionConfig::new(
                        vector.len(),
                        recern_vector::Metric::Cosine,
                    ),
                )
                .map_err(ann_err)?;
        }
        self.db
            .collection_mut(Self::COLLECTION)
            .map_err(ann_err)?
            .upsert(&id.to_string(), &vector, None)
            .map_err(ann_err)
    }

    fn search(&self, query: &[f32], k: usize) -> Result<Vec<(i64, f32)>> {
        let Ok(collection) = self.db.collection(Self::COLLECTION) else {
            return Ok(Vec::new());
        };
        let hits = collection
            .search(query, k, &recern_vector::SearchOptions::default().ef(self.ef))
            .map_err(ann_err)?;
        hits.iter()
            .map(|hit| {
                let id = hit
                    .id
                    .parse::<i64>()
                    .map_err(|e| crate::store::StoreError::Invalid(format!("ann id: {e}")))?;
                Ok((id, hit.distance))
            })
            .collect()
    }

    fn len(&self) -> usize {
        self.db
            .collection(Self::COLLECTION)
            .map(|collection| collection.len())
            .unwrap_or(0)
    }

    fn approximate(&self) -> bool {
        true
    }

    fn flush(&mut self) -> Result<()> {
        self.db.save().map_err(ann_err)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn upsert_replaces_and_search_orders_by_similarity() {
        let mut index = ExactIndex::default();
        index.upsert(1, vec![1.0, 0.0]).unwrap();
        index.upsert(2, vec![0.6, 0.8]).unwrap();
        index.upsert(1, vec![0.9, 0.1]).unwrap();
        assert_eq!(index.len(), 2);

        let hits = index.search(&[1.0, 0.0], 2).unwrap();
        assert_eq!(hits[0].0, 1);
        assert_eq!(hits[1].0, 2);
        assert!(hits[0].1 > hits[1].1);

        let one = index.search(&[0.0, 1.0], 1).unwrap();
        assert_eq!(one.len(), 1);
        assert_eq!(one[0].0, 2);
    }

    #[cfg(feature = "ann")]
    #[test]
    fn recern_index_roundtrips_and_persists() {
        let dir = std::env::temp_dir().join(format!("astra-ann-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("test.rvec");

        let mut index = RecernIndex::open(&path, 64).unwrap();
        for i in 0..10 {
            index
                .upsert(i, vec![i as f32 / 10.0, 1.0 - i as f32 / 10.0])
                .unwrap();
        }
        assert_eq!(index.len(), 10);
        let hits = index.search(&[0.9, 0.1], 3).unwrap();
        assert_eq!(hits[0].0, 9);
        index.flush().unwrap();

        drop(index);
        let reopened = RecernIndex::open(&path, 64).unwrap();
        assert_eq!(reopened.len(), 10);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn topk_matches_a_full_sort_with_ties() {
        let mut index = ExactIndex::default();
        for id in 0..50 {
            index.upsert(id, vec![(id % 5) as f32, 1.0]).unwrap();
        }
        let query = [1.0, 1.0];
        let got = index.search(&query, 7).unwrap();

        let mut all: Vec<(i64, f32)> = (0..50)
            .map(|id| (id, cosine(&query, &[(id % 5) as f32, 1.0])))
            .filter(|(_, score)| *score > 0.0)
            .collect();
        all.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap()
                .then(a.0.cmp(&b.0))
        });
        all.truncate(7);
        assert_eq!(got, all);
    }

    #[test]
    fn parallel_scan_matches_a_full_sort() {
        let mut index = ExactIndex::default();
        // Above PARALLEL_MIN_VECTORS so the threaded path runs; tiny dims keep
        // the test cheap.
        for id in 0..(PARALLEL_MIN_VECTORS as i64 + 500) {
            let vector = vec![(id % 7) as f32, 1.0, (id % 3) as f32, 0.5];
            index.upsert(id, vector).unwrap();
        }
        let query = [1.0, 1.0, 0.0, 0.0];
        let got = index.search(&query, 7).unwrap();

        let mut all: Vec<(i64, f32)> = (0..(PARALLEL_MIN_VECTORS as i64 + 500))
            .map(|id| {
                let vector = [(id % 7) as f32, 1.0, (id % 3) as f32, 0.5];
                (id, cosine(&query, &vector))
            })
            .filter(|(_, score)| *score > 0.0)
            .collect();
        all.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap().then(a.0.cmp(&b.0)));
        all.truncate(7);
        assert_eq!(got, all);
    }

    #[test]
    fn rerank_orders_candidates_by_exact_cosine() {
        let mut vectors = std::collections::HashMap::new();
        vectors.insert(1, vec![0.6, 0.8]);
        vectors.insert(2, vec![1.0, 0.0]);
        // Candidate 3 has no stored vector: skipped, never guessed.
        let candidates = [(1, 0.99), (2, 0.10), (3, 0.98)];
        let out = rerank(&[1.0, 0.0], &candidates, &vectors, 2);
        assert_eq!(out.len(), 2);
        assert_eq!(out[0].0, 2, "exact order wins over the approximate score");
        assert_eq!(out[1].0, 1);
        assert!(out[0].1 > out[1].1);
    }

    #[test]
    fn from_embeddings_keeps_everything_and_search_is_capped() {
        let index = ExactIndex::from_embeddings(vec![
            (5, vec![0.5, 0.5]),
            (3, vec![0.5, 0.5]),
        ]);
        assert_eq!(index.len(), 2);
        assert_eq!(index.search(&[0.5, 0.5], 10).unwrap().len(), 2);
    }
}
