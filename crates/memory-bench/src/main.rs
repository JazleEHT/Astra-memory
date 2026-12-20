//! Vector-database benchmark over the repository's EPUB corpus.
//!
//! Development surface only: this crate never ships and `memory-core` does
//! not depend on it. Every database adapter is behind a cargo feature so the
//! phone builds one database at a time.
//!
//! Run one adapter:
//!     cargo run --release -p memory-bench --features iqdb
//! or several:
//!     cargo run --release -p memory-bench --features sqlite-vec,vecdb,iqdb,recern
//!
//! The embedding is the deterministic hash embedder: this benchmark compares
//! indexes, not embedding quality, and every adapter receives identical
//! vectors.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

use clap::Parser;

use memory_core::document::split_text;
use memory_core::embed::{cosine, EmbeddingProvider, HashEmbedding};
use memory_core::epub::read_epub;
use memory_core::model::{Kind, NewAtom, Sensitivity};
use memory_core::vector::{ExactIndex, VectorIndex};
use memory_core::Store;

const DIM: usize = 512;
const MAX_TOKENS: usize = 400;
const K: usize = 10;
const QUERY_STRIDE: usize = 37;
const MAX_QUERIES: usize = 100;

#[derive(Parser)]
#[command(about = "Vector DB benchmark over the EPUB books in docs/")]
struct Args {
    /// Corpus directory with .epub and/or .txt files (default: docs/).
    #[arg(long)]
    corpus: Option<PathBuf>,
    /// Only this source: substring of its file stem, case-insensitive.
    #[arg(long)]
    book: Option<String>,
    /// Only this adapter: brute-force, exact, recern.
    #[arg(long)]
    db: Option<String>,
    /// Cap the number of queries.
    #[arg(long, default_value_t = MAX_QUERIES)]
    queries: usize,
    /// Repeat each measurement and report the median.
    #[arg(long, default_value_t = 1)]
    repeat: usize,
    /// ANN search width(s) for the recern adapter. Several comma-separated
    /// values are swept sequentially in one run, reusing a single ingest.
    #[arg(long, value_delimiter = ',')]
    ef: Vec<usize>,
    /// Append the markdown rows to this report file.
    #[arg(long)]
    out: Option<PathBuf>,
    /// Append the rows as JSONL to this baseline file.
    #[arg(long)]
    save: Option<PathBuf>,
    /// Compare against this baseline JSONL and print deltas.
    #[arg(long)]
    compare: Option<PathBuf>,
    /// Run the shelf-narrowing eval instead of the vector DB benchmark.
    #[arg(long)]
    facet_eval: bool,
    /// Run the chapter-first book eval instead of the vector DB benchmark.
    #[arg(long)]
    book_eval: bool,
}

/// One row as stored in a baseline file.
#[derive(serde::Serialize, serde::Deserialize)]
struct Entry {
    book: String,
    db: String,
    ingest_ms: u64,
    size_kb: u64,
    recall: f64,
    p50_us: u64,
    p95_us: u64,
}

/// A recall change smaller than this is noise.
const RECALL_EPSILON: f64 = 0.005;
/// Latency changes inside this ratio are noise on a phone.
const LATENCY_RATIO: f64 = 0.20;

/// Where rows go: stdout always, plus optional markdown and baseline files,
/// with an optional baseline to diff against.
struct Reporter {
    out: Option<PathBuf>,
    save: Option<PathBuf>,
    baseline: HashMap<(String, String), Entry>,
}

impl Reporter {
    fn new(args: &Args) -> std::io::Result<Self> {
        let baseline = match &args.compare {
            Some(path) => {
                let text = fs::read_to_string(path)?;
                let mut map = HashMap::new();
                for line in text.lines().filter(|line| !line.trim().is_empty()) {
                    let entry: Entry = serde_json::from_str(line).map_err(|error| {
                        std::io::Error::other(format!("baseline {path:?}: {error}"))
                    })?;
                    map.insert((entry.book.clone(), entry.db.clone()), entry);
                }
                map
            }
            None => HashMap::new(),
        };
        Ok(Self {
            out: args.out.clone(),
            save: args.save.clone(),
            baseline,
        })
    }

    fn emit(&self, book: &str, row: &Row) -> std::io::Result<()> {
        let entry = entry(book, row);
        let line = format!(
            "| {} | {} | {} | {} | {:.3} | {} | {} |",
            entry.book, entry.db, entry.ingest_ms, entry.size_kb, entry.recall,
            entry.p50_us, entry.p95_us
        );
        println!("{line}");
        if let Some(old) = self.baseline.get(&(entry.book.clone(), entry.db.clone())) {
            println!("{}", compare_line(old, &entry));
        }
        if let Some(path) = &self.out {
            let empty = fs::metadata(path).map(|m| m.len() == 0).unwrap_or(true);
            let mut file = fs::OpenOptions::new().create(true).append(true).open(path)?;
            if empty {
                writeln!(
                    file,
                    "| Book | DB | ingest ms | size KiB | recall@{K} | p50 µs | p95 µs |"
                )?;
                writeln!(file, "|---|---|---|---|---|---|---|")?;
            }
            writeln!(file, "{line}")?;
        }
        if let Some(path) = &self.save {
            let mut file = fs::OpenOptions::new().create(true).append(true).open(path)?;
            let json = serde_json::to_string(&entry).map_err(std::io::Error::other)?;
            writeln!(file, "{json}")?;
        }
        Ok(())
    }
}

/// One baseline entry from a measured row.
fn entry(book: &str, row: &Row) -> Entry {
    Entry {
        book: book.into(),
        db: row.db.clone(),
        ingest_ms: row.ingest_ms as u64,
        size_kb: row.size_kb,
        recall: row.recall,
        p50_us: row.p50_us as u64,
        p95_us: row.p95_us as u64,
    }
}

/// Human-readable delta with a verdict. Thresholds are named above.
fn compare_line(old: &Entry, new: &Entry) -> String {
    let recall_delta = new.recall - old.recall;
    let recall_verdict = if recall_delta < -RECALL_EPSILON {
        "worse"
    } else if recall_delta > RECALL_EPSILON {
        "better"
    } else {
        "same"
    };
    let ratio = |old: u64, new: u64| {
        if old == 0 {
            0.0
        } else {
            (new as f64 - old as f64) / old as f64
        }
    };
    let p95_delta = ratio(old.p95_us, new.p95_us);
    let p95_verdict = if p95_delta > LATENCY_RATIO {
        "worse"
    } else if p95_delta < -LATENCY_RATIO {
        "better"
    } else {
        "same"
    };
    format!(
        "  compare: recall {:.3} → {:.3} ({:+.3}) {} | p95 {} → {} µs ({:+.0}%) {}",
        old.recall, new.recall, recall_delta, recall_verdict,
        old.p95_us, new.p95_us, p95_delta * 100.0, p95_verdict
    )
}

#[derive(Clone)]
struct Chunk {
    id: u64,
    text: String,
    vector: Vec<f32>,
}

struct Query {
    vector: Vec<f32>,
    truth: Vec<u64>,
}

struct Row {
    db: String,
    ingest_ms: u128,
    size_kb: u64,
    recall: f64,
    p50_us: u128,
    p95_us: u128,
}

trait BenchDb: Sized {
    const NAME: &'static str;

    fn open(dir: &Path, ef: Option<usize>) -> Result<Self, String>;
    fn ingest(&mut self, chunks: &[Chunk]) -> Result<(), String>;
    fn search(&self, query: &[f32], k: usize) -> Result<Vec<u64>, String>;
    fn flush(&mut self) -> Result<(), String>;

    /// Change a search parameter between measurements, reusing the ingested
    /// data. Returns false when the adapter has no such knob. Only the
    /// recern sweep uses it today.
    #[cfg(feature = "recern")]
    fn tune(&mut self, _ef: Option<usize>) -> bool {
        false
    }

    /// Size of the stored database. File-backed adapters use the directory;
    /// in-memory indexes override this with what they actually hold.
    fn size_kb(&self, dir: &Path) -> u64 {
        dir_size(dir) / 1024
    }

    fn run(dir: &Path, chunks: &[Chunk], queries: &[Query], ef: Option<usize>) -> Result<Row, String> {
        if dir.exists() {
            fs::remove_dir_all(dir).map_err(|e| e.to_string())?;
        }
        fs::create_dir_all(dir).map_err(|e| e.to_string())?;

        let mut db = Self::open(dir, ef)?;
        let started = Instant::now();
        db.ingest(chunks)?;
        db.flush()?;
        let ingest_ms = started.elapsed().as_millis();
        let size_kb = db.size_kb(dir);
        let (recall, p50_us, p95_us) = measure(&db, queries)?;
        Ok(Row {
            db: Self::NAME.into(),
            ingest_ms,
            size_kb,
            recall,
            p50_us,
            p95_us,
        })
    }
}

/// Query-phase measurement: warm up, then recall and latency percentiles.
fn measure<D: BenchDb>(db: &D, queries: &[Query]) -> Result<(f64, u128, u128), String> {
    for q in queries.iter().take(5) {
        db.search(&q.vector, K)?;
    }
    let mut latencies: Vec<u128> = Vec::with_capacity(queries.len());
    let mut found = 0usize;
    for q in queries {
        let started = Instant::now();
        let got = db.search(&q.vector, K)?;
        latencies.push(started.elapsed().as_micros());
        found += got.iter().filter(|id| q.truth.contains(id)).count();
    }
    latencies.sort_unstable();
    let percentile =
        |p: f64| latencies[((latencies.len() as f64 - 1.0) * p).round() as usize];
    Ok((
        found as f64 / (queries.len() * K) as f64,
        percentile(0.5),
        percentile(0.95),
    ))
}

fn dir_size(path: &Path) -> u64 {
    let Ok(meta) = fs::metadata(path) else {
        return 0;
    };
    if meta.is_file() {
        return meta.len();
    }
    fs::read_dir(path)
        .map(|entries| entries.flatten().map(|e| dir_size(&e.path())).sum())
        .unwrap_or(0)
}

fn load_corpus(docs: &Path, book: Option<&str>) -> Vec<Chunk> {
    let embedder = HashEmbedding::new(DIM);
    let wanted = book.map(str::to_lowercase);
    let mut paths: Vec<PathBuf> = fs::read_dir(docs)
        .unwrap_or_else(|e| panic!("corpus {}: {e}", docs.display()))
        .flatten()
        .map(|e| e.path())
        .filter(|p| matches!(p.extension().and_then(|e| e.to_str()), Some("epub" | "txt")))
        .filter(|p| match &wanted {
            None => true,
            Some(w) => p
                .file_stem()
                .and_then(|s| s.to_str())
                .map(|s| s.to_lowercase().contains(w))
                .unwrap_or(false),
        })
        .collect();
    paths.sort();
    assert!(
        !paths.is_empty(),
        "no .epub/.txt matches {book:?} in {}",
        docs.display()
    );

    let mut chunks = Vec::new();
    for path in paths {
        let chapters: Vec<String> = match path.extension().and_then(|e| e.to_str()) {
            Some("epub") => {
                let bytes = fs::read(&path).unwrap();
                let book =
                    read_epub(&bytes).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
                book.chapters.into_iter().map(|c| c.text).collect()
            }
            _ => vec![fs::read_to_string(&path)
                .unwrap_or_else(|e| panic!("{}: {e}", path.display()))],
        };
        for chapter in chapters {
            for text in split_text(&chapter, MAX_TOKENS) {
                let vector = embedder.embed(text);
                chunks.push(Chunk {
                    id: chunks.len() as u64,
                    text: text.to_string(),
                    vector,
                });
            }
        }
    }
    chunks
}

fn make_queries(chunks: &[Chunk], max: usize) -> Vec<Query> {
    let embedder = HashEmbedding::new(DIM);
    chunks
        .iter()
        .step_by(QUERY_STRIDE)
        .take(max)
        .map(|chunk| {
            let cue: String = chunk.text.chars().take(160).collect();
            let vector = embedder.embed(&cue);
            let mut scored: Vec<(u64, f32)> = chunks
                .iter()
                .map(|other| (other.id, cosine(&other.vector, &vector)))
                .collect();
            scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            Query {
                vector,
                truth: scored.into_iter().take(K).map(|(id, _)| id).collect(),
            }
        })
        .collect()
}

fn baseline(chunks: &[Chunk], queries: &[Query]) -> Row {
    let mut latencies: Vec<u128> = Vec::with_capacity(queries.len());
    let mut found = 0usize;
    for query in queries {
        let started = Instant::now();
        let mut scored: Vec<(u64, f32)> = chunks
            .iter()
            .map(|chunk| (chunk.id, cosine(&chunk.vector, &query.vector)))
            .collect();
        scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        latencies.push(started.elapsed().as_micros());
        found += scored
            .iter()
            .take(K)
            .filter(|(id, _)| query.truth.contains(id))
            .count();
    }
    latencies.sort_unstable();
    let percentile = |p: f64| latencies[((latencies.len() as f64 - 1.0) * p).round() as usize];
    Row {
        db: "brute-force".into(),
        ingest_ms: 0,
        size_kb: (chunks.len() * DIM * 4) as u64 / 1024,
        recall: found as f64 / (queries.len() * K) as f64,
        p50_us: percentile(0.5),
        p95_us: percentile(0.95),
    }
}

/// Median of repeated measurements: one row out, no cherry-picking.
fn median(mut rows: Vec<Row>) -> Row {
    assert!(!rows.is_empty(), "median needs at least one row");
    if rows.len() == 1 {
        return rows.pop().expect("checked above");
    }
    let db = rows[0].db.clone();
    let mut ingest: Vec<u128> = rows.iter().map(|r| r.ingest_ms).collect();
    let mut size: Vec<u64> = rows.iter().map(|r| r.size_kb).collect();
    let mut recall: Vec<f64> = rows.iter().map(|r| r.recall).collect();
    let mut p50: Vec<u128> = rows.iter().map(|r| r.p50_us).collect();
    let mut p95: Vec<u128> = rows.iter().map(|r| r.p95_us).collect();
    ingest.sort_unstable();
    size.sort_unstable();
    recall.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    p50.sort_unstable();
    p95.sort_unstable();
    let mid = rows.len() / 2;
    Row {
        db,
        ingest_ms: ingest[mid],
        size_kb: size[mid],
        recall: recall[mid],
        p50_us: p50[mid],
        p95_us: p95[mid],
    }
}

fn report<D: BenchDb>(
    dir: &Path,
    chunks: &[Chunk],
    queries: &[Query],
    book: &str,
    reporter: &Reporter,
    repeat: usize,
    ef: Option<usize>,
) -> std::io::Result<()> {
    let rows = (0..repeat.max(1))
        .map(|_| {
            D::run(dir, chunks, queries, ef)
                .map_err(|error| std::io::Error::other(format!("{}: {error}", D::NAME)))
        })
        .collect::<std::io::Result<Vec<Row>>>()?;
    reporter.emit(book, &median(rows))
}

/// Run one adapter at several search widths, sequentially, reusing a single
/// ingest. Each variant is compared with the previous one, so the table shows
/// the direction of the trade-off, not just isolated numbers.
#[cfg(feature = "recern")]
fn report_sweep<D: BenchDb>(
    dir: &Path,
    chunks: &[Chunk],
    queries: &[Query],
    book: &str,
    reporter: &Reporter,
    repeat: usize,
    efs: &[Option<usize>],
) -> std::io::Result<()> {
    if dir.exists() {
        fs::remove_dir_all(dir)?;
    }
    fs::create_dir_all(dir)?;
    let mut db = D::open(dir, efs.first().copied().flatten()).map_err(std::io::Error::other)?;
    let started = Instant::now();
    db.ingest(chunks).map_err(std::io::Error::other)?;
    db.flush().map_err(std::io::Error::other)?;
    let ingest_ms = started.elapsed().as_millis();
    let size_kb = db.size_kb(dir);

    let mut previous: Option<Entry> = None;
    for (i, ef) in efs.iter().enumerate() {
        // The first width is the one the adapter was opened with.
        if i > 0 && !db.tune(*ef) {
            eprintln!("{}: cannot change ef, stopping the sweep", D::NAME);
            break;
        }
        let rows = (0..repeat.max(1))
            .map(|_| {
                let (recall, p50_us, p95_us) =
                    measure(&db, queries).map_err(std::io::Error::other)?;
                Ok(Row {
                    db: match ef {
                        Some(ef) => format!("{}-ef{ef}", D::NAME),
                        None => D::NAME.into(),
                    },
                    ingest_ms,
                    size_kb,
                    recall,
                    p50_us,
                    p95_us,
                })
            })
            .collect::<std::io::Result<Vec<Row>>>()?;
        let row = median(rows);
        reporter.emit(book, &row)?;
        let current = entry(book, &row);
        if let Some(old) = &previous {
            println!(
                "  {}",
                compare_line(old, &current).replacen("compare:", "vs previous:", 1)
            );
        }
        previous = Some(current);
    }
    Ok(())
}

/// Does shelf narrowing keep the answer?
///
/// Builds a memory from a sample of the corpus, assigns shelves, then for
/// queries drawn from each shelf measures how much the shelf candidate set
/// shrinks and how much of the exact top-k survives inside it. A shelf that
/// shrinks a lot but loses the truth is worse than no shelf.
fn facet_eval(docs: &Path) -> Result<(), Box<dyn std::error::Error>> {
    const SAMPLE: usize = 5_000;
    const QUERIES_PER_SHELF: usize = 5;
    const FACET_LIMIT: usize = 100_000;

    let all = load_corpus(docs, None);
    let stride = (all.len() / SAMPLE).max(1);
    let sample: Vec<&Chunk> = all.iter().step_by(stride).collect();
    let embedder = HashEmbedding::new(DIM);

    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/bench/facet-eval.db");
    for suffix in ["", "-wal", "-shm"] {
        let file = PathBuf::from(format!("{}{suffix}", path.display()));
        if file.exists() {
            fs::remove_file(file)?;
        }
    }
    let mut store = Store::open(&path)?;
    for chunk in &sample {
        let atom = NewAtom {
            kind: Kind::Document,
            context: "books".into(),
            sensitivity: Sensitivity::Normal,
            content: chunk.text.clone(),
            level: 0,
            occurred_at: None,
            subject: None,
            source: None,
            meta: None,
            importance: None,
            confidence: None,
            sources: vec![],
        };
        store.insert_atom(&atom, Some(&chunk.vector))?;
    }
    store.rebuild_facets()?;

    println!("# Shelf narrowing eval\n");
    println!("sample: {} chunks\n", sample.len());
    println!("| Shelf | Queries | Avg candidates | Reduction | Truth kept |");
    println!("|---|---|---|---|---|");

    let topics: Vec<_> = store
        .list_facets()?
        .into_iter()
        .filter(|facet| facet.kind == "topic")
        .collect();
    for topic in topics {
        let members = store.atoms_for_facets(&[topic.id], FACET_LIMIT)?;
        if members.is_empty() {
            continue;
        }
        let step = (members.len() / QUERIES_PER_SHELF).max(1);
        let mut queries = 0usize;
        let mut candidates = 0f64;
        let mut kept = 0f64;
        for atom_id in members.iter().step_by(step).take(QUERIES_PER_SHELF) {
            let Some(atom) = store.get_atom(*atom_id)? else {
                continue;
            };
            let cue: String = atom.content.chars().take(160).collect();
            let qv = embedder.embed(&cue);
            let truth: Vec<i64> = store
                .vector_search(&qv, K)?
                .into_iter()
                .map(|(id, _)| id)
                .collect();
            let query_facets = store.facets_in_text(&cue)?;
            let allowed = store.atoms_for_facets(&query_facets, FACET_LIMIT)?;
            candidates += allowed.len() as f64;
            kept += truth.iter().filter(|id| allowed.contains(id)).count() as f64
                / K as f64;
            queries += 1;
        }
        if queries == 0 {
            continue;
        }
        let avg_candidates = candidates / queries as f64;
        let reduction = 1.0 - avg_candidates / sample.len() as f64;
        println!(
            "| {} | {queries} | {avg_candidates:.0} | {:.1}% | {:.2} |",
            topic.name,
            reduction * 100.0,
            kept / queries as f64
        );
    }
    Ok(())
}

/// Lowercased alphanumeric tokens of a text, for the in-memory drill-down rank.
fn token_set(text: &str) -> HashSet<String> {
    text.to_lowercase()
        .split(|c: char| !c.is_alphanumeric())
        .filter(|t| !t.is_empty())
        .map(str::to_string)
        .collect()
}

/// Does the chapter-first hierarchy find the sentence without a vector per
/// sentence?
///
/// Imports the books through `Store::import_document` (chunks carry vectors,
/// sentences carry none), then for sampled sentences measures: is the owning
/// chapter among the vector top-k, and at what rank FTS returns the sentence
/// when the search is narrowed to that chapter.
fn book_eval(docs: &Path) -> Result<(), Box<dyn std::error::Error>> {
    const QUERIES: usize = 30;
    const FTS_DEPTH: usize = 50;

    let embedder = HashEmbedding::new(DIM);
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/bench/book-eval.db");
    for suffix in ["", "-wal", "-shm"] {
        let file = PathBuf::from(format!("{}{suffix}", path.display()));
        if file.exists() {
            fs::remove_file(file)?;
        }
    }
    let mut store = Store::open(&path)?;
    let mut epubs: Vec<PathBuf> = fs::read_dir(docs)?
        .flatten()
        .map(|entry| entry.path())
        .filter(|p| p.extension().and_then(|e| e.to_str()) == Some("epub"))
        .collect();
    epubs.sort();
    let mut corpus: Vec<(String, Vec<(String, String)>)> = Vec::new();
    let mut missing_spine: Vec<String> = Vec::new();
    for epub in &epubs {
        let bytes = fs::read(epub)?;
        let book = read_epub(&bytes)?;
        let doc_id = epub
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("doc")
            .to_string();
        for href in &book.missing {
            missing_spine.push(format!("{doc_id} / {href}"));
        }
        let chapters: Vec<(String, String)> = book
            .chapters
            .into_iter()
            .enumerate()
            .map(|(i, c)| (format!("{}:{}", i + 1, c.href), c.text))
            .collect();
        corpus.push((doc_id, chapters));
    }
    for (doc_id, chapters) in &corpus {
        store.import_document(
            doc_id,
            chapters,
            "books",
            Sensitivity::Normal,
            MAX_TOKENS,
            &embedder,
        )?;
    }

    let atoms = store.list_atoms(1_000_000, 0)?;
    let by_id: HashMap<i64, &memory_core::Atom> = atoms.iter().map(|a| (a.id, a)).collect();
    let is_sentence = |a: &memory_core::Atom| {
        a.level == 0 && a.meta.as_ref().and_then(|m| m.get("sentence")).is_some()
    };
    let sentences: Vec<&memory_core::Atom> = atoms.iter().filter(|a| is_sentence(a)).collect();
    let chunks = atoms
        .iter()
        .filter(|a| {
            a.level == 0
                && a.meta.as_ref().and_then(|m| m.get("inventory")).is_none()
                && !is_sentence(a)
        })
        .count();
    // Inventories are vectors too, keyed by the subtree they describe.
    let inventories: HashMap<&str, i64> = atoms
        .iter()
        .filter(|a| a.meta.as_ref().and_then(|m| m.get("inventory")).is_some())
        .filter_map(|a| {
            a.source
                .as_deref()
                .and_then(|s| s.strip_suffix(memory_core::import::INVENTORY_SUFFIX))
                .map(|chapter| (chapter, a.id))
        })
        .collect();

    // Integrity: do the stored chunks rebuild each chapter exactly, and does
    // any chapter look cut off mid-sentence?
    let mut anomalies: Vec<String> = Vec::new();
    for href in &missing_spine {
        anomalies.push(format!("{href}: spine item missing from the archive"));
    }
    for (doc_id, chapters) in &corpus {
        for (chapter, text) in chapters {
            let source = format!("doc:{doc_id}:{chapter}");
            let mut stored: Vec<(u64, String)> = atoms
                .iter()
                .filter(|a| {
                    a.source.as_deref() == Some(source.as_str())
                        && a.level == 0
                        && a.meta.as_ref().and_then(|m| m.get("sentence")).is_none()
                        && a.meta.as_ref().and_then(|m| m.get("inventory")).is_none()
                })
                .map(|a| {
                    let seq = a
                        .meta
                        .as_ref()
                        .and_then(|m| m.get("seq"))
                        .and_then(|s| s.as_u64())
                        .unwrap_or(0);
                    (seq, a.content.clone())
                })
                .collect();
            stored.sort_by_key(|(seq, _)| *seq);
            let rebuilt: String = stored.iter().map(|(_, c)| c.as_str()).collect();
            if rebuilt != *text {
                anomalies.push(format!(
                    "{doc_id} / {chapter}: chunks rebuild {} chars, source has {}",
                    rebuilt.chars().count(),
                    text.chars().count()
                ));
            }
            if stored.is_empty() && !text.trim().is_empty() {
                anomalies.push(format!("{doc_id} / {chapter}: no chunks stored"));
            }
            let tail = text.trim_end();
            let closed = tail.chars().next_back().map_or(true, |c| {
                matches!(
                    c,
                    '.' | '!' | '?' | '…' | '。' | '！' | '？' | '"' | '»' | ')' | ']'
                )
            });
            if !tail.is_empty() && !closed {
                let end: String = tail
                    .chars()
                    .rev()
                    .take(50)
                    .collect::<Vec<_>>()
                    .into_iter()
                    .rev()
                    .collect();
                anomalies.push(format!(
                    "{doc_id} / {chapter}: possible cut, chapter ends without punctuation: …{end}"
                ));
            }
        }
    }

    let step = (sentences.len() / QUERIES).max(1);
    let mut chapter_hits = 0usize;
    let mut inventory_hits = 0usize;
    let mut asked = 0usize;
    let mut ranks: Vec<usize> = Vec::new();
    let mut misses = 0usize;
    let mut drill_ranks: Vec<usize> = Vec::new();
    let mut drill_misses = 0usize;
    let mut vector_us: Vec<u128> = Vec::new();
    let mut fts_us: Vec<u128> = Vec::new();
    let mut fetch_us: Vec<u128> = Vec::new();
    let mut rank_us: Vec<u128> = Vec::new();
    let mut fetched = 0usize;
    // (bm25 margin top1/top2, chapter reached by bm25 alone, by vector)
    let mut early: Vec<(f64, bool, bool)> = Vec::new();
    // (vector top1/top2 margin, chapter reached) for the Brief thresholds.
    let mut calibration: Vec<(f64, bool)> = Vec::new();
    // Short user-style queries: (state, chapter reached, single hit).
    let mut brief_calibration: Vec<(&'static str, bool, bool)> = Vec::new();
    for target in sentences.iter().step_by(step).take(QUERIES) {
        let Some(source) = target.source.as_deref() else {
            continue;
        };
        let Some((chapter_source, _)) = source.rsplit_once(':') else {
            continue;
        };
        let prefix = format!("{chapter_source}:");
        let in_chapter = |id: &i64| {
            by_id
                .get(id)
                .and_then(|a| a.source.as_deref())
                .map_or(false, |s| s == chapter_source || s.starts_with(&prefix))
        };
        let query_tokens = token_set(&target.content);

        let started = Instant::now();
        let qv = embedder.embed(&target.content);
        let vector = store.vector_search(&qv, K)?;
        vector_us.push(started.elapsed().as_micros());

        // Variant A: bm25 ordering in SQL.
        let started = Instant::now();
        let scored = store.search_fts_scored(&target.content, FTS_DEPTH)?;
        fts_us.push(started.elapsed().as_micros());
        let fts: Vec<i64> = scored.iter().map(|(id, _)| *id).collect();

        // The drill-down: open the chapter by source range, rank in memory.
        let started = Instant::now();
        let chapter_texts = store.texts_in_source(&prefix, 10_000)?;
        fetch_us.push(started.elapsed().as_micros());
        fetched += chapter_texts.len();
        let started = Instant::now();
        let mut ranked: Vec<(usize, i64)> = chapter_texts
            .iter()
            .map(|(id, text)| {
                let lowered = text.to_lowercase();
                // Set semantics: a repeated token counts once, like the query.
                let mut seen: HashSet<&str> = HashSet::new();
                let overlap = lowered
                    .split(|c: char| !c.is_alphanumeric())
                    .filter(|t| !t.is_empty() && query_tokens.contains(*t) && seen.insert(t))
                    .count();
                (overlap, *id)
            })
            .collect();
        ranked.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
        rank_us.push(started.elapsed().as_micros());
        asked += 1;

        // Two variants of "did we reach the chapter", same vector result:
        // through its chunks, or through its own inventory vector.
        let chunk_hit = vector.iter().any(|(id, _)| in_chapter(id));
        let inventory_hit = inventories
            .get(chapter_source)
            .map_or(false, |inv| vector.iter().any(|(id, _)| id == inv));
        chapter_hits += chunk_hit as usize;
        inventory_hits += inventory_hit as usize;
        let vector_margin = match vector.as_slice() {
            [(_, first), (_, second), ..] => *first as f64 / (*second).max(1e-9) as f64,
            _ => 1.0,
        };
        calibration.push((vector_margin, chunk_hit));

        // A short user-style cue: the first content words of the sentence.
        let short_cue: String = target
            .content
            .split(|c: char| !c.is_alphanumeric())
            .filter(|token| token.chars().count() >= 3)
            .take(4)
            .collect::<Vec<_>>()
            .join(" ");
        if !short_cue.is_empty() {
            let short = store.vector_search(&embedder.embed(&short_cue), K)?;
            // Same rule as the product: margin only when there is a choice.
            let short_margin = match short.as_slice() {
                [(_, first), (_, second), ..] => *first as f64 / (*second).max(1e-9) as f64,
                _ => 1.0,
            };
            let state = if short_margin >= 1.2 {
                "assert"
            } else if short_margin >= 1.05 {
                "clarify"
            } else {
                "silent"
            };
            let reached = short.iter().any(|(id, _)| in_chapter(id));
            brief_calibration.push((state, reached, short.len() == 1));
        }

        // How much would an early exit lose? Margin = top1 / top2 score.
        let margin = match scored.as_slice() {
            [(_, first), (_, second), ..] => *first / second.max(1e-9),
            [(_, _)] => f64::INFINITY,
            [] => 0.0,
        };
        let bm25_hit = fts.iter().take(K).any(in_chapter);
        early.push((margin, bm25_hit, chunk_hit));

        match fts
            .iter()
            .filter(|id| in_chapter(id))
            .position(|id| *id == target.id)
        {
            Some(rank) => ranks.push(rank),
            None => misses += 1,
        }
        match ranked.iter().position(|(_, id)| *id == target.id) {
            Some(rank) => drill_ranks.push(rank),
            None => drill_misses += 1,
        }
    }
    let hit = |n: usize| {
        if asked == 0 {
            0.0
        } else {
            ranks.iter().filter(|r| **r < n).count() as f64 / asked as f64
        }
    };
    let drill_hit = |n: usize| {
        if asked == 0 {
            0.0
        } else {
            drill_ranks.iter().filter(|r| **r < n).count() as f64 / asked as f64
        }
    };
    let median_rank = if ranks.is_empty() {
        None
    } else {
        let mut sorted = ranks.clone();
        sorted.sort_unstable();
        Some(sorted[sorted.len() / 2])
    };
    let percentile = |values: &mut Vec<u128>, p: f64| {
        if values.is_empty() {
            return 0;
        }
        values.sort_unstable();
        values[((values.len() as f64 - 1.0) * p).round() as usize]
    };
    let vector_p50 = percentile(&mut vector_us, 0.5);
    let vector_p95 = percentile(&mut vector_us, 0.95);
    let fts_p50 = percentile(&mut fts_us, 0.5);
    let fts_p95 = percentile(&mut fts_us, 0.95);
    let fetch_p50 = percentile(&mut fetch_us, 0.5);
    let fetch_p95 = percentile(&mut fetch_us, 0.95);
    let rank_p50 = percentile(&mut rank_us, 0.5);
    let rank_p95 = percentile(&mut rank_us, 0.95);

    println!("# Book eval\n");
    println!(
        "books: {}, atoms: {}, chunks (vectors): {}, inventories (vectors): {}, \
         sentences: {} (no vectors of their own)\n",
        epubs.len(),
        atoms.len(),
        chunks,
        inventories.len(),
        sentences.len()
    );
    println!("| Metric | Value |");
    println!("|---|---|");
    println!("| queries | {asked} |");
    println!(
        "| chapter recall@{K} (chunks) | {:.3} |",
        chapter_hits as f64 / asked.max(1) as f64
    );
    println!(
        "| chapter recall@{K} (inventory) | {:.3} |",
        inventory_hits as f64 / asked.max(1) as f64
    );
    println!("| sentence hit@1 | {:.3} |", hit(1));
    println!("| sentence hit@5 | {:.3} |", hit(5));
    println!("| sentence hit@10 | {:.3} |", hit(10));
    println!("| sentence misses | {misses} |");
    match median_rank {
        Some(rank) => println!("| median rank in chapter | {rank} |"),
        None => println!("| median rank in chapter | - |"),
    }
    println!("| vector p50 / p95 µs | {vector_p50} / {vector_p95} |");
    println!("| fts bm25 p50 / p95 µs | {fts_p50} / {fts_p95} |");
    println!("| drill-down fetch p50 / p95 µs | {fetch_p50} / {fetch_p95} |");
    println!("| drill-down rank p50 / p95 µs | {rank_p50} / {rank_p95} |");
    println!(
        "| drill-down avg atoms per chapter | {:.0} |",
        fetched as f64 / asked.max(1) as f64
    );
    println!("| drill-down hit@1 | {:.3} |", drill_hit(1));
    println!("| drill-down misses | {drill_misses} |");

    println!("\n## Early exit (skip the vector scan when the bm25 margin is large)\n");
    println!("| margin ≥ | skipped | chapter recall | baseline recall |");
    println!("|---|---|---|---|");
    let baseline_recall = chapter_hits as f64 / asked.max(1) as f64;
    for threshold in [1.5, 2.0, 3.0, 5.0] {
        let skipped = early
            .iter()
            .filter(|(margin, _, _)| *margin >= threshold)
            .count();
        let reached = early
            .iter()
            .filter(|(margin, bm25, vector)| {
                if *margin >= threshold {
                    *bm25
                } else {
                    *vector
                }
            })
            .count();
        println!(
            "| {threshold} | {:.0}% | {:.3} | {:.3} |",
            skipped as f64 * 100.0 / asked.max(1) as f64,
            reached as f64 / asked.max(1) as f64,
            baseline_recall
        );
    }

    println!("\n## Confidence calibration (vector top1/top2 margin)\n");
    println!("| margin ≥ | queries | chapter precision |");
    println!("|---|---|---|");
    for threshold in [1.0, 1.05, 1.1, 1.2, 1.5] {
        let bucket: Vec<&(f64, bool)> = calibration
            .iter()
            .filter(|(margin, _)| *margin >= threshold)
            .collect();
        let precision = bucket.iter().filter(|(_, hit)| *hit).count() as f64
            / bucket.len().max(1) as f64;
        println!("| {threshold} | {} | {precision:.3} |", bucket.len());
    }

    println!("\n## Brief calibration on short queries\n");
    println!("| State | Queries | Chapter precision |");
    println!("|---|---|---|");
    let counts = |wanted: &str| {
        let rows: Vec<&(&str, bool, bool)> = brief_calibration
            .iter()
            .filter(|(state, _, _)| *state == wanted)
            .collect();
        (rows.len(), rows.iter().filter(|(_, hit, _)| *hit).count())
    };
    for name in ["assert", "clarify", "silent"] {
        let (n, hits) = counts(name);
        println!("| {name} | {n} | {:.3} |", hits as f64 / n.max(1) as f64);
    }
    let solo: Vec<&(&str, bool, bool)> = brief_calibration
        .iter()
        .filter(|(_, _, solo)| *solo)
        .collect();
    println!(
        "| single vector hit | {} | {:.3} |",
        solo.len(),
        solo.iter().filter(|(_, hit, _)| *hit).count() as f64 / solo.len().max(1) as f64
    );

    println!("\n## Integrity audit\n");
    println!(
        "{} chapters checked, {} anomalies",
        corpus.iter().map(|(_, chapters)| chapters.len()).sum::<usize>(),
        anomalies.len()
    );
    for anomaly in &anomalies {
        println!("- {anomaly}");
    }
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();
    let docs = args
        .corpus
        .clone()
        .unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("../../docs"));
    if args.facet_eval {
        return facet_eval(&docs);
    }
    if args.book_eval {
        return book_eval(&docs);
    }
    let chunks = load_corpus(&docs, args.book.as_deref());
    let queries = make_queries(&chunks, args.queries);
    let book = args.book.as_deref().unwrap_or("all");
    let reporter = Reporter::new(&args)?;

    if let Some(want) = args.db.as_deref() {
        if !DBS.contains(&want) {
            return Err(format!("unknown db '{want}'; enabled: {DBS:?}").into());
        }
    }
    let selected = |name: &str| args.db.as_deref().map_or(true, |want| want == name);

    println!("# Vector DB benchmark\n");
    println!(
        "corpus: {} chunks, dim {DIM}, {} queries, k={K}\n",
        chunks.len(),
        queries.len()
    );
    println!("| Book | DB | ingest ms | size KiB | recall@{K} | p50 µs | p95 µs |");
    println!("|---|---|---|---|---|---|---|");

    let repeat = args.repeat.max(1);
    if selected("brute-force") {
        let rows = (0..repeat).map(|_| baseline(&chunks, &queries)).collect();
        reporter.emit(book, &median(rows))?;
    }

    let bench = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/bench");
    if selected("exact") {
        report::<ExactDb>(
            &bench.join("exact"),
            &chunks,
            &queries,
            book,
            &reporter,
            repeat,
            args.ef.first().copied(),
        )?;
    }
    #[cfg(feature = "recern")]
    if selected("recern") {
        // One ingest, then every requested ef in order; each row is compared
        // with the one before it.
        let efs: Vec<Option<usize>> = if args.ef.is_empty() {
            vec![None]
        } else {
            args.ef.iter().copied().map(Some).collect()
        };
        report_sweep::<RecernDb>(
            &bench.join("recern"),
            &chunks,
            &queries,
            book,
            &reporter,
            repeat,
            &efs,
        )?;
    }
    Ok(())
}

/// Adapters compiled into this binary; `--db` must name one of them.
const DBS: &[&str] = &[
    "brute-force",
    "exact",
    #[cfg(feature = "recern")]
    "recern",
];

// ---- memory-core exact index -------------------------------------------

/// The product's default index, measured by the same harness as the
/// reference brute-force so an optimization is judged in-process, not
/// across runs on a busy phone.
struct ExactDb {
    index: ExactIndex,
}

impl BenchDb for ExactDb {
    const NAME: &'static str = "exact";

    fn open(_dir: &Path, _ef: Option<usize>) -> Result<Self, String> {
        Ok(Self {
            index: ExactIndex::default(),
        })
    }

    fn ingest(&mut self, chunks: &[Chunk]) -> Result<(), String> {
        for chunk in chunks {
            self.index
                .upsert(chunk.id as i64, chunk.vector.clone())
                .map_err(|e| e.to_string())?;
        }
        Ok(())
    }

    fn search(&self, query: &[f32], k: usize) -> Result<Vec<u64>, String> {
        let hits = self.index.search(query, k).map_err(|e| e.to_string())?;
        Ok(hits.into_iter().map(|(id, _)| id as u64).collect())
    }

    fn flush(&mut self) -> Result<(), String> {
        Ok(())
    }

    fn size_kb(&self, _dir: &Path) -> u64 {
        (self.index.len() * DIM * 4) as u64 / 1024
    }
}

// ---- recern-vector ------------------------------------------------------

#[cfg(feature = "recern")]
struct RecernDb {
    db: recern_vector::Database,
    ef: Option<usize>,
}

#[cfg(feature = "recern")]
impl BenchDb for RecernDb {
    const NAME: &'static str = "recern-vector";

    fn open(dir: &Path, ef: Option<usize>) -> Result<Self, String> {
        let db = recern_vector::Database::create(dir.join("chunks.rvec")).map_err(|e| e.to_string())?;
        Ok(Self { db, ef })
    }

    fn ingest(&mut self, chunks: &[Chunk]) -> Result<(), String> {
        let collection = self
            .db
            .create_collection(
                "chunks",
                recern_vector::CollectionConfig::new(DIM, recern_vector::Metric::Cosine),
            )
            .map_err(|e| e.to_string())?;
        let records = chunks
            .iter()
            .map(|chunk| (chunk.id.to_string(), chunk.vector.clone(), None));
        collection.upsert_many(records).map_err(|e| e.to_string())?;
        Ok(())
    }

    fn search(&self, query: &[f32], k: usize) -> Result<Vec<u64>, String> {
        let collection = self.db.collection("chunks").map_err(|e| e.to_string())?;
        let mut options = recern_vector::SearchOptions::default();
        if let Some(ef) = self.ef {
            options = options.ef(ef);
        }
        let hits = collection
            .search(query, k, &options)
            .map_err(|e| e.to_string())?;
        hits.iter()
            .map(|hit| hit.id.parse::<u64>().map_err(|e| e.to_string()))
            .collect()
    }

    fn flush(&mut self) -> Result<(), String> {
        self.db.save().map_err(|e| e.to_string())
    }

    fn tune(&mut self, ef: Option<usize>) -> bool {
        self.ef = ef;
        true
    }
}
