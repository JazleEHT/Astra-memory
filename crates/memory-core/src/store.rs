use crate::embed::{cosine, from_blob, to_blob};
use crate::model::*;
use crate::vector::{ExactIndex, VectorIndex};
use rusqlite::{params, Connection, OptionalExtension, Row};
use std::cell::{Ref, RefCell};
use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum StoreError {
    #[error("sqlite: {0}")]
    Sqlite(#[from] rusqlite::Error),
    #[error("json: {0}")]
    Json(#[from] serde_json::Error),
    #[error("invalid value: {0}")]
    Invalid(String),
    #[error("io: {0}")]
    Io(#[from] std::io::Error),
}

pub type Result<T> = std::result::Result<T, StoreError>;

/// One row of the consolidation audit log.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct ConsolidationRun {
    pub id: i64,
    pub ts: i64,
    pub groups: i64,
    pub created: i64,
    pub skipped: i64,
    pub tokens: i64,
    pub status: String,
}

pub fn now_millis() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0)
}

/// Injectable time source (epoch millis). Tests use a manually advanced clock
/// so "what happens after a year" is instant, deterministic and inspectable.
pub type Clock = std::sync::Arc<dyn Fn() -> i64 + Send + Sync>;

/// The real wall clock, used when no clock is injected.
pub fn system_clock() -> Clock {
    std::sync::Arc::new(now_millis)
}

const SCHEMA: &str = r#"
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS meta (
  key   TEXT PRIMARY KEY,
  value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS atoms (
  id           INTEGER PRIMARY KEY,
  kind         TEXT NOT NULL,
  context      TEXT NOT NULL DEFAULT 'default',
  sensitivity  TEXT NOT NULL DEFAULT 'normal',
  content      TEXT NOT NULL,
  level        INTEGER NOT NULL DEFAULT 0,
  occurred_at  INTEGER,
  subject      TEXT,
  source       TEXT,
  meta         TEXT,
  importance   REAL NOT NULL DEFAULT 0.5,
  confidence   REAL NOT NULL DEFAULT 0.8,
  novelty      REAL NOT NULL DEFAULT 0.5,
  lang         TEXT NOT NULL DEFAULT 'und',
  concept_id   INTEGER,
  created_at   INTEGER NOT NULL,
  updated_at   INTEGER NOT NULL,
  last_used_at INTEGER,
  use_count    INTEGER NOT NULL DEFAULT 0,
  content_hash TEXT NOT NULL,
  embedding    BLOB,
  dim          INTEGER,
  UNIQUE(content_hash, context)
);
CREATE INDEX IF NOT EXISTS atoms_context_idx ON atoms(context);
CREATE INDEX IF NOT EXISTS atoms_level_idx   ON atoms(level);
CREATE INDEX IF NOT EXISTS atoms_kind_idx    ON atoms(kind);

CREATE VIRTUAL TABLE IF NOT EXISTS atoms_fts USING fts5(content, tokenize='unicode61');

CREATE TRIGGER IF NOT EXISTS atoms_ai AFTER INSERT ON atoms BEGIN
  INSERT INTO atoms_fts(rowid, content) VALUES (new.id, new.content);
END;
CREATE TRIGGER IF NOT EXISTS atoms_ad AFTER DELETE ON atoms BEGIN
  DELETE FROM atoms_fts WHERE rowid = old.id;
END;
CREATE TRIGGER IF NOT EXISTS atoms_au AFTER UPDATE OF content ON atoms BEGIN
  UPDATE atoms_fts SET content = new.content WHERE rowid = new.id;
END;

CREATE TABLE IF NOT EXISTS atom_links (
  parent_id INTEGER NOT NULL REFERENCES atoms(id) ON DELETE CASCADE,
  child_id  INTEGER NOT NULL REFERENCES atoms(id) ON DELETE CASCADE,
  relation  TEXT NOT NULL DEFAULT 'summarizes',
  PRIMARY KEY (parent_id, child_id, relation)
);
CREATE INDEX IF NOT EXISTS atom_links_child_idx ON atom_links(child_id);

-- Entity graph: canonical nodes, their aliases, and which atoms mention them.
CREATE TABLE IF NOT EXISTS entities (
  id         INTEGER PRIMARY KEY,
  type       TEXT NOT NULL DEFAULT 'thing',
  name       TEXT NOT NULL,
  summary    TEXT,
  created_at INTEGER NOT NULL
);
CREATE UNIQUE INDEX IF NOT EXISTS entities_name_idx ON entities(type, name);
CREATE TABLE IF NOT EXISTS entity_aliases (
  entity_id INTEGER NOT NULL,
  alias     TEXT NOT NULL,
  PRIMARY KEY (entity_id, alias)
);
CREATE INDEX IF NOT EXISTS entity_aliases_alias_idx ON entity_aliases(alias);
CREATE TABLE IF NOT EXISTS entity_mentions (
  entity_id INTEGER NOT NULL,
  atom_id   INTEGER NOT NULL,
  PRIMARY KEY (entity_id, atom_id)
);
CREATE INDEX IF NOT EXISTS entity_mentions_atom_idx ON entity_mentions(atom_id);

-- Associative graph: directed weighted transitions between atoms.
-- Derived from the atoms themselves, fully rebuildable.
CREATE TABLE IF NOT EXISTS assoc_edges (
  src      INTEGER NOT NULL,
  dst      INTEGER NOT NULL,
  relation TEXT NOT NULL,
  count    INTEGER NOT NULL,
  PRIMARY KEY (src, dst, relation)
);
CREATE INDEX IF NOT EXISTS assoc_edges_dst_idx ON assoc_edges(dst);

-- Derived-state watermarks (how far the ANN index has consumed the atoms).
-- Losing this table is safe: the index is rebuilt from the atoms.
CREATE TABLE IF NOT EXISTS ann_state (
  key   TEXT PRIMARY KEY,
  value INTEGER NOT NULL
);

-- Library catalog: hierarchical shelves, their keywords, and what sits where.
CREATE TABLE IF NOT EXISTS facets (
  id     INTEGER PRIMARY KEY,
  parent INTEGER,
  name   TEXT NOT NULL,
  kind   TEXT NOT NULL DEFAULT 'topic'
);
CREATE UNIQUE INDEX IF NOT EXISTS facets_name_idx ON facets(IFNULL(parent, 0), name);
CREATE TABLE IF NOT EXISTS facet_terms (
  facet_id INTEGER NOT NULL,
  term     TEXT NOT NULL,
  PRIMARY KEY (facet_id, term)
);
CREATE TABLE IF NOT EXISTS atom_facets (
  atom_id    INTEGER NOT NULL,
  facet_id   INTEGER NOT NULL,
  confidence REAL NOT NULL DEFAULT 0.5,
  method     TEXT NOT NULL,
  PRIMARY KEY (atom_id, facet_id)
);
CREATE INDEX IF NOT EXISTS atom_facets_facet_idx ON atom_facets(facet_id);

-- Topic shelves that share atoms are related (math ~ physics ~ geometry).
-- Derived from atom_facets, rebuildable, weighted by shared atom count.
CREATE TABLE IF NOT EXISTS facet_links (
  src    INTEGER NOT NULL,
  dst    INTEGER NOT NULL,
  weight REAL NOT NULL,
  PRIMARY KEY (src, dst)
);

-- Preference weights as an append-only journal: the current weight of a
-- choice is the sum of its deltas, never a rewritten value.
CREATE TABLE IF NOT EXISTS preference_events (
  id      INTEGER PRIMARY KEY,
  subject TEXT NOT NULL,
  domain  TEXT NOT NULL,
  choice  TEXT NOT NULL,
  delta   REAL NOT NULL,
  ts      INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS preference_events_subject_idx
  ON preference_events(subject, domain);

CREATE TABLE IF NOT EXISTS episodes (
  id         INTEGER PRIMARY KEY,
  session    TEXT,
  started_at INTEGER NOT NULL,
  ended_at   INTEGER,
  summary    TEXT NOT NULL DEFAULT '',
  tokens     INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS atom_episodes (
  atom_id   INTEGER NOT NULL REFERENCES atoms(id) ON DELETE CASCADE,
  episode_id INTEGER NOT NULL REFERENCES episodes(id) ON DELETE CASCADE,
  PRIMARY KEY (atom_id, episode_id)
);

-- Voice identities (biometric): deliberately outside the atoms table so they
-- can never be recalled as ordinary memory. Embeddings only, no raw audio.
CREATE TABLE IF NOT EXISTS voices (
  id         INTEGER PRIMARY KEY,
  subject    TEXT NOT NULL,
  model      TEXT NOT NULL,
  dim        INTEGER NOT NULL,
  embedding  BLOB NOT NULL,
  samples    INTEGER NOT NULL DEFAULT 1,
  created_at INTEGER NOT NULL,
  updated_at INTEGER NOT NULL,
  UNIQUE(subject, model)
);

CREATE TABLE IF NOT EXISTS recall_log (
  id           INTEGER PRIMARY KEY,
  ts           INTEGER NOT NULL,
  query        TEXT NOT NULL,
  policy       TEXT NOT NULL,
  candidates   INTEGER NOT NULL,
  returned     INTEGER NOT NULL,
  tokens       INTEGER NOT NULL,
  latency_ms   INTEGER NOT NULL,
  returned_ids TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS usage_log (
  id         INTEGER PRIMARY KEY,
  ts         INTEGER NOT NULL,
  role       TEXT NOT NULL,
  provider   TEXT NOT NULL,
  model      TEXT NOT NULL,
  tokens_in  INTEGER NOT NULL,
  tokens_out INTEGER NOT NULL,
  purpose    TEXT
);

CREATE TABLE IF NOT EXISTS consolidation_log (
  id      INTEGER PRIMARY KEY,
  ts      INTEGER NOT NULL,
  groups  INTEGER NOT NULL,
  created INTEGER NOT NULL,
  skipped INTEGER NOT NULL,
  tokens  INTEGER NOT NULL,
  status  TEXT NOT NULL
);
"#;

/// Default top-level shelves. Terms are lowercase word-start prefixes so
/// Russian morphology resolves without a stemmer ("франц" matches "Франции").
/// They are defaults, not rules: a user can add, rename or delete shelves.
const DEFAULT_FACETS: &[(&str, &str, &[&str])] = &[
    ("books", "source", &[]),
    ("chats", "source", &[]),
    ("calls", "source", &[]),
    ("media", "source", &[]),
    (
        "geography",
        "topic",
        &["географ", "столиц", "город", "стран", "париж", "франц", "москв", "росси", "река"],
    ),
    (
        "math",
        "topic",
        &["матем", "теорем", "матриц", "вектор", "вероятн", "интеграл"],
    ),
    (
        "physics",
        "topic",
        &["физик", "квант", "энерги", "частиц", "гравитац"],
    ),
    (
        "programming",
        "topic",
        &["программ", "компил", "алгоритм", "функци", "баг", "rust", "sql"],
    ),
];

/// Two shelves sharing at least this many atoms become topic neighbours.
const MIN_SHARED_ATOMS: usize = 2;

/// Undirected associative neighbours: outgoing and incoming edges.
const ASSOC_NEIGHBORS_SQL: &str =
    "SELECT dst, count FROM assoc_edges WHERE src = ?1
     UNION ALL
     SELECT src, count FROM assoc_edges WHERE dst = ?1";

pub struct Store {
    conn: Connection,
    clock: Clock,
    /// Query-side vector index; exact today, ANN behind the same trait later.
    index: Box<dyn VectorIndex>,
    /// False until the exact index is built from the atoms on first use:
    /// opening a store for `stats` must not load every vector.
    index_ready: bool,
    /// Lazily built alias lookup, dropped whenever an alias is added.
    /// Derived from `entity_aliases`; never a source of truth.
    aliases: RefCell<Option<TermIndex>>,
    /// ANN candidates fetched per requested hit before the exact rerank.
    rerank_oversample: usize,
}

fn parse_err(idx: usize, value: &str) -> rusqlite::Error {
    rusqlite::Error::FromSqlConversionFailure(
        idx,
        rusqlite::types::Type::Text,
        format!("invalid value: {value}").into(),
    )
}

fn atom_from_row(row: &Row<'_>) -> rusqlite::Result<Atom> {
    let kind: String = row.get("kind")?;
    let sensitivity: String = row.get("sensitivity")?;
    let meta: Option<String> = row.get("meta")?;
    Ok(Atom {
        id: row.get("id")?,
        kind: Kind::parse(&kind).ok_or_else(|| parse_err(1, &kind))?,
        context: row.get("context")?,
        sensitivity: Sensitivity::parse(&sensitivity)
            .ok_or_else(|| parse_err(2, &sensitivity))?,
        content: row.get("content")?,
        level: row.get::<_, i64>("level")? as u8,
        occurred_at: row.get("occurred_at")?,
        subject: row.get("subject")?,
        source: row.get("source")?,
        meta: match meta {
            Some(s) => Some(serde_json::from_str(&s).map_err(|e| {
                rusqlite::Error::FromSqlConversionFailure(
                    6,
                    rusqlite::types::Type::Text,
                    Box::new(e),
                )
            })?),
            None => None,
        },
        importance: row.get("importance")?,
        confidence: row.get("confidence")?,
        novelty: row.get("novelty")?,
        lang: row.get("lang")?,
        concept_id: row.get("concept_id")?,
        created_at: row.get("created_at")?,
        updated_at: row.get("updated_at")?,
        last_used_at: row.get("last_used_at")?,
        use_count: row.get("use_count")?,
    })
}

/// Lowercase alias used for matching.
fn normalize_alias(s: &str) -> String {
    s.trim().to_lowercase()
}

/// Terms (entity aliases, shelf keywords) grouped by their first character,
/// so a text is only checked against terms that can possibly start in it.
/// Built once per bulk pass and reused for every text instead of rescanning
/// the table.
struct TermIndex {
    by_first: HashMap<char, Vec<(i64, String)>>,
}

impl TermIndex {
    fn build(pairs: impl IntoIterator<Item = (i64, String)>) -> Self {
        let mut by_first: HashMap<char, Vec<(i64, String)>> = HashMap::new();
        for (id, term) in pairs {
            if let Some(first) = term.chars().next() {
                by_first.entry(first).or_default().push((id, term));
            }
        }
        TermIndex { by_first }
    }

    /// Terms occurring in `text_lower` at a word start.
    fn matching<'a>(&'a self, text_lower: &'a str) -> impl Iterator<Item = (i64, &'a str)> + 'a {
        let mut seen = HashSet::new();
        text_lower
            .chars()
            .filter(move |c| seen.insert(*c))
            .flat_map(move |c| {
                self.by_first
                    .get(&c)
                    .into_iter()
                    .flatten()
                    .filter_map(move |(id, term)| {
                        alias_matches(text_lower, term).then_some((*id, term.as_str()))
                    })
            })
    }
}

/// Word-start substring match: "иван" matches "Иван" and "Ивана", but not
/// "диван". Suffixes are allowed on purpose (Russian morphology); the price
/// is that aliases should be a few characters long.
fn alias_matches(text_lower: &str, alias: &str) -> bool {
    if alias.chars().count() < 2 {
        return false;
    }
    let mut from = 0;
    while let Some(pos) = text_lower[from..].find(alias) {
        let at = from + pos;
        let boundary = text_lower[..at]
            .chars()
            .next_back()
            .map_or(true, |c| !c.is_alphanumeric());
        if boundary {
            return true;
        }
        from = at + alias.len();
    }
    false
}

/// Stable non-cryptographic 128-bit-ish hash for dedupe.
fn content_hash(text: &str) -> String {
    let normalized = text
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase();
    let a = fnv(normalized.as_bytes(), 0xcbf2_9ce4_8422_2325, 0x0000_0100_0000_01b3);
    let b = fnv(normalized.as_bytes(), 0x8422_2325_cbf2_9ce4, 0x0000_0100_0000_01b3);
    format!("{a:016x}{b:016x}")
}

/// Identity hash used for dedupe. Sensitivity is part of the identity:
/// identical text must never merge across visibility scopes, otherwise a
/// summary could end up linked to sources it is not allowed to represent.
/// Normal-sensitivity atoms keep the legacy content-only hash.
fn atom_hash(text: &str, sensitivity: Sensitivity) -> String {
    if sensitivity == Sensitivity::Normal {
        content_hash(text)
    } else {
        content_hash(&format!("{text}\u{1}{}", sensitivity.as_str()))
    }
}

/// Numeric view of a JSON value: numbers and numeric strings.
fn as_f64(v: &serde_json::Value) -> Option<f64> {
    match v {
        serde_json::Value::Number(n) => n.as_f64(),
        serde_json::Value::String(s) => s.parse().ok(),
        _ => None,
    }
}

fn fnv(bytes: &[u8], basis: u64, prime: u64) -> u64 {
    let mut hash = basis;
    for &b in bytes {
        hash ^= b as u64;
        hash = hash.wrapping_mul(prime);
    }
    hash
}

impl Store {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        Self::open_with_clock(path, system_clock())
    }

    /// Open a file with an injected clock (tests, simulations, replay).
    pub fn open_with_clock(path: impl AsRef<Path>, clock: Clock) -> Result<Self> {
        let conn = Connection::open(path)?;
        Self::from_conn(conn, clock)
    }

    /// Open a file with the ANN vector index synced from the atoms.
    ///
    /// The index file lives next to the database (`<db>.ann`) and is derived
    /// state: when its size disagrees with the store it is rebuilt from the
    /// atoms, so it can never be the only copy of anything.
    #[cfg(feature = "ann")]
    pub fn open_with_ann(
        path: impl AsRef<Path>,
        ef: usize,
        rerank_oversample: usize,
    ) -> Result<Self> {
        let path = path.as_ref();
        let conn = Connection::open(path)?;
        let mut store = Self {
            conn,
            clock: system_clock(),
            index: Box::new(ExactIndex::default()),
            index_ready: false,
            aliases: RefCell::new(None),
            rerank_oversample,
        };
        store.init()?;
        store.use_ann(path, ef)?;
        Ok(store)
    }

    /// Open a file with the best index for its size: exact below `min_atoms`
    /// (measured faster on small collections), ANN above it.
    #[cfg(feature = "ann")]
    pub fn open_auto(
        path: impl AsRef<Path>,
        ef: usize,
        rerank_oversample: usize,
        min_atoms: usize,
    ) -> Result<Self> {
        let path = path.as_ref();
        let conn = Connection::open(path)?;
        let mut store = Self {
            conn,
            clock: system_clock(),
            index: Box::new(ExactIndex::default()),
            index_ready: false,
            aliases: RefCell::new(None),
            rerank_oversample,
        };
        store.init()?;
        if store.embedding_count()? >= min_atoms {
            store.use_ann(path, ef)?;
        }
        // Below the threshold the exact index stays lazy: built on first use.
        Ok(store)
    }

    /// Build or sync the ANN index from the atoms and install it.
    ///
    /// The index is derived state: `ann_state` records which atom id it has
    /// consumed. Newer atoms are appended incrementally (upserts are
    /// idempotent); only a file that lost already-covered entries is rebuilt.
    /// Atoms themselves are never touched either way.
    #[cfg(feature = "ann")]
    fn use_ann(&mut self, path: &Path, ef: usize) -> Result<()> {
        let ann_path = std::path::PathBuf::from(format!("{}.ann", path.display()));
        let mut index = crate::vector::RecernIndex::open(&ann_path, ef)?;
        let watermark = self.ann_watermark()?;
        let covered: i64 = self.conn.query_row(
            "SELECT COUNT(*) FROM atoms WHERE embedding IS NOT NULL AND id <= ?1",
            params![watermark],
            |r| r.get(0),
        )?;
        if (index.len() as i64) < covered {
            // The file lost entries the watermark says it had: rebuild it.
            index.reset()?;
            for (id, vector) in self.all_embeddings()? {
                index.upsert(id, vector)?;
            }
            index.flush()?;
            self.set_ann_watermark(self.max_embedding_id()?)?;
        } else {
            // At least everything covered is present: (re)index what is new,
            // which also heals a watermark that lagged behind the file.
            let fresh = self.embeddings_after(watermark)?;
            let max_id = fresh.last().map(|(id, _)| *id);
            if let Some(max_id) = max_id {
                for (id, vector) in fresh {
                    index.upsert(id, vector)?;
                }
                index.flush()?;
                self.set_ann_watermark(max_id)?;
            }
        }
        self.index = Box::new(index);
        self.index_ready = true;
        Ok(())
    }

    #[cfg(feature = "ann")]
    fn ann_watermark(&self) -> Result<i64> {
        Ok(self
            .conn
            .query_row(
                "SELECT value FROM ann_state WHERE key = 'last_atom_id'",
                [],
                |r| r.get(0),
            )
            .optional()?
            .unwrap_or(0))
    }

    #[cfg(feature = "ann")]
    fn set_ann_watermark(&mut self, id: i64) -> Result<()> {
        self.conn.execute(
            "INSERT OR REPLACE INTO ann_state(key, value) VALUES ('last_atom_id', ?1)",
            params![id],
        )?;
        Ok(())
    }

    #[cfg(feature = "ann")]
    fn embeddings_after(&self, id: i64) -> Result<Vec<(i64, Vec<f32>)>> {
        let mut stmt = self.conn.prepare(
            "SELECT id, embedding FROM atoms
              WHERE embedding IS NOT NULL AND id > ?1 ORDER BY id",
        )?;
        let rows = stmt.query_map(params![id], |r| {
            Ok((r.get::<_, i64>(0)?, from_blob(&r.get::<_, Vec<u8>>(1)?)))
        })?;
        Ok(rows.collect::<rusqlite::Result<Vec<_>>>()?)
    }

    #[cfg(feature = "ann")]
    fn max_embedding_id(&self) -> Result<i64> {
        Ok(self.conn.query_row(
            "SELECT COALESCE(MAX(id), 0) FROM atoms WHERE embedding IS NOT NULL",
            [],
            |r| r.get(0),
        )?)
    }

    /// Number of stored embeddings, without loading them.
    pub fn embedding_count(&self) -> Result<usize> {
        let n: i64 = self.conn.query_row(
            "SELECT COUNT(*) FROM atoms WHERE embedding IS NOT NULL",
            [],
            |r| r.get(0),
        )?;
        Ok(n as usize)
    }

    /// Test-only: an in-memory store never ships in the binaries.
    #[cfg(test)]
    pub fn open_in_memory() -> Result<Self> {
        Self::open_in_memory_with_clock(system_clock())
    }

    /// In-memory store with an injected clock.
    #[cfg(test)]
    pub fn open_in_memory_with_clock(clock: Clock) -> Result<Self> {
        let conn = Connection::open_in_memory()?;
        Self::from_conn(conn, clock)
    }

    fn from_conn(conn: Connection, clock: Clock) -> Result<Self> {
        conn.execute_batch("PRAGMA journal_mode = WAL; PRAGMA synchronous = NORMAL;")?;
        let mut store = Self {
            conn,
            clock,
            index: Box::new(ExactIndex::default()),
            index_ready: false,
            aliases: RefCell::new(None),
            rerank_oversample: 4,
        };
        store.init()?;
        Ok(store)
    }

    /// Current time according to this store's clock.
    pub fn now(&self) -> i64 {
        (self.clock)()
    }

    pub fn init(&mut self) -> Result<()> {
        self.conn.execute_batch(SCHEMA)?;
        self.conn.execute(
            "INSERT OR IGNORE INTO meta(key, value) VALUES('schema_version', '2')",
            [],
        )?;
        self.migrate()?;
        self.seed_facets()?;
        Ok(())
    }

    /// Insert the default shelves if they are absent. Idempotent.
    fn seed_facets(&mut self) -> Result<()> {
        for (name, kind, terms) in DEFAULT_FACETS {
            let id = self.upsert_facet(None, name, kind)?;
            for term in *terms {
                self.add_facet_term(id, term)?;
            }
        }
        Ok(())
    }

    /// Forward-only, non-destructive migrations for existing files.
    fn migrate(&mut self) -> Result<()> {
        let mut statements = Vec::new();
        if !self.column_exists("atoms", "occurred_at")? {
            statements.push("ALTER TABLE atoms ADD COLUMN occurred_at INTEGER");
        }
        if !self.column_exists("atoms", "subject")? {
            statements.push("ALTER TABLE atoms ADD COLUMN subject TEXT");
        }
        if !self.column_exists("atoms", "novelty")? {
            statements.push("ALTER TABLE atoms ADD COLUMN novelty REAL NOT NULL DEFAULT 0.5");
        }
        if !self.column_exists("atoms", "lang")? {
            statements.push("ALTER TABLE atoms ADD COLUMN lang TEXT NOT NULL DEFAULT 'und'");
        }
        if !self.column_exists("atoms", "concept_id")? {
            statements.push("ALTER TABLE atoms ADD COLUMN concept_id INTEGER");
        }
        for sql in statements {
            self.conn.execute(sql, [])?;
        }
        // Index after the column is guaranteed to exist (fresh or migrated).
        self.conn
            .execute("CREATE INDEX IF NOT EXISTS atoms_subject_idx ON atoms(subject)", [])?;
        self.conn.execute(
            "CREATE INDEX IF NOT EXISTS atoms_concept_idx ON atoms(concept_id)",
            [],
        )?;
        // Range scans on source back subtree search (chapter drill-down).
        self.conn.execute(
            "CREATE INDEX IF NOT EXISTS atoms_source_idx ON atoms(source)",
            [],
        )?;
        Ok(())
    }

    fn column_exists(&self, table: &str, column: &str) -> Result<bool> {
        let mut stmt = self.conn.prepare(&format!("PRAGMA table_info({table})"))?;
        let names = stmt.query_map([], |r| r.get::<_, String>(1))?;
        for name in names {
            if name? == column {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// Bump usage counters for atoms actually delivered to the agent.
    /// Ranking reads these; nothing is ever deleted because of them.
    pub fn mark_used(&mut self, ids: &[i64]) -> Result<()> {
        let now = self.now();
        for chunk in ids.chunks(900) {
            let placeholders = vec!["?"; chunk.len()].join(",");
            let sql = format!(
                "UPDATE atoms SET use_count = use_count + 1, last_used_at = ?
                  WHERE id IN ({placeholders})"
            );
            let mut values: Vec<i64> = vec![now];
            values.extend(chunk);
            self.conn
                .execute(&sql, rusqlite::params_from_iter(values.iter()))?;
        }
        Ok(())
    }

    /// True when a transaction is already open (bulk import or explicit).
    pub fn in_transaction(&self) -> bool {
        !self.conn.is_autocommit()
    }

    /// Open one explicit transaction for bulk writes (imports).
    pub fn begin_bulk(&self) -> Result<()> {
        self.conn.execute_batch("BEGIN")?;
        Ok(())
    }

    pub fn commit_bulk(&self) -> Result<()> {
        self.conn.execute_batch("COMMIT")?;
        Ok(())
    }

    pub fn rollback_bulk(&self) -> Result<()> {
        self.conn.execute_batch("ROLLBACK")?;
        Ok(())
    }

    /// Existing atom with this identity hash in the context.
    fn find_duplicate(&self, hash: &str, context: &str, sensitivity: Sensitivity) -> Result<Option<i64>> {
        Ok(self
            .conn
            .query_row(
                "SELECT id FROM atoms
                  WHERE content_hash = ?1 AND context = ?2 AND sensitivity = ?3",
                params![hash, context, sensitivity.as_str()],
                |r| r.get(0),
            )
            .optional()?)
    }

    /// Rows written before source was part of a document's identity: the
    /// content-only hash still dedupes within the same chapter.
    fn find_legacy(
        &self,
        hash: &str,
        context: &str,
        sensitivity: Sensitivity,
        source: Option<&str>,
    ) -> Result<Option<i64>> {
        let existing = if let Some(source) = source {
            self.conn
                .query_row(
                    "SELECT id FROM atoms
                      WHERE content_hash = ?1 AND context = ?2 AND sensitivity = ?3
                        AND source IS ?4",
                    params![hash, context, sensitivity.as_str(), source],
                    |r| r.get(0),
                )
                .optional()?
        } else {
            self.conn
                .query_row(
                    "SELECT id FROM atoms
                      WHERE content_hash = ?1 AND context = ?2 AND sensitivity = ?3",
                    params![hash, context, sensitivity.as_str()],
                    |r| r.get(0),
                )
                .optional()?
        };
        Ok(existing)
    }

    /// Write one atom. Identical content in the same context *and sensitivity*
    /// is never duplicated: the existing atom is reinforced instead (content
    /// untouched).
    pub fn insert_atom(&mut self, new: &NewAtom, embedding: Option<&[f32]>) -> Result<InsertOutcome> {
        let now = self.now();
        let base = atom_hash(&new.content, new.sensitivity);
        let legacy = content_hash(&new.content);
        // Documents add `source` to their identity: the same sentence in two
        // chapters is two places in the library, not a duplicate. The unique
        // (content_hash, context) index enforces this in the schema too.
        let hash = match (new.kind == Kind::Document, new.source.as_deref()) {
            (true, Some(source)) => content_hash(&format!("{base}\u{1}{source}")),
            _ => base,
        };
        let existing = self.find_duplicate(&hash, &new.context, new.sensitivity)?;
        // Rows written before sensitivity/source were part of the identity
        // still dedupe correctly.
        let existing = match existing {
            Some(id) => Some(id),
            None if hash != legacy => self.find_legacy(
                &legacy,
                &new.context,
                new.sensitivity,
                if new.kind == Kind::Document {
                    new.source.as_deref()
                } else {
                    None
                },
            )?,
            None => None,
        };

        if let Some(id) = existing {
            self.conn.execute(
                "UPDATE atoms
                    SET use_count = use_count + 1,
                        importance = MIN(1.0, importance + 0.03),
                        updated_at = ?2
                  WHERE id = ?1",
                params![id, now],
            )?;
            for src in &new.sources {
                self.link(*src, id, "summarizes")?;
            }
            return Ok(InsertOutcome {
                id,
                reinforced: true,
            });
        }

        let importance = new.importance.unwrap_or_else(|| new.kind.base_importance());
        let meta_json = match &new.meta {
            Some(v) => Some(serde_json::to_string(v)?),
            None => None,
        };
        let blob = embedding.map(to_blob);
        let dim = embedding.map(|e| e.len() as i64);
        let lang = crate::lang::detect(&new.content);
        self.conn.execute(
            "INSERT INTO atoms
               (kind, context, sensitivity, content, level, occurred_at, subject, source, meta,
                importance, confidence, created_at, updated_at, content_hash, embedding, dim, lang)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?12, ?13, ?14, ?15, ?16)",
            params![
                new.kind.as_str(),
                new.context,
                new.sensitivity.as_str(),
                new.content,
                new.level as i64,
                new.occurred_at,
                new.subject,
                new.source,
                meta_json,
                importance,
                new.confidence.unwrap_or(0.8),
                now,
                hash,
                blob,
                dim,
                lang,
            ],
        )?;
        let id = self.conn.last_insert_rowid();
        if let Some(vector) = embedding {
            // A lazy index is built from the atoms later and will see this
            // row; an already loaded index must be kept in sync now.
            if self.index_ready {
                self.index.upsert(id, vector.to_vec())?;
            }
        }
        for src in &new.sources {
            self.link(*src, id, "summarizes")?;
        }
        self.index_mentions(id, &new.content)?;
        Ok(InsertOutcome {
            id,
            reinforced: false,
        })
    }

    /// Create one directed edge. Returns `true` when it was new.
    pub fn link(&mut self, child_id: i64, parent_id: i64, relation: &str) -> Result<bool> {
        let mut stmt = self.conn.prepare_cached(
            "INSERT OR IGNORE INTO atom_links(parent_id, child_id, relation)
             VALUES (?1, ?2, ?3)",
        )?;
        Ok(stmt.execute(params![parent_id, child_id, relation])? > 0)
    }

    pub fn sources_of(&self, parent_id: i64) -> Result<Vec<i64>> {
        let mut stmt = self
            .conn
            .prepare_cached("SELECT child_id FROM atom_links WHERE parent_id = ?1")?;
        let rows = stmt.query_map(params![parent_id], |r| r.get(0))?;
        Ok(rows.collect::<rusqlite::Result<Vec<i64>>>()?)
    }

    pub fn parents_of(&self, child_id: i64) -> Result<Vec<i64>> {
        let mut stmt = self
            .conn
            .prepare_cached("SELECT parent_id FROM atom_links WHERE child_id = ?1")?;
        let rows = stmt.query_map(params![child_id], |r| r.get(0))?;
        Ok(rows.collect::<rusqlite::Result<Vec<i64>>>()?)
    }

    /// Undirected view of the memory graph: every linked atom with the
    /// relation that connects it, in both directions.
    pub fn neighbors(&self, id: i64) -> Result<Vec<(i64, String)>> {
        let mut out: Vec<(i64, String)> = Vec::new();
        let mut stmt = self
            .conn
            .prepare_cached("SELECT parent_id, relation FROM atom_links WHERE child_id = ?1")?;
        let rows = stmt.query_map(params![id], |r| Ok((r.get(0)?, r.get(1)?)))?;
        out.extend(rows.collect::<rusqlite::Result<Vec<_>>>()?);
        let mut stmt = self
            .conn
            .prepare_cached("SELECT child_id, relation FROM atom_links WHERE parent_id = ?1")?;
        let rows = stmt.query_map(params![id], |r| Ok((r.get(0)?, r.get(1)?)))?;
        out.extend(rows.collect::<rusqlite::Result<Vec<_>>>()?);
        out.sort();
        out.dedup();
        Ok(out)
    }

    /// Join one atom to its `k` nearest atoms in embedding space with
    /// `similar` edges. Explicit, never automatic: bulk ingest stays linear,
    /// and the graph is an index that can be rebuilt at any time.
    pub fn link_similar(&mut self, id: i64, k: usize, threshold: f32) -> Result<usize> {
        let all = self.all_embeddings()?;
        let Some((_, target)) = all.iter().find(|(other, _)| *other == id) else {
            return Ok(0);
        };
        let mut scored: Vec<(i64, f32)> = all
            .iter()
            .filter(|(other, _)| *other != id)
            .map(|(other, e)| (*other, cosine(target, e)))
            .filter(|(_, s)| *s >= threshold)
            .collect();
        scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        scored.truncate(k);
        let n = scored.len();
        for (other, _) in scored {
            // One canonical direction: smaller id is the parent.
            let (parent, child) = if other < id { (other, id) } else { (id, other) };
            self.link(child, parent, "similar")?;
        }
        Ok(n)
    }

    /// Classify living atoms by novelty in one pass over the embeddings.
    ///
    /// `novelty = 1 − max cosine` to a neighbour in the same context, and the
    /// closest neighbour gets a typed edge (`same_as` / `refines` / `similar`).
    /// Static documents and derived summaries are skipped: they never change
    /// or carry no new information. O(n²) over living atoms only, explicit
    /// maintenance command.
    pub fn classify(
        &mut self,
        k: usize,
        similar: f32,
        refines: f32,
        same_as: f32,
    ) -> Result<ClassifyReport> {
        let mut stmt = self.conn.prepare(
            "SELECT id, context, kind, embedding FROM atoms
              WHERE embedding IS NOT NULL ORDER BY id",
        )?;
        let rows = stmt.query_map([], |r| {
            Ok((
                r.get::<_, i64>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, String>(2)?,
                r.get::<_, Vec<u8>>(3)?,
            ))
        })?;
        let mut items: Vec<(i64, String, Kind, Vec<f32>)> = Vec::new();
        for row in rows {
            let (id, context, kind, blob) = row?;
            let kind = Kind::parse(&kind).ok_or_else(|| {
                StoreError::Invalid(format!("atom {id}: unknown kind {kind}"))
            })?;
            items.push((id, context, kind, from_blob(&blob)));
        }
        drop(stmt);

        // Only living memory is compared: books and summaries are static.
        let living: Vec<&(i64, String, Kind, Vec<f32>)> = items
            .iter()
            .filter(|(_, _, kind, _)| kind.is_novelty_classified())
            .collect();

        let mut report = ClassifyReport::default();
        let mut similar_pairs: HashSet<(i64, i64)> = HashSet::new();
        // Compute first, write once: the O(n²) pass produces rows, and only
        // the final transaction touches the database.
        let mut novelty_updates: Vec<(i64, f64)> = Vec::new();
        let mut link_requests: Vec<(i64, i64, &'static str)> = Vec::new();
        // Compare only inside one context, like the concept pass.
        let mut by_context: HashMap<&str, Vec<usize>> = HashMap::new();
        for (i, (_, context, _, _)) in living.iter().enumerate() {
            by_context.entry(context.as_str()).or_default().push(i);
        }
        for (i, (id, context, _, vector)) in living.iter().enumerate() {
            let mut scored: Vec<(i64, f32)> = by_context[context.as_str()]
                .iter()
                .filter(|j| **j != i)
                .map(|j| (living[*j].0, cosine(vector, &living[*j].3)))
                .collect();
            scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

            let best = scored.first().map(|(_, score)| *score).unwrap_or(0.0);
            novelty_updates.push((*id, 1.0 - best as f64));
            report.classified += 1;

            if let Some(&(other, score)) = scored.first() {
                let (parent, child) = if *id < other { (*id, other) } else { (other, *id) };
                let relation = if score >= same_as {
                    Some("same_as")
                } else if score >= refines {
                    Some("refines")
                } else if score >= similar {
                    Some("similar")
                } else {
                    None
                };
                if let Some(relation) = relation {
                    link_requests.push((child, parent, relation));
                }
            }
            for (other, score) in scored.iter().take(k) {
                if *score >= similar {
                    similar_pairs.insert(((*id).min(*other), (*id).max(*other)));
                }
            }
        }
        for (parent, child) in similar_pairs {
            link_requests.push((child, parent, "similar"));
        }

        let tx = self.conn.transaction()?;
        {
            let mut update = tx.prepare("UPDATE atoms SET novelty = ?1 WHERE id = ?2")?;
            for (id, novelty) in &novelty_updates {
                update.execute(params![novelty, id])?;
            }
            let mut link = tx.prepare(
                "INSERT OR IGNORE INTO atom_links(parent_id, child_id, relation)
                 VALUES (?1, ?2, ?3)",
            )?;
            for (child, parent, relation) in &link_requests {
                if link.execute(params![parent, child, relation])? > 0 {
                    match *relation {
                        "same_as" => report.same_as += 1,
                        "refines" => report.refines += 1,
                        _ => report.similar += 1,
                    }
                }
            }
        }
        tx.commit()?;
        Ok(report)
    }

    /// Group atoms that carry the same information across languages.
    ///
    /// Union-find over embeddings inside one context: two atoms with
    /// cosine >= `threshold` share a concept id. Translations are linked,
    /// never merged - every atom keeps its own text and language. O(n²) once,
    /// explicit maintenance command; the ids are derived and rebuildable.
    pub fn cluster_concepts(&mut self, threshold: f32) -> Result<usize> {
        let mut stmt = self.conn.prepare(
            "SELECT id, context, embedding FROM atoms
              WHERE embedding IS NOT NULL ORDER BY id",
        )?;
        let rows = stmt.query_map([], |r| {
            Ok((
                r.get::<_, i64>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, Vec<u8>>(2)?,
            ))
        })?;
        let mut items: Vec<(i64, String, Vec<f32>)> = Vec::new();
        for row in rows {
            let (id, context, blob) = row?;
            items.push((id, context, from_blob(&blob)));
        }
        drop(stmt);

        fn root(parent: &mut [usize], mut i: usize) -> usize {
            while parent[i] != i {
                parent[i] = parent[parent[i]];
                i = parent[i];
            }
            i
        }
        // Compare only inside one context: cross-context pairs were always
        // skipped, this just stops computing them.
        let mut by_context: HashMap<&str, Vec<usize>> = HashMap::new();
        for (i, (_, context, _)) in items.iter().enumerate() {
            by_context.entry(context.as_str()).or_default().push(i);
        }
        let mut parent: Vec<usize> = (0..items.len()).collect();
        for group in by_context.values() {
            for (offset, i) in group.iter().enumerate() {
                for j in &group[offset + 1..] {
                    if cosine(&items[*i].2, &items[*j].2) >= threshold {
                        let (a, b) = (root(&mut parent, *i), root(&mut parent, *j));
                        if a != b {
                            parent[a] = b;
                        }
                    }
                }
            }
        }

        let mut ids: HashMap<usize, i64> = HashMap::new();
        let tx = self.conn.transaction()?;
        {
            let mut update = tx.prepare("UPDATE atoms SET concept_id = ?1 WHERE id = ?2")?;
            for i in 0..items.len() {
                let r = root(&mut parent, i);
                let next = ids.len() as i64 + 1;
                let concept = *ids.entry(r).or_insert(next);
                update.execute(params![concept, items[i].0])?;
            }
        }
        tx.commit()?;
        Ok(ids.len())
    }

    // ---- library catalog (facets) ---------------------------------------

    /// Create (or find) one shelf. `parent = None` is a top-level shelf.
    pub fn upsert_facet(&mut self, parent: Option<i64>, name: &str, kind: &str) -> Result<i64> {
        let name = name.trim().to_lowercase();
        if name.is_empty() {
            return Err(StoreError::Invalid("facet name is empty".into()));
        }
        let existing: Option<i64> = self
            .conn
            .query_row(
                "SELECT id FROM facets
                  WHERE IFNULL(parent, 0) = IFNULL(?1, 0) AND name = ?2",
                params![parent, name],
                |r| r.get(0),
            )
            .optional()?;
        if let Some(id) = existing {
            return Ok(id);
        }
        self.conn.execute(
            "INSERT INTO facets(parent, name, kind) VALUES (?1, ?2, ?3)",
            params![parent, name, kind],
        )?;
        Ok(self.conn.last_insert_rowid())
    }

    /// Register one keyword for a shelf (lowercased, word-start match).
    pub fn add_facet_term(&mut self, facet_id: i64, term: &str) -> Result<()> {
        let term = term.trim().to_lowercase();
        if term.chars().count() < 2 {
            return Err(StoreError::Invalid(format!("facet term too short: {term}")));
        }
        self.conn.execute(
            "INSERT OR IGNORE INTO facet_terms(facet_id, term) VALUES (?1, ?2)",
            params![facet_id, term],
        )?;
        Ok(())
    }

    pub fn list_facets(&self) -> Result<Vec<Facet>> {
        let mut stmt = self.conn.prepare(
            "SELECT id, parent, name, kind FROM facets ORDER BY IFNULL(parent, 0), name",
        )?;
        let rows = stmt.query_map([], |r| {
            Ok(Facet {
                id: r.get(0)?,
                parent: r.get(1)?,
                name: r.get(2)?,
                kind: r.get(3)?,
            })
        })?;
        Ok(rows.collect::<rusqlite::Result<Vec<_>>>()?)
    }

    fn all_facet_terms(&self) -> Result<Vec<(i64, String)>> {
        let mut stmt = self.conn.prepare("SELECT facet_id, term FROM facet_terms")?;
        let rows = stmt.query_map([], |r| Ok((r.get(0)?, r.get(1)?)))?;
        Ok(rows.collect::<rusqlite::Result<Vec<_>>>()?)
    }

    /// Shelves whose keyword occurs in `text` (word-start match).
    pub fn facets_in_text(&self, text: &str) -> Result<Vec<i64>> {
        let lower = text.to_lowercase();
        let terms = TermIndex::build(self.all_facet_terms()?);
        let mut ids: Vec<i64> = terms.matching(&lower).map(|(id, _)| id).collect();
        ids.sort_unstable();
        ids.dedup();
        Ok(ids)
    }

    /// Atoms sitting on any of these shelves, most confident first.
    pub fn atoms_for_facets(&self, facet_ids: &[i64], limit: usize) -> Result<Vec<i64>> {
        if facet_ids.is_empty() {
            return Ok(Vec::new());
        }
        let placeholders = vec!["?"; facet_ids.len()].join(",");
        let sql = format!(
            "SELECT atom_id FROM atom_facets WHERE facet_id IN ({placeholders})
             GROUP BY atom_id ORDER BY MAX(confidence) DESC, atom_id DESC LIMIT ?"
        );
        let mut stmt = self.conn.prepare(&sql)?;
        let mut values: Vec<i64> = facet_ids.to_vec();
        values.push(limit as i64);
        let rows = stmt.query_map(rusqlite::params_from_iter(values.iter()), |r| r.get(0))?;
        Ok(rows.collect::<rusqlite::Result<Vec<_>>>()?)
    }

    /// Directly related shelves: parents, children and topic neighbours of
    /// the given ones. One step only - widening is explicit, never silent.
    pub fn related_facets(&self, facet_ids: &[i64]) -> Result<Vec<i64>> {
        let mut out: Vec<i64> = Vec::new();
        let mut parent_stmt = self
            .conn
            .prepare("SELECT parent FROM facets WHERE id = ?1")?;
        let mut child_stmt = self
            .conn
            .prepare("SELECT id FROM facets WHERE parent = ?1")?;
        let mut link_stmt = self
            .conn
            .prepare("SELECT dst FROM facet_links WHERE src = ?1")?;
        for id in facet_ids {
            let parent: Option<Option<i64>> = parent_stmt
                .query_row(params![id], |r| r.get(0))
                .optional()?;
            if let Some(Some(parent)) = parent {
                out.push(parent);
            }
            for child in child_stmt.query_map(params![id], |r| r.get(0))? {
                out.push(child?);
            }
            for linked in link_stmt.query_map(params![id], |r| r.get(0))? {
                out.push(linked?);
            }
        }
        out.sort_unstable();
        out.dedup();
        Ok(out)
    }

    /// Rebuild topic-shelf relations from shared atoms. Only `topic` shelves
    /// are linked: source shelves (books/chats/...) would add noise to query
    /// widening. Returns the number of directed links.
    pub fn link_facets(&mut self, min_shared: usize) -> Result<usize> {
        let pairs: Vec<(i64, i64, i64)> = {
            let mut stmt = self.conn.prepare(
                "SELECT a.facet_id, b.facet_id, COUNT(*) AS shared
                   FROM atom_facets a
                   JOIN atom_facets b
                     ON a.atom_id = b.atom_id AND a.facet_id < b.facet_id
                   JOIN facets fa ON fa.id = a.facet_id AND fa.kind = 'topic'
                   JOIN facets fb ON fb.id = b.facet_id AND fb.kind = 'topic'
                  GROUP BY a.facet_id, b.facet_id
                 HAVING COUNT(*) >= ?1",
            )?;
            let rows = stmt.query_map(params![min_shared as i64], |r| {
                Ok((r.get(0)?, r.get(1)?, r.get(2)?))
            })?;
            rows.collect::<rusqlite::Result<Vec<_>>>()?
        };
        let tx = self.conn.transaction()?;
        tx.execute("DELETE FROM facet_links", [])?;
        {
            let mut stmt = tx.prepare(
                "INSERT OR REPLACE INTO facet_links(src, dst, weight)
                 VALUES (?1, ?2, ?3)",
            )?;
            for (a, b, shared) in &pairs {
                for (src, dst) in [(*a, *b), (*b, *a)] {
                    stmt.execute(params![src, dst, *shared as f64])?;
                }
            }
        }
        tx.commit()?;
        Ok(pairs.len() * 2)
    }

    /// Shelves touched by these entities, through the atoms mentioning them.
    pub fn facets_for_entities(&self, entity_ids: &[i64]) -> Result<Vec<i64>> {
        if entity_ids.is_empty() {
            return Ok(Vec::new());
        }
        let placeholders = vec!["?"; entity_ids.len()].join(",");
        let sql = format!(
            "SELECT DISTINCT af.facet_id FROM entity_mentions m
               JOIN atom_facets af ON af.atom_id = m.atom_id
              WHERE m.entity_id IN ({placeholders})"
        );
        let mut stmt = self.conn.prepare(&sql)?;
        let rows =
            stmt.query_map(rusqlite::params_from_iter(entity_ids.iter()), |r| r.get(0))?;
        let mut out: Vec<i64> = rows.collect::<rusqlite::Result<Vec<_>>>()?;
        out.sort_unstable();
        out.dedup();
        Ok(out)
    }

    pub fn facets_of(&self, atom_id: i64) -> Result<Vec<Facet>> {
        let mut stmt = self.conn.prepare(
            "SELECT f.id, f.parent, f.name, f.kind FROM atom_facets a
               JOIN facets f ON f.id = a.facet_id
              WHERE a.atom_id = ?1 ORDER BY f.name",
        )?;
        let rows = stmt.query_map(params![atom_id], |r| {
            Ok(Facet {
                id: r.get(0)?,
                parent: r.get(1)?,
                name: r.get(2)?,
                kind: r.get(3)?,
            })
        })?;
        Ok(rows.collect::<rusqlite::Result<Vec<_>>>()?)
    }

    /// Rebuild the atom→shelf assignments from sources and keywords.
    ///
    /// Derived and idempotent: the catalog can be thrown away and rebuilt.
    /// Source rules are explicit; keyword matches carry lower confidence.
    pub fn rebuild_facets(&mut self) -> Result<usize> {
        self.conn.execute("DELETE FROM atom_facets", [])?;
        let facets = self.list_facets()?;
        let by_name = |name: &str| facets.iter().find(|f| f.name == name).map(|f| f.id);
        let (books, chats, calls, media) = (
            by_name("books"),
            by_name("chats"),
            by_name("calls"),
            by_name("media"),
        );
        let terms = TermIndex::build(self.all_facet_terms()?);

        let mut stmt = self.conn.prepare(
            "SELECT id, kind, source, meta, content FROM atoms ORDER BY id",
        )?;
        let rows = stmt.query_map([], |r| {
            Ok((
                r.get::<_, i64>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, Option<String>>(2)?,
                r.get::<_, Option<String>>(3)?,
                r.get::<_, String>(4)?,
            ))
        })?;

        let mut assignments: Vec<(i64, i64, f64, &'static str)> = Vec::new();
        for row in rows {
            let (id, kind, source, meta, content) = row?;
            let kind = Kind::parse(&kind).ok_or_else(|| {
                StoreError::Invalid(format!("atom {id}: unknown kind {kind}"))
            })?;
            let mut hits: HashMap<i64, (f64, &'static str)> = HashMap::new();
            let mut put = |facet: Option<i64>, confidence: f64, method: &'static str| {
                if let Some(facet) = facet {
                    let slot = hits.entry(facet).or_insert((0.0, method));
                    if confidence > slot.0 {
                        *slot = (confidence, method);
                    }
                }
            };
            match kind {
                Kind::Document => put(books, 0.9, "source"),
                Kind::Summary | Kind::Exchange => {}
                _ => put(chats, 0.6, "source"),
            }
            if source.as_deref().map_or(false, |s| s.starts_with("call")) {
                put(calls, 0.8, "source");
            }
            if meta.as_deref().map_or(false, |m| m.contains("media")) {
                put(media, 0.8, "source");
            }
            let lower = content.to_lowercase();
            for (facet, _) in terms.matching(&lower) {
                put(Some(facet), 0.5, "term");
            }
            for (facet, (confidence, method)) in hits {
                assignments.push((id, facet, confidence, method));
            }
        }
        drop(stmt);

        let assigned = assignments.len();
        // One transaction and one prepared statement for all assignments.
        let tx = self.conn.transaction()?;
        {
            let mut stmt = tx.prepare(
                "INSERT OR REPLACE INTO atom_facets(atom_id, facet_id, confidence, method)
                 VALUES (?1, ?2, ?3, ?4)",
            )?;
            for (atom, facet, confidence, method) in &assignments {
                stmt.execute(params![atom, facet, confidence, method])?;
            }
        }
        tx.commit()?;
        self.link_facets(MIN_SHARED_ATOMS)?;
        Ok(assigned)
    }

    // ---- associative graph --------------------------------------------

    /// Rebuild the associative graph from the atoms.
    ///
    /// Atoms are ordered by id inside each context; every atom is linked to
    /// the next `window` atoms (`co_occurs`, both directions on read) and to
    /// its immediate successor (`follows`). Counts are the edge weights;
    /// nothing is normalized at write time. Returns the number of edges.
    pub fn build_assoc(&mut self, window: usize) -> Result<usize> {
        if window == 0 {
            return Err(StoreError::Invalid("assoc window must be > 0".into()));
        }
        self.conn.execute("DELETE FROM assoc_edges", [])?;
        let mut stmt = self
            .conn
            .prepare("SELECT id, context FROM atoms ORDER BY context, id")?;
        let rows = stmt.query_map([], |r| Ok((r.get::<_, i64>(0)?, r.get::<_, String>(1)?)))?;
        let mut atoms: Vec<(i64, String)> = Vec::new();
        for row in rows {
            atoms.push(row?);
        }
        drop(stmt);

        let tx = self.conn.transaction()?;
        let mut edges = 0usize;
        {
            let mut bump = tx.prepare(
                "INSERT INTO assoc_edges(src, dst, relation, count) VALUES (?1, ?2, ?3, 1)
                 ON CONFLICT(src, dst, relation) DO UPDATE SET count = count + 1",
            )?;
            let mut start = 0usize;
            while start < atoms.len() {
                let mut end = start;
                while end < atoms.len() && atoms[end].1 == atoms[start].1 {
                    end += 1;
                }
                let group = &atoms[start..end];
                for a in 0..group.len() {
                    for b in (a + 1)..(a + window + 1).min(group.len()) {
                        bump.execute(params![group[a].0, group[b].0, "co_occurs"])?;
                        edges += 1;
                    }
                    if a + 1 < group.len() {
                        bump.execute(params![group[a].0, group[a + 1].0, "follows"])?;
                        edges += 1;
                    }
                }
                start = end;
            }
        }
        tx.commit()?;
        Ok(edges)
    }

    /// Undirected neighbours of one atom with their raw counts.
    pub fn assoc_neighbors(&self, id: i64) -> Result<Vec<(i64, i64)>> {
        let mut stmt = self.conn.prepare(ASSOC_NEIGHBORS_SQL)?;
        Self::assoc_neighbors_from(&mut stmt, id)
    }

    fn assoc_neighbors_from(
        stmt: &mut rusqlite::Statement<'_>,
        id: i64,
    ) -> Result<Vec<(i64, i64)>> {
        let rows = stmt.query_map(params![id], |r| {
            Ok((r.get::<_, i64>(0)?, r.get::<_, i64>(1)?))
        })?;
        let mut by_id: HashMap<i64, i64> = HashMap::new();
        for row in rows {
            let (other, count) = row?;
            *by_id.entry(other).or_insert(0) += count;
        }
        let mut out: Vec<(i64, i64)> = by_id.into_iter().collect();
        out.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
        Ok(out)
    }

    /// Spread activation from `seeds` over the associative graph.
    ///
    /// Each hop distributes a node's activation over its neighbours
    /// proportionally to edge counts, damped per hop. Seeds are not returned:
    /// the result is what the seeds *bring up*, best first.
    pub fn activate(
        &self,
        seeds: &[i64],
        hops: u8,
        damping: f64,
        limit: usize,
    ) -> Result<Vec<(i64, f64)>> {
        let mut scores: HashMap<i64, f64> = seeds.iter().map(|id| (*id, 1.0)).collect();
        let mut frontier: Vec<i64> = seeds.to_vec();
        // One prepared statement for the whole walk, not one per node.
        let mut stmt = self.conn.prepare(ASSOC_NEIGHBORS_SQL)?;
        for _ in 0..hops {
            let mut spread: HashMap<i64, f64> = HashMap::new();
            for id in &frontier {
                let edges = Self::assoc_neighbors_from(&mut stmt, *id)?;
                let total: f64 = edges.iter().map(|(_, count)| *count as f64).sum();
                if total <= 0.0 {
                    continue;
                }
                let from = scores.get(id).copied().unwrap_or(0.0) * damping;
                for (dst, count) in edges {
                    *spread.entry(dst).or_insert(0.0) += from * count as f64 / total;
                }
            }
            frontier = spread
                .keys()
                .filter(|id| !scores.contains_key(id))
                .copied()
                .collect();
            frontier.sort_unstable();
            if frontier.is_empty() {
                break;
            }
            for (id, value) in spread {
                *scores.entry(id).or_insert(0.0) += value;
            }
        }
        let mut out: Vec<(i64, f64)> = scores
            .into_iter()
            .filter(|(id, _)| !seeds.contains(id))
            .collect();
        out.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(a.0.cmp(&b.0))
        });
        out.truncate(limit);
        Ok(out)
    }

    // ---- entity graph -------------------------------------------------

    /// Create (or find) an entity and make its canonical name an alias.
    pub fn upsert_entity(&mut self, entity_type: &str, name: &str) -> Result<i64> {
        let now = self.now();
        let name = name.trim().to_string();
        if name.is_empty() {
            return Err(StoreError::Invalid("entity name is empty".into()));
        }
        self.conn.execute(
            "INSERT OR IGNORE INTO entities(type, name, created_at) VALUES (?1, ?2, ?3)",
            params![entity_type, name, now],
        )?;
        let id: i64 = self.conn.query_row(
            "SELECT id FROM entities WHERE type = ?1 AND name = ?2",
            params![entity_type, name],
            |r| r.get(0),
        )?;
        self.add_alias(id, &name)?;
        Ok(id)
    }

    /// Register one surface form. Stored lowercased; matching is word-start
    /// substring, so Russian suffixes (Иван → Ивана) resolve without a stemmer.
    pub fn add_alias(&mut self, entity_id: i64, alias: &str) -> Result<()> {
        let a = normalize_alias(alias);
        if a.chars().count() < 2 {
            return Err(StoreError::Invalid(format!("alias too short: {alias}")));
        }
        self.conn.execute(
            "INSERT OR IGNORE INTO entity_aliases(entity_id, alias) VALUES (?1, ?2)",
            params![entity_id, a],
        )?;
        // The lookup is derived state: drop it, it rebuilds on next use.
        self.aliases.get_mut().take();
        Ok(())
    }

    /// Alias lookup for matching, built on first use and reused until an
    /// alias is added. Derived from `entity_aliases`: dropping it is always
    /// safe, and `add_alias` does exactly that.
    fn alias_index(&self) -> Result<Ref<'_, TermIndex>> {
        let needs_build = self.aliases.borrow().is_none();
        if needs_build {
            let index = TermIndex::build(self.all_aliases()?);
            *self.aliases.borrow_mut() = Some(index);
        }
        Ok(Ref::map(self.aliases.borrow(), |cached| {
            cached.as_ref().expect("filled above")
        }))
    }

    fn all_aliases(&self) -> Result<Vec<(i64, String)>> {
        let mut stmt = self
            .conn
            .prepare("SELECT entity_id, alias FROM entity_aliases")?;
        let rows = stmt.query_map([], |r| Ok((r.get(0)?, r.get(1)?)))?;
        Ok(rows.collect::<rusqlite::Result<Vec<_>>>()?)
    }

    /// Record which entities one atom mentions. Returns new mention count.
    pub fn index_mentions(&mut self, atom_id: i64, text: &str) -> Result<usize> {
        let lower = text.to_lowercase();
        // Collect first: the alias borrow must end before writing mentions.
        let entity_ids: Vec<i64> = self
            .alias_index()?
            .matching(&lower)
            .map(|(id, _)| id)
            .collect();
        let mut stmt = self.conn.prepare_cached(
            "INSERT OR IGNORE INTO entity_mentions(entity_id, atom_id) VALUES (?1, ?2)",
        )?;
        let mut added = 0usize;
        for entity_id in entity_ids {
            added += stmt.execute(params![entity_id, atom_id])?;
        }
        Ok(added)
    }

    /// Bulk form: `aliases` is built once and reused for every atom, and the
    /// caller may pass a transaction as the connection.
    fn index_mentions_with(
        conn: &rusqlite::Connection,
        atom_id: i64,
        text: &str,
        aliases: &TermIndex,
    ) -> Result<usize> {
        let lower = text.to_lowercase();
        let mut stmt = conn.prepare_cached(
            "INSERT OR IGNORE INTO entity_mentions(entity_id, atom_id) VALUES (?1, ?2)",
        )?;
        let mut added = 0usize;
        for (entity_id, _) in aliases.matching(&lower) {
            added += stmt.execute(params![entity_id, atom_id])?;
        }
        Ok(added)
    }

    /// Entities whose alias occurs in `text` (word-start match).
    pub fn entities_in_text(&self, text: &str) -> Result<Vec<i64>> {
        let lower = text.to_lowercase();
        let aliases = self.alias_index()?;
        let mut ids: Vec<i64> = aliases.matching(&lower).map(|(id, _)| id).collect();
        ids.sort_unstable();
        ids.dedup();
        Ok(ids)
    }

    /// Atoms mentioning any of these entities, most-mentioned first.
    pub fn atoms_for_entities(&self, entity_ids: &[i64], limit: usize) -> Result<Vec<i64>> {
        if entity_ids.is_empty() {
            return Ok(Vec::new());
        }
        let placeholders = vec!["?"; entity_ids.len()].join(",");
        let sql = format!(
            "SELECT atom_id FROM entity_mentions WHERE entity_id IN ({placeholders})
             GROUP BY atom_id ORDER BY COUNT(*) DESC, atom_id DESC LIMIT ?"
        );
        let mut stmt = self.conn.prepare(&sql)?;
        let mut values: Vec<i64> = entity_ids.to_vec();
        values.push(limit as i64);
        let rows = stmt.query_map(rusqlite::params_from_iter(values.iter()), |r| r.get(0))?;
        Ok(rows.collect::<rusqlite::Result<Vec<_>>>()?)
    }

    pub fn list_entities(&self) -> Result<Vec<Entity>> {
        let mut stmt = self.conn.prepare(
            "SELECT e.id, e.type, e.name, e.summary,
                    (SELECT COUNT(*) FROM entity_mentions m WHERE m.entity_id = e.id)
               FROM entities e ORDER BY e.id",
        )?;
        let rows = stmt.query_map([], |r| {
            Ok(Entity {
                id: r.get(0)?,
                entity_type: r.get(1)?,
                name: r.get(2)?,
                summary: r.get(3)?,
                aliases: Vec::new(),
                mentions: r.get(4)?,
            })
        })?;
        let mut out: Vec<Entity> = rows.collect::<rusqlite::Result<Vec<_>>>()?;
        drop(stmt);
        // One pass over all aliases instead of a query per entity.
        let mut aliases: HashMap<i64, Vec<String>> = HashMap::new();
        let mut stmt = self.conn.prepare(
            "SELECT entity_id, alias FROM entity_aliases ORDER BY entity_id, alias",
        )?;
        let rows = stmt.query_map([], |r| Ok((r.get::<_, i64>(0)?, r.get::<_, String>(1)?)))?;
        for row in rows {
            let (id, alias) = row?;
            aliases.entry(id).or_default().push(alias);
        }
        for e in &mut out {
            if let Some(list) = aliases.remove(&e.id) {
                e.aliases = list;
            }
        }
        Ok(out)
    }

    /// Rebuild the derived mention index from stored atoms. The index is not
    /// memory: dropping and recomputing it loses nothing.
    pub fn reindex_mentions(&mut self) -> Result<usize> {
        // One local lookup for the whole pass; the shared cache stays out of
        // the way of the write transaction.
        let aliases = TermIndex::build(self.all_aliases()?);
        let atoms = self.list_atoms(100_000, 0)?;
        let tx = self.conn.transaction()?;
        tx.execute("DELETE FROM entity_mentions", [])?;
        let mut total = 0usize;
        for a in atoms {
            total += Self::index_mentions_with(&tx, a.id, &a.content, &aliases)?;
        }
        tx.commit()?;
        Ok(total)
    }

    /// Everything stored about one person, newest event first. This is what a
    /// read-only viewer surface reads.
    pub fn list_by_subject(&self, subject: &str, limit: usize) -> Result<Vec<Atom>> {
        let mut stmt = self.conn.prepare(
            "SELECT * FROM atoms WHERE subject = ?1
             ORDER BY COALESCE(occurred_at, created_at) DESC, id DESC LIMIT ?2",
        )?;
        let rows = stmt.query_map(params![subject, limit as i64], atom_from_row)?;
        Ok(rows.collect::<rusqlite::Result<Vec<_>>>()?)
    }

    pub fn get_atom(&self, id: i64) -> Result<Option<Atom>> {
        Ok(self
            .conn
            .query_row("SELECT * FROM atoms WHERE id = ?1", params![id], |r| {
                atom_from_row(r)
            })
            .optional()?)
    }

    /// Id of the atom at exactly this source location, if any.
    pub fn atom_by_source(&self, source: &str) -> Result<Option<i64>> {
        Ok(self
            .conn
            .query_row(
                "SELECT id FROM atoms WHERE source = ?1 ORDER BY id LIMIT 1",
                params![source],
                |r| r.get(0),
            )
            .optional()?)
    }

    pub fn list_atoms(&self, limit: usize, offset: usize) -> Result<Vec<Atom>> {
        let mut stmt = self.conn.prepare(
            "SELECT * FROM atoms ORDER BY created_at DESC, id DESC LIMIT ?1 OFFSET ?2",
        )?;
        let rows = stmt.query_map(params![limit as i64, offset as i64], |r| atom_from_row(r))?;
        Ok(rows.collect::<rusqlite::Result<Vec<_>>>()?)
    }

    /// BM25 search. Returns atom ids best-first.
    pub fn search_fts(&self, query: &str, limit: usize) -> Result<Vec<i64>> {
        Ok(self
            .search_fts_scored(query, limit)?
            .into_iter()
            .map(|(id, _)| id)
            .collect())
    }

    /// BM25 search with scores (higher is better), best first.
    pub fn search_fts_scored(&self, query: &str, limit: usize) -> Result<Vec<(i64, f64)>> {
        let Some(fts) = fts_query(query) else {
            return Ok(Vec::new());
        };
        let mut stmt = self.conn.prepare(
            "SELECT rowid, -bm25(atoms_fts) FROM atoms_fts WHERE atoms_fts MATCH ?1
             ORDER BY bm25(atoms_fts) LIMIT ?2",
        )?;
        let rows = stmt.query_map(params![fts, limit as i64], |r| Ok((r.get(0)?, r.get(1)?)))?;
        Ok(rows.collect::<rusqlite::Result<Vec<_>>>()?)
    }

    /// Ids and texts inside one source subtree, by the indexed `source`
    /// range. The drill-down only ranks text, so it never pays for full atom
    /// rows. Ordered by source so the index serves both range and order -
    /// without it SQLite prefers a full scan under LIMIT.
    pub fn texts_in_source(&self, source_prefix: &str, limit: usize) -> Result<Vec<(i64, String)>> {
        let mut upper = source_prefix.to_string();
        upper.push('\u{10FFFF}');
        let mut stmt = self.conn.prepare(
            "SELECT id, content FROM atoms
              WHERE source >= ?1 AND source < ?2
              ORDER BY source LIMIT ?3",
        )?;
        let rows = stmt.query_map(params![source_prefix, upper, limit as i64], |r| {
            Ok((r.get(0)?, r.get(1)?))
        })?;
        Ok(rows.collect::<rusqlite::Result<Vec<_>>>()?)
    }

    /// Build the exact index from the atoms on first use.
    fn ensure_index(&mut self) -> Result<()> {
        if !self.index_ready {
            let embeddings = self.all_embeddings()?;
            self.index = Box::new(ExactIndex::from_embeddings(embeddings));
            self.index_ready = true;
        }
        Ok(())
    }

    /// Query-side nearest neighbours through the configured index.
    ///
    /// An approximate index only picks the candidate set; the final order is
    /// always exact cosine, so ANN can miss neighbours but never misrank the
    /// ones it found.
    pub fn vector_search(&mut self, query: &[f32], k: usize) -> Result<Vec<(i64, f32)>> {
        self.ensure_index()?;
        if !self.index.approximate() {
            return self.index.search(query, k);
        }
        let candidates = self
            .index
            .search(query, k.saturating_mul(self.rerank_oversample.max(1)))?;
        let ids: Vec<i64> = candidates.iter().map(|(id, _)| *id).collect();
        let vectors = self.embeddings_for(&ids)?;
        Ok(crate::vector::rerank(query, &candidates, &vectors, k))
    }

    /// Embeddings of the given atoms, chunked like every IN query here.
    fn embeddings_for(&self, ids: &[i64]) -> Result<HashMap<i64, Vec<f32>>> {
        let mut map = HashMap::with_capacity(ids.len());
        for chunk in ids.chunks(900) {
            let placeholders = vec!["?"; chunk.len()].join(",");
            let sql = format!(
                "SELECT id, embedding FROM atoms
                  WHERE id IN ({placeholders}) AND embedding IS NOT NULL"
            );
            let mut stmt = self.conn.prepare(&sql)?;
            let rows = stmt.query_map(rusqlite::params_from_iter(chunk.iter()), |r| {
                Ok((r.get::<_, i64>(0)?, r.get::<_, Vec<u8>>(1)?))
            })?;
            for row in rows {
                let (id, blob) = row?;
                map.insert(id, from_blob(&blob));
            }
        }
        Ok(map)
    }

    /// Everything with an embedding, for maintenance passes (classify, relink).
    pub fn all_embeddings(&self) -> Result<Vec<(i64, Vec<f32>)>> {
        let mut stmt = self
            .conn
            .prepare("SELECT id, embedding FROM atoms WHERE embedding IS NOT NULL")?;
        let rows = stmt.query_map([], |r| {
            let id: i64 = r.get(0)?;
            let blob: Vec<u8> = r.get(1)?;
            Ok((id, from_blob(&blob)))
        })?;
        Ok(rows.collect::<rusqlite::Result<Vec<_>>>()?)
    }

    pub fn log_recall(&mut self, result: &RecallResult, policy: &RecallPolicy) -> Result<()> {
        let ids: Vec<i64> = result
            .hits
            .iter()
            .filter(|h| !h.covered)
            .map(|h| h.atom.id)
            .collect();
        self.conn.execute(
            "INSERT INTO recall_log(ts, query, policy, candidates, returned, tokens, latency_ms, returned_ids)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
            params![
                self.now(),
                result.query,
                serde_json::to_string(policy)?,
                result.candidates as i64,
                ids.len() as i64,
                result.tokens as i64,
                result.latency_ms as i64,
                serde_json::to_string(&ids)?,
            ],
        )?;
        Ok(())
    }

    /// Account for one LLM/TTS call so the inspector can show where tokens go.
    pub fn log_usage(
        &mut self,
        role: &str,
        provider: &str,
        model: &str,
        tokens_in: usize,
        tokens_out: usize,
        purpose: Option<&str>,
    ) -> Result<()> {
        self.conn.execute(
            "INSERT INTO usage_log(ts, role, provider, model, tokens_in, tokens_out, purpose)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
            params![
                self.now(),
                role,
                provider,
                model,
                tokens_in as i64,
                tokens_out as i64,
                purpose
            ],
        )?;
        Ok(())
    }

    /// Read one key from the meta table (settings, schema version...).
    pub fn get_meta(&self, key: &str) -> Result<Option<String>> {
        Ok(self
            .conn
            .query_row("SELECT value FROM meta WHERE key = ?1", params![key], |r| {
                r.get(0)
            })
            .optional()?)
    }

    /// Upsert one key in the meta table.
    pub fn set_meta(&mut self, key: &str, value: &str) -> Result<()> {
        self.conn.execute(
            "INSERT INTO meta(key, value) VALUES(?1, ?2)
             ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            params![key, value],
        )?;
        Ok(())
    }

    /// Append one consolidation run to the audit log.
    pub fn log_consolidation(
        &mut self,
        groups: i64,
        created: i64,
        skipped: i64,
        tokens: i64,
        status: &str,
    ) -> Result<()> {
        self.conn.execute(
            "INSERT INTO consolidation_log(ts, groups, created, skipped, tokens, status)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
            params![self.now(), groups, created, skipped, tokens, status],
        )?;
        Ok(())
    }

    /// Recent consolidation runs, newest first.
    pub fn consolidation_runs(&self, limit: usize) -> Result<Vec<ConsolidationRun>> {
        let mut stmt = self.conn.prepare(
            "SELECT id, ts, groups, created, skipped, tokens, status
               FROM consolidation_log ORDER BY id DESC LIMIT ?1",
        )?;
        let rows = stmt.query_map(params![limit as i64], |r| {
            Ok(ConsolidationRun {
                id: r.get(0)?,
                ts: r.get(1)?,
                groups: r.get(2)?,
                created: r.get(3)?,
                skipped: r.get(4)?,
                tokens: r.get(5)?,
                status: r.get(6)?,
            })
        })?;
        Ok(rows.collect::<rusqlite::Result<Vec<_>>>()?)
    }

    pub fn add_episode(&mut self, session: Option<&str>, started_at: i64) -> Result<i64> {
        self.conn.execute(
            "INSERT INTO episodes(session, started_at) VALUES (?1, ?2)",
            params![session, started_at],
        )?;
        Ok(self.conn.last_insert_rowid())
    }

    pub fn attach_episode(&mut self, atom_id: i64, episode_id: i64) -> Result<()> {
        self.conn.execute(
            "INSERT OR IGNORE INTO atom_episodes(atom_id, episode_id) VALUES (?1, ?2)",
            params![atom_id, episode_id],
        )?;
        Ok(())
    }

    /// Record one preference change. Append-only: nothing is rewritten, the
    /// current weight is always the sum of the journal.
    pub fn log_preference(
        &mut self,
        subject: &str,
        domain: &str,
        choice: &str,
        delta: f64,
    ) -> Result<i64> {
        if subject.trim().is_empty() || domain.trim().is_empty() || choice.trim().is_empty() {
            return Err(StoreError::Invalid(
                "preference needs subject, domain and choice".into(),
            ));
        }
        let now = self.now();
        self.conn.execute(
            "INSERT INTO preference_events(subject, domain, choice, delta, ts)
             VALUES (?1, ?2, ?3, ?4, ?5)",
            params![subject, domain, choice, delta, now],
        )?;
        Ok(self.conn.last_insert_rowid())
    }

    /// Current weights for one subject, strongest first.
    pub fn preferences(&self, subject: &str) -> Result<Vec<Preference>> {
        let mut stmt = self.conn.prepare(
            "SELECT domain, choice, SUM(delta) AS weight
               FROM preference_events WHERE subject = ?1
              GROUP BY domain, choice
              ORDER BY weight DESC, domain, choice",
        )?;
        let rows = stmt.query_map(params![subject], |r| {
            Ok(Preference {
                subject: subject.to_string(),
                domain: r.get(0)?,
                choice: r.get(1)?,
                weight: r.get(2)?,
            })
        })?;
        Ok(rows.collect::<rusqlite::Result<Vec<_>>>()?)
    }

    /// Close a session. Idempotent: an already closed episode keeps its end.
    pub fn end_episode(&mut self, episode_id: i64) -> Result<()> {
        let now = self.now();
        self.conn.execute(
            "UPDATE episodes SET ended_at = ?2 WHERE id = ?1 AND ended_at IS NULL",
            params![episode_id, now],
        )?;
        Ok(())
    }

    /// Record one tool call and its result as a linked pair of atoms.
    ///
    /// The call atom carries the tool name and arguments; the result atom
    /// carries the output and the machine status. Both join the episode
    /// (session) when one is given. Errors are stored exactly like successes:
    /// knowing what fails is memory too.
    pub fn log_tool_call(
        &mut self,
        episode_id: Option<i64>,
        context: &str,
        tool: &str,
        args: &serde_json::Value,
        status: ToolStatus,
        output: &str,
    ) -> Result<(i64, i64)> {
        let call = self.insert_atom(
            &NewAtom {
                kind: Kind::ToolCall,
                context: context.into(),
                sensitivity: Sensitivity::Normal,
                content: format!("{tool} {args}"),
                level: 0,
                occurred_at: None,
                subject: None,
                source: Some(format!("tool:{tool}")),
                meta: Some(serde_json::json!({
                    "tool": tool,
                    "args": args,
                    "status": status.as_str(),
                })),
                importance: None,
                confidence: None,
                sources: vec![],
            },
            None,
        )?;
        let result = self.insert_atom(
            &NewAtom {
                kind: Kind::ToolResult,
                context: context.into(),
                sensitivity: Sensitivity::Normal,
                content: output.into(),
                level: 0,
                occurred_at: None,
                subject: None,
                source: Some(format!("tool:{tool}")),
                meta: Some(serde_json::json!({
                    "tool": tool,
                    "status": status.as_str(),
                    "error": if status == ToolStatus::Error { Some(output) } else { None },
                })),
                importance: None,
                confidence: None,
                sources: vec![],
            },
            None,
        )?;
        self.link(result.id, call.id, "tool_result_of")?;
        if let Some(episode) = episode_id {
            self.attach_episode(call.id, episode)?;
            self.attach_episode(result.id, episode)?;
        }
        Ok((call.id, result.id))
    }

    /// Reliability per tool across every stored call/result pair.
    pub fn tool_stats(&self) -> Result<Vec<ToolStat>> {
        let mut stmt = self.conn.prepare(
            "SELECT c.id, c.meta, r.meta FROM atoms c
               LEFT JOIN atom_links l
                 ON l.parent_id = c.id AND l.relation = 'tool_result_of'
               LEFT JOIN atoms r ON r.id = l.child_id
              WHERE c.kind = 'tool_call'
              ORDER BY c.id",
        )?;
        let rows = stmt.query_map([], |r| {
            Ok((
                r.get::<_, i64>(0)?,
                r.get::<_, Option<String>>(1)?,
                r.get::<_, Option<String>>(2)?,
            ))
        })?;

        let mut ok: HashMap<String, usize> = HashMap::new();
        let mut errors: HashMap<String, HashMap<String, usize>> = HashMap::new();
        let mut call_ids: HashMap<String, Vec<i64>> = HashMap::new();
        for row in rows {
            let (call_id, call_meta, result_meta) = row?;
            let call: serde_json::Value = match call_meta {
                Some(meta) => serde_json::from_str(&meta)?,
                None => return Err(StoreError::Invalid("tool_call atom without meta".into())),
            };
            let tool = call
                .get("tool")
                .and_then(|v| v.as_str())
                .ok_or_else(|| StoreError::Invalid("tool_call meta without tool".into()))?
                .to_string();
            call_ids.entry(tool.clone()).or_default().push(call_id);
            let result: Option<serde_json::Value> = match result_meta {
                Some(meta) => Some(serde_json::from_str(&meta)?),
                None => None,
            };
            let status = result
                .as_ref()
                .and_then(|r| r.get("status"))
                .or_else(|| call.get("status"))
                .and_then(|v| v.as_str())
                .unwrap_or("error");
            if status == "ok" {
                *ok.entry(tool).or_insert(0) += 1;
            } else {
                let error = result
                    .as_ref()
                    .and_then(|r| r.get("error"))
                    .and_then(|v| v.as_str())
                    .unwrap_or("unknown error")
                    .to_string();
                *errors.entry(tool).or_default().entry(error).or_insert(0) += 1;
            }
        }

        let mut tools: Vec<String> = ok.keys().cloned().collect();
        for tool in errors.keys() {
            if !ok.contains_key(tool) {
                tools.push(tool.clone());
            }
        }
        tools.sort();
        Ok(tools
            .into_iter()
            .map(|tool| {
                let error_counts = errors.get(&tool);
                let top_error = error_counts.and_then(|counts| {
                    counts
                        .iter()
                        .max_by(|a, b| a.1.cmp(b.1).then(b.0.cmp(a.0)))
                        .map(|(error, _)| error.clone())
                });
                ToolStat {
                    ok: ok.get(&tool).copied().unwrap_or(0),
                    errors: error_counts
                        .map(|counts| counts.values().sum())
                        .unwrap_or(0),
                    top_error,
                    call_ids: call_ids.get(&tool).cloned().unwrap_or_default(),
                    tool,
                }
            })
            .collect())
    }

    /// Turn tool reliability into derived knowledge atoms.
    ///
    /// One atom per tool: how often it works, how often it fails and the most
    /// common error, linked to every call it summarizes. Deterministic
    /// content means a second run reinforces instead of duplicating.
    pub fn consolidate_tools(&mut self, context: &str) -> Result<usize> {
        let mut written = 0;
        for stat in self.tool_stats()? {
            if stat.call_ids.is_empty() {
                continue;
            }
            let content = format!(
                "tool {}: {} ok, {} errors{}",
                stat.tool,
                stat.ok,
                stat.errors,
                stat.top_error
                    .as_ref()
                    .map(|error| format!("; top error: {error}"))
                    .unwrap_or_default()
            );
            let outcome = self.insert_atom(
                &NewAtom {
                    kind: Kind::Fact,
                    context: context.into(),
                    sensitivity: Sensitivity::Normal,
                    content,
                    level: 0,
                    occurred_at: None,
                    subject: None,
                    source: Some("toolstats".into()),
                    meta: Some(serde_json::json!({
                        "tool": stat.tool,
                        "ok": stat.ok,
                        "errors": stat.errors,
                        "top_error": stat.top_error,
                    })),
                    importance: None,
                    confidence: None,
                    sources: stat.call_ids,
                },
                None,
            )?;
            if !outcome.reinforced {
                written += 1;
            }
        }
        Ok(written)
    }

    /// Enroll a speaker embedding for `subject`, or update it with a running
    /// average when one already exists. Biometric data: never enters recall.
    pub fn enroll_voice(&mut self, subject: &str, model: &str, embedding: &[f32]) -> Result<i64> {
        let now = self.now();
        let existing: Option<(i64, Vec<u8>, i64)> = self
            .conn
            .query_row(
                "SELECT id, embedding, samples FROM voices WHERE subject = ?1 AND model = ?2",
                params![subject, model],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
            )
            .optional()?;
        if let Some((id, blob, samples)) = existing {
            let old = from_blob(&blob);
            if old.len() != embedding.len() {
                return Err(StoreError::Invalid(format!(
                    "embedding dim mismatch: stored {} vs new {}",
                    old.len(),
                    embedding.len()
                )));
            }
            let n = samples as f32;
            let merged: Vec<f32> = old
                .iter()
                .zip(embedding.iter())
                .map(|(a, b)| (a * n + b) / (n + 1.0))
                .collect();
            self.conn.execute(
                "UPDATE voices SET embedding = ?2, samples = samples + 1, updated_at = ?3
                 WHERE id = ?1",
                params![id, to_blob(&merged), now],
            )?;
            return Ok(id);
        }
        self.conn.execute(
            "INSERT INTO voices(subject, model, dim, embedding, samples, created_at, updated_at)
             VALUES (?1, ?2, ?3, ?4, 1, ?5, ?5)",
            params![subject, model, embedding.len() as i64, to_blob(embedding), now],
        )?;
        Ok(self.conn.last_insert_rowid())
    }

    /// Closest enrolled speaker above `threshold`, if any.
    pub fn identify_voice(
        &self,
        model: &str,
        embedding: &[f32],
        threshold: f32,
    ) -> Result<Option<crate::voice::VoiceMatch>> {
        let mut stmt = self
            .conn
            .prepare("SELECT subject, embedding FROM voices WHERE model = ?1")?;
        let rows = stmt.query_map(params![model], |r| {
            Ok((r.get::<_, String>(0)?, r.get::<_, Vec<u8>>(1)?))
        })?;
        let mut enrolled: Vec<(String, Vec<f32>)> = Vec::new();
        for row in rows {
            let (subject, blob) = row?;
            enrolled.push((subject, from_blob(&blob)));
        }
        Ok(crate::voice::best_match(
            embedding,
            enrolled.iter().map(|(s, e)| (s.as_str(), e.as_slice())),
            threshold,
        ))
    }

    /// Enrolled voice profiles: subject, model, sample count. No embeddings.
    pub fn voice_profiles(&self, subject: Option<&str>) -> Result<Vec<(String, String, i64)>> {
        let mut stmt = self.conn.prepare(
            "SELECT subject, model, samples FROM voices
             WHERE (?1 IS NULL OR subject = ?1) ORDER BY subject, model",
        )?;
        let rows = stmt.query_map(params![subject], |r| {
            Ok((r.get(0)?, r.get(1)?, r.get(2)?))
        })?;
        Ok(rows.collect::<rusqlite::Result<Vec<_>>>()?)
    }

    /// Sum one numeric metadata field across atoms visible to `policy`
    /// (which carries the time window). Powers questions like
    /// "сколько задонатили за прошлую неделю".
    pub fn aggregate_meta(
        &self,
        field: &str,
        label_field: Option<&str>,
        policy: &RecallPolicy,
    ) -> Result<Aggregate> {
        let mut stmt = self.conn.prepare(
            "SELECT context, sensitivity, meta, COALESCE(occurred_at, created_at)
               FROM atoms WHERE meta IS NOT NULL",
        )?;
        let rows = stmt.query_map([], |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, String>(2)?,
                r.get::<_, i64>(3)?,
            ))
        })?;

        let mut agg = Aggregate {
            field: field.to_string(),
            ..Default::default()
        };
        let mut labels: HashMap<String, (f64, i64)> = HashMap::new();
        for row in rows {
            let (context, sensitivity, meta, at) = row?;
            let Some(sensitivity) = Sensitivity::parse(&sensitivity) else {
                continue;
            };
            if !policy.allows_at(&context, sensitivity, at) {
                continue;
            }
            let Ok(value) = serde_json::from_str::<serde_json::Value>(&meta) else {
                continue;
            };
            let Some(num) = value.get(field).and_then(as_f64) else {
                continue;
            };
            agg.total += num;
            agg.count += 1;
            if let Some(lf) = label_field {
                if let Some(label) = value.get(lf).and_then(|v| v.as_str()) {
                    let entry = labels.entry(label.to_string()).or_default();
                    entry.0 += num;
                    entry.1 += 1;
                }
            }
        }
        agg.by_label = labels
            .into_iter()
            .map(|(label, (total, count))| LabelAggregate {
                label,
                total,
                count,
            })
            .collect();
        agg.by_label
            .sort_by(|a, b| b.total.partial_cmp(&a.total).unwrap_or(std::cmp::Ordering::Equal));
        Ok(agg)
    }

    /// Profile claims visible to `policy`, most important first.
    /// `subject` narrows to one person (`twitch:123`), `None` means all.
    pub fn profile_atoms(
        &self,
        policy: &RecallPolicy,
        subject: Option<&str>,
        limit: usize,
    ) -> Result<Vec<Atom>> {
        let mut stmt = self.conn.prepare(
            "SELECT * FROM atoms WHERE (kind = 'profile' OR level >= 4)
               AND (?1 IS NULL OR subject = ?1)
             ORDER BY importance DESC, updated_at DESC LIMIT ?2",
        )?;
        let rows = stmt.query_map(params![subject, limit as i64], atom_from_row)?;
        let mut out = Vec::new();
        for row in rows {
            let atom = row?;
            if policy.allows(&atom.context, atom.sensitivity) {
                out.push(atom);
            }
        }
        Ok(out)
    }

    /// Compact user card (≤ `max_chars`): visible profile claims joined.
    /// This is the small always-on block the agent gets for free.
    pub fn render_profile(
        &self,
        policy: &RecallPolicy,
        subject: Option<&str>,
        max_chars: usize,
    ) -> Result<String> {
        let mut card = String::new();
        let mut seen: std::collections::HashSet<String> = std::collections::HashSet::new();
        for atom in self.profile_atoms(policy, subject, 50)? {
            let piece = atom.content.trim().trim_end_matches(['.', ';']).to_string();
            if piece.is_empty() || !seen.insert(piece.to_lowercase()) {
                continue;
            }
            let candidate = if card.is_empty() {
                piece
            } else {
                format!("{card}; {piece}")
            };
            if candidate.chars().count() > max_chars {
                break;
            }
            card = candidate;
        }
        Ok(card)
    }

    pub fn stats(&self) -> Result<Stats> {
        let mut s = Stats::default();
        s.atoms = self.count("SELECT COUNT(*) FROM atoms")?;
        s.derived = self.count("SELECT COUNT(*) FROM atoms WHERE level > 0")?;
        s.episodes = self.count("SELECT COUNT(*) FROM episodes")?;
        s.links = self.count("SELECT COUNT(*) FROM atom_links")?;
        s.recall_calls = self.count("SELECT COUNT(*) FROM recall_log")?;
        s.recall_tokens = self.count("SELECT COALESCE(SUM(tokens), 0) FROM recall_log")?;
        s.avg_recall_tokens = if s.recall_calls > 0 {
            s.recall_tokens as f64 / s.recall_calls as f64
        } else {
            0.0
        };
        s.usage_calls = self.count("SELECT COUNT(*) FROM usage_log")?;
        s.usage_tokens_in = self.count("SELECT COALESCE(SUM(tokens_in), 0) FROM usage_log")?;
        s.usage_tokens_out = self.count("SELECT COALESCE(SUM(tokens_out), 0) FROM usage_log")?;
        s.by_context = self.grouped("SELECT context, COUNT(*) FROM atoms GROUP BY 1 ORDER BY 2 DESC")?;
        s.by_kind = self.grouped("SELECT kind, COUNT(*) FROM atoms GROUP BY 1 ORDER BY 2 DESC")?;
        s.by_level = {
            let mut stmt = self
                .conn
                .prepare("SELECT level, COUNT(*) FROM atoms GROUP BY 1 ORDER BY 1")?;
            let rows = stmt.query_map([], |r| Ok((r.get::<_, i64>(0)? as u8, r.get(1)?)))?;
            rows.collect::<rusqlite::Result<Vec<_>>>()?
        };
        s.top_queries = self.grouped(
            "SELECT query, COUNT(*) FROM recall_log GROUP BY 1 ORDER BY 2 DESC LIMIT 10",
        )?;
        Ok(s)
    }

    fn count(&self, sql: &str) -> Result<i64> {
        Ok(self.conn.query_row(sql, [], |r| r.get(0))?)
    }

    fn grouped(&self, sql: &str) -> Result<Vec<(String, i64)>> {
        let mut stmt = self.conn.prepare(sql)?;
        let rows = stmt.query_map([], |r| Ok((r.get(0)?, r.get(1)?)))?;
        Ok(rows.collect::<rusqlite::Result<Vec<_>>>()?)
    }

    /// Full logical export (atoms + links) for backups. Consolidation never
    /// needs this; humans do.
    pub fn export_jsonl(&self) -> Result<String> {
        let atoms = self.list_atoms(usize::MAX >> 8, 0)?;
        let mut out = String::new();
        for a in atoms {
            out.push_str(&serde_json::to_string(&a)?);
            out.push('\n');
        }
        Ok(out)
    }

    /// Every atom at one level, oldest first, through the level index.
    /// No silent cap: consolidation must see the whole archive.
    pub fn atoms_by_level(&self, level: u8) -> Result<Vec<Atom>> {
        let mut stmt = self
            .conn
            .prepare("SELECT * FROM atoms WHERE level = ?1 ORDER BY id")?;
        let rows = stmt.query_map(params![level as i64], atom_from_row)?;
        Ok(rows.collect::<rusqlite::Result<Vec<_>>>()?)
    }

    /// Child links held by derived atoms (level > 0): how much of the archive
    /// is already represented by summaries.
    pub fn summarized_source_count(&self) -> Result<i64> {
        Ok(self.conn.query_row(
            "SELECT COUNT(*) FROM atom_links l
               JOIN atoms a ON a.id = l.parent_id
              WHERE a.level > 0",
            [],
            |r| r.get(0),
        )?)
    }

    pub fn atom_map(&self, ids: &[i64]) -> Result<HashMap<i64, Atom>> {
        let mut map = HashMap::with_capacity(ids.len());
        // One IN query per chunk instead of one query per id; 900 stays under
        // SQLite's bound-parameter limit on every build.
        for chunk in ids.chunks(900) {
            let placeholders = vec!["?"; chunk.len()].join(",");
            let sql = format!("SELECT * FROM atoms WHERE id IN ({placeholders})");
            let mut stmt = self.conn.prepare(&sql)?;
            let rows = stmt.query_map(rusqlite::params_from_iter(chunk.iter()), atom_from_row)?;
            for atom in rows {
                let atom = atom?;
                map.insert(atom.id, atom);
            }
        }
        Ok(map)
    }
}

/// Turn free text into a forgiving FTS5 query: every unique token OR-ed,
/// quoted. Duplicate tokens add nothing to an OR, so they are dropped.
fn fts_query(query: &str) -> Option<String> {
    let mut seen: HashSet<String> = HashSet::new();
    let tokens: Vec<String> = query
        .split(|c: char| !c.is_alphanumeric())
        .filter(|t| !t.is_empty())
        .filter(|t| seen.insert(t.to_lowercase()))
        .map(|t| format!("\"{}\"", t.replace('"', "\"\"")))
        .collect();
    if tokens.is_empty() {
        return None;
    }
    Some(tokens.join(" OR "))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn atom(content: &str) -> NewAtom {
        NewAtom {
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
        }
    }

    #[test]
    fn atoms_in_source_plan_uses_the_source_index() {
        let s = Store::open_in_memory().unwrap();
        let mut stmt = s
            .conn
            .prepare(
                "EXPLAIN QUERY PLAN
                 SELECT id, content FROM atoms
                  WHERE source >= ?1 AND source < ?2
                  ORDER BY source LIMIT ?3",
            )
            .unwrap();
        let plan: Vec<String> = stmt
            .query_map(params!["a", "b", 10], |r| r.get::<_, String>(3))
            .unwrap()
            .collect::<rusqlite::Result<Vec<_>>>()
            .unwrap();
        assert!(
            plan.iter().any(|step| step.contains("atoms_source_idx")),
            "chapter drill-down must be an index range, got {plan:?}"
        );
    }

    #[test]
    fn texts_in_source_reads_one_subtree_by_range() {
        let mut s = Store::open_in_memory().unwrap();
        let mut inside = atom("париж это столица");
        inside.source = Some("doc:1:1:0".into());
        let inside_id = s.insert_atom(&inside, None).unwrap().id;
        let mut child = atom("франция и её города");
        child.source = Some("doc:1:1:1".into());
        let child_id = s.insert_atom(&child, None).unwrap().id;
        let mut elsewhere = atom("париж в другом месте");
        elsewhere.source = Some("doc:1:10:0".into());
        s.insert_atom(&elsewhere, None).unwrap();

        // The prefix has a trailing delimiter, so chapter 1 never matches 10.
        let ids: Vec<i64> = s
            .texts_in_source("doc:1:1:", 100)
            .unwrap()
            .into_iter()
            .map(|(id, _)| id)
            .collect();
        assert_eq!(ids, vec![inside_id, child_id]);
        assert!(s.texts_in_source("doc:2:", 100).unwrap().is_empty());
    }

    #[test]
    fn document_dedupe_respects_source_but_other_kinds_do_not() {
        let mut s = Store::open_in_memory().unwrap();
        let mut doc = atom("Повторяющаяся фраза.");
        doc.kind = Kind::Document;
        doc.source = Some("doc:1:1".into());
        let a = s.insert_atom(&doc, None).unwrap();
        doc.source = Some("doc:1:2".into());
        let b = s.insert_atom(&doc, None).unwrap();
        assert_ne!(
            a.id, b.id,
            "the same sentence in another chapter is another place"
        );
        let c = s.insert_atom(&doc, None).unwrap();
        assert_eq!(b.id, c.id);
        assert!(c.reinforced, "same source still dedupes");

        // Non-document atoms keep the text-only identity.
        let mut fact = atom("user likes rust");
        fact.source = Some("a".into());
        let x = s.insert_atom(&fact, None).unwrap();
        fact.source = Some("b".into());
        let y = s.insert_atom(&fact, None).unwrap();
        assert_eq!(x.id, y.id);
    }

    #[test]
    fn dedupe_reinforces_instead_of_duplicating() {
        let mut s = Store::open_in_memory().unwrap();
        let a = s.insert_atom(&atom("user likes rust"), None).unwrap();
        let b = s.insert_atom(&atom("user  likes RUST"), None).unwrap();
        assert_eq!(a.id, b.id);
        assert!(b.reinforced);
        assert_eq!(s.stats().unwrap().atoms, 1);
        let stored = s.get_atom(a.id).unwrap().unwrap();
        assert_eq!(stored.use_count, 1);
        assert_eq!(stored.content, "user likes rust"); // content never rewritten
    }

    #[test]
    fn same_text_different_sensitivity_is_a_separate_atom() {
        let mut s = Store::open_in_memory().unwrap();
        let mut normal = atom("same words");
        normal.context = "personal".into();
        let mut secret = atom("same words");
        secret.context = "personal".into();
        secret.sensitivity = Sensitivity::Secret;
        let a = s.insert_atom(&normal, None).unwrap();
        let b = s.insert_atom(&secret, None).unwrap();
        assert_ne!(a.id, b.id);
        assert!(!b.reinforced);
        assert_eq!(s.stats().unwrap().atoms, 2);
        assert_eq!(
            s.get_atom(b.id).unwrap().unwrap().sensitivity,
            Sensitivity::Secret
        );
    }

    #[test]
    fn entity_aliases_match_word_starts_and_index_mentions() {
        let mut s = Store::open_in_memory().unwrap();
        let id = s.upsert_entity("person", "Иван").unwrap();
        // Stem alias covers Ваня / Вани / Ваню...
        s.add_alias(id, "ван").unwrap();
        let a = s.insert_atom(&atom("Ваня любит тёмную тему"), None).unwrap().id;
        let b = s.insert_atom(&atom("диван стоит у окна"), None).unwrap().id;
        assert_ne!(a, b);
        // "диван" contains "ван" but not at a word start: no mention.
        assert_eq!(s.atoms_for_entities(&[id], 10).unwrap(), vec![a]);
        assert_eq!(s.entities_in_text("спроси у Вани").unwrap(), vec![id]);
        assert_eq!(
            s.entities_in_text("диван у окна").unwrap(),
            Vec::<i64>::new()
        );
    }

    #[test]
    fn atoms_by_level_filters_in_sql_and_counts_summary_sources() {
        let mut s = Store::open_in_memory().unwrap();
        let raw = s.insert_atom(&atom("raw one"), None).unwrap().id;
        let mut summary = atom("level one");
        summary.level = 1;
        summary.sources = vec![raw];
        s.insert_atom(&summary, None).unwrap();

        let raws = s.atoms_by_level(0).unwrap();
        assert_eq!(raws.len(), 1);
        assert_eq!(raws[0].content, "raw one");
        assert_eq!(s.atoms_by_level(1).unwrap().len(), 1);
        assert_eq!(s.summarized_source_count().unwrap(), 1);
    }

    #[test]
    fn atom_map_spans_multiple_parameter_chunks() {
        let mut s = Store::open_in_memory().unwrap();
        let a = s.insert_atom(&atom("first"), None).unwrap().id;
        let b = s.insert_atom(&atom("second"), None).unwrap().id;
        // More ids than one IN chunk holds; only the real ones come back.
        let mut ids = vec![a, b];
        ids.extend(10_000..10_899);
        let map = s.atom_map(&ids).unwrap();
        assert_eq!(map.len(), 2);
        assert_eq!(map[&a].content, "first");
        assert_eq!(map[&b].content, "second");
    }

    #[test]
    fn alias_cache_is_invalidated_by_new_aliases() {
        let mut s = Store::open_in_memory().unwrap();
        let ivan = s.upsert_entity("person", "Иван").unwrap();
        // First lookup builds the cached index...
        assert!(s.entities_in_text("Саша").unwrap().is_empty());
        // ...and a new alias must invalidate it.
        let sasha = s.upsert_entity("person", "Саша").unwrap();
        assert_eq!(s.entities_in_text("Саша пришла").unwrap(), vec![sasha]);
        assert_eq!(s.entities_in_text("спроси у Ивана").unwrap(), vec![ivan]);
    }

    #[test]
    fn bulk_reindex_matches_per_atom_indexing() {
        let mut s = Store::open_in_memory().unwrap();
        let ivan = s.upsert_entity("person", "Иван").unwrap();
        s.add_alias(ivan, "ван").unwrap();
        let maria = s.upsert_entity("person", "Мария").unwrap();
        let a = s.insert_atom(&atom("Ваня и Мария"), None).unwrap().id;
        let b = s.insert_atom(&atom("диван у окна"), None).unwrap().id;

        let bulk = s.reindex_mentions().unwrap();
        assert_eq!(bulk, 2);
        assert_eq!(s.atoms_for_entities(&[ivan], 10).unwrap(), vec![a]);
        assert_eq!(s.atoms_for_entities(&[maria], 10).unwrap(), vec![a]);

        s.conn.execute("DELETE FROM entity_mentions", []).unwrap();
        let single = s.index_mentions(a, "Ваня и Мария").unwrap()
            + s.index_mentions(b, "диван у окна").unwrap();
        assert_eq!(single, bulk);
    }

    #[test]
    fn preferences_are_a_summed_journal() {
        let mut s = Store::open_in_memory().unwrap();
        s.log_preference("user:self", "music", "rock", 1.0).unwrap();
        s.log_preference("user:self", "music", "pop", -1.0).unwrap();
        s.log_preference("user:self", "music", "rock", 0.5).unwrap();
        s.log_preference("user:other", "music", "jazz", 2.0).unwrap();

        let prefs = s.preferences("user:self").unwrap();
        assert_eq!(prefs.len(), 2);
        assert_eq!(prefs[0].choice, "rock");
        assert_eq!(prefs[0].weight, 1.5);
        assert_eq!(prefs[1].choice, "pop");
        assert_eq!(prefs[1].weight, -1.0);
        assert!(s.log_preference("", "music", "rock", 1.0).is_err());
    }

    #[test]
    fn tool_calls_are_paired_logged_and_aggregated() {
        let mut s = Store::open_in_memory().unwrap();
        let episode = s.add_episode(Some("discord"), 1_000).unwrap();
        let (call, result) = s
            .log_tool_call(
                Some(episode),
                "personal",
                "spotify.play",
                &serde_json::json!({"track": "x"}),
                ToolStatus::Ok,
                "playing",
            )
            .unwrap();
        s.log_tool_call(
            Some(episode),
            "personal",
            "spotify.play",
            &serde_json::json!({"track": "y"}),
            ToolStatus::Error,
            "unknown track",
        )
        .unwrap();

        assert_eq!(
            s.neighbors(call).unwrap(),
            vec![(result, "tool_result_of".to_string())]
        );

        let stats = s.tool_stats().unwrap();
        assert_eq!(stats.len(), 1);
        assert_eq!(stats[0].tool, "spotify.play");
        assert_eq!(stats[0].ok, 1);
        assert_eq!(stats[0].errors, 1);
        assert_eq!(stats[0].top_error.as_deref(), Some("unknown track"));
        assert_eq!(stats[0].call_ids.len(), 2);

        assert_eq!(s.consolidate_tools("tools").unwrap(), 1);
        assert_eq!(
            s.consolidate_tools("tools").unwrap(),
            0,
            "second run reinforces instead of duplicating"
        );
        let (derived, sources): (i64, i64) = s
            .conn
            .query_row(
                "SELECT id, (SELECT COUNT(*) FROM atom_links
                              WHERE parent_id = atoms.id AND relation = 'summarizes')
                   FROM atoms WHERE context = 'tools'",
                [],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .unwrap();
        assert_eq!(s.sources_of(derived).unwrap().len(), 2);
        assert_eq!(sources, 2);

        let attached: i64 = s
            .conn
            .query_row(
                "SELECT COUNT(*) FROM atom_episodes WHERE episode_id = ?1",
                params![episode],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(attached, 4, "two calls + two results in the session");

        s.end_episode(episode).unwrap();
        let ended: Option<i64> = s
            .conn
            .query_row(
                "SELECT ended_at FROM episodes WHERE id = ?1",
                params![episode],
                |r| r.get(0),
            )
            .unwrap();
        assert!(ended.is_some());
    }

    #[test]
    fn topic_shelves_link_by_shared_atoms() {
        let mut s = Store::open_in_memory().unwrap();
        let math = s.upsert_facet(None, "math", "topic").unwrap();
        let physics = s.upsert_facet(None, "physics", "topic").unwrap();
        for text in ["математика и физика", "математика в физике"] {
            s.insert_atom(&atom(text), None).unwrap();
        }
        s.rebuild_facets().unwrap();
        assert!(s.related_facets(&[math]).unwrap().contains(&physics));
        assert!(s.related_facets(&[physics]).unwrap().contains(&math));
    }

    #[test]
    fn related_facets_walks_one_step_and_entities_reach_shelves() {
        let mut s = Store::open_in_memory().unwrap();
        let geo = s.upsert_facet(None, "geography", "topic").unwrap();
        let cities = s.upsert_facet(Some(geo), "cities", "topic").unwrap();
        let math = s.upsert_facet(None, "math", "topic").unwrap();
        assert_eq!(s.related_facets(&[cities]).unwrap(), vec![geo]);
        assert_eq!(s.related_facets(&[geo]).unwrap(), vec![cities]);

        let entity = s.upsert_entity("person", "Иван").unwrap();
        s.insert_atom(&atom("Иван любит Францию"), None).unwrap();
        s.rebuild_facets().unwrap();
        let shelves = s.facets_for_entities(&[entity]).unwrap();
        assert!(shelves.contains(&geo));
        assert!(!shelves.contains(&math));
    }

    #[test]
    fn facets_assign_by_source_and_terms_and_match_word_starts() {
        let mut s = Store::open_in_memory().unwrap();
        let geo = s.upsert_facet(None, "geography", "topic").unwrap();

        let fact = s
            .insert_atom(&atom("Париж столица Франции"), None)
            .unwrap()
            .id;
        let mut doc = atom("глава про Францию");
        doc.kind = Kind::Document;
        let book = s.insert_atom(&doc, None).unwrap().id;

        let assigned = s.rebuild_facets().unwrap();
        assert!(assigned >= 3, "assigned={assigned}");
        let names = |f: Vec<crate::model::Facet>| -> Vec<String> {
            f.into_iter().map(|facet| facet.name).collect()
        };
        let fact_facets = names(s.facets_of(fact).unwrap());
        assert!(fact_facets.contains(&"geography".to_string()));
        assert!(fact_facets.contains(&"chats".to_string()));
        let book_facets = names(s.facets_of(book).unwrap());
        assert!(book_facets.contains(&"books".to_string()));

        assert_eq!(s.facets_in_text("столица Франции").unwrap(), vec![geo]);
        assert!(s.facets_in_text("диван").unwrap().is_empty());
    }

    #[test]
    fn concepts_link_translations_without_merging_them() {
        let mut s = Store::open_in_memory().unwrap();
        let v = vec![0.5f32, 0.5, 0.5, 0.5];
        let ru = s.insert_atom(&atom("Париж - столица Франции"), Some(&v)).unwrap().id;
        let en = s.insert_atom(&atom("Paris is the capital of France"), Some(&v)).unwrap().id;
        let mut other = atom("Paris is the capital of France");
        other.context = "work".into();
        let far = s.insert_atom(&other, Some(&v)).unwrap().id;

        let concepts = s.cluster_concepts(0.9).unwrap();
        assert_eq!(concepts, 2, "one concept per context");

        let ru_atom = s.get_atom(ru).unwrap().unwrap();
        let en_atom = s.get_atom(en).unwrap().unwrap();
        let far_atom = s.get_atom(far).unwrap().unwrap();
        assert_eq!(ru_atom.lang, "ru");
        assert_eq!(en_atom.lang, "en");
        assert_eq!(ru_atom.concept_id, en_atom.concept_id);
        assert_ne!(ru_atom.concept_id, far_atom.concept_id);
        assert_eq!(ru_atom.content, "Париж - столица Франции", "text is never merged");
    }

    #[test]
    fn assoc_links_neighbours_inside_a_context_and_activation_spreads() {
        let mut s = Store::open_in_memory().unwrap();
        let a = s.insert_atom(&atom("Париж столица Франции"), None).unwrap().id;
        let b = s.insert_atom(&atom("Франция большая страна"), None).unwrap().id;
        let mut other = atom("другой контекст");
        other.context = "work".into();
        let c = s.insert_atom(&other, None).unwrap().id;

        let edges = s.build_assoc(1).unwrap();
        assert_eq!(edges, 2, "one co_occurs + one follows, nothing across contexts");
        assert_eq!(s.assoc_neighbors(a).unwrap(), vec![(b, 2)]);
        assert!(s.assoc_neighbors(c).unwrap().is_empty());

        let activated = s.activate(&[a], 1, 0.5, 10).unwrap();
        assert_eq!(activated.len(), 1);
        assert_eq!(activated[0].0, b);
        assert!((activated[0].1 - 0.5).abs() < 1e-9);
        assert!(activated.iter().all(|(id, _)| *id != c));
    }

    #[test]
    fn classify_scores_living_atoms_skips_documents_and_links_duplicates() {
        let mut s = Store::open_in_memory().unwrap();
        let v = vec![0.5f32, 0.5, 0.5, 0.5];
        let a = s
            .insert_atom(&atom("Иван любит тёмную тему"), Some(&v))
            .unwrap()
            .id;
        let b = s
            .insert_atom(&atom("Ваня обожает тёмную тему"), Some(&v))
            .unwrap()
            .id;
        let mut doc = atom("страница книги");
        doc.kind = Kind::Document;
        let d = s.insert_atom(&doc, Some(&v)).unwrap().id;

        let report = s.classify(3, 0.70, 0.85, 0.95).unwrap();
        assert_eq!(report.classified, 2, "documents are not novelty-classified");
        assert_eq!(report.same_as, 1);
        assert_eq!(s.get_atom(a).unwrap().unwrap().novelty, 0.0);
        assert_eq!(s.get_atom(b).unwrap().unwrap().novelty, 0.0);
        assert_eq!(
            s.get_atom(d).unwrap().unwrap().novelty,
            0.5,
            "document keeps the default"
        );
        assert!(s
            .neighbors(a)
            .unwrap()
            .iter()
            .any(|(other, relation)| *other == b && relation == "same_as"));
        assert!(s.neighbors(d).unwrap().is_empty());
    }

    #[test]
    fn voice_enrollment_averages_and_identifies() {
        let mut s = Store::open_in_memory().unwrap();
        s.enroll_voice("twitch:ivan", "manual", &[1.0, 0.0, 0.0]).unwrap();
        s.enroll_voice("twitch:maria", "manual", &[0.0, 1.0, 0.0]).unwrap();

        let m = s
            .identify_voice("manual", &[0.9, 0.1, 0.0], 0.75)
            .unwrap()
            .unwrap();
        assert_eq!(m.subject, "twitch:ivan");

        // second sample updates the running average instead of adding a row
        s.enroll_voice("twitch:ivan", "manual", &[1.0, 0.0, 0.0]).unwrap();
        let profiles = s.voice_profiles(Some("twitch:ivan")).unwrap();
        assert_eq!(profiles.len(), 1);
        assert_eq!(profiles[0].2, 2);

        // unknown speaker is rejected
        assert!(s
            .identify_voice("manual", &[0.0, 0.0, 1.0], 0.75)
            .unwrap()
            .is_none());
    }

    #[test]
    fn profile_card_respects_policy_and_cap() {
        let mut s = Store::open_in_memory().unwrap();
        let mut visible = atom("живёт в Москве, любит Rust");
        visible.kind = Kind::Profile;
        visible.level = LEVEL_PROFILE;
        s.insert_atom(&visible, None).unwrap();
        let mut secret = atom("секрет: пароль от банка 1234");
        secret.kind = Kind::Profile;
        secret.level = LEVEL_PROFILE;
        secret.sensitivity = Sensitivity::Secret;
        s.insert_atom(&secret, None).unwrap();

        let card = s.render_profile(&RecallPolicy::default(), None, 200).unwrap();
        assert!(card.contains("Москве"));
        assert!(!card.contains("пароль"));

        let card = s.render_profile(&RecallPolicy::everything(), None, 200).unwrap();
        assert!(card.contains("пароль"));

        let short = s.render_profile(&RecallPolicy::everything(), None, 10).unwrap();
        assert!(short.chars().count() <= 10);
    }

    #[test]
    fn fts_finds_russian_text() {
        let mut s = Store::open_in_memory().unwrap();
        s.insert_atom(&atom("пользователь любит ржавчину и память"), None)
            .unwrap();
        let ids = s.search_fts("память", 10).unwrap();
        assert_eq!(ids.len(), 1);
    }

    #[test]
    fn fts_query_is_injection_safe() {
        let mut s = Store::open_in_memory().unwrap();
        s.insert_atom(&atom("hello world"), None).unwrap();
        assert!(s.search_fts("hello NEAR( world", 10).is_ok());
        assert!(s.search_fts("\"unbalanced", 10).is_ok());
    }

    #[test]
    fn lazy_index_sees_rows_written_before_and_after_open() {
        let dir = std::env::temp_dir().join(format!("astra-lazy-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let db = dir.join("mem.db");

        let a = {
            let mut s = Store::open(&db).unwrap();
            s.insert_atom(&atom("alpha"), Some(&[1.0, 0.0])).unwrap().id
        };
        let mut s = Store::open(&db).unwrap();
        // Written while the index is still lazy: must not be lost.
        let b = s.insert_atom(&atom("beta"), Some(&[0.0, 1.0])).unwrap().id;
        let ids: Vec<i64> = s
            .vector_search(&[1.0, 1.0], 2)
            .unwrap()
            .into_iter()
            .map(|(id, _)| id)
            .collect();
        assert!(ids.contains(&a), "row from before open");
        assert!(ids.contains(&b), "row written after open");
        drop(s);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(feature = "ann")]
    #[test]
    fn ann_index_syncs_incrementally_and_never_touches_atoms() {
        let dir = std::env::temp_dir().join(format!("astra-ann-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let db = dir.join("mem.db");

        let (a, b) = {
            let mut s = Store::open_with_ann(&db, 32, 2).unwrap();
            let a = s.insert_atom(&atom("alpha"), Some(&[1.0, 0.0])).unwrap().id;
            let b = s.insert_atom(&atom("beta"), Some(&[0.0, 1.0])).unwrap().id;
            (a, b)
        };

        // Reopen: atoms written after the last sync are appended past the
        // watermark instead of rebuilding the whole index.
        let mut s = Store::open_with_ann(&db, 32, 2).unwrap();
        assert_eq!(s.ann_watermark().unwrap(), b);
        let hits: Vec<i64> = s
            .vector_search(&[1.0, 0.0], 2)
            .unwrap()
            .into_iter()
            .map(|(id, _)| id)
            .collect();
        assert!(hits.contains(&a) && hits.contains(&b));
        assert_eq!(s.get_atom(a).unwrap().unwrap().content, "alpha");

        // A lost watermark is healed from the file, not by dropping atoms.
        s.conn.execute("DELETE FROM ann_state", []).unwrap();
        drop(s);
        let s = Store::open_with_ann(&db, 32, 2).unwrap();
        assert_eq!(s.embedding_count().unwrap(), 2);
        assert_eq!(s.ann_watermark().unwrap(), b);
        assert_eq!(s.get_atom(b).unwrap().unwrap().content, "beta");
        drop(s);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
