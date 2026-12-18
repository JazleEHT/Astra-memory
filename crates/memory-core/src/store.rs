use crate::embed::{from_blob, to_blob};
use crate::model::*;
use rusqlite::{params, Connection, OptionalExtension, Row};
use std::collections::HashMap;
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

pub struct Store {
    conn: Connection,
    clock: Clock,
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
        created_at: row.get("created_at")?,
        updated_at: row.get("updated_at")?,
        last_used_at: row.get("last_used_at")?,
        use_count: row.get("use_count")?,
    })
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

    pub fn open_in_memory() -> Result<Self> {
        Self::open_in_memory_with_clock(system_clock())
    }

    /// In-memory store with an injected clock.
    pub fn open_in_memory_with_clock(clock: Clock) -> Result<Self> {
        let conn = Connection::open_in_memory()?;
        Self::from_conn(conn, clock)
    }

    fn from_conn(conn: Connection, clock: Clock) -> Result<Self> {
        conn.execute_batch("PRAGMA journal_mode = WAL; PRAGMA synchronous = NORMAL;")?;
        let mut store = Self { conn, clock };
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
        for sql in statements {
            self.conn.execute(sql, [])?;
        }
        // Index after the column is guaranteed to exist (fresh or migrated).
        self.conn
            .execute("CREATE INDEX IF NOT EXISTS atoms_subject_idx ON atoms(subject)", [])?;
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
        for id in ids {
            self.conn.execute(
                "UPDATE atoms SET use_count = use_count + 1, last_used_at = ?2 WHERE id = ?1",
                params![id, now],
            )?;
        }
        Ok(())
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

    /// Write one atom. Identical content in the same context *and sensitivity*
    /// is never duplicated: the existing atom is reinforced instead (content
    /// untouched).
    pub fn insert_atom(&mut self, new: &NewAtom, embedding: Option<&[f32]>) -> Result<InsertOutcome> {
        let now = self.now();
        let hash = atom_hash(&new.content, new.sensitivity);
        let legacy = content_hash(&new.content);
        let existing: Option<i64> = self
            .conn
            .query_row(
                "SELECT id FROM atoms WHERE content_hash = ?1 AND context = ?2 AND sensitivity = ?3",
                params![hash, new.context, new.sensitivity.as_str()],
                |r| r.get(0),
            )
            .optional()?;
        // Rows written before sensitivity was part of the identity still
        // dedupe correctly.
        let existing = match existing {
            Some(id) => Some(id),
            None if hash != legacy => self
                .conn
                .query_row(
                    "SELECT id FROM atoms
                      WHERE content_hash = ?1 AND context = ?2 AND sensitivity = ?3",
                    params![legacy, new.context, new.sensitivity.as_str()],
                    |r| r.get(0),
                )
                .optional()?,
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
        self.conn.execute(
            "INSERT INTO atoms
               (kind, context, sensitivity, content, level, occurred_at, subject, source, meta,
                importance, confidence, created_at, updated_at, content_hash, embedding, dim)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?12, ?13, ?14, ?15)",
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
            ],
        )?;
        let id = self.conn.last_insert_rowid();
        for src in &new.sources {
            self.link(*src, id, "summarizes")?;
        }
        Ok(InsertOutcome {
            id,
            reinforced: false,
        })
    }

    pub fn link(&mut self, child_id: i64, parent_id: i64, relation: &str) -> Result<()> {
        self.conn.execute(
            "INSERT OR IGNORE INTO atom_links(parent_id, child_id, relation)
             VALUES (?1, ?2, ?3)",
            params![parent_id, child_id, relation],
        )?;
        Ok(())
    }

    pub fn sources_of(&self, parent_id: i64) -> Result<Vec<i64>> {
        let mut stmt = self
            .conn
            .prepare("SELECT child_id FROM atom_links WHERE parent_id = ?1")?;
        let rows = stmt.query_map(params![parent_id], |r| r.get(0))?;
        Ok(rows.collect::<rusqlite::Result<Vec<i64>>>()?)
    }

    pub fn parents_of(&self, child_id: i64) -> Result<Vec<i64>> {
        let mut stmt = self
            .conn
            .prepare("SELECT parent_id FROM atom_links WHERE child_id = ?1")?;
        let rows = stmt.query_map(params![child_id], |r| r.get(0))?;
        Ok(rows.collect::<rusqlite::Result<Vec<i64>>>()?)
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

    pub fn list_atoms(&self, limit: usize, offset: usize) -> Result<Vec<Atom>> {
        let mut stmt = self.conn.prepare(
            "SELECT * FROM atoms ORDER BY created_at DESC, id DESC LIMIT ?1 OFFSET ?2",
        )?;
        let rows = stmt.query_map(params![limit as i64, offset as i64], |r| atom_from_row(r))?;
        Ok(rows.collect::<rusqlite::Result<Vec<_>>>()?)
    }

    /// BM25 search. Returns atom ids best-first.
    pub fn search_fts(&self, query: &str, limit: usize) -> Result<Vec<i64>> {
        let Some(fts) = fts_query(query) else {
            return Ok(Vec::new());
        };
        let mut stmt = self.conn.prepare(
            "SELECT rowid FROM atoms_fts WHERE atoms_fts MATCH ?1
             ORDER BY bm25(atoms_fts) LIMIT ?2",
        )?;
        let rows = stmt.query_map(params![fts, limit as i64], |r| r.get(0))?;
        Ok(rows.collect::<rusqlite::Result<Vec<i64>>>()?)
    }

    /// All stored embeddings. v0 scans them; an ANN index slots in later
    /// behind this same call.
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

    pub fn atom_map(&self, ids: &[i64]) -> Result<HashMap<i64, Atom>> {
        let mut map = HashMap::with_capacity(ids.len());
        for id in ids {
            if let Some(a) = self.get_atom(*id)? {
                map.insert(*id, a);
            }
        }
        Ok(map)
    }
}

/// Turn free text into a forgiving FTS5 query: every token OR-ed, quoted.
fn fts_query(query: &str) -> Option<String> {
    let tokens: Vec<String> = query
        .split(|c: char| !c.is_alphanumeric())
        .filter(|t| !t.is_empty())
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
}
