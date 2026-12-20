use serde::{Deserialize, Serialize};

/// Summarization ladder. Every atom lives on one level; higher levels are
/// *derived views* over lower ones and never replace them.
pub const LEVEL_RAW: u8 = 0;
/// One exchange pair ("привет" / "ответ").
pub const LEVEL_EXCHANGE: u8 = 1;
/// A dialog episode.
pub const LEVEL_EPISODE: u8 = 2;
/// A topic / thread across episodes.
pub const LEVEL_TOPIC: u8 = 3;
/// A claim in the living user profile.
pub const LEVEL_PROFILE: u8 = 4;

/// How dangerous a memory is to leak.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Sensitivity {
    Normal,
    Private,
    Secret,
}

impl Sensitivity {
    pub fn as_str(self) -> &'static str {
        match self {
            Sensitivity::Normal => "normal",
            Sensitivity::Private => "private",
            Sensitivity::Secret => "secret",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "normal" => Some(Sensitivity::Normal),
            "private" => Some(Sensitivity::Private),
            "secret" => Some(Sensitivity::Secret),
            _ => None,
        }
    }
}

/// What kind of memory atom this is.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Kind {
    /// Durable fact about the user or their world.
    Fact,
    /// Like / dislike / style preference.
    Preference,
    /// Something that happened at a point in time (donations, milestones...).
    Event,
    /// Something the user asked for.
    Request,
    /// Explicit correction of a previous belief.
    Correction,
    /// A decision that was made.
    Decision,
    /// Part of the living user profile (identity claims).
    Profile,
    /// L1 summary of a single exchange pair.
    Exchange,
    /// L2+ summary of a larger chunk.
    Summary,
    /// Lossless chunk of a static document (book, article, dump).
    Document,
    /// Text derived from a media file (caption, transcript); the original
    /// bytes live in the media archive, the atom only points at them.
    Media,
    /// One tool invocation: what the agent called with which arguments.
    ToolCall,
    /// What the tool answered: output or error.
    ToolResult,
}

/// Machine outcome of one tool call. The runtime decides, not the model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ToolStatus {
    Ok,
    Error,
}

impl ToolStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            ToolStatus::Ok => "ok",
            ToolStatus::Error => "error",
        }
    }
}

/// One aggregated user preference: the sum of all logged deltas.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Preference {
    pub subject: String,
    pub domain: String,
    pub choice: String,
    pub weight: f64,
}

/// Aggregated reliability of one tool across stored calls.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolStat {
    pub tool: String,
    pub ok: usize,
    pub errors: usize,
    pub top_error: Option<String>,
    /// Every call atom behind these numbers (provenance for derived rules).
    pub call_ids: Vec<i64>,
}

impl Kind {
    pub fn as_str(self) -> &'static str {
        match self {
            Kind::Fact => "fact",
            Kind::Preference => "preference",
            Kind::Event => "event",
            Kind::Request => "request",
            Kind::Correction => "correction",
            Kind::Decision => "decision",
            Kind::Profile => "profile",
            Kind::Exchange => "exchange",
            Kind::Summary => "summary",
            Kind::Document => "document",
            Kind::Media => "media",
            Kind::ToolCall => "tool_call",
            Kind::ToolResult => "tool_result",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "fact" => Some(Kind::Fact),
            "preference" => Some(Kind::Preference),
            "event" => Some(Kind::Event),
            "request" => Some(Kind::Request),
            "correction" => Some(Kind::Correction),
            "decision" => Some(Kind::Decision),
            "profile" => Some(Kind::Profile),
            "exchange" => Some(Kind::Exchange),
            "summary" => Some(Kind::Summary),
            "document" => Some(Kind::Document),
            "media" => Some(Kind::Media),
            "tool_call" => Some(Kind::ToolCall),
            "tool_result" => Some(Kind::ToolResult),
            _ => None,
        }
    }

    /// Only living, user-facing claims are classified by novelty.
    ///
    /// Static documents never change and derived summaries carry no new
    /// information, so measuring their novelty would be wasted work.
    pub fn is_novelty_classified(self) -> bool {
        !matches!(
            self,
            Kind::Document
                | Kind::Media
                | Kind::Summary
                | Kind::Exchange
                | Kind::ToolCall
                | Kind::ToolResult
        )
    }

    /// Base importance for a freshly written atom.
    pub fn base_importance(self) -> f64 {
        match self {
            Kind::Profile => 0.9,
            Kind::Correction => 0.85,
            Kind::Preference => 0.7,
            Kind::Decision => 0.65,
            Kind::Fact => 0.6,
            Kind::Request => 0.5,
            Kind::Event => 0.5,
            Kind::Exchange => 0.15,
            Kind::Summary => 0.4,
            Kind::Document => 0.3,
            Kind::Media => 0.3,
            Kind::ToolCall => 0.2,
            Kind::ToolResult => 0.2,
        }
    }
}

/// Visibility policy for one retrieval call.
///
/// Contexts are free-form user namespaces ("personal", "work", "stream",
/// "family", "project-x"...). The policy is what a *surface* (private chat,
/// stream overlay, public bot, phone widget) is allowed to see - nothing about
/// a particular person's life is hardcoded.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RecallPolicy {
    /// Contexts this surface may read. Empty means every context.
    pub allowed_contexts: Vec<String>,
    /// Highest sensitivity this surface may read.
    pub max_sensitivity: Sensitivity,
    /// Secrets additionally require an explicit unlock.
    pub unlock_secrets: bool,
    /// Inclusive lower bound on event time (epoch ms).
    #[serde(default)]
    pub from: Option<i64>,
    /// Exclusive upper bound on event time (epoch ms).
    #[serde(default)]
    pub to: Option<i64>,
}

impl Default for RecallPolicy {
    /// Safe default: everything, but only normal-sensitivity atoms.
    fn default() -> Self {
        Self {
            allowed_contexts: Vec::new(),
            max_sensitivity: Sensitivity::Normal,
            unlock_secrets: false,
            from: None,
            to: None,
        }
    }
}

impl RecallPolicy {
    pub fn everything() -> Self {
        Self {
            allowed_contexts: Vec::new(),
            max_sensitivity: Sensitivity::Secret,
            unlock_secrets: true,
            from: None,
            to: None,
        }
    }

    pub fn within(mut self, from: Option<i64>, to: Option<i64>) -> Self {
        self.from = from;
        self.to = to;
        self
    }

    /// Hard visibility filter. This is the only place scope rules live.
    pub fn allows(&self, context: &str, sensitivity: Sensitivity) -> bool {
        if !self.allowed_contexts.is_empty()
            && !self.allowed_contexts.iter().any(|c| c == context)
        {
            return false;
        }
        match sensitivity {
            Sensitivity::Normal => true,
            Sensitivity::Private => self.max_sensitivity >= Sensitivity::Private,
            Sensitivity::Secret => {
                self.unlock_secrets && self.max_sensitivity >= Sensitivity::Secret
            }
        }
    }

    /// Visibility plus event-time window.
    pub fn allows_at(&self, context: &str, sensitivity: Sensitivity, at: i64) -> bool {
        if !self.allows(context, sensitivity) {
            return false;
        }
        self.from.map_or(true, |f| at >= f) && self.to.map_or(true, |t| at < t)
    }
}

/// A single unit of meaning stored in memory.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Atom {
    pub id: i64,
    pub kind: Kind,
    pub context: String,
    pub sensitivity: Sensitivity,
    pub content: String,
    pub level: u8,
    /// When it happened (epoch ms). Falls back to `created_at` when absent.
    pub occurred_at: Option<i64>,
    /// Whose memory this is about: `user:self`, `twitch:123`, `discord:...`.
    pub subject: Option<String>,
    pub source: Option<String>,
    pub meta: Option<serde_json::Value>,
    pub importance: f64,
    pub confidence: f64,
    /// 1 − similarity to the closest neighbour at classification time.
    /// Only meaningful for living, chat-like atoms; documents keep 0.5.
    pub novelty: f64,
    /// Detected language tag (`ru`, `en`, `zh`, ... or `und`).
    pub lang: String,
    /// Concept cluster shared by translations of the same information.
    /// Linked, never merged: each atom keeps its own text and language.
    pub concept_id: Option<i64>,
    pub created_at: i64,
    pub updated_at: i64,
    pub last_used_at: Option<i64>,
    pub use_count: i64,
}

/// Input for writing a new atom.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NewAtom {
    pub kind: Kind,
    #[serde(default = "default_context")]
    pub context: String,
    #[serde(default = "default_sensitivity")]
    pub sensitivity: Sensitivity,
    pub content: String,
    #[serde(default)]
    pub level: u8,
    /// When it happened (epoch ms). Defaults to the write time.
    #[serde(default)]
    pub occurred_at: Option<i64>,
    /// Whose memory this is about: `user:self`, `twitch:123`, `discord:...`.
    #[serde(default)]
    pub subject: Option<String>,
    #[serde(default)]
    pub source: Option<String>,
    /// Arbitrary JSON: donation amount, device, app, mood, whatever.
    #[serde(default)]
    pub meta: Option<serde_json::Value>,
    #[serde(default)]
    pub importance: Option<f64>,
    #[serde(default)]
    pub confidence: Option<f64>,
    /// Atoms this one summarizes / derives from.
    #[serde(default)]
    pub sources: Vec<i64>,
}

fn default_context() -> String {
    "default".to_string()
}

fn default_sensitivity() -> Sensitivity {
    Sensitivity::Normal
}

/// A dialog segment atoms can point back to.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Episode {
    pub id: i64,
    pub session: Option<String>,
    pub started_at: i64,
    pub ended_at: Option<i64>,
    pub summary: String,
}

/// One scored recall hit.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RecallHit {
    pub atom: Atom,
    pub score: f64,
    pub bm25_rank: Option<usize>,
    pub vector_rank: Option<usize>,
    pub tokens: usize,
    /// Covered by an already-packed higher-level summary.
    #[serde(default)]
    pub covered: bool,
    /// Set when the hit came from graph expansion, not direct search.
    #[serde(default)]
    pub graph_hop: Option<u8>,
    /// Rank in the entity-mention candidate list, when the query named an
    /// entity known to the graph.
    #[serde(default)]
    pub entity_rank: Option<usize>,
}

/// Full result of one recall call, including its own accounting.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RecallResult {
    pub query: String,
    /// Always-on compact user card (≤200 chars), already visibility-filtered.
    #[serde(default)]
    pub profile: String,
    pub hits: Vec<RecallHit>,
    pub tokens: usize,
    pub budget: usize,
    pub candidates: usize,
    pub latency_ms: u64,
    /// Top-1/top-2 margin of the vector candidates (1.0 without a choice).
    /// Calibrated on the book corpus: ≥ 1.2 meant 100% chapter precision.
    #[serde(default = "default_confidence")]
    pub confidence: f64,
}

fn default_confidence() -> f64 {
    1.0
}

/// What the librarian says to the clerk about one request. Never a hard
/// filter: the clerk always keeps the original request.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum Brief {
    /// Nothing confident enough to say: the clerk works from the request.
    Silent,
    /// Candidates but no clear winner: ask before acting.
    Clarify { question: String, options: Vec<i64> },
    /// Confident: the answer atoms plus everything that supports them.
    Assert { answer: Vec<i64>, evidence: Vec<i64> },
}

/// Aggregate counters for the inspector.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Stats {
    pub atoms: i64,
    pub derived: i64,
    pub episodes: i64,
    pub links: i64,
    pub recall_calls: i64,
    pub recall_tokens: i64,
    pub avg_recall_tokens: f64,
    pub usage_calls: i64,
    pub usage_tokens_in: i64,
    pub usage_tokens_out: i64,
    pub by_context: Vec<(String, i64)>,
    pub by_kind: Vec<(String, i64)>,
    pub by_level: Vec<(u8, i64)>,
    pub top_queries: Vec<(String, i64)>,
}

/// Outcome of a write.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InsertOutcome {
    pub id: i64,
    /// True when an identical atom already existed and was reinforced
    /// instead of duplicated.
    pub reinforced: bool,
}

/// Sum over one numeric metadata field (e.g. donations).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Aggregate {
    pub field: String,
    pub total: f64,
    pub count: i64,
    pub by_label: Vec<LabelAggregate>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LabelAggregate {
    pub label: String,
    pub total: f64,
    pub count: i64,
}

/// One shelf in the library catalog. `parent = None` is a top-level shelf.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Facet {
    pub id: i64,
    pub parent: Option<i64>,
    pub name: String,
    pub kind: String,
}

/// Outcome of one novelty-classification pass.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClassifyReport {
    /// Living atoms that got a novelty score.
    pub classified: usize,
    /// New `same_as` edges (near-duplicates).
    pub same_as: usize,
    /// New `refines` edges (same thing, more detail).
    pub refines: usize,
    /// New `similar` edges.
    pub similar: usize,
}

/// One node of the entity graph: a person, project, concept... with its
/// aliases and how many stored atoms mention it.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Entity {
    pub id: i64,
    pub entity_type: String,
    pub name: String,
    pub summary: Option<String>,
    pub aliases: Vec<String>,
    pub mentions: i64,
}
