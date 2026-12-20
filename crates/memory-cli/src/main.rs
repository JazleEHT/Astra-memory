use clap::{Args, Parser, Subcommand};
use memory_core::config::Config;
use memory_core::consolidate::{self, ConsolidateOptions};
use memory_core::embed::{EmbeddingProvider, HashEmbedding};
use memory_core::epub::EpubImage;
use memory_core::model::*;
use memory_core::pipeline::MemoryPipeline;
use memory_core::providers::{
    LlmProvider, MockProvider, OpenAiCompatProvider, OpenAiEmbedding,
};
use memory_core::store::Store;
use memory_core::timeutil;
use memory_core::RecallEngine;
use std::io::Read;
use std::path::PathBuf;
use std::time::Duration;

#[derive(Parser)]
#[command(name = "astra-memory", version, about = "Astra memory core CLI harness")]
struct Cli {
    /// SQLite memory file.
    #[arg(long, global = true, default_value = "astra-memory.db")]
    db: PathBuf,
    /// Use the ANN vector index (needs a build with --features ann).
    #[arg(long, global = true)]
    ann: bool,
    /// JSON config file (weights, thresholds, index).
    #[arg(long, global = true)]
    config: Option<PathBuf>,
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Args, Clone)]
struct ProviderOpts {
    /// LLM provider: mock | openai (any OpenAI-compatible endpoint).
    #[arg(long, default_value = "mock")]
    provider: String,
    /// Base URL, e.g. http://localhost:11434/v1 (Ollama) or https://api.openai.com/v1.
    #[arg(long)]
    base_url: Option<String>,
    #[arg(long)]
    model: Option<String>,
    /// Env var holding the API key (keys never go on the command line).
    #[arg(long, default_value = "ASTRA_API_KEY")]
    api_key_env: String,
    /// Embedder: hash | openai.
    #[arg(long, default_value = "hash")]
    embedder: String,
    #[arg(long)]
    embedding_model: Option<String>,
    #[arg(long)]
    embedding_dim: Option<usize>,
}

impl ProviderOpts {
    fn base_url(&self) -> String {
        self.base_url
            .clone()
            .unwrap_or_else(|| "http://localhost:11434/v1".into())
    }

    fn api_key(&self) -> Option<String> {
        std::env::var(&self.api_key_env)
            .ok()
            .filter(|s| !s.is_empty())
    }

    fn provider(&self, mock_reply: &str) -> Result<Box<dyn LlmProvider>, String> {
        match self.provider.as_str() {
            "mock" => Ok(Box::new(MockProvider::new(mock_reply))),
            "openai" => Ok(Box::new(OpenAiCompatProvider::new(
                self.base_url(),
                self.model.clone().unwrap_or_else(|| "llama3".into()),
                self.api_key(),
            ))),
            other => Err(format!("unknown provider '{other}' (mock|openai)")),
        }
    }

    fn embedder(&self) -> Box<dyn EmbeddingProvider> {
        match self.embedder.as_str() {
            "openai" => Box::new(OpenAiEmbedding::new(
                self.base_url(),
                self.embedding_model
                    .clone()
                    .or_else(|| self.model.clone())
                    .unwrap_or_else(|| "nomic-embed-text".into()),
                self.api_key(),
                self.embedding_dim.unwrap_or(1536),
            )),
            _ => Box::new(HashEmbedding::new(self.embedding_dim.unwrap_or(512))),
        }
    }
}

#[derive(Subcommand)]
enum Cmd {
    /// Create the database (idempotent).
    Init,
    /// Write one memory atom.
    Remember {
        content: String,
        #[arg(long, default_value = "fact")]
        kind: String,
        #[arg(long, default_value = "default")]
        context: String,
        #[arg(long, default_value = "normal")]
        sensitivity: String,
        #[arg(long, default_value_t = 0)]
        level: u8,
        /// When it happened: YYYY-MM-DD, YYYY-MM-DDTHH:MM, 7d, 2w, now.
        #[arg(long)]
        occurred_at: Option<String>,
        /// Whose memory: user:self, twitch:123, discord:...
        #[arg(long)]
        subject: Option<String>,
        #[arg(long)]
        source: Option<String>,
        /// Arbitrary JSON metadata, e.g. '{"donation": 500, "donor": "ivan"}'.
        #[arg(long)]
        meta: Option<String>,
        /// Source atom ids this atom summarizes.
        #[arg(long = "from-atom")]
        from_atom: Vec<i64>,
        #[command(flatten)]
        provider: ProviderOpts,
    },
    /// Retrieve a token-budgeted memory context.
    Recall {
        query: String,
        #[arg(long, value_delimiter = ',')]
        contexts: Vec<String>,
        #[arg(long, default_value = "normal")]
        max_sensitivity: String,
        #[arg(long)]
        unlock_secrets: bool,
        /// Lower time bound (YYYY-MM-DD, 7d, now...).
        #[arg(long)]
        from: Option<String>,
        /// Upper time bound.
        #[arg(long)]
        to: Option<String>,
        #[arg(long, default_value_t = 400)]
        budget: usize,
        #[arg(long, default_value_t = 10)]
        limit: usize,
        /// Walk the memory graph after the direct search (0 = off).
        #[arg(long, default_value_t = 1)]
        graph_hops: u8,
        /// Hops of associative activation from the direct candidates (0 = off).
        #[arg(long, default_value_t = 0)]
        assoc_hops: u8,
        #[arg(long)]
        json: bool,
        #[command(flatten)]
        provider: ProviderOpts,
    },
    /// Three-state librarian answer: silent, clarify or assert.
    Brief {
        query: String,
        #[arg(long, default_value_t = 400)]
        budget: usize,
        #[arg(long, default_value_t = 10)]
        limit: usize,
        #[arg(long)]
        json: bool,
        #[command(flatten)]
        provider: ProviderOpts,
    },
    /// Sum a numeric metadata field (donations, etc.) over a time window.
    Aggregate {
        #[arg(long)]
        field: String,
        /// Metadata field to group by, e.g. donor.
        #[arg(long)]
        label: Option<String>,
        #[arg(long, value_delimiter = ',')]
        contexts: Vec<String>,
        #[arg(long, default_value = "normal")]
        max_sensitivity: String,
        #[arg(long)]
        unlock_secrets: bool,
        #[arg(long)]
        from: Option<String>,
        #[arg(long)]
        to: Option<String>,
        #[arg(long)]
        json: bool,
    },
    /// Summarize atoms into one derived memory (LLM-backed).
    Summarize {
        #[arg(long, value_delimiter = ',')]
        ids: Vec<i64>,
        #[arg(long, default_value_t = 1)]
        level: u8,
        #[command(flatten)]
        provider: ProviderOpts,
    },
    /// Extract memory atoms from text (LLM-backed).
    Extract {
        /// Text to ingest. Omit to read --file or stdin.
        text: Option<String>,
        #[arg(long)]
        file: Option<PathBuf>,
        #[arg(long, default_value = "personal")]
        context: String,
        /// Sensitivity cap: extracted atoms can be lowered, never raised.
        #[arg(long, default_value = "secret")]
        max_sensitivity: String,
        #[command(flatten)]
        provider: ProviderOpts,
    },
    /// Show and manage the compact user profile card.
    Profile {
        #[command(subcommand)]
        action: ProfileCmd,
    },
    /// Read-only viewer surface for one person (backend for the viewer app).
    View {
        /// Whose timeline: twitch:123, discord:..., user:self.
        subject: String,
        #[arg(long, value_delimiter = ',')]
        contexts: Vec<String>,
        #[arg(long, default_value = "normal")]
        max_sensitivity: String,
        #[arg(long)]
        unlock_secrets: bool,
        #[arg(long, default_value_t = 50)]
        limit: usize,
        #[arg(long)]
        json: bool,
    },
    /// Bulk-import atoms from JSONL (one NewAtom per line).
    Import {
        /// Input file; omit to read stdin.
        file: Option<PathBuf>,
        /// Skip embeddings (faster, BM25-only recall for these atoms).
        #[arg(long)]
        no_embed: bool,
    },
    /// Voice identity: enroll and identify speakers.
    Voice {
        #[command(subcommand)]
        action: VoiceCmd,
    },
    /// List stored atoms.
    Inspect {
        #[arg(long, default_value_t = 20)]
        limit: usize,
        #[arg(long, default_value_t = 0)]
        offset: usize,
        #[arg(long)]
        full: bool,
        #[arg(long)]
        json: bool,
    },
    /// Aggregate counters.
    Stats {
        #[arg(long)]
        json: bool,
    },
    /// Show links for one atom.
    Links { atom: i64 },
    /// Explain an atom: what it is, how and why it was derived, when.
    Explain {
        atom: i64,
        #[arg(long)]
        json: bool,
    },
    /// Consolidate raw memories into derived atoms (LLM-backed).
    Consolidate {
        /// AFK mode: read limits from the meta table and log the run.
        #[arg(long)]
        auto: bool,
        /// Plan and estimate only; never writes.
        #[arg(long)]
        dry_run: bool,
        /// Max time between atoms of one group (10m, 30s, 1h, 2d...).
        #[arg(long, default_value = "10m")]
        gap: String,
        /// Stop after this many new summaries.
        #[arg(long)]
        max_groups: Option<usize>,
        /// Stop when estimated prompt tokens exceed this.
        #[arg(long)]
        budget_tokens: Option<usize>,
        /// Target level: 1 exchange, 2 episode, 3 topic.
        #[arg(long, default_value_t = 1)]
        level: u8,
        /// Repeat every N seconds until interrupted (daemon/cron hook).
        #[arg(long = "loop", value_name = "SECONDS")]
        loop_secs: Option<u64>,
        #[command(flatten)]
        provider: ProviderOpts,
    },
    /// Read or write a setting in the meta table.
    Config {
        #[command(subcommand)]
        action: ConfigCmd,
    },
    /// Dump all atoms as JSONL.
    Export { out: Option<PathBuf> },
    /// Propose safe L1 exchange groups (never writes anything).
    Plan {
        #[arg(long, default_value_t = 600_000)]
        gap_ms: i64,
        #[arg(long, default_value_t = 2)]
        min_atoms: usize,
    },
    /// Backfill similarity edges between embedded atoms (graph index).
    /// Tool call journal: log calls, see reliability.
    Tool {
        #[command(subcommand)]
        action: ToolCmd,
    },
    /// Sessions (episodes): open and close.
    Session {
        #[command(subcommand)]
        action: SessionCmd,
    },
    /// Record one preference change (weight delta, append-only).
    Prefer {
        domain: String,
        choice: String,
        #[arg(default_value_t = 1.0)]
        delta: f64,
        #[arg(long, default_value = "user:self")]
        subject: String,
    },
    /// Aggregated preference weights for one subject.
    Prefers {
        #[arg(long, default_value = "user:self")]
        subject: String,
    },
    /// Library catalog: shelves, keywords, assignments.
    Facet {
        #[command(subcommand)]
        action: FacetCmd,
    },
    /// Cluster atoms that carry the same information across languages.
    Concepts {
        #[arg(long, default_value_t = 0.90)]
        threshold: f32,
    },
    /// Build the associative graph: co-occurrence and follow transitions.
    Associate {
        /// How many following atoms each atom links to (default from config).
        #[arg(long)]
        window: Option<usize>,
    },
    /// Classify living atoms by novelty and link near-duplicates.
    Classify {
        /// All thresholds default from the config file.
        #[arg(long)]
        k: Option<usize>,
        #[arg(long)]
        similar: Option<f32>,
        #[arg(long)]
        refines: Option<f32>,
        #[arg(long)]
        same_as: Option<f32>,
    },
    /// Entity graph: canonical nodes, aliases, mentions.
    Entity {
        #[command(subcommand)]
        action: EntityCmd,
    },
    /// Ingest a document (EPUB or plain text) as lossless chunk atoms.
    Ingest {
        file: PathBuf,
        /// Stable document id; defaults to the file stem.
        #[arg(long)]
        doc_id: Option<String>,
        #[arg(long, default_value = "books")]
        context: String,
        #[arg(long, default_value = "normal")]
        sensitivity: String,
        /// Max tokens per chunk.
        #[arg(long, default_value_t = 400)]
        max_tokens: usize,
        /// Archive original media bytes here (overrides `media.archive`).
        #[arg(long)]
        media_dir: Option<PathBuf>,
        #[command(flatten)]
        provider: ProviderOpts,
    },
}

#[derive(Subcommand)]
enum ToolCmd {
    /// Log one call and its result as a linked pair.
    Log {
        tool: String,
        /// Arguments as JSON.
        #[arg(default_value = "{}")]
        args: String,
        /// Successful output.
        #[arg(long, conflicts_with = "error")]
        result: Option<String>,
        /// Error text: the call failed.
        #[arg(long)]
        error: Option<String>,
        /// Attach to this session (episode id).
        #[arg(long)]
        session: Option<i64>,
        #[arg(long, default_value = "personal")]
        context: String,
    },
    /// Reliability per tool.
    Stats,
    /// Write tool reliability into derived knowledge atoms.
    Consolidate {
        #[arg(long, default_value = "tools")]
        context: String,
    },
}

#[derive(Subcommand)]
enum SessionCmd {
    /// Open a session.
    Start { channel: String },
    /// Close a session.
    End { id: i64 },
}

#[derive(Subcommand)]
enum FacetCmd {
    /// All shelves.
    List,
    /// Create a shelf (idempotent) with optional keywords.
    Add {
        name: String,
        #[arg(long)]
        parent: Option<i64>,
        #[arg(long, default_value = "topic")]
        kind: String,
        #[arg(long, value_delimiter = ',')]
        terms: Vec<String>,
    },
    /// Add one keyword to a shelf.
    Term { facet: i64, term: String },
    /// Rebuild atom→shelf assignments from sources and keywords.
    Build,
    /// Shelves of one atom.
    Show { atom: i64 },
}

#[derive(Subcommand)]
enum EntityCmd {
    /// Create an entity, register aliases, reindex mentions.
    Add {
        name: String,
        #[arg(long = "type", default_value = "thing")]
        entity_type: String,
        /// Extra surface forms, comma-separated (Иван,Ваня,vanya).
        #[arg(long, value_delimiter = ',')]
        aliases: Vec<String>,
    },
    /// All entities with mention counts.
    List,
    /// One entity: aliases and the atoms that mention it.
    Show { id: i64 },
    /// Rebuild the mention index from stored atoms.
    Reindex,
}

#[derive(Subcommand)]
enum ProfileCmd {
    /// Show the compact user card (hot block, ≤200 chars by default).
    Show {
        #[arg(long, value_delimiter = ',')]
        contexts: Vec<String>,
        /// Narrow the card to one person: twitch:123, user:self...
        #[arg(long)]
        subject: Option<String>,
        #[arg(long, default_value = "normal")]
        max_sensitivity: String,
        #[arg(long)]
        unlock_secrets: bool,
        #[arg(long, default_value_t = 200)]
        max_chars: usize,
        #[arg(long)]
        json: bool,
    },
    /// Store a profile claim ("who the user is").
    Set {
        text: String,
        #[arg(long, default_value = "personal")]
        context: String,
        #[arg(long, default_value = "normal")]
        sensitivity: String,
        /// Whose claim this is: user:self, twitch:123...
        #[arg(long)]
        subject: Option<String>,
    },
    /// Rebuild the profile card with the LLM from stored profile claims.
    Refresh {
        #[arg(long, value_delimiter = ',')]
        contexts: Vec<String>,
        #[arg(long, default_value = "normal")]
        max_sensitivity: String,
        #[arg(long)]
        subject: Option<String>,
        #[command(flatten)]
        provider: ProviderOpts,
    },
}

#[derive(Subcommand)]
enum ConfigCmd {
    /// Print one meta-table value.
    Get { key: String },
    /// Set one meta-table value.
    Set { key: String, value: String },
}

#[derive(Subcommand)]
enum VoiceCmd {
    /// Enroll (or update) a speaker embedding for a subject.
    Enroll {
        #[arg(long)]
        subject: String,
        /// Embedding model name the vectors belong to.
        #[arg(long, default_value = "manual")]
        model: String,
        /// JSON array of floats, or a path to a .json file.
        embedding: String,
    },
    /// Identify the closest enrolled speaker.
    Identify {
        #[arg(long, default_value = "manual")]
        model: String,
        /// JSON array of floats, or a path to a .json file.
        embedding: String,
        #[arg(long, default_value_t = memory_core::voice::DEFAULT_THRESHOLD)]
        threshold: f32,
    },
    /// List enrolled voice profiles (no embeddings shown).
    List {
        #[arg(long)]
        subject: Option<String>,
    },
}

fn parse_embedding(arg: &str) -> Result<Vec<f32>, Box<dyn std::error::Error>> {
    let text = if std::path::Path::new(arg).is_file() {
        std::fs::read_to_string(arg)?
    } else {
        arg.to_string()
    };
    Ok(serde_json::from_str(&text)?)
}

fn main() {
    if let Err(e) = run() {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), Box<dyn std::error::Error>> {
    let cli = Cli::parse();
    let config = match &cli.config {
        Some(path) => Config::load(path)?,
        None => Config::default(),
    };
    #[cfg(feature = "ann")]
    let mut store = if cli.ann {
        // Explicit flag: ANN even on a small collection.
        Store::open_with_ann(&cli.db, config.vector.ef, config.vector.rerank_oversample)?
    } else if config.vector.ann {
        // Config asks for ANN, but only past the measured crossover.
        Store::open_auto(
            &cli.db,
            config.vector.ef,
            config.vector.rerank_oversample,
            config.vector.ann_min_atoms,
        )?
    } else {
        Store::open(&cli.db)?
    };
    #[cfg(not(feature = "ann"))]
    let mut store = {
        if cli.ann || config.vector.ann {
            return Err("ANN requires building astra-memory with --features ann".into());
        }
        Store::open(&cli.db)?
    };

    match cli.cmd {
        Cmd::Init => println!("ok: {}", cli.db.display()),

        Cmd::Remember {
            content,
            kind,
            context,
            sensitivity,
            level,
            occurred_at,
            subject,
            source,
            meta,
            from_atom,
            provider,
        } => {
            let kind = Kind::parse(&kind).ok_or("unknown kind")?;
            let sensitivity = Sensitivity::parse(&sensitivity).ok_or("unknown sensitivity")?;
            let meta = match meta {
                Some(s) => Some(serde_json::from_str(&s)?),
                None => None,
            };
            let occurred_at = match occurred_at {
                Some(s) => Some(timeutil::parse_point(&s, store.now())?),
                None => None,
            };
            let embedding = provider.embedder().embed(&content);
            let outcome = store.insert_atom(
                &NewAtom {
                    kind,
                    context,
                    sensitivity,
                    content,
                    level,
                    occurred_at,
                    subject,
                    source,
                    meta,
                    importance: None,
                    confidence: None,
                    sources: from_atom,
                },
                Some(embedding.as_slice()),
            )?;
            if !outcome.reinforced {
                store.link_similar(outcome.id, 3, 0.75)?;
            }
            println!(
                "id {} ({})",
                outcome.id,
                if outcome.reinforced { "reinforced" } else { "new" }
            );
        }

        Cmd::Recall {
            query,
            contexts,
            max_sensitivity,
            unlock_secrets,
            from,
            to,
            budget,
            limit,
            graph_hops,
            assoc_hops,
            json,
            provider,
        } => {
            let max_sensitivity =
                Sensitivity::parse(&max_sensitivity).ok_or("unknown sensitivity")?;
            let now = store.now();
            let policy = RecallPolicy {
                allowed_contexts: contexts,
                max_sensitivity,
                unlock_secrets,
                from: from.map(|s| timeutil::parse_point(&s, now)).transpose()?,
                to: to.map(|s| timeutil::parse_point(&s, now)).transpose()?,
            };
            let embedder = provider.embedder();
            let opts = memory_core::recall::RecallOptions {
                graph_hops,
                assoc_hops,
                ..config.recall
            };
            let result = RecallEngine::new(&mut store, embedder.as_ref()).recall_with(
                &query,
                &policy,
                budget,
                limit,
                opts,
            )?;
            if json {
                println!("{}", serde_json::to_string_pretty(&result)?);
            } else {
                println!(
                    "{} hits, {} tokens (budget {}), {} candidates, {} ms",
                    result.hits.iter().filter(|h| !h.covered).count(),
                    result.tokens,
                    result.budget,
                    result.candidates,
                    result.latency_ms
                );
                if !result.profile.is_empty() {
                    println!("profile: {}", result.profile);
                }
                for h in &result.hits {                    let a = &h.atom;
                    println!(
                        "\n[{}] L{} {}/{} {} score={:.3} tokens={}{}{}",
                        a.id,
                        a.level,
                        a.kind.as_str(),
                        a.context,
                        a.sensitivity.as_str(),
                        h.score,
                        h.tokens,
                        if h.covered { " (covered)" } else { "" },
                        match h.graph_hop {
                            Some(n) => format!(" graph=+{n}"),
                            None => String::new(),
                        }
                    );
                    println!("   {}", a.content);
                }
            }
        }

        Cmd::Brief {
            query,
            budget,
            limit,
            json,
            provider,
        } => {
            let embedder = provider.embedder();
            let brief = RecallEngine::new(&mut store, embedder.as_ref()).brief_with(
                &query,
                &RecallPolicy::everything(),
                budget,
                limit,
                config.recall,
                &config.brief,
            )?;
            if json {
                println!("{}", serde_json::to_string_pretty(&brief)?);
            } else {
                match &brief {
                    Brief::Silent => println!("silent: nothing confident enough"),
                    Brief::Clarify { question, options } => {
                        println!("clarify: {question}\n  options: {options:?}")
                    }
                    Brief::Assert { answer, evidence } => {
                        println!("assert: {answer:?}\n  evidence: {evidence:?}")
                    }
                }
            }
        }

        Cmd::Session { action } => match action {
            SessionCmd::Start { channel } => {
                let now = store.now();
                let id = store.add_episode(Some(&channel), now)?;
                println!("session {id}");
            }
            SessionCmd::End { id } => {
                store.end_episode(id)?;
                println!("session {id} closed");
            }
        },

        Cmd::Prefer {
            domain,
            choice,
            delta,
            subject,
        } => {
            let id = store.log_preference(&subject, &domain, &choice, delta)?;
            println!("preference event {id}");
        }

        Cmd::Prefers { subject } => {
            for preference in store.preferences(&subject)? {
                println!(
                    "{:<10} {:<24} weight={:+.2}",
                    preference.domain, preference.choice, preference.weight
                );
            }
        }

        Cmd::Tool { action } => match action {
            ToolCmd::Log {
                tool,
                args,
                result,
                error,
                session,
                context,
            } => {
                let args: serde_json::Value = serde_json::from_str(&args)?;
                let (status, output) = match (result, error) {
                    (Some(output), None) => (ToolStatus::Ok, output),
                    (None, Some(error)) => (ToolStatus::Error, error),
                    _ => return Err("exactly one of --result or --error is required".into()),
                };
                let (call, response) =
                    store.log_tool_call(session, &context, &tool, &args, status, &output)?;
                println!("call {call} result {response}");
            }
            ToolCmd::Stats => {
                for stat in store.tool_stats()? {
                    println!(
                        "{:<24} ok={:<4} errors={:<4} top_error={:?}",
                        stat.tool, stat.ok, stat.errors, stat.top_error
                    );
                }
            }
            ToolCmd::Consolidate { context } => {
                println!("written: {}", store.consolidate_tools(&context)?);
            }
        },

        Cmd::Facet { action } => match action {
            FacetCmd::List => {
                for facet in store.list_facets()? {
                    println!(
                        "[{}] {:<12} {} (parent {:?})",
                        facet.id, facet.kind, facet.name, facet.parent
                    );
                }
            }
            FacetCmd::Add {
                name,
                parent,
                kind,
                terms,
            } => {
                let id = store.upsert_facet(parent, &name, &kind)?;
                for term in &terms {
                    store.add_facet_term(id, term)?;
                }
                println!("facet {id} ({name}) with {} terms", terms.len());
            }
            FacetCmd::Term { facet, term } => {
                store.add_facet_term(facet, &term)?;
                println!("term added");
            }
            FacetCmd::Build => println!("assignments: {}", store.rebuild_facets()?),
            FacetCmd::Show { atom } => {
                for facet in store.facets_of(atom)? {
                    println!("{:<12} {}", facet.kind, facet.name);
                }
            }
        },

        Cmd::Concepts { threshold } => {
            let concepts = store.cluster_concepts(threshold)?;
            println!("concepts: {concepts}");
        }

        Cmd::Associate { window } => {
            let edges = store.build_assoc(window.unwrap_or(config.assoc.window))?;
            println!("assoc edges: {edges}");
        }

        Cmd::Classify {
            k,
            similar,
            refines,
            same_as,
        } => {
            let report = store.classify(
                k.unwrap_or(config.classify.k),
                similar.unwrap_or(config.classify.similar),
                refines.unwrap_or(config.classify.refines),
                same_as.unwrap_or(config.classify.same_as),
            )?;
            println!(
                "classified {} atoms: same_as {}, refines {}, similar {}",
                report.classified, report.same_as, report.refines, report.similar
            );
        }

        Cmd::Entity { action } => match action {
            EntityCmd::Add {
                name,
                entity_type,
                aliases,
            } => {
                let id = store.upsert_entity(&entity_type, &name)?;
                for a in &aliases {
                    store.add_alias(id, a)?;
                }
                let mentions = store.reindex_mentions()?;
                println!("entity {id} ({entity_type}), mentions indexed: {mentions}");
            }
            EntityCmd::List => {
                for e in store.list_entities()? {
                    println!(
                        "[{}] {:<8} {:<20} mentions={} aliases={:?}",
                        e.id, e.entity_type, e.name, e.mentions, e.aliases
                    );
                }
            }
            EntityCmd::Show { id } => {
                let entity = store.list_entities()?.into_iter().find(|e| e.id == id);
                match entity {
                    Some(e) => {
                        println!("[{}] {} {}", e.id, e.entity_type, e.name);
                        println!("  aliases:  {:?}", e.aliases);
                        println!("  mentions: {}", e.mentions);
                        for atom_id in store.atoms_for_entities(&[id], 50)? {
                            if let Some(a) = store.get_atom(atom_id)? {
                                println!("  - [{}] {}", a.id, a.content);
                            }
                        }
                    }
                    None => println!("no entity {id}"),
                }
            }
            EntityCmd::Reindex => {
                println!("mentions indexed: {}", store.reindex_mentions()?)
            }
        },

        Cmd::Ingest {
            file,
            doc_id,
            context,
            sensitivity,
            max_tokens,
            media_dir,
            provider,
        } => {
            let sensitivity = Sensitivity::parse(&sensitivity).ok_or("unknown sensitivity")?;
            let bytes = std::fs::read(&file)?;
            // Binary media never goes through the text pipeline: archive the
            // bytes, keep a pointer atom, and read tags/probe when present.
            // The extension is only a hint; magic bytes decide when it lies.
            let extension = file.extension().and_then(|e| e.to_str()).unwrap_or("");
            let detected = memory_core::media::media_mime(extension)
                .or_else(|| memory_core::media::sniff_mime(&bytes));
            if let Some(mime) = detected {
                let Some(root) = media_dir.or_else(|| config.media.archive.clone()) else {
                    return Err(
                        "media file needs --media-dir or media.archive in config".into()
                    );
                };
                let info = if mime.starts_with("audio/") || mime.starts_with("video/") {
                    memory_core::media::probe::probe(&file)?
                } else {
                    None
                };
                let archive = memory_core::media::MediaArchive::new(root);
                let saved = archive.put(&bytes, mime)?;
                let tags = memory_core::media::music_tags(&bytes);
                let caption = tags
                    .as_ref()
                    .and_then(|tags| tags.caption())
                    .unwrap_or_else(|| {
                        file.file_name()
                            .and_then(|n| n.to_str())
                            .unwrap_or("media")
                            .to_string()
                    });
                let outcome = store.insert_atom(
                    &NewAtom {
                        kind: Kind::Media,
                        context: context.clone(),
                        sensitivity,
                        content: caption,
                        level: 0,
                        occurred_at: None,
                        subject: None,
                        source: Some(format!("media:{}", saved.sha256)),
                        meta: Some(serde_json::json!({
                            "media": {
                                "sha256": saved.sha256,
                                "mime": saved.mime,
                                "bytes": saved.bytes,
                                "path": saved.path,
                            },
                            "tags": tags,
                            "probe": info,
                        })),
                        importance: None,
                        confidence: None,
                        sources: vec![],
                    },
                    None,
                )?;
                println!(
                    "media {mime}: atom {}, {} bytes at {}",
                    outcome.id,
                    saved.bytes,
                    saved.path.display()
                );
                return Ok(());
            }
            let doc_id = doc_id.unwrap_or_else(|| {
                file.file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("doc")
                    .to_string()
            });
            let is_epub = file
                .extension()
                .and_then(|e| e.to_str())
                .map(|e| e.eq_ignore_ascii_case("epub"))
                .unwrap_or(false);
            let (chapters, images): (Vec<(String, String)>, Vec<(String, EpubImage)>) = if is_epub
            {
                let book = memory_core::epub::read_epub(&bytes)?;
                if let Some(t) = &book.title {
                    println!("title: {t}");
                }
                if let Some(a) = &book.author {
                    println!("author: {a}");
                }
                if !book.missing.is_empty() {
                    eprintln!(
                        "warning: {} spine entries missing from the archive: {:?}",
                        book.missing.len(),
                        book.missing
                    );
                }
                let mut chapters = Vec::new();
                let mut images = Vec::new();
                for (i, chapter) in book.chapters.into_iter().enumerate() {
                    let label = format!("{}:{}", i + 1, chapter.href);
                    for image in chapter.images {
                        images.push((label.clone(), image));
                    }
                    chapters.push((label, chapter.text));
                }
                (chapters, images)
            } else {
                (
                    vec![("1".into(), String::from_utf8_lossy(&bytes).into_owned())],
                    Vec::new(),
                )
            };
            let embedder = provider.embedder();
            let report = store.import_document(
                &doc_id,
                &chapters,
                &context,
                sensitivity,
                max_tokens,
                embedder.as_ref(),
            )?;
            let chars: usize = chapters.iter().map(|(_, text)| text.chars().count()).sum();
            println!(
                "doc {doc_id}: {} chunks, {} sentences, {} chapter inventories, \
                 {} book inventory, {} reinforced, {chars} chars, {} chapters",
                report.chunks,
                report.sentences,
                report.chapters,
                report.books,
                report.reinforced,
                chapters.len()
            );

            // Original media bytes go to the content-addressed archive; the
            // atom keeps a pointer and is linked to its chapter inventory.
            if let Some(root) = media_dir.or_else(|| config.media.archive.clone()) {
                let archive = memory_core::media::MediaArchive::new(root);
                let mut stored = 0usize;
                for (chapter, image) in images {
                    let saved = archive.put(&image.bytes, &image.mime)?;
                    let atom_id = store
                        .insert_atom(
                            &NewAtom {
                                kind: Kind::Media,
                                context: context.clone(),
                                sensitivity,
                                content: format!("image: {}", image.href),
                                level: 0,
                                occurred_at: None,
                                subject: None,
                                source: Some(format!("doc:{doc_id}:{chapter}:img:{}", image.href)),
                                meta: Some(serde_json::json!({
                                    "doc": doc_id,
                                    "chapter": chapter,
                                    "media": {
                                        "sha256": saved.sha256,
                                        "mime": saved.mime,
                                        "bytes": saved.bytes,
                                        "path": saved.path,
                                    },
                                })),
                                importance: None,
                                confidence: None,
                                sources: vec![],
                            },
                            None,
                        )?
                        .id;
                    if let Some(inventory) =
                        store.atom_by_source(&format!("doc:{doc_id}:{chapter}:inv"))?
                    {
                        store.link(atom_id, inventory, "depicts")?;
                    }
                    stored += 1;
                }
                println!(
                    "media: {stored} images archived under {}",
                    archive.root().display()
                );
            }
        }

        Cmd::Aggregate {
            field,
            label,
            contexts,
            max_sensitivity,
            unlock_secrets,
            from,
            to,
            json,
        } => {
            let max_sensitivity =
                Sensitivity::parse(&max_sensitivity).ok_or("unknown sensitivity")?;
            let now = store.now();
            let policy = RecallPolicy {
                allowed_contexts: contexts,
                max_sensitivity,
                unlock_secrets,
                from: from.map(|s| timeutil::parse_point(&s, now)).transpose()?,
                to: to.map(|s| timeutil::parse_point(&s, now)).transpose()?,
            };
            let agg = store.aggregate_meta(&field, label.as_deref(), &policy)?;
            if json {
                println!("{}", serde_json::to_string_pretty(&agg)?);
            } else {
                println!("{}: {:.2} ({} events)", agg.field, agg.total, agg.count);
                for l in &agg.by_label {
                    println!("  {:<20} {:>10.2}  ({})", l.label, l.total, l.count);
                }
            }
        }

        Cmd::Summarize {
            ids,
            level,
            provider,
        } => {
            let llm = provider.provider("(mock summary) краткая сводка фрагмента")?;
            let embedder = provider.embedder();
            let out = MemoryPipeline::new(&mut store, llm.as_ref(), embedder.as_ref())
                .summarize(&ids, level)?;
            match out {
                Some(o) => println!(
                    "summary id {} ({})",
                    o.id,
                    if o.reinforced { "reinforced" } else { "new" }
                ),
                None => println!("nothing to summarize"),
            }
        }

        Cmd::Extract {
            text,
            file,
            context,
            max_sensitivity,
            provider,
        } => {
            let text = match (text, file) {
                (Some(t), _) => t,
                (None, Some(path)) => std::fs::read_to_string(path)?,
                (None, None) => {
                    let mut buf = String::new();
                    std::io::stdin().read_to_string(&mut buf)?;
                    buf
                }
            };
            if text.trim().is_empty() {
                return Err("empty input".into());
            }
            let cap = Sensitivity::parse(&max_sensitivity).ok_or("unknown sensitivity")?;
            let llm = provider.provider(
                r#"[{"kind":"fact","context":"personal","sensitivity":"normal","content":"(mock) extracted fact","importance":0.5}]"#,
            )?;
            let embedder = provider.embedder();
            let outcomes = MemoryPipeline::new(&mut store, llm.as_ref(), embedder.as_ref())
                .extract(&text, &context, cap)?;
            for o in outcomes {
                println!(
                    "id {} ({})",
                    o.id,
                    if o.reinforced { "reinforced" } else { "new" }
                );
            }
        }

        Cmd::Profile { action } => match action {
            ProfileCmd::Show {
                contexts,
                subject,
                max_sensitivity,
                unlock_secrets,
                max_chars,
                json,
            } => {
                let max_sensitivity =
                    Sensitivity::parse(&max_sensitivity).ok_or("unknown sensitivity")?;
                let policy = RecallPolicy {
                    allowed_contexts: contexts,
                    max_sensitivity,
                    unlock_secrets,
                    ..Default::default()
                };
                let card = store.render_profile(&policy, subject.as_deref(), max_chars)?;
                if json {
                    println!(
                        "{}",
                        serde_json::json!({
                            "profile": card,
                            "tokens": memory_core::tokens::estimate_tokens(&card),
                        })
                    );
                } else {
                    println!("{card}");
                }
            }
            ProfileCmd::Set {
                text,
                context,
                sensitivity,
                subject,
            } => {
                let sensitivity =
                    Sensitivity::parse(&sensitivity).ok_or("unknown sensitivity")?;
                let outcome = store.insert_atom(
                    &NewAtom {
                        kind: Kind::Profile,
                        context,
                        sensitivity,
                        content: text,
                        level: LEVEL_PROFILE,
                        occurred_at: None,
                        subject,
                        source: Some("profile:manual".into()),
                        meta: None,
                        importance: Some(0.9),
                        confidence: None,
                        sources: vec![],
                    },
                    None,
                )?;
                println!(
                    "id {} ({})",
                    outcome.id,
                    if outcome.reinforced { "reinforced" } else { "new" }
                );
            }
            ProfileCmd::Refresh {
                contexts,
                max_sensitivity,
                subject,
                provider,
            } => {
                let max_sensitivity =
                    Sensitivity::parse(&max_sensitivity).ok_or("unknown sensitivity")?;
                let policy = RecallPolicy {
                    allowed_contexts: contexts,
                    max_sensitivity,
                    ..Default::default()
                };
                let atoms = store.profile_atoms(&policy, subject.as_deref(), 50)?;
                if atoms.is_empty() {
                    return Err("no profile claims to refresh; use `profile set` first".into());
                }
                let ids: Vec<i64> = atoms.iter().map(|a| a.id).collect();
                let llm = provider
                    .provider("(mock) пользователь: разработчик Astra, любит Rust")?;
                let embedder = provider.embedder();
                let out = MemoryPipeline::new(&mut store, llm.as_ref(), embedder.as_ref())
                    .summarize(&ids, LEVEL_PROFILE)?;
                match out {
                    Some(o) => println!(
                        "profile card id {} ({})",
                        o.id,
                        if o.reinforced { "reinforced" } else { "new" }
                    ),
                    None => println!("nothing to refresh"),
                }
            }
        },

        Cmd::View {
            subject,
            contexts,
            max_sensitivity,
            unlock_secrets,
            limit,
            json,
        } => {
            let max_sensitivity =
                Sensitivity::parse(&max_sensitivity).ok_or("unknown sensitivity")?;
            let policy = RecallPolicy {
                allowed_contexts: contexts,
                max_sensitivity,
                unlock_secrets,
                ..Default::default()
            };
            let card = store.render_profile(&policy, Some(&subject), 200)?;
            let timeline: Vec<Atom> = store
                .list_by_subject(&subject, limit)?
                .into_iter()
                .filter(|a| policy.allows(&a.context, a.sensitivity))
                .collect();
            if json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&serde_json::json!({
                        "subject": subject,
                        "profile": card,
                        "timeline": timeline,
                    }))?
                );
            } else {
                println!("subject: {subject}");
                if !card.is_empty() {
                    println!("profile: {card}");
                }
                println!("--- timeline (read-only) ---");
                for a in &timeline {
                    println!(
                        "[{}] L{} {}/{} {} :: {}",
                        timeutil::format_point(a.occurred_at.unwrap_or(a.created_at)),
                        a.level,
                        a.kind.as_str(),
                        a.context,
                        a.sensitivity.as_str(),
                        a.content
                    );
                }
            }
        }

        Cmd::Import { file, no_embed } => {
            use std::io::BufRead;
            let input: Box<dyn Read> = match file {
                Some(path) => Box::new(std::fs::File::open(path)?),
                None => Box::new(std::io::stdin()),
            };
            let reader = std::io::BufReader::new(input);
            let embedder = HashEmbedding::new(512);
            let mut inserted = 0usize;
            let mut reinforced = 0usize;
            let mut failed = 0usize;
            store.begin_bulk()?;
            for (i, line) in reader.lines().enumerate() {
                let line = line?;
                if line.trim().is_empty() {
                    continue;
                }
                match serde_json::from_str::<NewAtom>(&line) {
                    Ok(new) => {
                        let embedding = if no_embed {
                            None
                        } else {
                            Some(embedder.embed(&new.content))
                        };
                        match store.insert_atom(&new, embedding.as_deref()) {
                            Ok(o) => {
                                if o.reinforced {
                                    reinforced += 1
                                } else {
                                    inserted += 1
                                }
                            }
                            Err(e) => {
                                failed += 1;
                                eprintln!("line {}: {e}", i + 1);
                            }
                        }
                    }
                    Err(e) => {
                        failed += 1;
                        eprintln!("line {}: {e}", i + 1);
                    }
                }
            }
            store.commit_bulk()?;
            println!("imported: {inserted} new, {reinforced} reinforced, {failed} failed");
        }

        Cmd::Voice { action } => match action {
            VoiceCmd::Enroll {
                subject,
                model,
                embedding,
            } => {
                let emb = parse_embedding(&embedding)?;
                let id = store.enroll_voice(&subject, &model, &emb)?;
                println!("voice profile {id} for {subject} ({model}, dim {})", emb.len());
            }
            VoiceCmd::Identify {
                model,
                embedding,
                threshold,
            } => {
                let emb = parse_embedding(&embedding)?;
                match store.identify_voice(&model, &emb, threshold)? {
                    Some(m) => println!("{} (score {:.3})", m.subject, m.score),
                    None => println!("unknown speaker"),
                }
            }
            VoiceCmd::List { subject } => {
                for (s, m, n) in store.voice_profiles(subject.as_deref())? {
                    println!("{s}\t{m}\tsamples={n}");
                }
            }
        },

        Cmd::Inspect {
            limit,
            offset,
            full,
            json,
        } => {
            let atoms = store.list_atoms(limit, offset)?;
            if json {
                println!("{}", serde_json::to_string_pretty(&atoms)?);
            } else {
                for a in atoms {
                    let content = if full || a.content.chars().count() <= 120 {
                        a.content.clone()
                    } else {
                        let mut s: String = a.content.chars().take(120).collect();
                        s.push('…');
                        s
                    };
                    println!(
                        "[{}] L{} {}/{} {} imp={:.2} used={} :: {}",
                        a.id,
                        a.level,
                        a.kind.as_str(),
                        a.context,
                        a.sensitivity.as_str(),
                        a.importance,
                        a.use_count,
                        content
                    );
                }
            }
        }

        Cmd::Stats { json } => {
            let s = store.stats()?;
            if json {
                println!("{}", serde_json::to_string_pretty(&s)?);
            } else {
                println!(
                    "atoms: {} (derived {}), episodes: {}, links: {}",
                    s.atoms, s.derived, s.episodes, s.links
                );
                println!(
                    "recall: {} calls, {} tokens total, {:.1} avg",
                    s.recall_calls, s.recall_tokens, s.avg_recall_tokens
                );
                println!(
                    "llm usage: {} calls, {} in / {} out tokens",
                    s.usage_calls, s.usage_tokens_in, s.usage_tokens_out
                );
                println!("by context: {:?}", s.by_context);
                println!("by kind:    {:?}", s.by_kind);
                println!("by level:   {:?}", s.by_level);
                println!("top queries: {:?}", s.top_queries);
            }
        }

        Cmd::Links { atom } => match store.get_atom(atom)? {
            Some(a) => {
                println!(
                    "[{}] L{} {}/{} {}\n  {}",
                    a.id,
                    a.level,
                    a.kind.as_str(),
                    a.context,
                    a.sensitivity.as_str(),
                    a.content
                );
                println!("  links:");
                for (other, relation) in store.neighbors(a.id)? {
                    println!("    {relation:<12} {other}");
                }
            }
            None => println!("no atom {atom}"),
        },

        Cmd::Explain { atom, json } => match consolidate::explain(&store, atom)? {
            Some(e) => {
                if json {
                    println!("{}", serde_json::to_string_pretty(&e)?);
                } else {
                    print_explanation(&e, 0);
                }
            }
            None => println!("no atom {atom}"),
        },

        Cmd::Consolidate {
            auto,
            dry_run,
            gap,
            max_groups,
            budget_tokens,
            level,
            loop_secs,
            provider,
        } => {
            if !(1..=3).contains(&level) {
                return Err("level must be 1, 2 or 3".into());
            }
            let gap_ms = timeutil::parse_duration_ms(&gap)?;
            let llm = provider.provider("(mock) краткая сводка фрагмента")?;
            let embedder = provider.embedder();
            loop {
                let report = if auto {
                    let cfg = consolidate::auto_config(&store)?;
                    println!(
                        "auto: enabled={} max_groups={} budget_tokens={} min_gap={}ms",
                        cfg.enabled, cfg.max_groups, cfg.budget_tokens, cfg.min_gap_ms
                    );
                    if dry_run {
                        let opts = ConsolidateOptions {
                            level,
                            gap_ms: cfg.min_gap_ms,
                            min_atoms: consolidate::DEFAULT_MIN_ATOMS,
                            max_groups: Some(cfg.max_groups),
                            budget_tokens: Some(cfg.budget_tokens),
                        };
                        consolidate::plan_report(&store, &opts)?
                    } else {
                        consolidate::auto_consolidate(
                            &mut store,
                            llm.as_ref(),
                            embedder.as_ref(),
                            level,
                        )?
                    }
                } else {
                    let opts = ConsolidateOptions {
                        level,
                        gap_ms,
                        min_atoms: consolidate::DEFAULT_MIN_ATOMS,
                        max_groups,
                        budget_tokens,
                    };
                    if dry_run {
                        consolidate::plan_report(&store, &opts)?
                    } else {
                        consolidate::consolidate(
                            &mut store,
                            llm.as_ref(),
                            embedder.as_ref(),
                            &opts,
                        )?
                    }
                };
                print_consolidation(&report, dry_run);
                match loop_secs {
                    Some(secs) => std::thread::sleep(Duration::from_secs(secs.max(1))),
                    None => break,
                }
            }
        }

        Cmd::Config { action } => match action {
            ConfigCmd::Get { key } => match store.get_meta(&key)? {
                Some(value) => println!("{value}"),
                None => return Err(format!("no config key '{key}'").into()),
            },
            ConfigCmd::Set { key, value } => {
                store.set_meta(&key, &value)?;
                println!("{key} = {value}");
            }
        },

        Cmd::Export { out } => {
            let jsonl = store.export_jsonl()?;
            match out {
                Some(path) => {
                    std::fs::write(&path, &jsonl)?;
                    println!("exported to {}", path.display());
                }
                None => print!("{jsonl}"),
            }
        }

        Cmd::Plan { gap_ms, min_atoms } => {
            let groups = consolidate::plan_exchange_groups(&store, gap_ms, min_atoms)?;
            for g in &groups {
                println!(
                    "group: {} atoms in '{}'/{} ({}..{})",
                    g.ids.len(),
                    g.context,
                    g.sensitivity.as_str(),
                    g.started_at,
                    g.ended_at
                );
            }
            let cov = consolidate::coverage(&store)?;
            println!("\ncoverage: {:?}", cov);
        }
    }
    Ok(())
}

fn print_explanation(e: &consolidate::Explanation, depth: usize) {
    let pad = "  ".repeat(depth);
    let a = &e.atom;
    println!(
        "{pad}[{}] L{} {}/{} {}",
        a.id,
        a.level,
        a.kind.as_str(),
        a.context,
        a.sensitivity.as_str()
    );
    println!("{pad}  what: {}", e.what);
    let last_used = match e.when.last_used_at {
        Some(t) => format!(" | last used {}", timeutil::format_point(t)),
        None => String::new(),
    };
    println!(
        "{pad}  when: occurred {} | created {} | updated {} | used {}x{}",
        e.when.occurred_at_text,
        e.when.created_at_text,
        e.when.updated_at_text,
        e.when.use_count,
        last_used
    );
    println!("{pad}  how:  {}", e.how);
    println!("{pad}  why:  {}", e.why);
    println!("{pad}  tokens: ~{}", e.tokens);
    println!("{pad}  content: {}", a.content);
    for s in &e.sources {
        print_explanation(s, depth + 1);
    }
}

fn print_consolidation(r: &consolidate::ConsolidateReport, dry_run: bool) {
    let verb = if dry_run { "would create" } else { "created" };
    println!(
        "consolidation L{}: planned {}, {verb} {}, duplicates {}, skipped {}, ~{} tokens, status {}",
        r.level, r.planned, r.created, r.duplicates, r.skipped, r.tokens, r.status
    );
    for o in &r.outcomes {
        let summary = match o.summary_id {
            Some(id) => format!("-> #{id}"),
            None => String::new(),
        };
        let ids = o
            .ids
            .iter()
            .map(|i| i.to_string())
            .collect::<Vec<_>>()
            .join(",");
        println!(
            "  [{}] {}/{} [{}] {} {}",
            o.status,
            o.context,
            o.sensitivity.as_str(),
            ids,
            summary,
            if o.tokens > 0 {
                format!("~{} tok", o.tokens)
            } else {
                String::new()
            }
        );
    }
}
