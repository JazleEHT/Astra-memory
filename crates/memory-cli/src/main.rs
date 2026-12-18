use clap::{Args, Parser, Subcommand};
use memory_core::consolidate;
use memory_core::embed::{EmbeddingProvider, HashEmbedding};
use memory_core::model::*;
use memory_core::pipeline::MemoryPipeline;
use memory_core::providers::{
    LlmProvider, MockProvider, OpenAiCompatProvider, OpenAiEmbedding,
};
use memory_core::store::{now_millis, Store};
use memory_core::timeutil;
use memory_core::RecallEngine;
use std::io::Read;
use std::path::PathBuf;

#[derive(Parser)]
#[command(name = "astra-memory", version, about = "Astra memory core CLI harness")]
struct Cli {
    /// SQLite memory file.
    #[arg(long, global = true, default_value = "astra-memory.db")]
    db: PathBuf,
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
    /// Dump all atoms as JSONL.
    Export { out: Option<PathBuf> },
    /// Propose safe L1 exchange groups (never writes anything).
    Plan {
        #[arg(long, default_value_t = 600_000)]
        gap_ms: i64,
        #[arg(long, default_value_t = 2)]
        min_atoms: usize,
    },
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

fn main() {
    if let Err(e) = run() {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), Box<dyn std::error::Error>> {
    let cli = Cli::parse();
    let mut store = Store::open(&cli.db)?;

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
                Some(s) => Some(timeutil::parse_point(&s, now_millis())?),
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
            )?;            println!(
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
            json,
            provider,
        } => {
            let max_sensitivity =
                Sensitivity::parse(&max_sensitivity).ok_or("unknown sensitivity")?;
            let now = now_millis();
            let policy = RecallPolicy {
                allowed_contexts: contexts,
                max_sensitivity,
                unlock_secrets,
                from: from.map(|s| timeutil::parse_point(&s, now)).transpose()?,
                to: to.map(|s| timeutil::parse_point(&s, now)).transpose()?,
            };
            let embedder = provider.embedder();
            let result =
                RecallEngine::new(&mut store, embedder.as_ref()).recall(&query, &policy, budget, limit)?;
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
                        "\n[{}] L{} {}/{} {} score={:.3} tokens={}{}",
                        a.id,
                        a.level,
                        a.kind.as_str(),
                        a.context,
                        a.sensitivity.as_str(),
                        h.score,
                        h.tokens,
                        if h.covered { " (covered)" } else { "" }
                    );
                    println!("   {}", a.content);
                }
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
            let now = now_millis();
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
                println!("  sources (summarizes): {:?}", store.sources_of(a.id)?);
                println!("  derived into:        {:?}", store.parents_of(a.id)?);
            }
            None => println!("no atom {atom}"),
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
                    "group: {} atoms in '{}' ({}..{})",
                    g.ids.len(),
                    g.context,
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
