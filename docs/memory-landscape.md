# Memory Landscape for Astra

*Research note, December 2026. Sources are primary papers, docs and repos; links at the bottom. Vendor-run benchmark numbers are labelled as such. Nothing here was tested against our own store yet.*

## Why this note exists

`astra-memory` already has the skeleton that most of this field is converging on: immutable raw atoms, derived summaries linked to their sources, a hard visibility gate at recall, hybrid BM25 + vector retrieval fused with RRF, and background consolidation with budgets. The interesting questions are therefore not "what memory system should we copy" but:

- which ideas still hold up when implemented losslessly,
- which ones only work because the system is allowed to destroy or rewrite memory,
- and what is worth adding to a Rust + SQLite core without turning it into a distributed graph database.

Short version of the findings:

1. **Lossless append is now the consensus.** Mem0 v3 dropped UPDATE/DELETE for ADD-only. Zep invalidates facts instead of deleting them. Hindsight archives invalidated facts recoverably. MIRIX-2.0 explicitly avoids rewriting records. Our "raw is never rewritten" invariant is not a quirk; it is where the field landed after two years of losing data.
2. **The real gap is fact-level structure, not more tiers.** Everyone has tiers now. The differentiators are entity links, contradiction/supersession state, and provenance. We have provenance and summary links, but no entity graph and no way to say "this fact replaced that one".
3. **Retrieval quality is a separate axis from storage.** The strongest 2025-2026 systems all combine lexical + dense + graph/entity signals, then rerank and budget. We have the first two and RRF; we lack a third signal, a reranker, query expansion and diversity in packing.
4. **Evaluation is the bottleneck.** Almost every ranking change proposed below is unfalsifiable without a harness. That is why it is proposal P0-1.
5. **Benchmark tables are not comparable.** Different answer models, judges, token budgets and harnesses. Treat single-number claims (including ours, if we ever publish one) as marketing until the run is reproducible.

## 1. Survey

### 1.1 Comparison table

| System (year) | Storage model | Write pipeline | Consolidation / forgetting | Retrieval |
|---|---|---|---|---|
| **Supermemory** (2026) | Chunks + memory graph + user profile; proprietary temporal vector-graph engine | Chunk, then extract atomic memories with temporal metadata; relations `updates` / `extends` / `derives` | "Dreaming" merges and organizes memories; contradictions marked via `isLatest`, history preserved; type-based decay | Hybrid semantic + graph; a matched memory pulls in its source chunk; profile is always-on context |
| **Hindsight** (2026) | Postgres + pgvector; world / experience / observation / opinion networks | `retain`: LLM extracts 2-5 narrative facts, entities, occurrence intervals | Consolidation into evidence-backed observations; mental models and pages; invalidated facts kept in a recoverable archive | TEMPR: vector + BM25 + graph + temporal, RRF, cross-encoder, token budget; `reflect` is an agentic answer loop |
| **MIRIX-2.0** (2026; MIRIX 2025) | Six typed stores (core, episodic, semantic, procedural, resource, knowledge vault) + provenance hypergraph | Meta-agent routes each input to per-type writer agents | AutoDream merges duplicate anchors and distills skills outside the write path; no record rewriting | Per-type BM25 / vector / string search, budgeted evidence selection |
| **EverMemOS** (2026) | MemCells (episodic trace + atomic facts + foresight) → MemScenes → profiles | Episodic trace formation from the dialogue stream | Semantic consolidation into thematic scenes; profile updates | MemScene-guided agentic retrieval composing "necessary and sufficient" context |
| **MemGAS** (2026) | Multi-granularity memory units | LLM summaries and keywords at several granularities | GMM clustering associates new memories with historical ones | Entropy-based router picks granularity per query, then LLM filtering |
| **Memory-R1** (2026) | External memory bank | RL-trained manager emits ADD / UPDATE / DELETE / NOOP | Learned update policy (PPO or GRPO), not heuristics | Answer agent pre-selects and reasons over retrieved entries |
| **Honcho** (2026) | Postgres; messages, conclusions, summaries, peer cards, `(observer, observed)` collections | Async deriver extracts premises and deductive conclusions; dreamer induces patterns later | Consolidates redundant or contradictory conclusions; representation keeps evolving | Vector search over representation artifacts; session context assembly by peer target |
| **MemOS** (2025-26) | MemCube: plaintext text, KV activation cache, LoRA parameters; graph and vector backends | MemReader turns input into memory operations | MemScheduler / MemLifecycle move hot→cold and text→KV→parameters; TTL and governance | Hybrid graph/vector with scheduler preloading |
| **LangMem** (2025) | LangGraph BaseStore: namespaced documents + vector index | Hot-path tools or background memory manager; semantic / episodic / procedural schemas | Background reflection executor; LLM-driven create/update | Namespace-scoped vector search via agent tools |
| **MemoryOS** (2025) | Per-user JSON: STM page queue, MTM topic segments, LPM profile and knowledge | Dialogue pages with chain summaries | FIFO STM→MTM; heat-based MTM eviction; hot segments promoted to LPM | Two-stage semantic search (segment summaries, then pages) + profile |
| **Cognee** (2023-26) | Relational + vector + graph stores (SQLite / LanceDB / Ladybug defaults) | ECL: classify, chunk, LLM entity/relation extraction, summarize, embed | `memify` prunes, strengthens, reweights and derives facts; `forget` removes by dataset | 14 modes: vector, graph, hybrid, chain-of-thought traversal |
| **HippoRAG 2** (2025) | Schema-less KG of phrase nodes + passage nodes, synonym edges | OpenIE triples per passage; passages linked to their phrases | Graph only grows; no forgetting or invalidation | Query-to-triple matching, LLM recognition filter, Personalized PageRank seeded by phrases and passages |
| **A-MEM** (2025) | Chroma vector store + note objects | LLM writes note metadata (keywords, tags, context) | Link generation; memory evolution rewrites neighbours' metadata in place | Cosine top-k over notes, optionally following links |
| **Zep / Graphiti** (2025) | Temporal KG: episodes, entities, fact edges, communities; Neo4j / FalkorDB / Neptune | Episode → entity and edge extraction → resolution → bi-temporal timestamps → contradiction invalidation | Community summaries; invalidation instead of deletion | Semantic + BM25 + graph traversal; no LLM in the query path |
| **Mem0** (2025-26) | SQL fact store + vector DB + entity store (platform graph) | Message pair → fact extraction → hash dedupe → embed → entity extraction | v3 is ADD-only; earlier versions did ADD/UPDATE/DELETE; recency handled at retrieval; graph on platform | Semantic + BM25 + entity match fused; temporal ranking |
| **Letta / MemGPT** (2023-26) | Core memory blocks (in-context, DB-backed), recall memory (history), archival memory (vector DB), files | Agent tools self-edit blocks; sleep-time agent rewrites them asynchronously | Sleep-time compute, `memory_rethink`, block compaction; archival paging | Agentic: the model calls tools to page memory in, search archival or recall |
| **MemoryBank** (2023-24) | JSON memory bank + FAISS + user portrait | Per-turn memories, daily summaries, portrait | Ebbinghaus decay with strength increments on recall; stochastic deletion | Cosine similarity |
| **Generative Agents** (2023) | Memory stream of timestamped natural-language records | Observe → store; LLM rates importance 1-10; reflections written back | Reflection trees when summed importance crosses a threshold | Weighted sum of recency (0.995/hour), importance, cosine relevance |
| **astra-memory** (this repo) | SQLite WAL: atoms + links + FTS5 + embedding blobs + logs | Hash dedupe/reinforce; LLM `extract`; LLM `summarize` with source links | L0-L4 consolidation, deterministic group planning, idempotent by source set, ranking-only decay | BM25 + brute-force vector → RRF → policy filter → importance/recency/usage rerank → token budget with summary coverage |

### 1.2 System notes, roughly newest first

#### Supermemory (2026)

**Storage / write.** Documents are chunked; a memory model extracts atomic memories with temporal metadata and links them into a graph where facts sit on top of other facts. Every memory can carry both `documentDate` (when the source was authored) and `eventDate` (when the event happened). Relations are `updates`, `extends`, `derives`; `isLatest` marks the current version while history stays queryable. There is also a per-user profile and a full RAG path over the same namespace.

**Consolidate / forget.** A phase called "dreaming" batches related documents so memories are formed from coherent units rather than isolated writes, then merges and organizes them. Contradiction resolution is an `updates` edge, not a deletion. Memory types decay differently: facts persist, preferences strengthen with repetition, episodes decay unless significant.

**Retrieval.** Hybrid semantic search; when a memory matches, its original source chunk is injected too, so the answer model gets a precise index plus the underlying detail.

**Good at.** The most complete product shape: memory graph, profile, RAG and connectors in one namespace, with a sane update model. **Costs.** The core engine is proprietary; benchmarks are vendor-run; the graph engine is custom, so there is nothing to port, only to imitate. **Maturity.** Production (commercial, partly open source).

#### Hindsight (2026)

**Storage / write.** Postgres + pgvector. Facts are typed into four networks: world (told to the agent), experience (the agent did it), observation (a consolidated belief), opinion (subjective, with confidence). `retain` extracts coarse narrative facts (2-5 per conversation), resolves entities, stamps occurrence intervals and links facts to entities and to each other.

**Consolidate / forget.** Background consolidation merges overlapping facts into observations with evidence quotes and support counts; new facts can confirm, refine or contradict. Mental models and knowledge pages are pre-computed answers to recurring questions. Invalidated facts move to a recoverable archive rather than disappearing.

**Retrieval.** `recall` runs four searches in parallel (vector, BM25, graph spreading activation, temporal filter), fuses with RRF, reranks with a cross-encoder and packs into a token budget. `reflect` is a separate agentic loop that checks mental models, then observations, then raw facts, and must cite retrieved IDs.

**Good at.** Fact/belief separation, evidence-grounded observations, and the clean split between cheap `recall` (no LLM) and expensive `reflect`. This is the closest external design to ours, one layer up. **Costs.** Postgres dependency, an LLM extraction call per retain, and observation drift if consolidation is wrong. **Maturity.** Open source + ACL 2026 demo; the hosted product is newer.

#### MIRIX and MIRIX-2.0 (2025, 2026)

**Storage / write.** Six memory types with different schemas: core (always-in-context persona/human blocks), episodic, semantic, procedural, resource documents and a knowledge vault for credentials. A meta-agent classifies each input and routes it to per-type memory-manager agents, which write in parallel.

**Consolidate / forget.** Core blocks are rewritten when they exceed 90% of capacity. The original paper claims redundancy avoidance and event merging but the implementation leaves much of it to the LLM. MIRIX-2.0 adds a provenance hypergraph (n-ary frames citing their rows) and AutoDream, which merges duplicate anchors and distills task sessions into skills without rewriting records.

**Retrieval.** Per-type search (BM25, vector, string match) with active retrieval: an agent generates the current topic and searches across types before answering. MIRIX-2.0 enforces explicit retrieval budgets.

**Good at.** Typed memory is a genuinely useful lens (a credential is not an episode), and the hypergraph provenance in 2.0 is interesting. **Costs.** Many LLM calls per turn, routing errors are silent, complexity is high, and the knowledge vault stores secrets in the same searchable index as everything else (an independent code review flagged this). **Maturity.** Research paper + OSS implementation; 2.0 is research.

#### EverMemOS (2026)

**Storage / write.** Dialogue streams become MemCells: an episodic trace plus atomic facts plus time-bounded foresight. Semantic consolidation then groups MemCells into MemScenes, distilling stable semantics and updating user profiles.

**Retrieval.** Reconstructive recollection: MemScene-guided agentic retrieval that tries to return the necessary and sufficient context rather than everything relevant.

**Good at.** The lifecycle vocabulary (trace → scene → recollection) and the refusal to retrieve indiscriminately. **Costs.** LLM-heavy consolidation, scene drift, and no isolation model is described in the paper. **Maturity.** Research (ACL 2026) + OSS.

#### MemGAS (2026)

**Storage / write.** Builds memory units at several granularities with LLM summaries and keywords.

**Consolidation.** Gaussian mixture models cluster and associate new memories with historical ones, which is a lighter alternative to an explicit graph.

**Retrieval.** An entropy-based router looks at the query's relevance distribution and picks the granularity that best balances completeness against noise; an LLM filters the result.

**Good at.** Adaptive granularity is a real problem that fixed top-k ignores. **Costs.** Clustering hyperparameters, LLM summarization at write, no isolation story. **Maturity.** Research (ICLR 2026).

#### Memory-R1 (2026)

**Storage / write.** An external memory bank plus two learned agents: a Memory Manager that emits ADD / UPDATE / DELETE / NOOP and an Answer Agent that pre-selects and reasons over entries. Both are fine-tuned with PPO or GRPO on only 152 QA pairs.

**Good at.** Shows that memory operations can be learned rather than hand-written, with strong LoCoMo gains. **Costs.** Training infrastructure, reward hacking risk, non-determinism, no scope or audit model, and the policy is tied to a backbone. **Maturity.** Research (ACL 2026).

#### Honcho (2026)

**Storage / write.** Workspaces contain peers and sessions; messages are stored synchronously and reasoned about asynchronously. A deriver extracts explicit statements and deductive conclusions; a dreamer periodically consolidates and induces patterns. Representations are collections of conclusions, summaries and peer cards, stored per `(observer, observed)` pair.

**Good at.** Perspective-aware representations are the closest commercial idea to our context isolation: Alice's model of Bob is different from Charlie's because it is built only from what Alice witnessed. Async write path keeps latency low. **Costs.** Proprietary reasoning models, LLM-heavy background work, representation drift, and it is not a document memory store. **Maturity.** Production API + OSS.

#### MemOS (2025-26)

**Storage / write.** The MemCube is a payload (plaintext, KV-cache activation, or parametric adapter) plus metadata: provenance, version, access scope, lifespan, priority, sensitivity, usage. MemReader turns requests into memory operations.

**Consolidate / forget.** MemScheduler and MemLifecycle move memories between hot KV, warm vector and cold blob storage, and can convert text → KV → parameters and back. MemGovernance enforces ACLs, TTL and audit.

**Retrieval.** Hybrid graph/vector search with scheduler-driven preloading.

**Good at.** Treating memory as a governed, schedulable resource with a lifecycle is the right vocabulary, and the metadata model is worth copying conceptually. **Costs.** Enormous surface, behaviour highly configuration-dependent, and KV/LoRA memory requires serving-stack integration. **Maturity.** Research paper + production framework.

#### LangMem (2025)

**Storage / write.** Storage-agnostic core API, with first-class integration for LangGraph's BaseStore (namespaced documents + vector index). Memories can be written in the hot path (agent tools) or in the background (memory manager / reflection executor). Schemas cover semantic facts, episodic experiences and procedural prompt updates.

**Good at.** The hot-path versus background split is clean, and namespaces map naturally to tenancy. **Costs.** No built-in ranking, decay or consolidation invariants; you bring the store and the policy; tied to the LangChain ecosystem. **Maturity.** SDK.

#### MemoryOS (2025)

**Storage / write.** Three tiers per user: STM is a 7-page queue of query/response/timestamp pages with dialogue-chain summaries; MTM holds up to 200 topic segments of paged dialogues; LPM holds user profile, knowledge base and agent traits (including a 90-dimension user-trait vector).

**Consolidate / forget.** FIFO moves pages from STM to MTM. Segments get a heat score `H = α·visits + β·interactions + γ·recency`; the coldest are evicted when MTM is full, and segments above heat 5 are promoted into LPM.

**Retrieval.** Two-stage: match segment summaries, then pages inside them, plus all of STM and top LPM entries.

**Good at.** The OS analogy is carried through concretely, and heat is a usable notion of "this keeps mattering". **Costs.** Tiny STM, destructive eviction, dubious psychological profiling, no scope or dedupe model. Reported +49.11% F1 and +46.18% BLEU-1 on LoCoMo over baselines. **Maturity.** Research (EMNLP 2025) + OSS.

#### Cognee (2023-2026)

**Storage / write.** Three stores with different jobs: relational (documents, chunks, provenance), vector (embeddings), graph (entities and relations). The ECL pipeline (extract, cognify, load) classifies documents, extracts entities and relations with an LLM, summarizes, embeds and commits edges. Defaults are embedded (SQLite, LanceDB, Ladybug); Neo4j and others are adapters.

**Consolidate / forget.** `memify` runs enrichment pipelines over the existing graph: prune stale nodes, strengthen frequent connections, reweight by usage, add derived facts. v1.0 exposes `remember`, `recall`, `improve`, `forget`; `forget` is dataset-scoped removal.

**Retrieval.** 14 modes from plain RAG to chain-of-thought graph traversal, over vector, graph or both.

**Good at.** The pipeline/task abstraction is flexible and the provenance tracking is solid. **Costs.** Heavy LLM ingestion, many moving parts, Python, and the best graph features want a graph backend. **Maturity.** Production OSS + platform.

#### HippoRAG 2 (2025)

**Storage / write.** Offline, an LLM extracts OpenIE triples from each passage. Subjects and objects become phrase nodes, relations become edges, embedding-similar phrases get synonym edges, and every passage is itself a node connected to the phrases it contains. The result is a schema-less KG over both concepts and context.

**Retrieval.** Online, the query is matched against triples (not just named entities), an LLM "recognition memory" filter keeps the relevant ones, and those phrases plus every passage (weighted by embedding similarity) seed Personalized PageRank. Top passages by PPR go to the reader. If no triple survives filtering, it falls back to plain dense retrieval.

**Good at.** Associative multi-hop retrieval with no training, and passage nodes fix the context loss of the first HippoRAG. Paper-reported average F1 59.8 vs 57.0 for the strongest embedding baseline (Llama-3.3-70B reader). **Costs.** Indexing took 99.5 minutes vs 12.1 for embeddings alone on 11,656 passages (4×H100), an LLM call per query, no temporal or contradiction handling, and OpenIE noise propagates. **Maturity.** Research (ICML 2025) + OSS.

#### A-MEM (2025)

**Storage / write.** Each interaction becomes a note `{content, timestamp, keywords, tags, context, embedding, links}`. An LLM writes the metadata, and the embedding is computed over content + metadata.

**Consolidate / forget.** For a new note, vector search finds candidates; the LLM decides which to link; then "memory evolution" lets the new note rewrite the context, keywords and tags of its neighbours in place.

**Retrieval.** Cosine top-k over notes, optionally following links.

**Good at.** No fixed schema, and the structure adapts as knowledge arrives; strongest gains on temporal questions. **Costs.** Several LLM calls per write, irreversible rewriting of old notes (a corruption vector), no lexical search, budget, scope filter or temporal invalidation. **Maturity.** Research (NeurIPS 2025) + small OSS repo.

#### Zep / Graphiti (2025)

**Storage / write.** A temporal knowledge graph with three subgraphs: episodes (raw input), semantic entities (people, places, concepts with evolving summaries) and communities. Ingestion takes episodes (messages, text, JSON), extracts entities and fact edges, resolves them against the existing graph, and assigns four timestamps: `valid_at` / `invalid_at` for world time, `created_at` / `expired_at` for system time. Contradictions invalidate the old edge instead of deleting it.

**Consolidate / forget.** Community summaries are rebuilt incrementally. Nothing is removed; edges expire.

**Retrieval.** Hybrid semantic + BM25 + graph traversal, with no LLM in the query path. Paper-reported DMR 94.8% vs 93.4% for MemGPT, and up to 18.5% accuracy gain on LongMemEval with 90% lower latency.

**Good at.** The best temporal model in the survey, plus episode-level provenance and real incremental updates. **Costs.** LLM extraction and resolution per episode, graph database operations, and community maintenance. **Maturity.** Production (Zep) + OSS framework (Graphiti).

#### Mem0 (2025-2026)

**Storage / write.** The 2025 paper describes extraction from a message pair plus historical context, then an update phase that compares new facts against similar existing ones and asks an LLM to emit ADD / UPDATE / DELETE via tool calls. The graph variant (Mem0^g) extracts entities and relation triplets, runs conflict detection against existing edges by embedding similarity, and keeps a directed labelled graph.

**Consolidate / forget.** The 2026 v3 algorithm reversed course: a single-pass ADD-only extraction (one LLM call), hash dedupe, batch embedding and entity extraction. Nothing is overwritten; recency and contradiction are handled at retrieval time. Graph memory moved out of OSS into the managed platform.

**Retrieval.** Multi-signal: semantic + BM25 + entity matching, with temporal ranking.

**Good at.** Pragmatic engineering, public benchmarks and a real cost story. The ADD-only pivot is the strongest external validation of our lossless stance. **Costs.** An LLM call per add, platform-only graph, approximate entity resolution, and no hard scope gate like ours. Paper-reported 26% relative LLM-judge gain over OpenAI memory on LoCoMo, 91% lower p95 latency and >90% token savings vs full context. **Maturity.** Production (OSS + platform).

#### Letta / MemGPT (2023-2026)

**Storage / write.** MemGPT framed the context window as RAM and external storage as disk: in-context core memory (editable blocks), recall memory (conversation history) and archival memory (a vector DB). The agent manages its own memory through function calls and uses interrupts to coordinate with the user. Letta productized this into memory blocks with labels, descriptions, values and character limits, shared between agents, plus a filesystem abstraction for large sources.

**Consolidate / forget.** Sleep-time agents run asynchronously and rewrite the primary agent's blocks with `memory_rethink` / `memory_finish_edits`, moving memory maintenance off the hot path. The block value is replaced in place; the previous wording is not part of the memory model by default.

**Retrieval.** Agentic: the model decides what to search and what to page in.

**Good at.** The cleanest tiered-memory abstraction and the most mature self-editing loop; sleep-time compute is a genuinely good idea. **Costs.** Depends on a capable model to manage memory well, block rewrites are lossy, and memory tools consume tokens and turns. **Maturity.** Production (OSS + cloud).

### 1.3 Foundational ideas

#### Generative Agents memory stream (2023)

Every observation is a timestamped natural-language record. Retrieval scores each record with `α·recency + β·importance + γ·relevance`, min-max normalized, all weights 1: recency is `0.995^hours since last access`, importance is an LLM 1-10 poignancy rating at write time, relevance is cosine to the query embedding. When summed importance crosses a threshold, the agent reflects: it writes higher-level insights back into the same stream, and reflections can build on reflections. Plans live in the stream too.

**Contribution.** The canonical scoring triad and the reflection loop. Almost every system in this survey is a descendant.
**Caveat.** O(N) scan per step, no dedupe, no scope, no budget, and an LLM call per importance rating. Recency is global-decay, not per-item.

#### Ebbinghaus forgetting curve and MemoryBank (1885, 2023-24)

Retention is modelled as `R = e^(-t/S)`: forgetting over elapsed time, slowed by memory strength `S`, which grows when the memory is recalled. MemoryBank implemented this in an LLM memory bank: strength starts at 1, increments on each recall, and time resets, so frequently used memories survive longer. It also generated daily summaries and a user portrait.

**Contribution.** Per-item strength rather than a global half-life; the idea that retrieval should reinforce.
**Caveat.** MemoryBank's forgetting is destructive and stochastic. An independent code review found its reference implementation computes `exp(-t / 5 * S)` instead of `exp(-t / (5 * S))`, so stronger memories were deleted *faster*. Separately, empirical forgetting curves are usually better fit by power laws than a single exponential (Wixted & Ebbesen 1991; the 2015 PLOS replication of Ebbinghaus).

#### Spaced repetition: SM-2 and descendants (1987-)

SM-2 keeps per-item interval `I` and easiness `EF`: `I(1)=1`, `I(2)=6`, `I(n)=I(n-1)·EF`, with `EF' = EF + (0.1 - (5-q)·(0.08 + (5-q)·0.02))` from a 0-5 recall grade, floored at 1.3. Modern schedulers (FSRS, SuperMemo SM-17+) model three state variables instead: difficulty, stability and retrievability, where stability grows most when a successful recall happens at the edge of forgetting.

**Contribution.** The right mental model for decay: a single global e-fold is wrong; each item needs stability, and successful retrieval should increase it. Difficulty should modulate how much.
**Caveat.** Designed for deliberate review of flashcards. Agent memory has no clean "recall grade"; the closest proxies are whether a retrieved memory was actually used, and whether it was later contradicted.

#### Reciprocal Rank Fusion (2009)

`RRF(d) = Σ_r 1/(k + rank_r(d))`, with `k=60` from the original pilot. It needs no score calibration, no training data and no tuning, which is why it became the default way to merge BM25 and dense results. Cormack et al. showed it beating Condorcet fusion and the best individual system by 4-5% MAP on average across TREC collections.

**Contribution.** Exactly what we use it for. A robust baseline that is hard to beat without effort.
**Caveat.** It throws away score magnitudes, and later analysis (Bruch et al., TOIS 2023) found RRF is more parameter-sensitive than advertised and that a tuned convex combination can outperform it, especially out of domain. If we add a third and fourth signal, we should keep the option of weighted fusion.

## 2. What we already have

Mapping the current code to the landscape. File references are the source of truth.

| Capability | In astra-memory | Closest external analog | Delta |
|---|---|---|---|
| Lossless append + derived views | `atoms` + `atom_links` (`store.rs`), invariants in `consolidate.rs` | Zep episodes/facts, Hindsight facts/observations, Mem0 v3 ADD-only, MIRIX-2.0 | We have summary links only; no supersession, correction or duplicate links, and no edge metadata |
| Multi-level summarization L0-L4 | `model.rs` levels; `consolidate.rs` planners; `pipeline.rs::summarize` | MemoryOS STM/MTM/LPM, MemGPT/Letta blocks, Hindsight observations/mental models | Every level is planned from L0 raw atoms (`raw_atoms` filters `level == 0`), so the ladder does not actually stack; no scene/community layer |
| Scope isolation at recall | `RecallPolicy::allows_at` (`model.rs`), canary test in `recall.rs` | Honcho observer/observed, MemOS ACL, Zep ABAC | Best-in-class as a hard gate; but scope lives only on atoms, so any future entity graph must inherit it explicitly |
| Hybrid lexical + dense + RRF | `recall.rs`: FTS5 top-50 + cosine top-50 → RRF k=60 | Hindsight TEMPR, Mem0 v3, Graphiti, MIRIX skills | Only two signals; no entity, graph or query-expansion list; no reranker |
| Token-budgeted packing with summary coverage | `recall.rs` packing loop; direct children marked `covered` | RAPTOR-style tree retrieval, Hindsight token budget, Letta context hierarchy | Coverage is one hop only; no MMR/diversity, no per-level or per-context caps |
| Ranking-only decay | `decay_factor`, 45-day e-fold, applied to `updated_at` | Generative Agents recency, MemoryBank/Ebbinghaus, MemoryOS heat | Fixed global half-life; ignores event time; `use_count` is not fed by recall |
| Background consolidation | `consolidate.rs`: deterministic grouping, idempotent by source set, budgets, AFK loop, audit log | Letta sleep-time, Cognee memify, Zep invalidation, MemoryOS promotion | No entity merge, no contradiction handling, no reflection pass, flat levels |
| LLM extraction and summarization | `pipeline.rs` (`extract`, `summarize`), strict JSON | Mem0 extraction, LangMem manager, A-MEM note construction | Atoms lack keywords/tags/entities/confidence rationale; no link generation beyond sources |
| Always-on profile card | `render_profile` (≤200 chars), L4 atoms | MemGPT core `human` block, MIRIX core, Supermemory profile, Hindsight mental models | Profile is only as fresh as L4 consolidation; no promotion policy from facts, and it ignores the time window |
| Dedupe and reinforcement | `insert_atom`: normalized hash + context + sensitivity | Mem0 hash dedupe, Zep entity resolution | Exact normalized text only; near-duplicates are not linked or merged |
| Event time vs write time | `occurred_at`, `created_at`, `timeutil` parser | Zep bi-temporal (4 timestamps) | One world-time point, no validity interval or invalidation; ranking ignores it |
| Numeric aggregation | `aggregate_meta` over JSON meta | Zep structured business data (nearest) | Rare capability; keep it |
| Audit logs | `recall_log`, `usage_log`, `consolidation_log` | Zep provenance, MemOS lifecycle, Hindsight citations | No per-hit usefulness feedback |
| Deterministic, injectable clock | `Store::open_with_clock` | test-only in most systems | Keep; it is what makes decay testable |
| Provider abstraction | `providers.rs` traits (`LlmProvider`, `EmbeddingProvider`, `TtsProvider`) | MemOS backend factories, Letta provider layer | Add a reranker trait and an embedding-version guard |

**Strongest differentiators to protect:** the lossless invariant, the single hard policy gate with canary tests, deterministic scope-safe consolidation, ranking-only decay, and event-time accounting. Nothing in the survey suggests weakening any of these; the 2026 systems moved toward them.

**Weakest points:** no evaluation harness; no semantic structure beyond summary links; vector search is O(N) with a hash embedder by default; `use_count` does not reflect retrieval; consolidation is flat; Russian morphology is not handled in FTS; and the documented `forget` action does not exist in code yet.

## 3. What to integrate

Effort: **S** ≤ 1 day, **M** 1-3 days, **L** > 3 days (schema + pipeline + tests).

### P0 - do first (cheap, high leverage)

**P0-1. Evaluation harness.**
*What:* a `memory-eval` crate or `astra-memory eval` subcommand that ingests LongMemEval and LoCoMo conversations into a temp DB, runs recall, and reports recall@k, answer F1/exact-match, tokens per question and latency; plus a tiny Russian scope-leak canary set.
*Why:* every ranking proposal below is a guess without it. The field's benchmark numbers are not comparable, so we need our own repeatable harness more than we need to beat a leaderboard.
*How:* dataset adapters behind a trait, datasets downloaded outside the repo; deterministic hash embedder in CI, real embedder optional; no LLM judge in CI.
*Effort:* M.

**P0-2. Feed recall back into usage.**
*What:* `Store::mark_returned(ids)` and an explicit `mark_used(ids)` path; separate `return_count` from `use_count`.
*Why:* `use_count` currently increments only when an identical atom is re-inserted, so the `usage` term in `recall.rs` mostly measures duplicate writes, not usefulness. MemoryOS heat and spaced-repetition stability both depend on real recall events.
*How:* two new columns with defaults, update in the packing loop (returned) and from an explicit CLI/API call (used); ranking-only, never touches content.
*Effort:* S.

**P0-3. Diversity and caps in packing.**
*What:* greedy MMR in the packing loop and per-level/per-context caps.
*Why:* RRF happily returns five paraphrases of the same summary, and a token budget spent on redundancy is worse than a budget spent on one more distinct fact.
*How:* fetch embeddings for the candidate set (new `Store::embeddings_for(ids)`), `mmr = λ·score - (1-λ)·max_sim(selected)`, λ≈0.7; caps configurable through `meta`.
*Effort:* S.

**P0-4. Per-item stability instead of one e-fold.**
*What:* replace `decay_factor(age)` with `retrievability(age, stability)` using a power-law curve, where stability grows with successful use and depends on kind; use `occurred_at` for events and `updated_at` otherwise.
*Why:* the 45-day e-fold treats a thrice-recalled preference like a one-off observation, and ignores that an event from last year may be more relevant than a chat from yesterday. Empirical forgetting is closer to a power law. This stays ranking-only, so the invariant holds.
*How:* `S = S0(kind) · (1 + ln(1 + use_count))`, `R = (1 + age/(9·S))^-1` (FSRS-like), all in `recall.rs`; add clock-travel tests.
*Effort:* S.

**P0-5. Generalize RRF to N lists and add query expansion.**
*What:* refactor the two-list fusion into `rrf(&[Vec<(id, rank)>])`; add an optional expansion list from LLM query rewrite or token variants.
*Why:* we will add entity and graph lists later; doing the refactor now avoids a second rewrite. Expansion helps the Russian morphology problem without a stemmer.
*How:* cache expansions per query, cap at 2-3 lists, and keep the original query list always present.
*Effort:* S.

**P0-6. Near-duplicate linking at write.**
*What:* after insert, compare the new atom's embedding against top-k neighbours in the same scope; above ~0.9 cosine add a `same_as` link and lower the new atom's importance (never delete).
*Why:* exact hash dedupe misses "Иван любит Rust" vs "Иван обожает Rust". Mem0 and Zep both do entity-level resolution; we can do a safe, link-only version.
*How:* generalize `insert_atom` so each source carries a relation instead of hardcoding `summarizes`; reuse `all_embeddings` for now, scoped.
*Effort:* S.

**P0-7. Reranker trait, default off.**
*What:* `trait Reranker { fn rerank(&self, query: &str, hits: &mut [RecallHit]) }` with a no-op default and an optional OpenAI-compatible/cross-encoder implementation.
*Why:* hybrid top-50 is noisy; HippoRAG 2 and Hindsight both spend effort on the last stage. But reranking costs latency, so it must be optional and measured.
*How:* `providers.rs`, wired into `recall.rs` after policy filtering and before packing; record its usage in `usage_log`.
*Effort:* S/M.

**P0-8. Embedding version guard.**
*What:* store `embedding.model`, `embedding.dim` and a version in `meta`; refuse the vector path (fall back to BM25 with a warning) on mismatch; add a `reembed` command.
*Why:* `cosine` silently returns 0 for mismatched dimensions, so switching embedders would silently degrade recall with no error.
*How:* check at `Store::open` and in the CLI embedder factory.
*Effort:* S.

### P1 - next (structural)

**P1-1. Fact supersession with bi-temporal state.**
*What:* a `fact_state(atom_id, valid_from, valid_to, recorded_at, superseded_by, reason)` table (or equivalent columns on a side table), plus `supersedes` / `corrects` links. Retrieval excludes invalid facts by default and accepts an `as_of` policy for history queries.
*Why:* this is the single biggest semantic gap versus Zep, Supermemory and Hindsight. Right now two contradictory atoms coexist forever and both can rank. We must not fix it by rewriting either atom.
*How:* after extraction, retrieve same-scope neighbours by BM25+vector, ask the LLM whether the new atom contradicts or supersedes any of them, and store the answer as a derived edge with model/prompt provenance. Never auto-set validity across sensitivity scopes. Add a `--as-of` flag and an `explain` view.
*Effort:* M.

**P1-2. Entity index as a third retrieval signal.**
*What:* `entities(id, name_norm, kind, embedding)`, `atom_entities(atom_id, entity_id, role)`, `entity_links(src, dst, relation, confidence)`.
*Why:* entities are what make multi-hop questions answerable, and every serious system in the survey has some version. We can start with a ranking boost before touching PPR.
*How:* extend the `extract` JSON schema with `entities: [{name, type}]`; resolve by normalized name + embedding cosine; add an entity-match RRF list in recall; all joins must pass the same `RecallPolicy` on the atom side, so an entity can never leak an invisible atom.
*Effort:* M (index + boost), L (graph expansion).

**P1-3. Hierarchical consolidation.**
*What:* L2 plans from L1 summaries, L3 from L2, L4 from L3 + corrections; coverage-aware planning skips atoms already covered by a summary at that level.
*Why:* the README promises a ladder but `raw_atoms` only ever returns L0, so L2/L3 are just bigger flat summaries of raw data. True stacking is what gives compression without losing detail.
*How:* parameterize the planner's input level; keep idempotency by source set; handle overlapping groups by superseding older summaries rather than creating parallel coverage.
*Effort:* M.

**P1-4. Episode and working-set wiring.**
*What:* create `episodes` rows on ingest, attach atoms, add `recall_recent(context, n)` and include the recent set in `RecallResult`.
*Why:* the tables exist but the pipeline never uses them, and every OS-style system (MemGPT, MemoryOS, Letta) has a working-memory tier. This gives the harness a coherent "what just happened" block without implementing paging in the core.
*How:* CLI `session start/end` or infer from `source`; recent atoms bypass vector search but still pass the policy.
*Effort:* S/M.

**P1-5. Profile maintenance policy.**
*What:* deterministic promotion rules (corrections and preferences → L4), regeneration triggered by profile-atom changes, and ranking of stale claims instead of silent inclusion.
*Why:* the always-on card is the highest-leverage 200 characters in the system, but today it only changes when someone runs L4 consolidation.
*How:* `profile_epoch` in `meta`, a `refresh_profile` step at the end of consolidation, and a dedupe by normalized content.
*Effort:* M.

**P1-6. Contradiction-aware consolidation + reflection pass.**
*What:* before summarizing a group, detect conflicting atoms and emit a `corrects` link; after consolidation, a separate reflection prompt writes durable insights at L3/L4 from recent summaries and corrections, with sources.
*Why:* summarization currently averages contradictions into mush ("user lives in Moscow and Petersburg"). Reflection is the Generative Agents / sleep-time idea that turns episodes into knowledge.
*How:* new prompt + `Kind::Summary` atoms; runs inside the existing AFK loop as a distinct phase, with its own budget.
*Effort:* M.

**P1-7. Multilingual FTS normalization.**
*What:* a normalized shadow column for FTS (case-folded, common Russian endings stripped) or a trigram FTS table; document the tradeoff.
*Why:* `unicode61` does not stem, so "донаты" does not match "донат", and the README's own examples are Russian.
*How:* keep the raw content untouched; index a derived normalized string; query through the same normalizer. Real multilingual embeddings cover the semantic half.
*Effort:* S.

**P1-8. ANN behind `all_embeddings`.**
*What:* `sqlite-vec` if it can be loaded, otherwise an in-memory HNSW (e.g. `hnsw_rs`) persisted in a table, behind the existing call.
*Why:* brute force is fine for a personal DB, but recall cost grows linearly and every recall loads all blobs. The API was designed for this swap.
*How:* trigger by atom count or measured p95; keep brute force as the fallback and the correctness oracle.
*Effort:* M.

**P1-9. Context assembly API.**
*What:* a typed `RecallRequest` (policy, budget, limit, mmr, include_recent, include_profile, as_of, rerank) and a `render_context()` that returns labelled blocks (`<profile>`, `<recent>`, `<memory>`), not just hits.
*Why:* the harness should not reimplement packing, and labelled blocks make prompt injection of memory data explicit.
*How:* small refactor of `recall.rs` + serde types; CLI `--json` stays compatible.
*Effort:* S.

### P2 - research / later

**P2-1. Personalized PageRank over the atom/entity graph.** HippoRAG 2's core trick, applied to our `atom_links` + `atom_entities`: seeds from BM25/vector/entity, power iteration with damping 0.5, score used as a ranking signal. Only worth it if the eval shows a multi-hop gap. Must traverse with a policy check at every step. Effort L.

**P2-2. Graph community summaries.** Graphiti-style communities over the entity graph, summarized at L3/L4 for global questions ("what do I know about this project"). Effort L; needs P1-2 first.

**P2-3. Procedural memory / skill extraction.** EverMemOS and MIRIX-2.0 distill completed task sessions into reusable skills. For Astra this is likely a separate store with its own retrieval, not an atom kind. Effort L.

**P2-4. Learned memory policy.** Memory-R1-style RL for ADD/UPDATE/DELETE decisions, or an LLM "memory editor" that proposes supersession/merges with human-readable rationale. We already get most of the value from the deterministic + LLM-proposal split in P1-1/P1-6; full RL is not justified at our scale. Effort L.

### What NOT to integrate

- **Destructive forgetting/eviction of raw memories** (MemoryOS cold-segment eviction, MemoryBank stochastic deletion, A-MEM's in-place note rewriting). It violates the lossless invariant, breaks replay and audit, and the MemoryBank reference implementation is a cautionary tale: an inverted formula made frequently recalled memories *more* likely to be deleted. If storage becomes a problem, archive cold atoms to a separate table or file and keep them queryable.
- **LLM rewriting of existing atoms** (Mem0's pre-v3 UPDATE/DELETE, A-MEM memory evolution). Corrections should be new atoms plus `corrects`/`supersedes` edges, so the old belief remains inspectable.
- **KV-cache and parametric memory** (MemOS MemCube activation/parametric payloads). This requires a serving stack and model-specific state; it does not belong in a portable SQLite core.
- **Multi-agent memory-manager orchestration** (MIRIX's six writer agents, Letta's separate sleep-time agent). One background pipeline captures most of the value; agent orchestration belongs to the harness.
- **OS paging / virtual-context management as a core responsibility** (MemGPT, MemoryOS FIFO tiers). The harness owns the context window; the core should expose ranked, budgeted, policy-filtered recall, not page tables.
- **A graph database dependency** (Neo4j, Kuzu, Ladybug) or a separate vector service. SQLite recursive CTEs and a BLOB scan are enough at personal scale, and single-file deployment is a feature.
- **Vector-only retrieval.** Already known to be worse than hybrid; the survey confirms it.
- **Psychological trait vectors / 90-dimension user profiles** (MemoryOS). High privacy cost, weak evidence, and it invites overfitting.
- **RL-trained memory managers as a dependency** (Memory-R1). Research-stage, needs training infrastructure, and the policy is opaque compared to an auditable rule + LLM proposal.
- **Embedding secrets in the same searchable index as ordinary memories** (as MIRIX's knowledge vault does). We already isolate by sensitivity; do not regress for convenience.
- **Unbounded LLM-in-the-loop query rewriting or reranking by default.** Graphiti deliberately avoids LLM calls at query time; latency is a product decision, so make these opt-in and measure them.

## 4. Open questions for the owner

1. **Single user or multi-tenant?** It changes whether `context` is a personal namespace or a tenant boundary, and whether entity tables need a tenant key.
2. **Hot-path writes or background only?** Letta/LangMem let the agent write its own memory mid-turn; we currently extract in the pipeline/AFK loop. Do we want a `remember` tool for the agent, with the same policy gate?
3. **Target DB size and latency?** Brute-force vectors are fine at 10k atoms, not at 1M. This decides whether P1-8 is near-term.
4. **Do we need point-in-time queries?** "What did I believe on 2026-03-01" requires validity intervals (P1-1). If nobody asks that question, we can store supersession links without the time travel.
5. **What should `forget` do?** Hard delete (privacy), tombstone (audit), or archive (recoverable, Hindsight-style)? The invariant mentions it but there is no code path. These are different products.
6. **How do we handle a contradiction across sensitivity scopes?** A private fact may correct a normal one. The correction link itself can leak the private fact's existence. Options: same-scope-only supersession, or a sanitized "there is a correction" marker.
7. **Should the entity graph be global or per context?** Global entities make multi-hop work; per-context avoids cross-contamination. A hybrid (global canonical entities, scoped edges) needs a rule for what may be returned.
8. **Where does working memory live?** In the core (P1-4) or in the harness? The answer determines whether `RecallResult` should include a recent block.
9. **Which benchmarks matter?** LongMemEval and LoCoMo are the common ones, BEAM is the new long-horizon one, and none of them test Russian or our scope model. We should build our own canary set regardless.
10. **LLM budget per write vs recall latency?** Extraction, entity linking and contradiction detection can each add a call. Which do we pay for on the write path, and which in the background?
11. **Embedding model and language coverage.** The hash embedder is a placeholder. Do we commit to a multilingual model (Russian + English), and do we accept a dimension migration?
12. **Is the profile card allowed to be LLM-generated prose, or must it be a join of atomic claims?** Prose reads better; claims are auditable and policy-filterable. We currently do the latter.
13. **Encryption at rest?** Secrets are stored in plaintext SQLite today, protected only by the recall gate. Is SQLCipher or an encrypted blob for `secret` atoms in scope?

## Sources

**Letta / MemGPT**
- MemGPT paper: https://arxiv.org/abs/2310.08560
- Letta agent memory overview: https://www.letta.com/blog/agent-memory
- Letta memory management docs: https://docs.letta.com/advanced/memory-management
- Memory blocks: https://www.letta.com/blog/memory-blocks
- Sleep-time compute paper: https://arxiv.org/abs/2504.13171

**Mem0**
- Paper: https://arxiv.org/abs/2504.19413
- How it works: https://docs.mem0.ai/core-concepts/how-it-works
- Graph memory: https://docs.mem0.ai/platform/features/graph-memory
- Repo: https://github.com/mem0ai/mem0

**Zep / Graphiti**
- Zep paper: https://arxiv.org/abs/2501.13956
- Graphiti repo: https://github.com/getzep/graphiti
- Facts and timestamps: https://help.getzep.com/v4/facts
- Two timelines per fact: https://www.getzep.com/blog/context-graphs-two-timelines-every-fact

**Cognee**
- Architecture: https://docs.cognee.ai/core-concepts/architecture
- Memify: https://www.cognee.ai/blog/cognee-news/product-update-memify
- Repo: https://github.com/topoteretes/cognee

**A-MEM**
- Paper: https://arxiv.org/abs/2502.12110
- Repo: https://github.com/agiresearch/A-mem

**MemoryOS**
- Paper: https://arxiv.org/abs/2506.06326
- EMNLP version: https://aclanthology.org/2025.emnlp-main.1318/
- Repo: https://github.com/BAI-LAB/MemoryOS

**HippoRAG / HippoRAG 2**
- HippoRAG 2 paper: https://arxiv.org/abs/2502.14802
- HippoRAG paper: https://arxiv.org/abs/2405.14831
- Repo: https://github.com/OSU-NLP-Group/HippoRAG

**LangMem**
- Docs: https://langchain-ai.github.io/langmem
- Announcement: https://www.langchain.com/blog/langmem-sdk-launch
- Repo: https://github.com/langchain-ai/langmem

**MemOS**
- Paper: https://arxiv.org/abs/2507.03724
- Docs: https://memos-docs.openmem.net/
- Repo: https://github.com/MemTensor/MemOS

**Supermemory**
- Docs: https://supermemory.ai/docs/overview/what-is-supermemory
- Graph memory: https://supermemory.ai/docs/concepts/graph-memory
- Research / benchmarks: https://supermemory.ai/research
- Repo: https://github.com/supermemoryai/supermemory
- MemoryBench: https://github.com/supermemoryai/memorybench

**MIRIX**
- Original paper: https://arxiv.org/abs/2507.07957
- MIRIX-2.0: https://arxiv.org/html/2611.12068
- Repo: https://github.com/Mirix-AI/MIRIX
- Docs: https://docs.mirix.io/

**EverMemOS**
- ACL 2026: https://aclanthology.org/2026.acl-long.2125/
- Repo: https://github.com/EverMind-AI/EverOS

**MemGAS**
- ICLR 2026: https://proceedings.iclr.cc/paper_files/paper/2026/file/93e444b4a1a64815631c3c74977ee200-Paper-Conference.pdf

**Memory-R1**
- ACL 2026: https://aclanthology.org/2026.acl-long.583.pdf
- arXiv: https://arxiv.org/abs/2508.19828

**Hindsight**
- ACL 2026 demo: https://aclanthology.org/2026.acl-demo.27/
- Docs: https://hindsight.ai/oss
- Repo: https://github.com/vectorize-io/hindsight

**Honcho**
- Architecture: https://honcho.dev/docs/v3/documentation/core-concepts/architecture
- Repo: https://github.com/plastic-labs/honcho

**Foundations**
- Generative Agents paper: https://arxiv.org/abs/2304.03442
- Generative Agents (UIST 2023): https://dl.acm.org/doi/10.1145/3586183.3606763
- MemoryBank paper: https://arxiv.org/abs/2305.10250
- MemoryBank (AAAI 2024): https://ojs.aaai.org/index.php/AAAI/article/view/29946
- Ebbinghaus replication and curve fitting (PLOS One 2015): https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0120644
- On the form of forgetting (Wixted & Ebbesen 1991): https://journals.sagepub.com/doi/10.1111/j.1467-9280.1991.tb00175.x
- SM-2 algorithm: https://supermemo.com/en/archives1990-2015/english/ol/sm2
- SuperMemo algorithm overview: https://help.supermemo.org/wiki/SuperMemo_Algorithm
- RRF (Cormack et al., SIGIR 2009): https://dl.acm.org/doi/10.1145/1571941.1572114
- RRF analysis (Bruch et al., TOIS 2023): https://dl.acm.org/doi/full/10.1145/3596512

**Surveys and benchmark meta**
- Memory in the Age of AI Agents survey: https://arxiv.org/abs/2512.13564
- Agent Memory Paper List: https://github.com/Shichun-Liu/Agent-Memory-Paper-List
- Agent Memory Atlas (independent code analyses): https://neoneye.github.io/agent-memory-atlas/
- LongMemEval: https://github.com/xiaowu0162/LongMemEval
- LoCoMo: https://arxiv.org/abs/2402.17753
