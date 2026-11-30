use std::path::PathBuf;

use anyhow::{Result, anyhow};
use clap::{Parser, Subcommand};
use serde::Serialize;

use crate::ast::{
    LanguageInfo, active_feature_mode, compiled_languages, parse_blob_thread_local_with_path,
};
use crate::drift::{
    BlastEdgeHit, BlastOptions, BlastReport, DriftReport, IndexReport, InitReport, QueryOptions,
    QueryReport, run_blast, run_drift, run_index, run_init, run_query, run_raw_query,
};
use crate::embed::default_embedder;
use crate::git::GitRepo;
use crate::init_ai::{InitAiReport, run_init_ai};
use crate::llama_embed::{LazyLlamaEmbedder, PoolingStrategy};
use crate::mcp::run_mcp_server;
use crate::model_registry::{
    ImportModelOptions, ModelListEntry, import_model, install_model, list_models, remove_model,
    resolve_active_model_dir, use_model,
};
use crate::store::{RawQueryResult, Store, rows_as_json_objects};

#[derive(Parser)]
#[command(
    name = "lattice",
    bin_name = "lat",
    version,
    disable_help_subcommand = true,
    about = "AI-native semantic Git sidecar for AST-level drift and semantic code search"
)]
pub struct Cli {
    /// Path inside the target Git repository
    #[arg(long, global = true, default_value = ".")]
    pub repo: PathBuf,

    /// Emit incremental indexing progress and llama.cpp logs to stderr
    #[arg(long, global = true)]
    pub verbose: bool,

    /// Compute device override for local GGUF models: cpu or metal
    #[arg(long, global = true)]
    pub device: Option<String>,

    #[command(subcommand)]
    pub command: Commands,
}

#[derive(Subcommand)]
pub enum Commands {
    /// Initialize .lattice/, exclude it in Git, warm the index, and install auto-index hooks
    Init {
        /// Target Git revision to warm in .lattice/index.db
        #[arg(long, default_value = "HEAD")]
        rev: String,
        /// Skip installing post-commit and post-checkout background auto-index hooks
        #[arg(long)]
        no_hooks: bool,
        /// Emit strict machine-readable JSON output
        #[arg(long)]
        json: bool,
    },
    /// Configure SKILL.md, MCP server configs, and agent routing pointers across AI coding tools
    #[command(name = "init-ai")]
    InitAi {
        /// Comma-separated tools: all or subset of claude,cursor,codex,gemini,agents
        #[arg(long, default_value = "all")]
        tools: String,
        /// Overwrite existing Lattice SKILL.md, MCP lattice entry, or marked routing block
        #[arg(long)]
        force: bool,
        /// Emit strict machine-readable JSON output
        #[arg(long)]
        json: bool,
    },
    /// Compute AST-level semantic drift between two Git revisions (<revA>..<revB>)
    Drift {
        /// Revision range, e.g. HEAD~5..HEAD
        rev_range: String,
        /// Emit strict machine-readable JSON output
        #[arg(long)]
        json: bool,
    },
    /// Eagerly parse and embed all symbols in a Git revision into .lattice/index.db
    Index {
        /// Target Git revision to index
        #[arg(long, default_value = "HEAD")]
        rev: String,
        /// Suppress stdout summary output (used by background Git hooks)
        #[arg(long, short = 'q')]
        quiet: bool,
        /// Emit strict machine-readable JSON output
        #[arg(long)]
        json: bool,
    },
    /// Semantically query symbols in a Git revision, or run read-only SQL with --raw
    #[command(after_long_help = QUERY_AFTER_LONG_HELP)]
    Query {
        /// Concept/natural-language search query, or read-only SQL query when --raw is set
        concept: String,
        /// Execute the positional argument as read-only SQL against .lattice/index.db + TEMP.rev_files
        #[arg(long)]
        raw: bool,
        /// Target Git revision to index and search (or populate TEMP.rev_files for --raw)
        #[arg(long, default_value = "HEAD")]
        rev: String,
        /// Number of top results to return
        #[arg(long, default_value_t = 10)]
        top_k: usize,
        /// Embed all missing symbols instead of using two-stage cold retrieval
        #[arg(long)]
        full_index: bool,
        /// Exclude test symbols from search results
        #[arg(long, conflicts_with = "include_tests")]
        no_tests: bool,
        /// Rank test symbols without the 0.85x production-first multiplier
        #[arg(long, conflicts_with = "no_tests")]
        include_tests: bool,
        /// Emit strict machine-readable JSON output
        #[arg(long)]
        json: bool,
    },
    /// Trace 1-to-3 hop structural callers, callees, implementations, tests, and config links for a symbol
    Blast {
        /// Target symbol name (exact name or Type::method suffix)
        symbol: String,
        /// Target Git revision to inspect
        #[arg(long, default_value = "HEAD")]
        rev: String,
        /// Traversal hop depth (1..=3)
        #[arg(long, default_value_t = 2)]
        hops: usize,
        /// Minimum edge confidence threshold (0.0..=1.0)
        #[arg(long, default_value_t = 0.7)]
        min_confidence: f32,
        /// Emit strict machine-readable JSON output
        #[arg(long)]
        json: bool,
    },
    /// Manage local in-process GGUF neural embedding models (BYOEmbedding registry)
    Model {
        #[command(subcommand)]
        action: ModelAction,
    },
    /// List compiled language extractors, file patterns, and active feature mode
    Languages {
        /// Emit strict machine-readable JSON output
        #[arg(long)]
        json: bool,
    },
    /// Show concise setup guide, command reference, and tool selection matrix
    Help {
        /// Optional topic: query, raw, blast, drift, init-ai, init
        topic: Option<String>,
        /// Emit strict machine-readable JSON output
        #[arg(long)]
        json: bool,
    },
    /// Run stdio JSON-RPC 2.0 MCP server exposing semantic graph and drift tools
    Mcp,
    /// Internal helper: embed a JSON array of texts from stdin and print JSON float vectors
    #[command(hide = true)]
    EmbedBatch,
    /// Internal helper: audit exact llama.cpp token length percentiles across HEAD symbols
    #[command(hide = true)]
    TokenAudit {
        #[arg(long, default_value = "HEAD")]
        rev: String,
    },
}

#[derive(Subcommand)]
pub enum ModelAction {
    /// Download and activate a built-in Q8_0 GGUF alias (bge-small, jina-code) or Hugging Face GGUF repo
    Install {
        /// Model alias (bge-small, jina-code) or Hugging Face repo ID (org/model-GGUF)
        model: String,
        /// Optional GGUF filename inside the Hugging Face repo
        #[arg(long)]
        file: Option<String>,
        /// Optional Matryoshka dimension truncation (e.g. 256)
        #[arg(long)]
        dims: Option<usize>,
        /// Custom registry slug name
        #[arg(long)]
        name: Option<String>,
        /// Maximum token context budget per symbol
        #[arg(long, default_value_t = 512)]
        max_tokens: usize,
        /// Pooling strategy override: mean or cls
        #[arg(long)]
        pooling: Option<String>,
        /// Emit strict machine-readable JSON output
        #[arg(long)]
        json: bool,
    },
    /// Import a local GGUF file (or directory containing one) into the registry
    Import {
        /// Path to local .gguf file or directory containing a .gguf file
        local_path: PathBuf,
        /// Registry slug name (defaults to GGUF filename stem)
        #[arg(long)]
        name: Option<String>,
        /// Pooling strategy override: mean or cls
        #[arg(long)]
        pooling: Option<String>,
        /// Optional Matryoshka dimension truncation (e.g. 256)
        #[arg(long)]
        dims: Option<usize>,
        /// Maximum token context budget per symbol
        #[arg(long, default_value_t = 512)]
        max_tokens: usize,
        /// Optional query prefix prepended before embedding search queries
        #[arg(long)]
        query_prefix: Option<String>,
        /// Optional document prefix prepended before embedding symbols
        #[arg(long)]
        doc_prefix: Option<String>,
        /// Symlink GGUF weights instead of copying
        #[arg(long)]
        symlink: bool,
        /// Emit strict machine-readable JSON output
        #[arg(long)]
        json: bool,
    },
    /// List installed local GGUF embedding models
    List {
        /// Emit strict machine-readable JSON output
        #[arg(long)]
        json: bool,
    },
    /// Activate an installed local embedding model (or 'none'/'lexical' to deactivate)
    Use {
        /// Model slug name (or 'none'/'lexical')
        name: String,
    },
    /// Remove an installed local embedding model
    Remove {
        /// Model slug name
        name: String,
    },
}

pub fn run() -> Result<()> {
    let cli = Cli::parse();
    if let Some(ref dev) = cli.device {
        unsafe {
            std::env::set_var("LATTICE_DEVICE", dev);
        }
    }
    if cli.verbose {
        unsafe {
            std::env::set_var("LATTICE_VERBOSE", "1");
        }
    }

    match cli.command {
        Commands::Init {
            rev,
            no_hooks,
            json,
        } => {
            let repo = GitRepo::open(&cli.repo)?;
            let embedder = default_embedder()?;
            let report = run_init(&repo, embedder.as_ref(), &rev, no_hooks, cli.verbose)?;
            if json {
                println!("{}", serde_json::to_string(&report)?);
            } else {
                print_init_human(&report);
            }
        }
        Commands::InitAi { tools, force, json } => {
            let root = GitRepo::open(&cli.repo)
                .map(|r| r.root_dir().to_path_buf())
                .unwrap_or_else(|_| cli.repo.clone());
            let report = run_init_ai(&root, &tools, force)?;
            if json {
                println!("{}", serde_json::to_string(&report)?);
            } else {
                print_init_ai_human(&report);
            }
        }
        Commands::Drift { rev_range, json } => {
            let repo = GitRepo::open(&cli.repo)?;
            let db_path = repo.ensure_lattice_dir()?;
            let mut store = Store::open(&db_path)?;
            let embedder = default_embedder()?;
            let report = run_drift(&repo, &mut store, embedder.as_ref(), &rev_range)?;
            if json {
                println!("{}", serde_json::to_string(&report)?);
            } else {
                print_drift_human(&report);
            }
        }
        Commands::Index { rev, quiet, json } => {
            let repo = GitRepo::open(&cli.repo)?;
            let db_path = repo.ensure_lattice_dir()?;
            let mut store = Store::open(&db_path)?;
            let embedder = default_embedder()?;
            let report = run_index(&repo, &mut store, embedder.as_ref(), &rev, cli.verbose)?;
            if json {
                println!("{}", serde_json::to_string(&report)?);
            } else if !quiet {
                print_index_human(&report);
            }
        }
        Commands::Query {
            concept,
            raw,
            rev,
            top_k,
            full_index,
            no_tests,
            include_tests,
            json,
        } => {
            let repo = GitRepo::open(&cli.repo)?;
            if raw {
                let db_path = repo.root_dir().join(".lattice").join("index.db");
                let res = run_raw_query(&repo, &db_path, &concept, &rev)?;
                if json {
                    println!("{}", serde_json::to_string(&rows_as_json_objects(&res))?);
                } else {
                    print_raw_query_table(&res);
                }
            } else {
                let db_path = repo.ensure_lattice_dir()?;
                let mut store = Store::open(&db_path)?;
                let embedder = default_embedder()?;
                let opts = QueryOptions {
                    rev,
                    top_k,
                    full_index,
                    no_tests,
                    include_tests,
                    verbose: cli.verbose,
                };
                let report = run_query(&repo, &mut store, embedder.as_ref(), &concept, &opts)?;
                if json {
                    println!("{}", serde_json::to_string(&report)?);
                } else {
                    print_query_human(&report);
                }
            }
        }
        Commands::Blast {
            symbol,
            rev,
            hops,
            min_confidence,
            json,
        } => {
            let repo = GitRepo::open(&cli.repo)?;
            let db_path = repo.ensure_lattice_dir()?;
            let mut store = Store::open(&db_path)?;
            let opts = BlastOptions {
                rev,
                hops,
                min_confidence,
            };
            let report = run_blast(&repo, &mut store, &symbol, &opts)?;
            if json {
                println!("{}", serde_json::to_string(&report)?);
            } else {
                print_blast_human(&report);
            }
        }
        Commands::Model { action } => match action {
            ModelAction::Install {
                model,
                file,
                dims,
                name,
                max_tokens,
                pooling,
                json,
            } => {
                let parsed_pooling = pooling.as_deref().map(parse_pooling).transpose()?;
                let entry = install_model(
                    &model,
                    file.as_deref(),
                    dims,
                    name.as_deref(),
                    max_tokens,
                    parsed_pooling,
                )?;
                if json {
                    println!("{}", serde_json::to_string(&entry)?);
                } else {
                    println!(
                        "Installed and activated model '{}' (pooling: {}, dims: {}, max_tokens: {}, path: {})",
                        entry.name,
                        entry.pooling,
                        entry.matryoshka_dims.unwrap_or(entry.dims),
                        entry.max_tokens,
                        entry.path
                    );
                }
            }
            ModelAction::Import {
                local_path,
                name,
                pooling,
                dims,
                max_tokens,
                query_prefix,
                doc_prefix,
                symlink,
                json,
            } => {
                let parsed_pooling = pooling.as_deref().map(parse_pooling).transpose()?;
                let opts = ImportModelOptions {
                    name,
                    pooling: parsed_pooling,
                    dims,
                    max_tokens,
                    query_prefix,
                    doc_prefix,
                    symlink,
                };
                let entry = import_model(&local_path, &opts)?;
                if json {
                    println!("{}", serde_json::to_string(&entry)?);
                } else {
                    println!(
                        "Imported and activated model '{}' (pooling: {}, dims: {}, max_tokens: {}, path: {})",
                        entry.name,
                        entry.pooling,
                        entry.matryoshka_dims.unwrap_or(entry.dims),
                        entry.max_tokens,
                        entry.path
                    );
                }
            }
            ModelAction::List { json } => {
                let entries = list_models()?;
                if json {
                    println!("{}", serde_json::to_string(&entries)?);
                } else {
                    print_models_human(&entries);
                }
            }
            ModelAction::Use { name } => {
                use_model(&name)?;
                if name == "none" || name == "lexical" {
                    println!(
                        "Deactivated local neural model (using det-fhash-v2-256 unless EMBEDDING_URL is set)."
                    );
                } else {
                    println!("Activated local model '{name}'.");
                }
            }
            ModelAction::Remove { name } => {
                remove_model(&name)?;
                println!("Removed local model '{name}'.");
            }
        },
        Commands::Languages { json } => {
            let mode = active_feature_mode();
            let langs = compiled_languages();
            if json {
                let ids: Vec<&'static str> = langs.iter().map(|l| l.id).collect();
                let payload = serde_json::json!({
                    "mode": mode,
                    "count": langs.len(),
                    "language_ids": ids,
                    "languages": langs,
                });
                println!("{}", serde_json::to_string(&payload)?);
            } else {
                print_languages_human(mode, &langs);
            }
        }
        Commands::Help { topic, json } => {
            let doc = build_help_document(topic.as_deref())?;
            if json {
                println!("{}", serde_json::to_string(&doc)?);
            } else {
                print_help_human(&doc);
            }
        }
        Commands::Mcp => {
            run_mcp_server(&cli.repo)?;
        }
        Commands::EmbedBatch => {
            use std::io::Read;
            let mut input = String::new();
            std::io::stdin().read_to_string(&mut input)?;
            let texts: Vec<String> = serde_json::from_str(&input)?;
            let embedder = default_embedder()?;
            let refs: Vec<&str> = texts.iter().map(String::as_str).collect();
            let vecs = embedder.embed_documents(&refs)?;
            println!("{}", serde_json::to_string(&vecs)?);
        }
        Commands::TokenAudit { rev } => {
            let model_dir = resolve_active_model_dir()?
                .ok_or_else(|| anyhow!("no active GGUF model installed for token-audit"))?;
            let lazy = LazyLlamaEmbedder::from_dir(&model_dir)?;
            let embedder = lazy.get_or_load()?;
            let repo = GitRepo::open(&cli.repo)?;
            let blobs = repo.list_source_blobs(&rev)?;

            let mut counts: Vec<usize> = Vec::new();
            for b in &blobs {
                let bytes = repo.read_blob(&b.oid)?;
                let parsed = parse_blob_thread_local_with_path(b.language, &b.path, &bytes)?;
                for sym in &parsed.symbols {
                    counts.push(embedder.count_tokens(&sym.embed_text)?);
                }
            }
            counts.sort_unstable();
            let n = counts.len();
            let pct = |p: f64| -> usize {
                if n == 0 {
                    return 0;
                }
                let idx = ((n - 1) as f64 * p).round() as usize;
                counts[idx.min(n - 1)]
            };
            let over_384 = counts.iter().filter(|&&c| c > 384).count();
            let over_512 = counts.iter().filter(|&&c| c > 512).count();
            let out = serde_json::json!({
                "model": embedder.manifest().name,
                "rev": rev,
                "symbols": n,
                "p50": pct(0.50),
                "p90": pct(0.90),
                "p95": pct(0.95),
                "p99": pct(0.99),
                "p100": counts.last().copied().unwrap_or(0),
                "over_384": over_384,
                "over_512": over_512,
            });
            println!("{}", serde_json::to_string(&out)?);
        }
    }

    Ok(())
}

fn print_languages_human(mode: &str, langs: &[LanguageInfo]) {
    println!("Lattice compiled languages (mode: {mode}, count: {})", langs.len());
    if langs.is_empty() {
        println!("No language extractors compiled in this build.");
        return;
    }
    println!("{:<14} {}", "ID", "PATTERNS");
    for l in langs {
        println!("{:<14} {}", l.id, l.patterns.join(", "));
    }
}

fn parse_pooling(s: &str) -> Result<PoolingStrategy> {
    match s.trim().to_ascii_lowercase().as_str() {
        "mean" => Ok(PoolingStrategy::Mean),
        "cls" => Ok(PoolingStrategy::Cls),
        _ => Err(anyhow!(
            "unsupported --pooling '{s}'; expected 'mean' or 'cls'"
        )),
    }
}

fn print_models_human(entries: &[ModelListEntry]) {
    if entries.is_empty() {
        println!(
            "No local models installed. Run `lat model install bge-small` or `lat model install jina-code`."
        );
        return;
    }
    println!(
        "{:<2} {:<24} {:<8} {:<10} {:<10} {}",
        "", "NAME", "POOLING", "DIMS", "MAX_TOK", "SOURCE"
    );
    for m in entries {
        let star = if m.active { "*" } else { "" };
        let dims_str = match m.matryoshka_dims {
            Some(d) => format!("{d} (/{})", m.dims),
            None => format!("{}", m.dims),
        };
        println!(
            "{:<2} {:<24} {:<8} {:<10} {:<10} {}",
            star,
            m.name,
            m.pooling.to_string(),
            dims_str,
            m.max_tokens,
            m.source
        );
    }
}

fn print_init_human(report: &InitReport) {
    println!("Initialized Lattice in {}", report.repo_root);
    println!("  Index DB:  {}", report.db_path);
    println!(
        "  Exclude:   {} ({})",
        report.exclude_path,
        if report.exclude_updated {
            "added .lattice/"
        } else {
            ".lattice/ already excluded"
        }
    );
    println!(
        "  Embedder:  {} (model: {}, dims: {})",
        report.embedding_backend, report.model_id, report.index.dims
    );
    if let Some(ref tip) = report.install_tip {
        println!("  Tip:       {tip}");
    }
    println!(
        "  Warmed:    {} -> {} files, {} symbols (embedded: {}, cached: {}, parse_errors: {})",
        report.index.rev,
        report.index.total_files,
        report.index.total_symbols,
        report.index.vectors_embedded,
        report.index.vectors_cached,
        report.index.parse_errors
    );
    let hook_summary: Vec<String> = report
        .hooks
        .iter()
        .map(|h| format!("{}={}", h.name, h.status))
        .collect();
    println!("  Git hooks: {}", hook_summary.join(", "));
}

fn print_init_ai_human(report: &InitAiReport) {
    println!(
        "Configured Lattice AI integrations in {} (tools: {})",
        report.repo_root,
        report.tools.join(",")
    );
    for a in &report.actions {
        println!("  [{:<5}] {:<14} {}", a.kind, a.status, a.path);
    }
}

fn print_index_human(report: &IndexReport) {
    println!(
        "Indexed {} (model: {}, dims: {}, files: {}, symbols: {}, parsed: {}, cached_blobs: {}, vectors_embedded: {}, vectors_cached: {}, parse_errors: {})",
        report.rev,
        report.model_id,
        report.dims,
        report.total_files,
        report.total_symbols,
        report.blobs_parsed,
        report.blobs_cached,
        report.vectors_embedded,
        report.vectors_cached,
        report.parse_errors
    );
}

fn print_drift_human(report: &DriftReport) {
    println!(
        "Semantic Drift {}..{} (model: {}, files: {}, parsed: {}, cached: {}, parse_errors: {})",
        report.rev_a,
        report.rev_b,
        report.model_id,
        report.files_changed,
        report.blobs_parsed,
        report.blobs_cached,
        report.parse_errors
    );
    println!(
        "Summary: {} drifted/changed entries | {} unchanged | {} formatting-only | {} moved",
        report.entries.len(),
        report.unchanged_symbols,
        report.formatting_only_symbols,
        report.moved_symbols
    );
    if report.entries.is_empty() {
        return;
    }
    println!(
        "{:<8} {:<18} {:<10} {:<32} {:<10} {}",
        "DRIFT", "STATUS", "KIND", "SYMBOL", "LINES", "LOCATION"
    );
    for e in &report.entries {
        let loc = match (&e.old_path, &e.new_start_line) {
            (Some(old_p), Some(line)) if old_p != &e.path => format!("{old_p} -> {}:{}", e.path, line),
            (_, Some(line)) => format!("{}:{}", e.path, line),
            (_, None) => e.path.clone(),
        };
        let delta = format!("+{} -{}", e.lines_added, e.lines_removed);
        println!(
            "{:<8.4} {:<18} {:<10} {:<32} {:<10} {}",
            e.semantic_drift,
            format!("{:?}", e.status),
            e.kind,
            e.symbol_name,
            delta,
            loc
        );
    }
}

fn print_query_human(report: &QueryReport) {
    println!(
        "Semantic Query \"{}\" @ {} (model: {}, mode: {}, files: {}, symbols: {}, parsed: {}, cached: {})",
        report.query,
        report.rev,
        report.model_id,
        report.retrieval_mode,
        report.total_files,
        report.total_symbols,
        report.blobs_parsed,
        report.blobs_cached
    );
    if report.results.is_empty() {
        println!("No matching symbols found.");
        return;
    }
    println!(
        "{:<5} {:<8} {:<10} {:<32} {}",
        "RANK", "SCORE", "KIND", "SYMBOL", "LOCATION"
    );
    for hit in &report.results {
        let tag = if hit.is_test { " [test]" } else { "" };
        println!(
            "{:<5} {:<8.4} {:<10} {:<32} {}:{}-{}{}",
            hit.rank, hit.score, hit.kind, hit.symbol_name, hit.path, hit.start_line, hit.end_line, tag
        );
        if !hit.imports.is_empty() {
            println!("      imports: {}", hit.imports.join(", "));
        }
        if !hit.neighbor_files.is_empty() {
            println!("      neighbors: {}", hit.neighbor_files.join(", "));
        }
    }
}

fn print_blast_human(report: &BlastReport) {
    println!(
        "Blast Radius \"{}\" @ {} (hops: {}, min_conf: {:.2}, {:.2} ms)",
        report.symbol, report.rev, report.hops, report.min_confidence, report.elapsed_ms
    );
    if report.target_symbols.is_empty() {
        println!("No matching target symbols found.");
    } else {
        println!("Targets ({}):", report.target_symbols.len());
        for t in &report.target_symbols {
            let tag = if t.is_test { " [test]" } else { "" };
            println!(
                "  {:<10} {} ({}:{}-{}){} | {}",
                t.kind, t.symbol_name, t.path, t.start_line, t.end_line, tag, t.signature
            );
        }
    }
    print_blast_group("Upstream Callers", &report.upstream_callers);
    print_blast_group("Downstream Callees", &report.downstream_callees);
    print_blast_group("Implementations", &report.implementations);
    print_blast_group("Covering Tests", &report.covering_tests);
    print_blast_group("Config Links", &report.config_links);
}

fn print_blast_group(label: &str, hits: &[BlastEdgeHit]) {
    if hits.is_empty() {
        return;
    }
    println!("{label} ({}):", hits.len());
    for h in hits {
        let loc = if h.path.is_empty() {
            "external".to_string()
        } else {
            format!("{}:{}-{}", h.path, h.start_line, h.end_line)
        };
        println!(
            "  hop={} conf={:.2} [{:<13}] {:<10} {} ({})",
            h.hop, h.confidence, h.edge_kind, h.kind, h.symbol_name, loc
        );
    }
}

const QUERY_AFTER_LONG_HELP: &str = r#"SQLite Schema for `lat query --raw` (read-only SQLITE_OPEN_READ_ONLY + PRAGMA query_only = ON):
  TEMP.rev_files   (path TEXT, blob_oid BLOB, language TEXT)
                   Auto-populated from Git `--rev` (default: HEAD) before executing SQL.
  parsed_blobs     (blob_oid BLOB PRIMARY KEY, language TEXT, had_errors INTEGER)
  blob_symbols     (blob_oid BLOB, symbol_name TEXT, kind TEXT, start_line INTEGER,
                    end_line INTEGER, raw_hash BLOB, norm_hash BLOB, is_test INTEGER)
  blob_edges       (blob_oid BLOB, src_symbol TEXT, src_start_line INTEGER,
                    dst_symbol TEXT, edge_kind TEXT, confidence REAL)
                   edge_kind: 'calls' | 'implements' | 'tested_by' | 'configures'
  file_imports     (blob_oid BLOB, import_target TEXT)
  symbol_vectors   (norm_hash BLOB, model_id TEXT, dims INTEGER, scale REAL, vector_blob BLOB)
  query_vectors    (query_hash BLOB, model_id TEXT, dims INTEGER, scale REAL, vector_blob BLOB)

Examples (`--raw`):
  1. Untested large production functions in HEAD:
     lat query --raw "SELECT rf.path, bs.symbol_name, bs.start_line, bs.end_line,
       (bs.end_line - bs.start_line + 1) AS lines
       FROM rev_files rf
       JOIN blob_symbols bs ON bs.blob_oid = rf.blob_oid
       WHERE bs.is_test = 0 AND lines >= 50
         AND NOT EXISTS (
           SELECT 1 FROM rev_files rf2
           JOIN blob_edges be ON be.blob_oid = rf2.blob_oid
           JOIN blob_symbols ts ON ts.blob_oid = be.blob_oid
             AND ts.symbol_name = be.src_symbol AND ts.start_line = be.src_start_line
           WHERE ts.is_test = 1 AND be.edge_kind = 'calls' AND be.dst_symbol = bs.symbol_name
         )
       ORDER BY lines DESC LIMIT 15"

  2. Top-called internal symbols in HEAD:
     lat query --raw "SELECT be.dst_symbol, COUNT(*) AS call_count
       FROM rev_files rf
       JOIN blob_edges be ON be.blob_oid = rf.blob_oid
       WHERE be.edge_kind = 'calls'
         AND EXISTS (
           SELECT 1 FROM rev_files rf2
           JOIN blob_symbols bs ON bs.blob_oid = rf2.blob_oid
           WHERE bs.symbol_name = be.dst_symbol
         )
       GROUP BY be.dst_symbol ORDER BY call_count DESC LIMIT 10" --json

  3. Files with Tree-sitter parse errors:
     lat query --raw "SELECT rf.path, rf.language
       FROM rev_files rf
       JOIN parsed_blobs pb ON pb.blob_oid = rf.blob_oid
       WHERE pb.had_errors != 0""#;

#[derive(Debug, Clone, Serialize)]
struct HelpSection {
    heading: String,
    items: Vec<String>,
}

#[derive(Debug, Clone, Serialize)]
struct ToolMatrixRow {
    task: String,
    tool: String,
    notes: String,
}

#[derive(Debug, Clone, Serialize)]
struct HelpDocument {
    topic: String,
    title: String,
    summary: String,
    sections: Vec<HelpSection>,
    tool_matrix: Vec<ToolMatrixRow>,
    available_topics: Vec<String>,
}

fn available_help_topics() -> Vec<String> {
    ["query", "raw", "blast", "drift", "init-ai", "init"]
        .into_iter()
        .map(str::to_string)
        .collect()
}

fn build_help_document(topic: Option<&str>) -> Result<HelpDocument> {
    let available_topics = available_help_topics();
    let normalized = topic
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty());

    match normalized.as_deref() {
        None => Ok(HelpDocument {
            topic: "overview".to_string(),
            title: "Lattice (lat) — Semantic Git Sidecar & AST Graph".to_string(),
            summary: "Locate symbols by intent, trace structural blast radius, audit behavioral drift, and run read-only SQL over AST symbols and typed edges in .lattice/index.db.".to_string(),
            sections: vec![
                HelpSection {
                    heading: "1. Setup".to_string(),
                    items: vec![
                        "lat model install bge-small       Install fast local Q8_0 GGUF neural embedder (recommended)".to_string(),
                        "lat init                          Create .lattice/, exclude in Git, warm HEAD index, install hooks".to_string(),
                        "lat init-ai                       Generate SKILL.md (.agents/.claude/.cursor), MCP configs, and rule pointers".to_string(),
                    ],
                },
                HelpSection {
                    heading: "2. Daily Commands".to_string(),
                    items: vec![
                        "lat query \"<concept>\" [--top-k 10] [--no-tests]   Semantic concept search + 1-hop imports".to_string(),
                        "lat query --raw \"<sql>\" [--rev HEAD] [--json]      Read-only SQLite query joined with TEMP.rev_files".to_string(),
                        "lat blast <symbol> [--hops 2] [--json]             1-to-3 hop callers, callees, impls, tests, configs".to_string(),
                        "lat drift <revA>..<revB> [--json]                  Rank symbols by AST semantic drift vs formatting churn".to_string(),
                        "lat languages [--json]                             List compiled Tree-sitter language extractors".to_string(),
                        "lat mcp                                            Run stdio JSON-RPC 2.0 MCP server".to_string(),
                    ],
                },
                HelpSection {
                    heading: "4. Topic Drill-Downs".to_string(),
                    items: vec![
                        "Run `lat help <topic>` for detailed examples: query | raw | blast | drift | init-ai | init".to_string(),
                        "Run `lat query --help` for the full SQLite table & column reference.".to_string(),
                    ],
                },
            ],
            tool_matrix: vec![
                ToolMatrixRow {
                    task: "Concept discovery / unfamiliar modules".to_string(),
                    tool: "lat query \"<concept>\"".to_string(),
                    notes: "Read only returned path:start-end line spans".to_string(),
                },
                ToolMatrixRow {
                    task: "Callers, callees, impls, tests, configs".to_string(),
                    tool: "lat blast <symbol> + rg".to_string(),
                    notes: "Sub-5 ms graph; pair with rg/grep for 100% literal recall".to_string(),
                },
                ToolMatrixRow {
                    task: "Structural metrics, top-N, untested symbols".to_string(),
                    tool: "lat query --raw \"<sql>\"".to_string(),
                    notes: "Read-only SQL joining TEMP.rev_files with blob_symbols/blob_edges".to_string(),
                },
                ToolMatrixRow {
                    task: "Commit-range behavioral audit".to_string(),
                    tool: "lat drift <revA>..<revB>".to_string(),
                    notes: "Separates logic drift from formatting & version-bump churn".to_string(),
                },
                ToolMatrixRow {
                    task: "Exact regex / macro / string literal sweep".to_string(),
                    tool: "rg / grep".to_string(),
                    notes: "Never repeat `lat query` to enumerate callers of a known name".to_string(),
                },
            ],
            available_topics,
        }),
        Some("query") => Ok(HelpDocument {
            topic: "query".to_string(),
            title: "lat query — Semantic Symbol Search".to_string(),
            summary: "Find symbols by intent/behavior without knowing exact identifier names, returning ranked file:start-end line spans and 1-hop imports.".to_string(),
            sections: vec![
                HelpSection {
                    heading: "Usage & Flags".to_string(),
                    items: vec![
                        "lat query \"<concept>\" [--rev HEAD] [--top-k 10] [--no-tests] [--include-tests] [--full-index] [--json]".to_string(),
                        "--no-tests       Exclude test functions and test files".to_string(),
                        "--include-tests  Remove the 0.85x production-first multiplier on tests".to_string(),
                        "--full-index     Embed all missing symbols instead of two-stage cold retrieval".to_string(),
                    ],
                },
                HelpSection {
                    heading: "Agent Best Practices".to_string(),
                    items: vec![
                        "Use ONE well-phrased query with --top-k 10..15 rather than 10 narrow sweeps.".to_string(),
                        "Read only the exact [start_line..end_line] span returned by lat query.".to_string(),
                        "Do NOT use repeated `lat query` calls to list every caller of a known symbol; use `lat blast` + `rg`.".to_string(),
                    ],
                },
            ],
            tool_matrix: Vec::new(),
            available_topics,
        }),
        Some("raw") | Some("sql") => Ok(HelpDocument {
            topic: "raw".to_string(),
            title: "lat query --raw — Read-Only SQLite AST & Edge Analytics".to_string(),
            summary: "Execute read-only SELECT/WITH/EXPLAIN SQL directly against .lattice/index.db with an auto-populated TEMP.rev_files(path, blob_oid, language) table.".to_string(),
            sections: vec![
                HelpSection {
                    heading: "Core Tables (see `lat query --help` for full DDL)".to_string(),
                    items: vec![
                        "rev_files (TEMP): path TEXT, blob_oid BLOB, language TEXT  (populated from git --rev)".to_string(),
                        "blob_symbols:     blob_oid BLOB, symbol_name TEXT, kind TEXT, start_line INT, end_line INT, raw_hash BLOB, norm_hash BLOB, is_test INT".to_string(),
                        "blob_edges:       blob_oid BLOB, src_symbol TEXT, src_start_line INT, dst_symbol TEXT, edge_kind TEXT, confidence REAL".to_string(),
                        "file_imports:     blob_oid BLOB, import_target TEXT".to_string(),
                        "parsed_blobs:     blob_oid BLOB, language TEXT, had_errors INT".to_string(),
                    ],
                },
                HelpSection {
                    heading: "Examples".to_string(),
                    items: vec![
                        "lat query --raw \"SELECT rf.path, bs.symbol_name, (bs.end_line - bs.start_line + 1) AS lines FROM rev_files rf JOIN blob_symbols bs USING(blob_oid) WHERE bs.is_test = 0 ORDER BY lines DESC LIMIT 10\"".to_string(),
                        "lat query --raw \"SELECT be.dst_symbol, COUNT(*) AS refs FROM rev_files rf JOIN blob_edges be USING(blob_oid) WHERE be.edge_kind='calls' GROUP BY be.dst_symbol ORDER BY refs DESC LIMIT 15\" --json".to_string(),
                        "Note: SQLite runs with SQLITE_OPEN_READ_ONLY + PRAGMA query_only = ON; writes/DDL are rejected.".to_string(),
                    ],
                },
            ],
            tool_matrix: Vec::new(),
            available_topics,
        }),
        Some("blast") => Ok(HelpDocument {
            topic: "blast".to_string(),
            title: "lat blast — Multi-Hop Structural Call & Dependency Graph".to_string(),
            summary: "Trace 1-to-3 hop upstream callers, downstream callees, trait/interface implementations, covering tests, and config links in < 5 ms.".to_string(),
            sections: vec![
                HelpSection {
                    heading: "Usage & Flags".to_string(),
                    items: vec![
                        "lat blast <symbol> [--rev HEAD] [--hops 2] [--min-confidence 0.7] [--json]".to_string(),
                        "Supports exact symbol names (e.g. `ExtractedSymbol`) or `Type::method` suffixes.".to_string(),
                    ],
                },
                HelpSection {
                    heading: "Pairing with `rg` / `grep`".to_string(),
                    items: vec![
                        "Run `lat blast <symbol>` FIRST to map structural callers, covering tests, and trait impls.".to_string(),
                        "Follow with one `rg` / `grep` sweep when 100%-recall literal or macro token matches across all files are required.".to_string(),
                    ],
                },
            ],
            tool_matrix: Vec::new(),
            available_topics,
        }),
        Some("drift") => Ok(HelpDocument {
            topic: "drift".to_string(),
            title: "lat drift — AST Semantic Drift Between Git Revisions".to_string(),
            summary: "Compare two Git trees (<revA>..<revB>), detect cross-file symbol moves, and rank genuine behavioral logic changes above formatting, comment, or Cargo/version churn.".to_string(),
            sections: vec![
                HelpSection {
                    heading: "Usage & Output".to_string(),
                    items: vec![
                        "lat drift HEAD~5..HEAD [--json]".to_string(),
                        "Statuses: modified | moved_and_modified | moved | formatting_only | added | removed".to_string(),
                    ],
                },
            ],
            tool_matrix: Vec::new(),
            available_topics,
        }),
        Some("init-ai") | Some("init_ai") | Some("ai") => Ok(HelpDocument {
            topic: "init-ai".to_string(),
            title: "lat init-ai — Configure AI Coding Agents, Skills & MCP".to_string(),
            summary: "Install standardized `SKILL.md` skills, non-destructively merge MCP server entries, and append idempotent routing pointers in AGENTS.md and CLAUDE.md.".to_string(),
            sections: vec![
                HelpSection {
                    heading: "Usage & Generated Files".to_string(),
                    items: vec![
                        "lat init-ai [--tools all|claude,cursor,codex,gemini,agents] [--force] [--json]".to_string(),
                        "Skills:  .agents/skills/lattice/SKILL.md, .claude/skills/lattice/SKILL.md, .cursor/skills/lattice/SKILL.md".to_string(),
                        "MCP:     .mcp.json, .cursor/mcp.json (preserves existing mcpServers entries)".to_string(),
                        "Rules:   AGENTS.md, CLAUDE.md (idempotent <!-- lattice-routing-rules --> block)".to_string(),
                    ],
                },
            ],
            tool_matrix: Vec::new(),
            available_topics,
        }),
        Some("init") => Ok(HelpDocument {
            topic: "init".to_string(),
            title: "lat init — Repository Sidecar & Hook Onboarding".to_string(),
            summary: "Create .lattice/index.db, exclude it in <common_git_dir>/info/exclude, report active embedder, eagerly warm HEAD symbols/edges, and install non-blocking Git hooks.".to_string(),
            sections: vec![
                HelpSection {
                    heading: "Usage & Behavior".to_string(),
                    items: vec![
                        "lat init [--rev HEAD] [--no-hooks] [--json]".to_string(),
                        "Installs idempotent # lattice-auto-index post-commit and post-checkout hooks running `nice -n 15 lat index --quiet >/dev/null 2>&1 &`.".to_string(),
                        "Offline-safe: works with DeterministicFeatureHasherEmbedder if no GGUF model or EMBEDDING_URL is configured.".to_string(),
                    ],
                },
            ],
            tool_matrix: Vec::new(),
            available_topics,
        }),
        Some(other) => Err(anyhow!(
            "unknown help topic '{other}'. Available topics: {}",
            available_topics.join(", ")
        )),
    }
}

fn print_help_human(doc: &HelpDocument) {
    println!("{}", doc.title);
    println!("{}", doc.summary);
    let mut matrix_printed = false;
    for sec in &doc.sections {
        if !matrix_printed && !doc.tool_matrix.is_empty() && sec.heading.starts_with("4.") {
            print_tool_matrix(&doc.tool_matrix);
            matrix_printed = true;
        }
        println!("\n{}", sec.heading);
        for item in &sec.items {
            println!("  {item}");
        }
    }
    if !matrix_printed && !doc.tool_matrix.is_empty() {
        print_tool_matrix(&doc.tool_matrix);
    }
}

fn print_tool_matrix(tool_matrix: &[ToolMatrixRow]) {
    println!("\n3. Tool Selection Matrix");
    println!(
        "  {:<42} {:<26} {}",
        "TASK", "COMMAND / TOOL", "NOTES"
    );
    for row in tool_matrix {
        println!("  {:<42} {:<26} {}", row.task, row.tool, row.notes);
    }
}

fn format_raw_cell(val: &serde_json::Value) -> String {
    match val {
        serde_json::Value::Null => "NULL".to_string(),
        serde_json::Value::String(s) => s.replace(['\r', '\n'], " "),
        other => other.to_string(),
    }
}

fn print_raw_query_table(res: &RawQueryResult) {
    if res.columns.is_empty() {
        println!("(0 columns, {} rows, {:.2} ms)", res.row_count, res.elapsed_ms);
        return;
    }

    let mut widths: Vec<usize> = res.columns.iter().map(|c| c.chars().count()).collect();
    let formatted_rows: Vec<Vec<String>> = res
        .rows
        .iter()
        .map(|row| {
            row.iter()
                .enumerate()
                .map(|(i, val)| {
                    let s = format_raw_cell(val);
                    if i < widths.len() {
                        widths[i] = widths[i].max(s.chars().count());
                    }
                    s
                })
                .collect()
        })
        .collect();

    let header: Vec<String> = res
        .columns
        .iter()
        .enumerate()
        .map(|(i, c)| format!("{:<width$}", c, width = widths[i]))
        .collect();
    println!("{}", header.join(" | "));

    let sep: Vec<String> = widths.iter().map(|&w| "-".repeat(w)).collect();
    println!("{}", sep.join("-+-"));

    for row in &formatted_rows {
        let cells: Vec<String> = row
            .iter()
            .enumerate()
            .map(|(i, cell)| format!("{:<width$}", cell, width = widths[i]))
            .collect();
        println!("{}", cells.join(" | "));
    }

    println!("({} rows, {:.2} ms)", res.row_count, res.elapsed_ms);
}
