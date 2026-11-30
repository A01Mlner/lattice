use std::path::PathBuf;

use anyhow::{Result, anyhow};
use clap::{Parser, Subcommand};

use crate::ast::{
    LanguageInfo, active_feature_mode, compiled_languages, parse_blob_thread_local_with_path,
};
use crate::drift::{
    BlastEdgeHit, BlastOptions, BlastReport, DriftReport, IndexReport, QueryOptions, QueryReport,
    run_blast, run_drift, run_index, run_query,
};
use crate::embed::default_embedder;
use crate::git::GitRepo;
use crate::llama_embed::{LazyLlamaEmbedder, PoolingStrategy};
use crate::mcp::run_mcp_server;
use crate::model_registry::{
    ImportModelOptions, ModelListEntry, import_model, install_model, list_models, remove_model,
    resolve_active_model_dir, use_model,
};
use crate::store::Store;

#[derive(Parser)]
#[command(
    name = "lattice",
    bin_name = "lat",
    version,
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
        /// Emit strict machine-readable JSON output
        #[arg(long)]
        json: bool,
    },
    /// Semantically query symbols in a Git revision
    Query {
        /// Concept or natural-language search query
        concept: String,
        /// Target Git revision to index and search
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
        Commands::Index { rev, json } => {
            let repo = GitRepo::open(&cli.repo)?;
            let db_path = repo.ensure_lattice_dir()?;
            let mut store = Store::open(&db_path)?;
            let embedder = default_embedder()?;
            let report = run_index(&repo, &mut store, embedder.as_ref(), &rev, cli.verbose)?;
            if json {
                println!("{}", serde_json::to_string(&report)?);
            } else {
                print_index_human(&report);
            }
        }
        Commands::Query {
            concept,
            rev,
            top_k,
            full_index,
            no_tests,
            include_tests,
            json,
        } => {
            let repo = GitRepo::open(&cli.repo)?;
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
