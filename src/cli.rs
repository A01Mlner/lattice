use std::path::{Path, PathBuf};

use anyhow::{anyhow, Result};
use clap::{Args, CommandFactory, Parser, Subcommand};
use serde::Serialize;

#[cfg(feature = "bench-tools")]
use crate::ast::parse_blob;
use crate::ast::{active_feature_mode, compiled_languages, LanguageInfo};
use crate::drift::{
    ensure_bootstrapped_store, run_check, run_drift_with_filters, run_index_with_options,
    run_init, run_map, run_query, run_raw_query_with_options, run_setup, run_status,
    run_trace_path, run_trace_radial, BlastEdgeHit, BlastOptions, BlastReport, CheckOptions,
    CheckReport, DriftOptions, DriftReport, IndexReport, InitReport, MapOptions, MapReport,
    QueryOptions, QueryReport, SetupOptions, SetupReport, StatusOptions, StatusReport,
    TracePathOptions, TracePathReport,
};
use crate::embed::{
    default_embedder_with_config, DeterministicFeatureHasherEmbedder, EmbedConfig,
};
use crate::git::GitRepo;
use crate::init_ai::{
    run_hook_pre_tool_use, run_hook_prompt_submit, run_init_ai_with_options, touch_session_marker,
    InitAiOptions, InitAiReport,
};
#[cfg(feature = "bench-tools")]
use crate::llama_embed::LazyLlamaEmbedder;
use crate::llama_embed::PoolingStrategy;
use crate::mcp::run_mcp_server;
#[cfg(feature = "bench-tools")]
use crate::model_registry::resolve_active_model_dir;
use crate::model_registry::{
    import_model, install_model_with_options, list_models, remove_model, use_model,
    ImportModelOptions, InstallModelOptions, ModelListEntry, DEFAULT_MODEL_ALIAS,
};
use crate::store::{rows_as_json_objects, RawQueryResult, Store};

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

#[derive(Args)]
pub struct SnapshotArgs {
    /// Base Git revision to inspect (defaults to HEAD + dirty worktree unless --no-worktree)
    #[arg(long)]
    rev: Option<String>,
    /// Overlay dirty/untracked worktree files in memory
    #[arg(long, conflicts_with = "no_worktree")]
    worktree: bool,
    /// Ignore dirty worktree files and inspect pure revision
    #[arg(long, conflicts_with = "worktree")]
    no_worktree: bool,
}

#[derive(Args)]
pub struct FilterArgs {
    /// Filter to files matching this path prefix
    #[arg(long)]
    path: Option<String>,
    /// Filter symbols by kind (comma-separated, e.g. function,method,struct)
    #[arg(long)]
    kind: Option<String>,
}

#[derive(Args)]
pub struct SourceArgs {
    /// Include exact symbol source snippets from the active snapshot within --max-tokens
    #[arg(long)]
    include_source: bool,
    /// Token budget (~bytes/4) for inline source snippets when --include-source is set
    #[arg(long, default_value_t = 4000)]
    max_tokens: usize,
    /// Max lines per embedded symbol body when --include-source is set (0 = unlimited)
    #[arg(long, default_value_t = 60)]
    max_source_lines: usize,
    /// Return complete source bodies for symbols exceeding --max-source-lines
    #[arg(long)]
    full_body: bool,
}

#[derive(clap::ValueEnum, Clone, Copy, Debug)]
pub enum HookEvent {
    /// Claude Code UserPromptSubmit context injection
    PromptSubmit,
    /// Claude Code PreToolUse Grep/Glob gate
    PreToolUse,
}

#[derive(Subcommand)]
pub enum Commands {
    /// Internal agent hook handlers (reads JSON from stdin)
    #[command(hide = true)]
    Hook {
        #[arg(value_enum)]
        event: HookEvent,
    },
    /// One-command setup: install embeddinggemma-2, initialize .lattice/, configure AI tools, and print readiness
    Setup {
        /// Model alias ('embeddinggemma-2'), Hugging Face GGUF target, or 'none' to skip model install
        #[arg(long, default_value = DEFAULT_MODEL_ALIAS)]
        model: String,
        /// Comma-separated AI tools to configure: all or subset of copilot,claude,cursor,codex,gemini,agents
        #[arg(long, default_value = "all")]
        tools: String,
        /// Install strict enforcement (adds PreToolUse hook)
        #[arg(long)]
        strict: bool,
        /// Install unconditional routing rules (always-on)
        #[arg(long)]
        always_on: bool,
        /// Skip installing post-commit and post-checkout background auto-index hooks
        #[arg(long)]
        no_hooks: bool,
        /// Overwrite existing AI skill/MCP/routing blocks
        #[arg(long)]
        force: bool,
        /// Emit strict machine-readable JSON output
        #[arg(long)]
        json: bool,
    },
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
        /// Comma-separated tools: all or subset of copilot,claude,cursor,codex,gemini,agents
        #[arg(long, default_value = "all")]
        tools: String,
        /// Overwrite existing Lattice SKILL.md, MCP lattice entry, or marked routing block
        #[arg(long)]
        force: bool,
        /// Install unconditional routing rules (always-on)
        #[arg(long)]
        always_on: bool,
        /// Install strict enforcement (adds PreToolUse hook)
        #[arg(long)]
        strict: bool,
        /// Emit strict machine-readable JSON output
        #[arg(long)]
        json: bool,
    },
    /// Show Git health, embedding coverage, active model status, live ping, and usability tips
    Status {
        #[command(flatten)]
        snap: SnapshotArgs,
        /// Skip the live embedding health ping
        #[arg(long)]
        no_ping: bool,
        /// Emit strict machine-readable JSON output
        #[arg(long)]
        json: bool,
    },
    /// Produce a compact architectural overview of the repository (< 15 ms)
    Map {
        #[command(flatten)]
        snap: SnapshotArgs,
        /// Maximum entries per section (modules, hubs, entrypoints, untested)
        #[arg(long, default_value_t = 15)]
        top: usize,
        #[command(flatten)]
        filter: FilterArgs,
        /// Include non-code doc/config files (markdown, json, toml) in modules and untested sections
        #[arg(long)]
        all_langs: bool,
        /// Include test symbols and scripts/ or benches/ paths in hubs and entrypoints
        #[arg(long)]
        include_tests: bool,
        /// Emit strict machine-readable JSON output
        #[arg(long)]
        json: bool,
    },
    /// Compute AST-level semantic drift between two revisions or HEAD..WORKTREE
    Drift {
        /// Optional revision range (e.g. HEAD~5..HEAD). Defaults to HEAD..WORKTREE when dirty, else HEAD~1..HEAD
        rev_range: Option<String>,
        /// Compare against dirty working-tree files
        #[arg(long, conflicts_with = "no_worktree")]
        worktree: bool,
        /// Ignore dirty working-tree files
        #[arg(long, conflicts_with = "worktree")]
        no_worktree: bool,
        #[command(flatten)]
        filter: FilterArgs,
        /// Limit output to top N highest-drift entries
        #[arg(long)]
        top: Option<usize>,
        /// Exclude test files from drift output
        #[arg(long)]
        no_tests: bool,
        /// Attach 1-hop direct callers and covering tests to each drifted entry
        #[arg(long)]
        include_trace: bool,
        /// Flag drifted production symbols lacking 2-hop test coverage or with >= --min-callers callers
        #[arg(long)]
        risk: bool,
        /// Minimum semantic drift threshold when --risk is set
        #[arg(long, default_value_t = 0.15)]
        min_drift: f32,
        /// Transitive caller threshold when --risk is set
        #[arg(long, default_value_t = 5)]
        min_callers: usize,
        /// Emit strict machine-readable JSON output
        #[arg(long)]
        json: bool,
    },
    /// Self-audit drifted production symbols for missing 2-hop test coverage or high caller blast radius
    Check {
        /// Optional revision range (defaults to HEAD..WORKTREE when dirty, else HEAD~1..HEAD)
        #[arg(long)]
        rev_range: Option<String>,
        /// Minimum semantic drift score to evaluate
        #[arg(long, default_value_t = 0.15)]
        min_drift: f32,
        /// Flag symbols with at least this many transitive callers (within 2 hops)
        #[arg(long, default_value_t = 5)]
        min_callers: usize,
        /// Exit non-zero if any risky drifted symbol is flagged
        #[arg(long)]
        fail_on_risk: bool,
        #[command(flatten)]
        filter: FilterArgs,
        /// Emit strict machine-readable JSON output
        #[arg(long)]
        json: bool,
    },
    /// Eagerly parse and embed symbols in a Git revision into .lattice/index.db
    Index {
        #[command(flatten)]
        snap: SnapshotArgs,
        /// Suppress stdout summary output (used by background Git hooks)
        #[arg(long, short = 'q')]
        quiet: bool,
        /// Emit strict machine-readable JSON output
        #[arg(long)]
        json: bool,
    },
    /// Semantically query symbols, scan literals/regex, or run read-only SQL with --raw
    #[command(after_long_help = QUERY_AFTER_LONG_HELP)]
    Query {
        /// Concept/natural-language search query, literal/regex pattern, or SQL query when --raw is set
        concept: String,
        /// Execute the positional argument as read-only SQL against .lattice/index.db + TEMP.rev_files
        #[arg(long, conflicts_with_all = ["literal", "regex"])]
        raw: bool,
        /// Fast exact literal substring search across tracked + non-ignored files with AST symbol annotation
        #[arg(long, conflicts_with = "regex")]
        literal: bool,
        /// Fast regex search across tracked + non-ignored files with AST symbol annotation
        #[arg(long, conflicts_with = "literal")]
        regex: bool,
        /// Attach 1-hop callers, callees, implementations, and covering tests to top hits
        #[arg(long)]
        include_trace: bool,
        #[command(flatten)]
        snap: SnapshotArgs,
        /// Number of top results to return
        #[arg(long, alias = "top", default_value_t = 10)]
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
        #[command(flatten)]
        filter: FilterArgs,
        #[command(flatten)]
        source: SourceArgs,
        /// Print file-level import lists in human-readable output
        #[arg(long)]
        show_imports: bool,
        /// Emit strict machine-readable JSON output
        #[arg(long)]
        json: bool,
    },
    /// Trace radial blast radius (1 arg) or shortest directed execution path (2 args)
    #[command(alias = "blast")]
    Trace {
        /// Source/target symbol name (exact name or Type::method suffix)
        symbol: String,
        /// Optional destination symbol for 2-arg shortest directed path BFS
        to_symbol: Option<String>,
        #[command(flatten)]
        snap: SnapshotArgs,
        /// Radial traversal hop depth (1..=3, 1-arg mode)
        #[arg(long, default_value_t = 2)]
        hops: usize,
        /// Maximum path hop depth (1..=10, 2-arg mode)
        #[arg(long, default_value_t = 6)]
        max_hops: usize,
        /// Minimum edge confidence threshold (0.0..=1.0)
        #[arg(long, default_value_t = 0.7)]
        min_confidence: f32,
        /// Maximum callers/callees returned before truncation (0 = unlimited)
        #[arg(long, default_value_t = 15)]
        caller_limit: usize,
        #[command(flatten)]
        filter: FilterArgs,
        #[command(flatten)]
        source: SourceArgs,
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
        /// Optional topic: map, query, raw, trace, drift, status, model, init-ai, init
        topic: Option<String>,
        /// Emit strict machine-readable JSON output
        #[arg(long)]
        json: bool,
    },
    /// Run stdio JSON-RPC 2.0 MCP server exposing semantic graph and drift tools
    Mcp,
    /// Internal helper: embed a JSON array of texts from stdin and print JSON float vectors
    #[cfg(feature = "bench-tools")]
    #[command(hide = true)]
    EmbedBatch,
    /// Internal helper: audit exact llama.cpp token length percentiles across HEAD symbols
    #[cfg(feature = "bench-tools")]
    #[command(hide = true)]
    TokenAudit {
        #[arg(long, default_value = "HEAD")]
        rev: String,
    },
}

#[derive(Subcommand)]
pub enum ModelAction {
    /// Download and activate 'embeddinggemma-2' or any Hugging Face GGUF (<org>/<repo>/<file.gguf> or <org>/<repo> --file <X.gguf>)
    Install {
        /// Model alias ('embeddinggemma-2'), Hugging Face repo ID ('org/repo'), or direct path ('org/repo/file.gguf')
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
        /// Maximum token context budget per symbol (defaults to 1024 for embeddinggemma-2, 512 otherwise; up to 8192)
        #[arg(long)]
        max_tokens: Option<usize>,
        /// Pooling strategy override: mean, cls, or last
        #[arg(long)]
        pooling: Option<String>,
        /// Optional query prefix prepended before embedding search queries
        #[arg(long)]
        query_prefix: Option<String>,
        /// Optional document prefix prepended before embedding symbols
        #[arg(long)]
        doc_prefix: Option<String>,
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
        /// Pooling strategy override: mean, cls, or last
        #[arg(long)]
        pooling: Option<String>,
        /// Optional Matryoshka dimension truncation (e.g. 256)
        #[arg(long)]
        dims: Option<usize>,
        /// Maximum token context budget per symbol (defaults to 1024 for embeddinggemma-2, 512 otherwise; up to 8192)
        #[arg(long)]
        max_tokens: Option<usize>,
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

fn open_repo_and_store(path: &Path) -> Result<(GitRepo, Store)> {
    let repo = GitRepo::open(path)?;
    let (store, _) = ensure_bootstrapped_store(&repo)?;
    Ok((repo, store))
}

fn emit<T: Serialize>(json: bool, value: &T, human: impl FnOnce(&T)) -> Result<()> {
    if json {
        println!("{}", serde_json::to_string(value)?);
    } else {
        human(value);
    }
    Ok(())
}

pub fn run() -> Result<()> {
    let cli = Cli::parse();
    let embed_cfg = EmbedConfig {
        device: cli.device.or_else(|| std::env::var("LATTICE_DEVICE").ok()),
        verbose: cli.verbose
            || std::env::var("LATTICE_VERBOSE")
                .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
                .unwrap_or(false),
    };

    match cli.command {
        Commands::Setup {
            model,
            tools,
            strict,
            always_on,
            no_hooks,
            force,
            json,
        } => {
            let repo = GitRepo::open(&cli.repo)?;
            let opts = SetupOptions {
                model,
                tools,
                strict,
                always_on,
                no_hooks,
                force,
                verbose: cli.verbose,
            };
            let report = run_setup(&repo, &embed_cfg, &opts)?;
            touch_session_marker(repo.root_dir());
            emit(json, &report, print_setup_human)?;
        }
        Commands::Init {
            rev,
            no_hooks,
            json,
        } => {
            let repo = GitRepo::open(&cli.repo)?;
            let embedder = default_embedder_with_config(&embed_cfg)?;
            let report = run_init(&repo, embedder.as_ref(), &rev, no_hooks, cli.verbose)?;
            emit(json, &report, print_init_human)?;
        }
        Commands::Hook { event } => match event {
            HookEvent::PromptSubmit => run_hook_prompt_submit(&cli.repo)?,
            HookEvent::PreToolUse => run_hook_pre_tool_use(&cli.repo)?,
        },
        Commands::InitAi {
            tools,
            force,
            always_on,
            strict,
            json,
        } => {
            let root = GitRepo::open(&cli.repo)
                .map(|r| r.root_dir().to_path_buf())
                .unwrap_or_else(|_| cli.repo.clone());
            let opts = InitAiOptions {
                tools_spec: tools,
                force,
                always_on,
                strict,
            };
            let report = run_init_ai_with_options(&root, &opts)?;
            emit(json, &report, print_init_ai_human)?;
        }
        Commands::Status {
            snap,
            no_ping,
            json,
        } => {
            let repo = GitRepo::open(&cli.repo)?;
            touch_session_marker(repo.root_dir());
            let embedder = default_embedder_with_config(&embed_cfg)?;
            let opts = StatusOptions {
                rev: snap.rev,
                worktree: snap.worktree,
                no_worktree: snap.no_worktree,
                no_ping,
            };
            let report = run_status(&repo, embedder.as_ref(), &opts)?;
            emit(json, &report, print_status_human)?;
        }
        Commands::Map {
            snap,
            top,
            filter,
            all_langs,
            include_tests,
            json,
        } => {
            let (repo, mut store) = open_repo_and_store(&cli.repo)?;
            touch_session_marker(repo.root_dir());
            let opts = MapOptions {
                rev: snap.rev,
                worktree: snap.worktree,
                no_worktree: snap.no_worktree,
                top,
                path: filter.path,
                kind: filter.kind,
                all_langs,
                include_tests,
            };
            let report = run_map(&repo, &mut store, &opts)?;
            emit(json, &report, print_map_human)?;
        }
        Commands::Drift {
            rev_range,
            worktree,
            no_worktree,
            filter,
            top,
            no_tests,
            include_trace,
            risk,
            min_drift,
            min_callers,
            json,
        } => {
            let (repo, mut store) = open_repo_and_store(&cli.repo)?;
            touch_session_marker(repo.root_dir());
            let embedder = default_embedder_with_config(&embed_cfg)?;
            let opts = DriftOptions {
                rev_range,
                worktree,
                no_worktree,
                path: filter.path,
                kind: filter.kind,
                top,
                no_tests,
                include_trace,
                risk,
                min_drift,
                min_callers,
            };
            let report = run_drift_with_filters(&repo, &mut store, embedder.as_ref(), &opts)?;
            emit(json, &report, print_drift_human)?;
        }
        Commands::Check {
            rev_range,
            min_drift,
            min_callers,
            fail_on_risk,
            filter,
            json,
        } => {
            let (repo, mut store) = open_repo_and_store(&cli.repo)?;
            touch_session_marker(repo.root_dir());
            let embedder = default_embedder_with_config(&embed_cfg)?;
            let opts = CheckOptions {
                rev_range,
                min_drift,
                min_callers,
                path: filter.path,
                kind: filter.kind,
            };
            let report = run_check(&repo, &mut store, embedder.as_ref(), &opts)?;
            emit(json, &report, print_check_human)?;
            if fail_on_risk && !report.passed {
                return Err(anyhow!(
                    "lat check flagged {} risky drifted symbol(s)",
                    report.risky_count
                ));
            }
        }
        Commands::Index { snap, quiet, json } => {
            let (repo, mut store) = open_repo_and_store(&cli.repo)?;
            touch_session_marker(repo.root_dir());
            let embedder = default_embedder_with_config(&embed_cfg)?;
            let report = run_index_with_options(
                &repo,
                &mut store,
                embedder.as_ref(),
                snap.rev.as_deref(),
                snap.worktree,
                snap.no_worktree,
                cli.verbose,
            )?;
            if json {
                println!("{}", serde_json::to_string(&report)?);
            } else if !quiet {
                print_index_human(&report);
            }
        }
        Commands::Query {
            concept,
            raw,
            literal,
            regex,
            include_trace,
            snap,
            top_k,
            full_index,
            no_tests,
            include_tests,
            filter,
            source,
            show_imports,
            json,
        } => {
            if raw {
                let repo = GitRepo::open(&cli.repo)?;
                touch_session_marker(repo.root_dir());
                let db_path = repo.root_dir().join(".lattice").join("index.db");
                let res = run_raw_query_with_options(
                    &repo,
                    &db_path,
                    &concept,
                    snap.rev.as_deref(),
                    snap.worktree,
                    snap.no_worktree,
                    None,
                )?;
                if json {
                    println!("{}", serde_json::to_string(&rows_as_json_objects(&res))?);
                } else {
                    print_raw_query_table(&res);
                }
            } else {
                let (repo, mut store) = open_repo_and_store(&cli.repo)?;
                touch_session_marker(repo.root_dir());
                let explicit_rev = snap.rev.is_some();
                let opts = QueryOptions {
                    rev: snap.rev.unwrap_or_else(|| "HEAD".to_string()),
                    explicit_rev,
                    worktree: snap.worktree,
                    no_worktree: snap.no_worktree,
                    top_k,
                    full_index,
                    no_tests,
                    include_tests,
                    path: filter.path,
                    kind: filter.kind,
                    include_source: source.include_source,
                    max_tokens: source.max_tokens,
                    max_source_lines: source.max_source_lines,
                    full_body: source.full_body,
                    include_trace,
                    literal,
                    regex,
                    verbose: cli.verbose,
                };
                let report = if literal || regex {
                    let dummy = DeterministicFeatureHasherEmbedder::new(256);
                    run_query(&repo, &mut store, &dummy, &concept, &opts)?
                } else {
                    let embedder = default_embedder_with_config(&embed_cfg)?;
                    run_query(&repo, &mut store, embedder.as_ref(), &concept, &opts)?
                };
                emit(json, &report, |r| print_query_human(r, show_imports))?;
            }
        }
        Commands::Trace {
            symbol,
            to_symbol,
            snap,
            hops,
            max_hops,
            min_confidence,
            caller_limit,
            filter,
            source,
            json,
        } => {
            let (repo, mut store) = open_repo_and_store(&cli.repo)?;
            touch_session_marker(repo.root_dir());
            if let Some(dest) = to_symbol {
                let opts = TracePathOptions {
                    rev: snap.rev,
                    worktree: snap.worktree,
                    no_worktree: snap.no_worktree,
                    max_hops,
                    min_confidence,
                    path: filter.path,
                    kind: filter.kind,
                    include_source: source.include_source,
                    max_tokens: source.max_tokens,
                    max_source_lines: source.max_source_lines,
                    full_body: source.full_body,
                };
                let report = run_trace_path(&repo, &mut store, &symbol, &dest, &opts)?;
                emit(json, &report, print_trace_path_human)?;
            } else {
                let explicit_rev = snap.rev.is_some();
                let opts = BlastOptions {
                    rev: snap.rev.unwrap_or_else(|| "HEAD".to_string()),
                    explicit_rev,
                    worktree: snap.worktree,
                    no_worktree: snap.no_worktree,
                    hops,
                    min_confidence,
                    path: filter.path,
                    kind: filter.kind,
                    include_source: source.include_source,
                    max_tokens: source.max_tokens,
                    max_source_lines: source.max_source_lines,
                    caller_limit,
                    full_body: source.full_body,
                };
                let report = run_trace_radial(&repo, &mut store, &symbol, &opts)?;
                emit(json, &report, print_blast_human)?;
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
                query_prefix,
                doc_prefix,
                json,
            } => {
                let parsed_pooling = pooling.as_deref().map(parse_pooling).transpose()?;
                let opts = InstallModelOptions {
                    file,
                    dims,
                    name,
                    max_tokens,
                    pooling: parsed_pooling,
                    query_prefix,
                    doc_prefix,
                };
                let entry = install_model_with_options(&model, &opts)?;
                emit(json, &entry, |e| {
                    println!(
                        "Installed and activated model '{}' (pooling: {}, dims: {}, max_tokens: {}, path: {})",
                        e.name,
                        e.pooling,
                        e.matryoshka_dims.unwrap_or(e.dims),
                        e.max_tokens,
                        e.path
                    );
                })?;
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
                emit(json, &entry, |e| {
                    println!(
                        "Imported and activated model '{}' (pooling: {}, dims: {}, max_tokens: {}, path: {})",
                        e.name,
                        e.pooling,
                        e.matryoshka_dims.unwrap_or(e.dims),
                        e.max_tokens,
                        e.path
                    );
                })?;
            }
            ModelAction::List { json } => {
                let entries = list_models()?;
                emit(json, &entries, |e| print_models_human(e))?;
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
            let doc = lookup_help_document(topic.as_deref())?;
            emit(json, &doc, print_help_human)?;
        }
        Commands::Mcp => {
            run_mcp_server(&cli.repo)?;
        }
        #[cfg(feature = "bench-tools")]
        Commands::EmbedBatch => {
            use std::io::Read;
            let mut input = String::new();
            std::io::stdin().read_to_string(&mut input)?;
            let texts: Vec<String> = serde_json::from_str(&input)?;
            let embedder = default_embedder_with_config(&embed_cfg)?;
            let refs: Vec<&str> = texts.iter().map(String::as_str).collect();
            let vecs = embedder.embed_documents(&refs)?;
            println!("{}", serde_json::to_string(&vecs)?);
        }
        #[cfg(feature = "bench-tools")]
        Commands::TokenAudit { rev } => {
            let model_dir = resolve_active_model_dir()?
                .ok_or_else(|| anyhow!("no active GGUF model installed for token-audit"))?;
            let lazy = LazyLlamaEmbedder::from_dir_with_config(
                &model_dir,
                embed_cfg.device.clone(),
                embed_cfg.verbose,
            )?;
            let embedder = lazy.get_or_load()?;
            let repo = GitRepo::open(&cli.repo)?;
            let blobs = repo.list_source_blobs(&rev)?;

            let mut counts: Vec<usize> = Vec::new();
            for b in &blobs {
                let bytes = repo.read_blob(&b.oid)?;
                let parsed = parse_blob(b.language, &b.path, &bytes)?;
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
    println!(
        "Lattice compiled languages (mode: {mode}, count: {})",
        langs.len()
    );
    if langs.is_empty() {
        println!("No language extractors compiled in this build.");
        return;
    }
    println!("{:<14} PATTERNS", "ID");
    for l in langs {
        println!("{:<14} {}", l.id, l.patterns.join(", "));
    }
}

fn parse_pooling(s: &str) -> Result<PoolingStrategy> {
    s.parse()
}

fn print_models_human(entries: &[ModelListEntry]) {
    if entries.is_empty() {
        println!(
            "No local models installed. Run `lat model install embeddinggemma-2` or `lat model install <org/repo/file.gguf>`."
        );
        return;
    }
    println!(
        "{:<2} {:<24} {:<8} {:<10} {:<10} SOURCE",
        "", "NAME", "POOLING", "DIMS", "MAX_TOK"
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

fn print_setup_human(report: &SetupReport) {
    println!("Lattice setup complete in {}", report.repo_root);
    println!(
        "  Model:     {} ({})",
        report.model_requested, report.model_action
    );
    if let Some(ref warn) = report.model_warning {
        println!("  Warning:   {warn}");
    }
    print_init_human(&report.init);
    print_init_ai_human(&report.init_ai);
    println!();
    print_status_human(&report.status);
}

fn print_check_human(report: &CheckReport) {
    println!(
        "Lattice Check {}..{} (min_drift={:.2}, min_callers={}, evaluated={}, risky={}, passed={})",
        report.rev_a,
        report.rev_b,
        report.min_drift,
        report.min_callers,
        report.evaluated_entries,
        report.risky_count,
        report.passed
    );
    if report.risky_entries.is_empty() {
        println!("No risky drifted production symbols found.");
        return;
    }
    for e in &report.risky_entries {
        let loc = match e.new_start_line {
            Some(line) => format!("{}:{}", e.path, line),
            None => e.path.clone(),
        };
        let reasons = e
            .risk
            .as_ref()
            .map(|r| r.reasons.join("; "))
            .unwrap_or_default();
        println!(
            "  [RISK] {:<8.4} {:<10} {:<30} {} | {}",
            e.semantic_drift, e.kind, e.symbol_name, loc, reasons
        );
    }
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
        "{:<8} {:<18} {:<10} {:<32} {:<10} LOCATION",
        "DRIFT", "STATUS", "KIND", "SYMBOL", "LINES"
    );
    for e in &report.entries {
        let loc = match (&e.old_path, &e.new_start_line) {
            (Some(old_p), Some(line)) if old_p != &e.path => {
                format!("{old_p} -> {}:{}", e.path, line)
            }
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
        if let Some(ref r) = e.risk {
            if r.flagged {
                println!("      risk: {}", r.reasons.join("; "));
            }
        }
        if let Some(ref callers) = e.direct_callers {
            if !callers.is_empty() {
                let names: Vec<String> = callers
                    .iter()
                    .map(|c| format!("{} ({}:{})", c.symbol_name, c.path, c.start_line))
                    .collect();
                println!("      direct_callers: {}", names.join(", "));
            }
        }
        if let Some(ref tests) = e.covering_tests {
            if !tests.is_empty() {
                let names: Vec<String> = tests
                    .iter()
                    .map(|t| format!("{} ({}:{})", t.symbol_name, t.path, t.start_line))
                    .collect();
                println!("      covering_tests: {}", names.join(", "));
            }
        }
    }
}

fn print_query_human(report: &QueryReport, show_imports: bool) {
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
        "{:<5} {:<8} {:<10} {:<32} LOCATION",
        "RANK", "SCORE", "KIND", "SYMBOL"
    );
    for hit in &report.results {
        let tag = if hit.is_test { " [test]" } else { "" };
        println!(
            "{:<5} {:<8.4} {:<10} {:<32} {}:{}-{}{}",
            hit.rank,
            hit.score,
            hit.kind,
            hit.symbol_name,
            hit.path,
            hit.start_line,
            hit.end_line,
            tag
        );
        if let Some(ref lt) = hit.line_text {
            println!("      match: {lt}");
        }
        if show_imports && !hit.imports.is_empty() {
            println!("      imports: {}", hit.imports.join(", "));
        }
        if !hit.neighbor_files.is_empty() {
            println!("      neighbors: {}", hit.neighbor_files.join(", "));
        }
        if let Some(ref callers) = hit.callers {
            if !callers.is_empty() {
                let names: Vec<String> = callers
                    .iter()
                    .map(|c| format!("{} ({}:{})", c.symbol_name, c.path, c.start_line))
                    .collect();
                println!("      callers: {}", names.join(", "));
            }
        }
        if let Some(ref tests) = hit.covering_tests {
            if !tests.is_empty() {
                let names: Vec<String> = tests
                    .iter()
                    .map(|t| format!("{} ({}:{})", t.symbol_name, t.path, t.start_line))
                    .collect();
                println!("      covering_tests: {}", names.join(", "));
            }
        }
        if let Some(ref src) = hit.source {
            print_indented_source("source", src);
        }
    }
}

fn print_indented_source(label: &str, src: &str) {
    println!("      --- {label} ---");
    for line in src.lines() {
        println!("      {line}");
    }
}

fn print_status_human(report: &StatusReport) {
    println!("Lattice Status @ {} ({})", report.rev, report.git.repo_root);
    let hook_str: Vec<String> = report
        .git
        .hooks
        .iter()
        .map(|h| format!("{}={}", h.name, h.status))
        .collect();
    println!(
        "  Git:      branch={} head={} dirty={} exclude={} hooks=[{}]",
        report.git.branch,
        report.git.head_sha,
        report.git.dirty_files,
        if report.git.exclude_configured {
            "ok"
        } else {
            "missing"
        },
        hook_str.join(", ")
    );
    let lang_list: Vec<String> = report
        .languages
        .iter()
        .map(|(k, v)| format!("{k}:{v}"))
        .collect();
    println!(
        "  Scope:    {} files (dirty_supported: {}), parsed_blobs: {}, symbols: {}, edges: {}",
        report.total_files,
        report.dirty_supported_files,
        report.parsed_blobs,
        report.total_symbols,
        report.blob_edges
    );
    if !lang_list.is_empty() {
        println!("  Langs:    {}", lang_list.join(", "));
    }
    println!(
        "  Index DB: {} ({} bytes) | embeddings: {}/{} ({:.1}%)",
        report.db_path,
        report.db_size_bytes,
        report.embedded_symbols,
        report.unique_symbols_for_embedding,
        report.embedding_coverage_pct
    );
    println!(
        "  Model:    {} ({}, dims={}, detail={})",
        report.embedding_backend, report.model_id, report.dims, report.device_or_endpoint
    );
    match &report.ping.error {
        Some(err) => println!(
            "  Ping:     {} ({:.2} ms): {}",
            report.ping.status, report.ping.latency_ms, err
        ),
        None => println!(
            "  Ping:     {} ({:.2} ms)",
            report.ping.status, report.ping.latency_ms
        ),
    }
    if !report.tips.is_empty() {
        println!("  Tips:");
        for tip in &report.tips {
            println!("    - {tip}");
        }
    }
}

fn print_map_human(report: &MapReport) {
    println!(
        "Repo Map @ {} ({} files, {} symbols, {} edges, {:.2} ms)",
        report.rev, report.total_files, report.total_symbols, report.total_edges, report.elapsed_ms
    );
    let langs: Vec<String> = report
        .languages
        .iter()
        .map(|(k, v)| format!("{k}:{v}"))
        .collect();
    if !langs.is_empty() {
        println!("  Languages: {}", langs.join(", "));
    }
    if !report.top_modules.is_empty() {
        println!("\nTop Modules ({}):", report.top_modules.len());
        for m in &report.top_modules {
            println!(
                "  {:<28} {:>3} files  {:>4} symbols",
                m.module, m.files, m.symbols
            );
        }
    }
    if !report.hub_symbols.is_empty() {
        println!("\nHub Symbols ({}):", report.hub_symbols.len());
        for h in &report.hub_symbols {
            println!(
                "  {:<28} {:<10} in_deg={:<3} files={:<2} ({}:{}-{})",
                h.symbol_name,
                h.kind,
                h.in_degree,
                h.caller_files,
                h.path,
                h.start_line,
                h.end_line
            );
        }
    }
    if !report.entrypoints.is_empty() {
        println!("\nEntrypoints ({}):", report.entrypoints.len());
        for e in &report.entrypoints {
            println!(
                "  {:<28} {:<10} ({}:{}-{}, {} L)",
                e.symbol_name, e.kind, e.path, e.start_line, e.end_line, e.line_count
            );
        }
    }
    if !report.largest_untested.is_empty() {
        println!(
            "\nLargest Untested Production Functions ({}):",
            report.largest_untested.len()
        );
        for u in &report.largest_untested {
            println!(
                "  {:<28} {:<10} {:>4} L ({}:{}-{})",
                u.symbol_name, u.kind, u.line_count, u.path, u.start_line, u.end_line
            );
        }
    }
}

fn print_trace_path_human(report: &TracePathReport) {
    println!(
        "Trace Path \"{}\" -> \"{}\" @ {} (found: {}, hops: {}, max_hops: {}, {:.2} ms)",
        report.from_symbol,
        report.to_symbol,
        report.rev,
        report.found,
        report.hop_count,
        report.max_hops,
        report.elapsed_ms
    );
    if !report.found {
        println!(
            "No directed call/impl/config/import path found within {} hops.",
            report.max_hops
        );
        return;
    }
    for h in &report.hops {
        println!(
            "  [{}] {} ({}:{}-{}) --[{} {:.2}]--> {} ({}:{}-{})",
            h.step,
            h.from_symbol,
            h.from_path,
            h.from_start_line,
            h.from_end_line,
            h.edge_kind,
            h.confidence,
            h.to_symbol,
            h.to_path,
            h.to_start_line,
            h.to_end_line
        );
        if let Some(ref src) = h.from_source {
            print_indented_source(&format!("from source ({})", h.from_symbol), src);
        }
        if let Some(ref src) = h.to_source {
            print_indented_source(&format!("to source ({})", h.to_symbol), src);
        }
    }
}

fn print_blast_human(report: &BlastReport) {
    println!(
        "Trace Radial \"{}\" @ {} (hops: {}, min_conf: {:.2}, {:.2} ms)",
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
            if let Some(ref src) = t.source {
                print_indented_source("source", src);
            }
        }
    }
    print_blast_group_with_total("Upstream Callers", &report.upstream_callers, report.total_callers);
    print_blast_group_with_total("Downstream Callees", &report.downstream_callees, report.total_callees);
    print_blast_group("Implementations", &report.implementations);
    print_blast_group("Covering Tests", &report.covering_tests);
    print_blast_group("Config Links", &report.config_links);
}

fn print_blast_group_with_total(label: &str, hits: &[BlastEdgeHit], total: usize) {
    if hits.is_empty() {
        return;
    }
    if total > hits.len() {
        println!("{label} (showing {} of {total}):", hits.len());
    } else {
        println!("{label} ({}):", hits.len());
    }
    print_blast_group_items(hits);
}

fn print_blast_group(label: &str, hits: &[BlastEdgeHit]) {
    if hits.is_empty() {
        return;
    }
    println!("{label} ({}):", hits.len());
    print_blast_group_items(hits);
}

fn print_blast_group_items(hits: &[BlastEdgeHit]) {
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
        if let Some(ref src) = h.source {
            print_indented_source("source", src);
        }
    }
}

const QUERY_AFTER_LONG_HELP: &str = r#"SQLite Schema for `lat query --raw` (read-only SQLITE_OPEN_READ_ONLY + PRAGMA query_only = ON):
  TEMP.rev_files     (path TEXT, blob_oid BLOB, language TEXT)
  TEMP.v_symbols     Worktree-aware view: (path, language, blob_oid, symbol_name, kind,
                     start_line, end_line, lines, raw_hash, norm_hash, is_test)
  TEMP.v_edges       Worktree-aware view: (path, language, blob_oid, src_symbol,
                     src_start_line, dst_symbol, edge_kind, confidence)
  TEMP.v_imports     Worktree-aware view: (path, language, blob_oid, import_target)
  TEMP.v_parsed_blobs Worktree-aware view: (path, blob_oid, language, had_errors)
  parsed_blobs       (blob_oid BLOB PRIMARY KEY, language TEXT, had_errors INTEGER)
  blob_symbols       (blob_oid BLOB, symbol_name TEXT, kind TEXT, start_line INTEGER,
                      end_line INTEGER, raw_hash BLOB, norm_hash BLOB, is_test INTEGER)
  blob_edges         (blob_oid BLOB, src_symbol TEXT, src_start_line INTEGER,
                      dst_symbol TEXT, edge_kind TEXT, confidence REAL)
  file_imports       (blob_oid BLOB, import_target TEXT)
  symbol_vectors     (norm_hash BLOB, model_id TEXT, dims INTEGER, scale REAL, vector_blob BLOB)
  query_vectors      (query_hash BLOB, model_id TEXT, dims INTEGER, scale REAL, vector_blob BLOB)

Examples (`--raw`):
  lat query --raw "SELECT path, symbol_name, lines FROM v_symbols WHERE is_test = 0 ORDER BY lines DESC LIMIT 15"
  lat query --raw "SELECT dst_symbol, COUNT(*) AS refs FROM v_edges WHERE edge_kind='calls' GROUP BY dst_symbol ORDER BY refs DESC LIMIT 10" --json
  lat query --raw "SELECT path, language FROM v_parsed_blobs WHERE had_errors != 0""#;

#[derive(Debug, Clone, Serialize)]
struct HelpSection {
    heading: String,
    items: Vec<String>,
}

#[derive(Debug, Clone, Copy, Serialize)]
struct ToolMatrixRow {
    task: &'static str,
    tool: &'static str,
    notes: &'static str,
}

#[derive(Debug, Clone, Serialize)]
struct HelpDocument {
    topic: String,
    title: String,
    summary: String,
    sections: Vec<HelpSection>,
    tool_matrix: Vec<ToolMatrixRow>,
    available_topics: &'static [&'static str],
}

const HELP_TOPIC_NAMES: &[&str] = &[
    "setup", "map", "query", "raw", "trace", "drift", "check", "status", "model", "init-ai", "init",
];

const OVERVIEW_TOOL_MATRIX: &[ToolMatrixRow] = &[
    ToolMatrixRow {
        task: "One-command setup & onboarding",
        tool: "lat setup",
        notes: "Installs embeddinggemma-2, indexes HEAD, configures hooks & AI tools",
    },
    ToolMatrixRow {
        task: "Repo onboarding / hubs / entrypoints",
        tool: "lat map",
        notes: "Languages, top modules, hub symbols, untested large functions",
    },
    ToolMatrixRow {
        task: "Concept discovery / literal / regex",
        tool: "lat query \"<c>\" --include-source",
        notes: "Use --literal/--regex for exact file scans; --path/--kind to scope",
    },
    ToolMatrixRow {
        task: "Callers, callees, impls, tests, contracts",
        tool: "lat trace <sym> [--include-source]",
        notes: "Centrality-ranked blast radius + reads_env/routes/queries_table",
    },
    ToolMatrixRow {
        task: "Call chain from X to Y",
        tool: "lat trace <from> <to>",
        notes: "Shortest directed BFS across calls/implements/routes/imports",
    },
    ToolMatrixRow {
        task: "Structural metrics & untested code",
        tool: "lat query --raw \"<sql>\"",
        notes: "Read-only SQL over worktree-aware v_symbols/v_edges/v_imports",
    },
    ToolMatrixRow {
        task: "Behavioral drift & risk self-audit",
        tool: "lat drift / lat check",
        notes: "lat check flags drifted untested or >= 5-caller production symbols",
    },
];

struct TopicSpec {
    aliases: &'static [&'static str],
    cmd: &'static str,
    title: &'static str,
    items: &'static [&'static str],
}

const TOPIC_SPECS: &[TopicSpec] = &[
    TopicSpec {
        aliases: &["setup"],
        cmd: "setup",
        title: "lat setup — Single-Command Repository & AI Onboarding",
        items: &[
            "lat setup [--model embeddinggemma-2|none|<org/repo/file.gguf>] [--tools all|...] [--strict] [--always-on] [--no-hooks] [--json]",
        ],
    },
    TopicSpec {
        aliases: &["map"],
        cmd: "map",
        title: "lat map — Repository Architectural Overview",
        items: &[
            "lat map [--rev <REV>] [--worktree | --no-worktree] [--top 15] [--path <prefix>] [--kind <kind>] [--all-langs] [--include-tests] [--json]",
        ],
    },
    TopicSpec {
        aliases: &["query"],
        cmd: "query",
        title: "lat query — Semantic Symbol Search, Literal/Regex Scan & Inline Source",
        items: &[
            "lat query \"<concept>\" [--top 10] [--path src/] [--kind function,method] [--include-source] [--include-trace] [--max-tokens 4000] [--max-source-lines 60] [--full-body] [--no-tests] [--json]",
            "lat query --literal \"<pattern>\" [--path <prefix>] [--top 10] [--include-source] [--json]",
            "lat query --regex \"<regex>\" [--path <prefix>] [--top 10] [--json]",
        ],
    },
    TopicSpec {
        aliases: &["raw", "sql"],
        cmd: "query",
        title: "lat query --raw — Read-Only SQLite AST & Edge Analytics",
        items: &[
            "Worktree-aware views: v_symbols, v_edges, v_imports, v_parsed_blobs; base tables: parsed_blobs, blob_symbols, blob_edges, file_imports",
            "lat query --raw \"SELECT path, symbol_name, lines FROM v_symbols WHERE is_test = 0 ORDER BY lines DESC LIMIT 10\"",
            "lat query --raw \"SELECT dst_symbol, edge_kind, COUNT(*) AS refs FROM v_edges GROUP BY dst_symbol, edge_kind ORDER BY refs DESC LIMIT 15\" --json",
        ],
    },
    TopicSpec {
        aliases: &["trace", "blast"],
        cmd: "trace",
        title: "lat trace — Unified Radial Blast Radius & Shortest Directed Path",
        items: &[
            "lat trace <symbol> [--hops 2] [--caller-limit 15] [--path <prefix>] [--kind <kind>] [--include-source] [--full-body] [--max-tokens 4000] [--json]",
            "lat trace <from_symbol> <to_symbol> [--max-hops 6] [--min-confidence 0.7] [--include-source] [--full-body] [--json]",
        ],
    },
    TopicSpec {
        aliases: &["drift"],
        cmd: "drift",
        title: "lat drift — AST Semantic Drift (Committed & Uncommitted Worktree)",
        items: &[
            "lat drift [revA..revB] [--worktree | --no-worktree] [--path <prefix>] [--kind <kind>] [--top <N>] [--no-tests] [--include-trace] [--risk] [--json]",
        ],
    },
    TopicSpec {
        aliases: &["check"],
        cmd: "check",
        title: "lat check — Untested & High-Impact Drift Risk Self-Audit",
        items: &[
            "lat check [--rev-range HEAD..WORKTREE] [--min-drift 0.15] [--min-callers 5] [--fail-on-risk] [--path <prefix>] [--kind <kind>] [--json]",
        ],
    },
    TopicSpec {
        aliases: &["status"],
        cmd: "status",
        title: "lat status — Git Health, Embedding Coverage & Live Model Ping",
        items: &["lat status [--rev <REV>] [--worktree | --no-worktree] [--no-ping] [--json]"],
    },
    TopicSpec {
        aliases: &["model", "models", "embeddings", "byo"],
        cmd: "model",
        title: "lat model — Install & Switch Local GGUF Embedding Models (BYOEmbeddings)",
        items: &[
            "lat model list                                  Installed models (* = active)",
            "lat model install embeddinggemma-2              Built-in default model (unsloth/embeddinggemma-2-GGUF, mean pooling, 256d, 1024 max tokens, CodeRetrieval prefixes)",
            "lat model install <org>/<repo>/<file.gguf> [--name <slug>] [--pooling mean|cls|last] [--dims N] [--max-tokens N] [--query-prefix P] [--doc-prefix P]   Combined Hugging Face GGUF shorthand",
            "lat model install <org>/<repo> --file <X.gguf> [--name <slug>] [--pooling mean|cls|last] [--dims N] [--max-tokens N] [--query-prefix P] [--doc-prefix P]   Separate --file syntax",
            "lat model import ./local.gguf --name <slug> [--pooling mean|cls|last] [--dims N] [--max-tokens N] [--symlink] [--query-prefix P] [--doc-prefix P]   Local GGUF file or directory",
            "lat model use <name>                            Activate an installed model; `lat model use none` (or `lexical`) deactivates it",
            "lat model remove <name>                         Delete an installed model",
            "Prefixes: embeddinggemma-2 defaults to `task: code retrieval | query: ` and `title: {title} | text: ` (`{title}` extracts `path :: symbol_name` from leading `// ...` headers, or `none` when untitled); pass `--query-prefix \"\" --doc-prefix \"\"` to disable",
            "Env: LATTICE_MODELS_DIR overrides the registry dir; EMBEDDING_URL (+ EMBEDDING_MODEL, EMBEDDING_API_KEY, EMBEDDING_DIMS) uses an OpenAI-compatible HTTP endpoint instead of local GGUF; --device metal|cpu (or LATTICE_DEVICE) picks compute; LATTICE_NO_LOCAL_MODEL=1 disables local GGUF",
            "Switching is safe: vectors are cached per (norm_hash, model_id, dims) (isolated by prompt prefix fingerprint), so old or unprefixed vectors are kept and never mixed",
            "After switching, new vectors are populated by `lat index` (eager) or lazily by `lat query`; check embedding coverage with `lat status`",
        ],
    },
    TopicSpec {
        aliases: &["init-ai", "init_ai", "ai"],
        cmd: "init-ai",
        title: "lat init-ai — Configure AI Coding Agents, Skills & MCP",
        items: &[
            "lat init-ai [--tools all|copilot,claude,cursor,codex,gemini,agents] [--force] [--always-on | --strict] [--json]",
            "--always-on: unconditional rules (.cursor/rules, .github/instructions, Claude UserPromptSubmit hook, mandatory AGENTS.md/CLAUDE.md block)",
            "--strict: --always-on plus Claude PreToolUse hook (`lat hook pre-tool-use`) redirecting Grep/Glob sweeps to `lat query` / `lat query --literal`",
        ],
    },
    TopicSpec {
        aliases: &["init"],
        cmd: "init",
        title: "lat init — Repository Sidecar & Hook Onboarding",
        items: &["lat init [--rev HEAD] [--no-hooks] [--json]"],
    },
];

fn clap_subcommand_about(name: &str) -> String {
    Cli::command()
        .find_subcommand(name)
        .and_then(|s| s.get_about().map(|a| a.to_string()))
        .unwrap_or_default()
}

fn lookup_help_document(topic: Option<&str>) -> Result<HelpDocument> {
    let normalized = topic
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty());
    let Some(t) = normalized else {
        let cmd_items: Vec<String> = [
            "setup",
            "init",
            "init-ai",
            "status",
            "model",
            "map",
            "drift",
            "check",
            "query",
            "trace",
            "languages",
            "mcp",
        ]
        .iter()
        .map(|c| format!("lat {c:<12} {}", clap_subcommand_about(c)))
        .chain(std::iter::once(
            "lat query --raw \"<sql>\"  Read-only SQL over v_symbols/v_edges/v_imports".to_string(),
        ))
        .collect();
        return Ok(HelpDocument {
            topic: "overview".to_string(),
            title: "Lattice (lat) — Semantic Git Sidecar & AST Graph".to_string(),
            summary: Cli::command()
                .get_about()
                .map(|a| a.to_string())
                .unwrap_or_default(),
            sections: vec![
                HelpSection {
                    heading: "1. Setup & Commands".to_string(),
                    items: cmd_items,
                },
                HelpSection {
                    heading: "3. Topic Drill-Downs".to_string(),
                    items: vec![
                        format!(
                            "Run `lat help <topic>` for examples: {}",
                            HELP_TOPIC_NAMES.join(" | ")
                        ),
                        "Run `lat query --help` for the full SQLite table & column reference."
                            .to_string(),
                    ],
                },
            ],
            tool_matrix: OVERVIEW_TOOL_MATRIX.to_vec(),
            available_topics: HELP_TOPIC_NAMES,
        });
    };

    for spec in TOPIC_SPECS {
        if spec.aliases.contains(&t.as_str()) {
            let summary = if t == "raw" || t == "sql" {
                "Execute read-only SELECT/WITH/EXPLAIN SQL against .lattice/index.db with worktree-aware TEMP views.".to_string()
            } else {
                clap_subcommand_about(spec.cmd)
            };
            return Ok(HelpDocument {
                topic: spec.aliases[0].to_string(),
                title: spec.title.to_string(),
                summary,
                sections: vec![HelpSection {
                    heading: "Usage & Examples".to_string(),
                    items: spec.items.iter().map(|s| (*s).to_string()).collect(),
                }],
                tool_matrix: Vec::new(),
                available_topics: HELP_TOPIC_NAMES,
            });
        }
    }
    Err(anyhow!(
        "unknown help topic '{t}'. Available topics: {}",
        HELP_TOPIC_NAMES.join(", ")
    ))
}

fn print_help_human(doc: &HelpDocument) {
    println!("{}", doc.title);
    if !doc.summary.is_empty() {
        println!("{}", doc.summary);
    }
    let mut matrix_printed = false;
    for sec in &doc.sections {
        if !matrix_printed && !doc.tool_matrix.is_empty() && sec.heading.starts_with("3.") {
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
    println!("\n2. Tool Selection Matrix");
    println!("  {:<42} {:<26} NOTES", "TASK", "COMMAND / TOOL");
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

fn print_aligned_table(columns: &[String], rows: &[Vec<String>], footer: Option<&str>) {
    let mut widths: Vec<usize> = columns.iter().map(|c| c.chars().count()).collect();
    for row in rows {
        for (i, cell) in row.iter().enumerate() {
            if i < widths.len() {
                widths[i] = widths[i].max(cell.chars().count());
            }
        }
    }
    let fmt_row = |cells: &[String]| -> String {
        cells
            .iter()
            .enumerate()
            .map(|(i, c)| format!("{:<width$}", c, width = widths[i]))
            .collect::<Vec<_>>()
            .join(" | ")
    };
    println!("{}", fmt_row(columns));
    let sep: Vec<String> = widths.iter().map(|&w| "-".repeat(w)).collect();
    println!("{}", sep.join("-+-"));
    for row in rows {
        println!("{}", fmt_row(row));
    }
    if let Some(f) = footer {
        println!("{f}");
    }
}

fn print_raw_query_table(res: &RawQueryResult) {
    let trunc_note = if res.truncated { " [truncated]" } else { "" };
    let footer = format!(
        "({} rows, {:.2} ms){trunc_note}",
        res.row_count, res.elapsed_ms
    );
    if res.columns.is_empty() {
        println!(
            "(0 columns, {} rows, {:.2} ms){trunc_note}",
            res.row_count, res.elapsed_ms
        );
        return;
    }
    let formatted_rows: Vec<Vec<String>> = res
        .rows
        .iter()
        .map(|row| row.iter().map(format_raw_cell).collect())
        .collect();
    print_aligned_table(&res.columns, &formatted_rows, Some(&footer));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cli_accepts_pooling_last_on_install_and_import() {
        assert_eq!(parse_pooling("last").unwrap(), PoolingStrategy::Last);
        assert_eq!(parse_pooling("last_token").unwrap(), PoolingStrategy::Last);
        assert_eq!(parse_pooling("last-token").unwrap(), PoolingStrategy::Last);
        assert_eq!(parse_pooling("mean").unwrap(), PoolingStrategy::Mean);
        assert_eq!(parse_pooling("cls").unwrap(), PoolingStrategy::Cls);
        assert!(parse_pooling("invalid").is_err());

        let install_cli = Cli::try_parse_from([
            "lat",
            "model",
            "install",
            "jinaai/jina-code-embeddings-0.5b-GGUF",
            "--pooling",
            "last",
            "--dims",
            "256",
        ])
        .unwrap();
        match install_cli.command {
            Commands::Model {
                action:
                    ModelAction::Install {
                        pooling, dims, ..
                    },
            } => {
                assert_eq!(pooling.as_deref(), Some("last"));
                assert_eq!(dims, Some(256));
            }
            _ => panic!("expected ModelAction::Install"),
        }

        let import_cli = Cli::try_parse_from([
            "lat",
            "model",
            "import",
            "./model.gguf",
            "--pooling",
            "last",
        ])
        .unwrap();
        match import_cli.command {
            Commands::Model {
                action: ModelAction::Import { pooling, .. },
            } => {
                assert_eq!(pooling.as_deref(), Some("last"));
            }
            _ => panic!("expected ModelAction::Import"),
        }
    }

    #[test]
    fn cli_parses_v1_1_setup_check_literal_and_model_prefixes() {
        let setup_cli = Cli::try_parse_from([
            "lat",
            "setup",
            "--model",
            "none",
            "--strict",
            "--no-hooks",
            "--json",
        ])
        .unwrap();
        match setup_cli.command {
            Commands::Setup {
                model,
                strict,
                no_hooks,
                json,
                ..
            } => {
                assert_eq!(model, "none");
                assert!(strict);
                assert!(no_hooks);
                assert!(json);
            }
            _ => panic!("expected Commands::Setup"),
        }

        let check_cli = Cli::try_parse_from([
            "lat",
            "check",
            "--min-drift",
            "0.2",
            "--min-callers",
            "3",
            "--fail-on-risk",
            "--json",
        ])
        .unwrap();
        match check_cli.command {
            Commands::Check {
                min_drift,
                min_callers,
                fail_on_risk,
                json,
                ..
            } => {
                assert!((min_drift - 0.2).abs() < 1e-6);
                assert_eq!(min_callers, 3);
                assert!(fail_on_risk);
                assert!(json);
            }
            _ => panic!("expected Commands::Check"),
        }

        let lit_cli =
            Cli::try_parse_from(["lat", "query", "--literal", "JWT_SECRET", "--top-k", "5"])
                .unwrap();
        match lit_cli.command {
            Commands::Query {
                concept,
                literal,
                top_k,
                ..
            } => {
                assert_eq!(concept, "JWT_SECRET");
                assert!(literal);
                assert_eq!(top_k, 5);
            }
            _ => panic!("expected Commands::Query"),
        }

        let inst_cli = Cli::try_parse_from([
            "lat",
            "model",
            "install",
            "unsloth/embeddinggemma-2-GGUF/embeddinggemma-2-UD-Q4_K_XL.gguf",
            "--query-prefix",
            "q: ",
            "--doc-prefix",
            "d: ",
        ])
        .unwrap();
        match inst_cli.command {
            Commands::Model {
                action:
                    ModelAction::Install {
                        model,
                        query_prefix,
                        doc_prefix,
                        ..
                    },
            } => {
                assert_eq!(
                    model,
                    "unsloth/embeddinggemma-2-GGUF/embeddinggemma-2-UD-Q4_K_XL.gguf"
                );
                assert_eq!(query_prefix.as_deref(), Some("q: "));
                assert_eq!(doc_prefix.as_deref(), Some("d: "));
            }
            _ => panic!("expected ModelAction::Install"),
        }
    }
}
