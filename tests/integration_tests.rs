use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;
use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::{Arc, Mutex};

use lattice::drift::{run_drift, run_index, run_query, DriftStatus, QueryOptions};
use lattice::embed::{DeterministicFeatureHasherEmbedder, OpenAICompatibleEmbedder};
use lattice::git::GitRepo;
use lattice::store::Store;
use serde_json::{json, Value};
use tempfile::TempDir;

fn git(dir: &Path, args: &[&str]) -> String {
    let out = Command::new("git")
        .current_dir(dir)
        .args(args)
        .env("GIT_AUTHOR_NAME", "Lattice Test")
        .env("GIT_AUTHOR_EMAIL", "test@lattice.local")
        .env("GIT_COMMITTER_NAME", "Lattice Test")
        .env("GIT_COMMITTER_EMAIL", "test@lattice.local")
        .output()
        .expect("git command failed to spawn");
    assert!(
        out.status.success(),
        "git {:?} failed: {}",
        args,
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout).trim().to_string()
}

fn init_repo() -> TempDir {
    let dir = TempDir::new().unwrap();
    git(dir.path(), &["init", "-b", "main"]);
    git(dir.path(), &["config", "user.name", "Lattice Test"]);
    git(dir.path(), &["config", "user.email", "test@lattice.local"]);
    dir
}

fn commit_file(dir: &Path, rel: &str, content: &[u8], msg: &str) {
    let p = dir.join(rel);
    if let Some(parent) = p.parent() {
        fs::create_dir_all(parent).unwrap();
    }
    fs::write(&p, content).unwrap();
    git(dir, &["add", rel]);
    git(dir, &["commit", "-m", msg]);
}

#[test]
fn formatting_only_and_logic_inversion_drift() {
    let dir = init_repo();
    commit_file(
        dir.path(),
        "src/auth.rs",
        br#"
pub fn verify_token(token: i32, expected: i32) -> bool {
    if token == expected {
        return true;
    }
    false
}

pub fn format_label(a: i32, b: i32) -> i32 {
    if a > b { a + b } else { b }
}
"#,
        "initial auth",
    );

    commit_file(
        dir.path(),
        "src/auth.rs",
        br#"
pub fn verify_token(token: i32, expected: i32) -> bool {
    if token != expected {
        return false;
    }
    true
}

/// Purely reformatted with comments and trailing whitespace
pub fn format_label(
    a: i32,
    b: i32,
) -> i32 {
    // unchanged branch
    if a > b { a + b } else { b }
}
"#,
        "invert verify_token and reformat format_label",
    );

    let repo = GitRepo::open(dir.path()).unwrap();
    let db_path = repo.ensure_lattice_dir().unwrap();
    let mut store = Store::open(&db_path).unwrap();
    let embedder = DeterministicFeatureHasherEmbedder::new(256);

    let report = run_drift(&repo, &mut store, &embedder, "HEAD~1..HEAD").unwrap();
    assert_eq!(report.formatting_only_symbols, 1);

    let verify = report
        .entries
        .iter()
        .find(|e| e.symbol_name == "verify_token")
        .expect("verify_token entry");
    assert_eq!(verify.status, DriftStatus::Modified);
    assert!(
        verify.semantic_drift > 0.0,
        "logic inversion must have > 0 drift"
    );

    let fmt = report
        .entries
        .iter()
        .find(|e| e.symbol_name == "format_label")
        .expect("format_label entry");
    assert_eq!(fmt.status, DriftStatus::FormattingOnly);
    assert_eq!(fmt.semantic_drift, 0.0);

    //verify ranking: logic inversion strictly above formatting-only
    let pos_verify = report
        .entries
        .iter()
        .position(|e| e.symbol_name == "verify_token")
        .unwrap();
    let pos_fmt = report
        .entries
        .iter()
        .position(|e| e.symbol_name == "format_label")
        .unwrap();
    assert!(pos_verify < pos_fmt);

    // Warm run must hit blob_oid cache
    let warm = run_drift(&repo, &mut store, &embedder, "HEAD~1..HEAD").unwrap();
    assert_eq!(warm.blobs_parsed, 0);
    assert!(warm.blobs_cached > 0);
}

#[test]
fn cross_file_move_detection_rust_and_python() {
    let dir = init_repo();
    fs::create_dir_all(dir.path().join("src")).unwrap();
    fs::create_dir_all(dir.path().join("pkg")).unwrap();
    fs::write(
        dir.path().join("src/alpha.rs"),
        r#"
pub fn helper_keep() -> i32 { 1 }

pub fn migrate_me(x: i32, y: i32) -> i32 {
    let z = x * 2;
    z + y
}
"#,
    )
    .unwrap();
    fs::write(
        dir.path().join("src/beta.rs"),
        "pub fn existing_beta() -> i32 { 42 }\n",
    )
    .unwrap();
    fs::write(
        dir.path().join("pkg/one.py"),
        r#"
def keep_py():
    return 1

def move_py_fn(items):
    total = 0
    for item in items:
        total += item
    return total
"#,
    )
    .unwrap();
    fs::write(
        dir.path().join("pkg/two.py"),
        "def other_py():\n    return 2\n",
    )
    .unwrap();
    git(dir.path(), &["add", "."]);
    git(dir.path(), &["commit", "-m", "before moves"]);

    // Move migrate_me -> src/beta.rs (with formatting changes!) and move_py_fn -> pkg/two.py
    fs::write(
        dir.path().join("src/alpha.rs"),
        "pub fn helper_keep() -> i32 { 1 }\n",
    )
    .unwrap();
    fs::write(
        dir.path().join("src/beta.rs"),
        r#"
pub fn existing_beta() -> i32 { 42 }

// moved here with comment
pub fn migrate_me(
    x: i32,
    y: i32,
) -> i32 {
    let z = x * 2;
    z + y
}
"#,
    )
    .unwrap();
    fs::write(
        dir.path().join("pkg/one.py"),
        "def keep_py():\n    return 1\n",
    )
    .unwrap();
    fs::write(
        dir.path().join("pkg/two.py"),
        r#"
def other_py():
    return 2

def move_py_fn(items):
    # moved from one.py
    total = 0
    for item in items:
        total += item
    return total
"#,
    )
    .unwrap();
    git(dir.path(), &["add", "."]);
    git(dir.path(), &["commit", "-m", "move functions across files"]);

    let repo = GitRepo::open(dir.path()).unwrap();
    let db_path = repo.ensure_lattice_dir().unwrap();
    let mut store = Store::open(&db_path).unwrap();
    let embedder = DeterministicFeatureHasherEmbedder::new(256);

    let report = run_drift(&repo, &mut store, &embedder, "HEAD~1..HEAD").unwrap();
    assert_eq!(
        report.moved_symbols, 2,
        "expected 2 moved symbols: {:?}",
        report.entries
    );

    let moved_rs = report
        .entries
        .iter()
        .find(|e| e.symbol_name == "migrate_me")
        .unwrap();
    assert_eq!(moved_rs.status, DriftStatus::Moved);
    assert_eq!(moved_rs.old_path.as_deref(), Some("src/alpha.rs"));
    assert_eq!(moved_rs.path, "src/beta.rs");
    assert_eq!(moved_rs.semantic_drift, 0.0);

    let moved_py = report
        .entries
        .iter()
        .find(|e| e.symbol_name == "move_py_fn")
        .unwrap();
    assert_eq!(moved_py.status, DriftStatus::Moved);
    assert_eq!(moved_py.old_path.as_deref(), Some("pkg/one.py"));
    assert_eq!(moved_py.path, "pkg/two.py");
    assert_eq!(moved_py.semantic_drift, 0.0);
}

#[test]
fn worktree_exclude_and_query_with_imports() {
    let dir = init_repo();
    fs::create_dir_all(dir.path().join("src")).unwrap();
    fs::write(
        dir.path().join("src/tokenizer.rs"),
        r#"
pub fn tokenize_expression(input: &str) -> Vec<String> {
    input.split_whitespace().map(|s| s.to_string()).collect()
}
"#,
    )
    .unwrap();
    fs::write(
        dir.path().join("src/parser.rs"),
        r#"
use crate::tokenizer::tokenize_expression;

pub fn parse_ast_tokens(src: &str) -> usize {
    tokenize_expression(src).len()
}
"#,
    )
    .unwrap();
    git(dir.path(), &["add", "."]);
    git(dir.path(), &["commit", "-m", "initial parser"]);

    let wt_parent = TempDir::new().unwrap();
    let wt_dir = wt_parent.path().join("wt1");
    git(
        dir.path(),
        &[
            "worktree",
            "add",
            wt_dir.to_str().unwrap(),
            "-b",
            "wt-branch",
        ],
    );

    let repo = GitRepo::open(&wt_dir).unwrap();
    let db_path = repo.ensure_lattice_dir().unwrap();
    assert!(db_path.parent().unwrap().exists());

    // Calling ensure_lattice_dir twice should not duplicate `.lattice/` in exclude
    let _ = repo.ensure_lattice_dir().unwrap();
    let exclude_path = repo.common_git_dir().join("info/exclude");
    let exclude_txt = fs::read_to_string(&exclude_path).unwrap();
    assert_eq!(
        exclude_txt
            .lines()
            .filter(|l| l.trim() == ".lattice/")
            .count(),
        1
    );

    let mut store = Store::open(&db_path).unwrap();
    let embedder = DeterministicFeatureHasherEmbedder::new(256);
    let q = run_query(
        &repo,
        &mut store,
        &embedder,
        "parse ast tokens",
        &QueryOptions {
            top_k: 5,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(!q.results.is_empty());
    assert_eq!(q.results[0].symbol_name, "parse_ast_tokens");
    assert!(q.results[0]
        .imports
        .iter()
        .any(|i| i.contains("tokenize_expression")));
    assert!(q.results[0]
        .neighbor_files
        .contains(&"src/tokenizer.rs".to_string()));
}

#[test]
fn parse_error_and_non_utf8_resilience() {
    let dir = init_repo();
    commit_file(
        dir.path(),
        "src/broken.rs",
        b"pub fn valid_fn() -> i32 { 1 }\npub fn broken_fn( { let x = ;;; }\n",
        "broken rust",
    );
    commit_file(
        dir.path(),
        "pkg/binary_nul.py",
        b"\x00\xff\xfe\x00def fake(): pass\n",
        "binary nul py",
    );

    let repo = GitRepo::open(dir.path()).unwrap();
    let db_path = repo.ensure_lattice_dir().unwrap();
    let mut store = Store::open(&db_path).unwrap();
    let embedder = DeterministicFeatureHasherEmbedder::new(256);

    let q = run_query(
        &repo,
        &mut store,
        &embedder,
        "valid function",
        &QueryOptions {
            top_k: 5,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(q.parse_errors >= 2);
    assert!(q.results.iter().any(|r| r.symbol_name == "valid_fn"));
}

#[test]
fn mcp_stdio_json_rpc_roundtrip() {
    let dir = init_repo();
    commit_file(
        dir.path(),
        "src/lib.rs",
        b"pub fn encrypt_payload(data: &[u8]) -> usize { data.len() }\n",
        "v1",
    );
    commit_file(
        dir.path(),
        "src/lib.rs",
        b"pub fn encrypt_payload(data: &[u8]) -> usize { if data.is_empty() { return 0; } data.len() * 2 }\n",
        "v2",
    );

    let bin = env!("CARGO_BIN_EXE_lattice");
    let mut child = Command::new(bin)
        .args(["--repo", dir.path().to_str().unwrap(), "mcp"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn lattice mcp");

    let mut stdin = child.stdin.take().unwrap();
    let stdout = child.stdout.take().unwrap();
    let mut reader = BufReader::new(stdout);

    let requests = [
        json!({"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}),
        json!({"jsonrpc":"2.0","method":"notifications/initialized","params":{}}),
        json!({"jsonrpc":"2.0","id":2,"method":"tools/list","params":{}}),
        json!({
            "jsonrpc":"2.0",
            "id":3,
            "method":"tools/call",
            "params":{
                "name":"query_semantic_graph",
                "arguments":{"query":"encrypt payload","rev":"HEAD","top_k":3}
            }
        }),
        json!({
            "jsonrpc":"2.0",
            "id":4,
            "method":"tools/call",
            "params":{
                "name":"get_semantic_drift",
                "arguments":{"rev_range":"HEAD~1..HEAD"}
            }
        }),
    ];

    for req in &requests {
        writeln!(stdin, "{}", serde_json::to_string(req).unwrap()).unwrap();
    }
    stdin.flush().unwrap();
    drop(stdin);

    let mut responses = Vec::new();
    let mut line = String::new();
    while reader.read_line(&mut line).unwrap() > 0 {
        let v: Value = serde_json::from_str(line.trim()).unwrap();
        responses.push(v);
        line.clear();
    }

    let status = child.wait().unwrap();
    assert!(status.success());
    assert_eq!(responses.len(), 4, "notification must not emit response");
    assert_eq!(responses[0]["id"], 1);
    assert_eq!(responses[0]["result"]["serverInfo"]["name"], "lattice");
    assert_eq!(responses[0]["result"]["serverInfo"]["version"], "1.1.0");

    let tools = responses[1]["result"]["tools"].as_array().unwrap();
    assert_eq!(tools.len(), 5);
    for expected in [
        "get_repo_overview",
        "query_semantic_graph",
        "trace_symbols",
        "get_semantic_drift",
        "query_structural_sql",
    ] {
        assert!(
            tools.iter().any(|t| t["name"] == expected),
            "missing v0.9 MCP tool {expected}"
        );
    }

    let q_text = responses[2]["result"]["content"][0]["text"]
        .as_str()
        .unwrap();
    let q_json: Value = serde_json::from_str(q_text).unwrap();
    assert_eq!(q_json["results"][0]["symbol_name"], "encrypt_payload");

    let d_text = responses[3]["result"]["content"][0]["text"]
        .as_str()
        .unwrap();
    let d_json: Value = serde_json::from_str(d_text).unwrap();
    assert_eq!(d_json["entries"][0]["symbol_name"], "encrypt_payload");
    assert_eq!(d_json["entries"][0]["status"], "modified");
}

#[test]
fn decorated_python_and_attributed_rust_moves_into_colliding_names() {
    let dir = init_repo();
    fs::create_dir_all(dir.path().join("src")).unwrap();
    fs::create_dir_all(dir.path().join("pkg")).unwrap();

    fs::write(
        dir.path().join("pkg/src_mod.py"),
        r#"
def keep_src():
    return 1

@app.command(name="run")
def main(value: int, scale: int) -> int:
    total = value * scale
    if total > 10:
        return total - 1
    return total
"#,
    )
    .unwrap();
    fs::write(
        dir.path().join("pkg/dst_mod.py"),
        r#"
def main():
    return "existing_destination_main"
"#,
    )
    .unwrap();

    fs::write(
        dir.path().join("src/a.rs"),
        r#"
pub fn stay_in_a() -> i32 { 7 }

#[inline]
#[cfg(not(test))]
pub fn build(seed: i32, limit: i32) -> i32 {
    let acc = seed * 3 + 1;
    if acc > limit { limit } else { acc }
}

pub fn refactor_and_tweak(alpha: i32, beta: i32, gamma: i32) -> i32 {
    let step1 = alpha + beta;
    let step2 = step1 * gamma;
    if step2 > 100 {
        return step2 - 10;
    }
    step2 + 5
}
"#,
    )
    .unwrap();
    fs::write(
        dir.path().join("src/b.rs"),
        r#"
pub fn build() -> i32 { 999 }
"#,
    )
    .unwrap();

    git(dir.path(), &["add", "."]);
    git(dir.path(), &["commit", "-m", "before colliding moves"]);

    // Move decorated `main` into `dst_mod.py` (which ALREADY has `main`!)
    // Move attributed `build` into `b.rs` (REPLACING `b.rs`'s old `build`!)
    // Move & slightly edit `refactor_and_tweak` into `b.rs`
    fs::write(
        dir.path().join("pkg/src_mod.py"),
        "def keep_src():\n    return 1\n",
    )
    .unwrap();
    fs::write(
        dir.path().join("pkg/dst_mod.py"),
        r#"
def main():
    return "existing_destination_main"

@app.command(name="run")
def main(
    value: int,
    scale: int,
) -> int:
    # moved with formatting & comment
    total = value * scale
    if total > 10:
        return total - 1
    return total
"#,
    )
    .unwrap();

    fs::write(
        dir.path().join("src/a.rs"),
        "pub fn stay_in_a() -> i32 { 7 }\n",
    )
    .unwrap();
    fs::write(
        dir.path().join("src/b.rs"),
        r#"
#[inline]
/// moved attributed build
#[cfg(not(test))]
pub fn build(seed: i32, limit: i32) -> i32 {
    let acc = seed * 3 + 1;
    if acc > limit { limit } else { acc }
}

pub fn refactor_and_tweak(alpha: i32, beta: i32, gamma: i32) -> i32 {
    let step1 = alpha + beta;
    let step2 = step1 * gamma;
    if step2 > 100 {
        return step2 - 10;
    }
    step2 + 42
}
"#,
    )
    .unwrap();

    git(dir.path(), &["add", "."]);
    git(dir.path(), &["commit", "-m", "after colliding moves"]);

    let repo = GitRepo::open(dir.path()).unwrap();
    let db_path = repo.ensure_lattice_dir().unwrap();
    let mut store = Store::open(&db_path).unwrap();
    let embedder = DeterministicFeatureHasherEmbedder::new(256);

    let report = run_drift(&repo, &mut store, &embedder, "HEAD~1..HEAD").unwrap();

    let moved_py = report
        .entries
        .iter()
        .find(|e| e.symbol_name == "main" && e.status == DriftStatus::Moved)
        .expect("decorated Python main must be detected as Moved despite destination collision");
    assert_eq!(moved_py.old_path.as_deref(), Some("pkg/src_mod.py"));
    assert_eq!(moved_py.path, "pkg/dst_mod.py");
    assert_eq!(moved_py.semantic_drift, 0.0);

    let moved_rs = report
        .entries
        .iter()
        .find(|e| e.symbol_name == "build" && e.status == DriftStatus::Moved)
        .expect("attributed Rust build must be detected as Moved despite destination collision");
    assert_eq!(moved_rs.old_path.as_deref(), Some("src/a.rs"));
    assert_eq!(moved_rs.path, "src/b.rs");
    assert_eq!(moved_rs.semantic_drift, 0.0);

    let moved_mod = report
        .entries
        .iter()
        .find(|e| e.symbol_name == "refactor_and_tweak")
        .expect("refactor_and_tweak must match across files");
    assert_eq!(moved_mod.status, DriftStatus::MovedAndModified);
    assert_eq!(moved_mod.old_path.as_deref(), Some("src/a.rs"));
    assert_eq!(moved_mod.path, "src/b.rs");
    assert!(moved_mod.semantic_drift > 0.0 && moved_mod.semantic_drift < 0.25);
}

#[derive(Default)]
struct MockEmbedLog {
    batch_sizes: Vec<usize>,
    auth_headers: Vec<String>,
    inputs: Vec<String>,
}

#[test]
fn batched_http_neural_embedder_matryoshka_and_model_isolation() {
    let dir = init_repo();
    let mut code = String::new();
    for i in 0..130 {
        code.push_str(&format!(
            "pub fn compute_metric_{i}(x: i32) -> i32 {{ x + {i} }}\n"
        ));
    }
    commit_file(dir.path(), "src/lib.rs", code.as_bytes(), "130 functions");

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let log = Arc::new(Mutex::new(MockEmbedLog::default()));
    let log_srv = Arc::clone(&log);

    // Serve 5 requests total: 1 query + 3 doc batches (64, 64, 2) for 64-dim, then 1 query + 3 doc batches for 32-dim = 8 requests.
    let handle = std::thread::spawn(move || {
        for _ in 0..8 {
            let (mut stream, _) = listener.accept().unwrap();
            let mut buf = Vec::new();
            let mut tmp = [0u8; 4096];
            let mut header_end = None;
            let mut content_len = 0usize;
            loop {
                let n = stream.read(&mut tmp).unwrap();
                if n == 0 {
                    break;
                }
                buf.extend_from_slice(&tmp[..n]);
                if header_end.is_none() {
                    if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                        header_end = Some(pos + 4);
                        let hdr_str = String::from_utf8_lossy(&buf[..pos]);
                        for line in hdr_str.lines() {
                            if let Some((k, v)) = line.split_once(':') {
                                if k.eq_ignore_ascii_case("content-length") {
                                    content_len = v.trim().parse().unwrap_or(0);
                                } else if k.eq_ignore_ascii_case("authorization") {
                                    log_srv
                                        .lock()
                                        .unwrap()
                                        .auth_headers
                                        .push(v.trim().to_string());
                                }
                            }
                        }
                    }
                }
                if let Some(he) = header_end {
                    if buf.len() >= he + content_len {
                        break;
                    }
                }
            }
            let he = header_end.unwrap();
            let body_val: Value = serde_json::from_slice(&buf[he..he + content_len]).unwrap();
            let inputs = body_val["input"].as_array().unwrap();
            {
                let mut g = log_srv.lock().unwrap();
                g.batch_sizes.push(inputs.len());
                for item in inputs {
                    g.inputs.push(item.as_str().unwrap().to_string());
                }
            }

            let mut data = Vec::with_capacity(inputs.len());
            for (idx, item) in inputs.iter().enumerate() {
                let s = item.as_str().unwrap();
                let mut vec = vec![0.0_f32; 128];
                for (b_i, &b) in s.as_bytes().iter().enumerate() {
                    vec[(b as usize + b_i) % 128] += 1.0;
                }
                data.push(json!({ "index": idx, "embedding": vec }));
            }
            let resp_body = serde_json::to_string(&json!({ "data": data })).unwrap();
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                resp_body.len(),
                resp_body
            );
            stream.write_all(resp.as_bytes()).unwrap();
            stream.flush().unwrap();
        }
    });

    let url = format!("http://{addr}/v1/embeddings");
    let repo = GitRepo::open(dir.path()).unwrap();
    let db_path = repo.ensure_lattice_dir().unwrap();
    let mut store = Store::open(&db_path).unwrap();

    // First run: nomic-embed-text with Matryoshka truncation to 64 dims
    let emb64 = OpenAICompatibleEmbedder::new(
        url.clone(),
        "nomic-embed-text".to_string(),
        Some("secret-token".to_string()),
        Some(64),
    );
    let q64 = run_query(
        &repo,
        &mut store,
        &emb64,
        "compute metric 42",
        &QueryOptions {
            top_k: 5,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(q64.total_symbols, 130);
    assert_eq!(q64.retrieval_mode, "exact_neural");
    assert_eq!(q64.results.len(), 5);

    // Second run with different target_dims (32) must isolate (model_id, 32) from (model_id, 64)
    let emb32 = OpenAICompatibleEmbedder::new(
        url,
        "nomic-embed-text".to_string(),
        Some("secret-token".to_string()),
        Some(32),
    );
    let q32 = run_query(
        &repo,
        &mut store,
        &emb32,
        "compute metric 42",
        &QueryOptions {
            top_k: 5,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(q32.total_symbols, 130);
    assert_eq!(q32.retrieval_mode, "exact_neural");
    assert_eq!(q32.results.len(), 5);

    handle.join().unwrap();

    let recorded = log.lock().unwrap();
    // Each run makes 1 query call (len 1) + 3 batched document calls (64, 64, 2)
    assert_eq!(recorded.batch_sizes, vec![1, 64, 64, 2, 1, 64, 64, 2]);
    assert!(recorded
        .auth_headers
        .iter()
        .all(|h| h == "Bearer secret-token"));
    assert!(recorded
        .inputs
        .iter()
        .any(|s| s.starts_with("search_query: compute metric 42")));
    assert!(recorded
        .inputs
        .iter()
        .any(|s| s.starts_with("search_document: ")));
}

fn spawn_mock_embed_server(
    max_requests: usize,
    fail_on_request_index: Option<usize>,
) -> (
    String,
    Arc<Mutex<MockEmbedLog>>,
    std::thread::JoinHandle<()>,
) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let log = Arc::new(Mutex::new(MockEmbedLog::default()));
    let log_srv = Arc::clone(&log);

    let handle = std::thread::spawn(move || {
        for req_idx in 0..max_requests {
            let (mut stream, _) = listener.accept().unwrap();
            let mut buf = Vec::new();
            let mut tmp = [0u8; 4096];
            let mut header_end = None;
            let mut content_len = 0usize;
            loop {
                let n = stream.read(&mut tmp).unwrap();
                if n == 0 {
                    break;
                }
                buf.extend_from_slice(&tmp[..n]);
                if header_end.is_none() {
                    if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                        header_end = Some(pos + 4);
                        let hdr_str = String::from_utf8_lossy(&buf[..pos]);
                        for line in hdr_str.lines() {
                            if let Some((k, v)) = line.split_once(':') {
                                if k.eq_ignore_ascii_case("content-length") {
                                    content_len = v.trim().parse().unwrap_or(0);
                                }
                            }
                        }
                    }
                }
                if let Some(he) = header_end {
                    if buf.len() >= he + content_len {
                        break;
                    }
                }
            }
            let he = header_end.unwrap();
            let body_val: Value = serde_json::from_slice(&buf[he..he + content_len]).unwrap();
            let inputs = body_val["input"].as_array().unwrap();
            {
                let mut g = log_srv.lock().unwrap();
                g.batch_sizes.push(inputs.len());
                for item in inputs {
                    g.inputs.push(item.as_str().unwrap().to_string());
                }
            }

            if fail_on_request_index == Some(req_idx) {
                let resp = "HTTP/1.1 500 Internal Server Error\r\nContent-Length: 5\r\nConnection: close\r\n\r\nerror";
                stream.write_all(resp.as_bytes()).unwrap();
                stream.flush().unwrap();
                continue;
            }

            let mut data = Vec::with_capacity(inputs.len());
            for (idx, item) in inputs.iter().enumerate() {
                let s = item.as_str().unwrap();
                let mut vec = vec![0.0_f32; 64];
                for (b_i, &b) in s.as_bytes().iter().enumerate() {
                    vec[(b as usize + b_i) % 64] += 1.0;
                }
                data.push(json!({ "index": idx, "embedding": vec }));
            }
            let resp_body = serde_json::to_string(&json!({ "data": data })).unwrap();
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                resp_body.len(),
                resp_body
            );
            stream.write_all(resp.as_bytes()).unwrap();
            stream.flush().unwrap();
        }
    });

    (format!("http://{addr}/v1/embeddings"), log, handle)
}

#[test]
fn incremental_batch_persistence_survives_http_500() {
    let dir = init_repo();
    let mut code = String::new();
    for i in 0..150 {
        code.push_str(&format!(
            "pub fn batch_worker_{i}(v: i32) -> i32 {{ v + {i} }}\n"
        ));
    }
    commit_file(dir.path(), "src/lib.rs", code.as_bytes(), "150 functions");

    // Batches: req 0 = 64, req 1 = 64, req 2 = 22 -> fail on req 2 (HTTP 500), then retry serves req 3 (22)
    let (url, log, handle) = spawn_mock_embed_server(4, Some(2));
    let repo = GitRepo::open(dir.path()).unwrap();
    let db_path = repo.ensure_lattice_dir().unwrap();
    let mut store = Store::open(&db_path).unwrap();
    let emb = OpenAICompatibleEmbedder::new(url, "test-code-emb".to_string(), None, Some(64));

    let err = run_index(&repo, &mut store, &emb, "HEAD", false);
    assert!(err.is_err(), "expected HTTP 500 error on 3rd batch");

    // Verify 128 vectors were already persisted incrementally before the failure
    let syms = store
        .get_symbols_for_blobs(
            &repo
                .list_source_blobs("HEAD")
                .unwrap()
                .into_iter()
                .map(|b| b.oid)
                .collect::<Vec<_>>(),
        )
        .unwrap();
    let norms: Vec<String> = syms
        .values()
        .flatten()
        .map(|s| s.norm_hash.clone())
        .collect();
    let persisted = store
        .get_vector_key_set(&norms, "test-code-emb", Some(64))
        .unwrap();
    assert_eq!(persisted.len(), 128);

    // Retry must only embed the remaining 22 symbols in 1 HTTP call
    let report = run_index(&repo, &mut store, &emb, "HEAD", false).unwrap();
    assert_eq!(report.vectors_cached, 128);
    assert_eq!(report.vectors_embedded, 22);

    handle.join().unwrap();
    let recorded = log.lock().unwrap();
    assert_eq!(recorded.batch_sizes, vec![64, 64, 22, 22]);
}

#[test]
fn two_stage_cold_neural_query_and_explicit_index() {
    let dir = init_repo();
    let mut code = String::new();
    for i in 0..320 {
        code.push_str(&format!(
            "pub fn symbol_handler_{i}(x: i32) -> i32 {{ x * 2 + {i} }}\n"
        ));
    }
    commit_file(dir.path(), "src/lib.rs", code.as_bytes(), "320 functions");

    // Expected calls:
    // 1) cold two-stage query: 1 query + 4 doc batches (64*4 = 256) = 5 requests
    // 2) explicit run_index: 1 doc batch of remaining 64 symbols = 1 request
    // 3) warm repeat query ("symbol handler 42"): hits `query_vectors` -> 0 requests!
    // 4) warm novel query ("symbol handler 99"): 1 query + 0 doc batches = 1 request
    // Total = 7 requests
    let (url, log, handle) = spawn_mock_embed_server(7, None);
    let repo = GitRepo::open(dir.path()).unwrap();
    let db_path = repo.ensure_lattice_dir().unwrap();
    let mut store = Store::open(&db_path).unwrap();
    let emb = OpenAICompatibleEmbedder::new(url, "test-code-emb".to_string(), None, Some(64));

    let q_cold = run_query(
        &repo,
        &mut store,
        &emb,
        "symbol handler 42",
        &QueryOptions {
            top_k: 5,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(q_cold.total_symbols, 320);
    assert_eq!(q_cold.retrieval_mode, "two_stage_neural");
    assert_eq!(q_cold.results.len(), 5);

    let idx_report = run_index(&repo, &mut store, &emb, "HEAD", false).unwrap();
    assert_eq!(idx_report.vectors_cached, 256);
    assert_eq!(idx_report.vectors_embedded, 64);

    // Repeat query must hit `query_vectors` without contacting the HTTP server.
    let q_cached = run_query(
        &repo,
        &mut store,
        &emb,
        "symbol handler 42",
        &QueryOptions {
            top_k: 5,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(q_cached.retrieval_mode, "exact_neural");
    assert_eq!(log.lock().unwrap().batch_sizes.len(), 6);

    // Novel query embeds 1 query vector via HTTP against cached symbol_vectors.
    let q_warm_novel = run_query(
        &repo,
        &mut store,
        &emb,
        "symbol handler 99",
        &QueryOptions {
            top_k: 5,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(q_warm_novel.retrieval_mode, "exact_neural");

    handle.join().unwrap();
    let recorded = log.lock().unwrap();
    assert_eq!(recorded.batch_sizes, vec![1, 64, 64, 64, 64, 64, 1]);
}

#[test]
fn test_symbol_downweighting_and_flags() {
    let dir = init_repo();
    fs::create_dir_all(dir.path().join("src")).unwrap();
    fs::create_dir_all(dir.path().join("tests")).unwrap();
    fs::write(
        dir.path().join("src/walk.rs"),
        r#"
pub fn ignore_hidden_files_walk(ignore_hidden: bool, gitignore: bool) -> bool {
    ignore_hidden && gitignore
}
"#,
    )
    .unwrap();
    fs::write(
        dir.path().join("tests/tests.rs"),
        r#"
#[test]
fn test_ignore_hidden_files_and_gitignore_rules_during_directory_walk() {
    let ignore_hidden = true;
    let gitignore = true;
    let directory_walk = ignore_hidden && gitignore;
    assert!(directory_walk);
}
"#,
    )
    .unwrap();
    git(dir.path(), &["add", "."]);
    git(dir.path(), &["commit", "-m", "walk and test"]);

    let repo = GitRepo::open(dir.path()).unwrap();
    let db_path = repo.ensure_lattice_dir().unwrap();
    let mut store = Store::open(&db_path).unwrap();
    let embedder = DeterministicFeatureHasherEmbedder::new(256);

    // First verify raw scores without downweighting: the verbose test wins raw cosine
    let q_raw = run_query(
        &repo,
        &mut store,
        &embedder,
        "ignore hidden files and gitignore rules during directory walk",
        &QueryOptions {
            top_k: 5,
            include_tests: true,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(
        q_raw.results[0].is_test,
        "with --include-tests, verbose test ranks first"
    );

    // Default ranking applies 0.85x multiplier to test symbols -> production ranks #1!
    let q_default = run_query(
        &repo,
        &mut store,
        &embedder,
        "ignore hidden files and gitignore rules during directory walk",
        &QueryOptions {
            top_k: 5,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(
        !q_default.results[0].is_test,
        "production symbol must rank #1 by default"
    );
    assert_eq!(q_default.results[0].symbol_name, "ignore_hidden_files_walk");

    // --no-tests excludes test symbols completely
    let q_no_tests = run_query(
        &repo,
        &mut store,
        &embedder,
        "ignore hidden files and gitignore rules during directory walk",
        &QueryOptions {
            top_k: 5,
            no_tests: true,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(q_no_tests.results.len(), 1);
    assert!(!q_no_tests.results[0].is_test);
}

#[test]
fn lazy_llama_embedder_skips_gguf_load_on_warm_drift_and_cached_query() {
    use lattice::ast::parse_blob;
    use lattice::embed::quantize_f32_to_i8;
    use lattice::llama_embed::{LazyLlamaEmbedder, ModelManifest, PoolingStrategy};

    let models_dir = TempDir::new().unwrap();
    let model_dir = models_dir.path().join("dummy-lazy-4");
    fs::create_dir_all(&model_dir).unwrap();
    let manifest = ModelManifest {
        name: "dummy-lazy-4".to_string(),
        source: "offline/dummy".to_string(),
        gguf_file: "model.gguf".to_string(),
        pooling: PoolingStrategy::Cls,
        dims: 4,
        matryoshka_dims: None,
        max_tokens: 512,
        query_prefix: String::new(),
        doc_prefix: String::new(),
    };
    fs::write(
        model_dir.join("lattice_model.json"),
        serde_json::to_string_pretty(&manifest).unwrap(),
    )
    .unwrap();
    // Corrupt GGUF ensures ANY attempt to load weights fails loudly!
    fs::write(model_dir.join("model.gguf"), b"NOT_A_VALID_GGUF_FILE").unwrap();
    fs::write(models_dir.path().join("active_model"), "dummy-lazy-4\n").unwrap();

    let repo_dir = init_repo();
    let src_v1 = b"pub fn auth_token(x: i32) -> i32 { return x; }\npub fn parse_walk(y: i32) -> i32 { return y; }\n";
    let src_v2 = b"pub fn auth_token(x: i32) -> i32 { if x == 0 { return 1; } return x; }\npub fn parse_walk(y: i32) -> i32 { return y; }\n";
    commit_file(repo_dir.path(), "src/auth.rs", src_v1, "initial");
    commit_file(repo_dir.path(), "src/auth.rs", src_v2, "update auth_token");

    let repo = GitRepo::open(repo_dir.path()).unwrap();
    let db_path = repo.ensure_lattice_dir().unwrap();
    let mut store = Store::open(&db_path).unwrap();

    // Seed symbol_vectors and query_vectors for both commits + the query string
    let p1 = parse_blob("rust", "src/auth.rs", src_v1).unwrap();
    let p2 = parse_blob("rust", "src/auth.rs", src_v2).unwrap();
    let qv_a = quantize_f32_to_i8(&[1.0_f32, 0.0, 0.0, 0.0]);
    let qv_b = quantize_f32_to_i8(&[0.0_f32, 1.0, 0.0, 0.0]);
    let mut sym_vecs = Vec::new();
    for sym in p1.symbols.iter().chain(p2.symbols.iter()) {
        let vec = if sym.symbol_name == "auth_token" {
            qv_a.clone()
        } else {
            qv_b.clone()
        };
        sym_vecs.push((sym.norm_hash.clone(), vec));
    }
    store
        .put_quantized_vectors_batch("dummy-lazy-4", 4, &sym_vecs)
        .unwrap();

    let query_str = "auth token";
    let qh = blake3::hash(query_str.as_bytes());
    store
        .put_query_vector(qh.as_bytes(), "dummy-lazy-4", 4, &qv_a)
        .unwrap();

    let lazy = LazyLlamaEmbedder::from_dir(&model_dir).unwrap();
    assert!(!lazy.is_loaded(), "from_dir must not load GGUF eagerly");

    let q_rep = run_query(
        &repo,
        &mut store,
        &lazy,
        query_str,
        &QueryOptions {
            top_k: 2,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(
        !lazy.is_loaded(),
        "cached query_vectors + exact_neural must NOT load GGUF"
    );
    assert_eq!(q_rep.model_id, "dummy-lazy-4");
    assert_eq!(q_rep.results[0].symbol_name, "auth_token");

    let d_rep = run_drift(&repo, &mut store, &lazy, "HEAD~1..HEAD").unwrap();
    assert!(
        !lazy.is_loaded(),
        "warm drift with 0 missing symbols must NOT load GGUF"
    );
    assert_eq!(d_rep.model_id, "dummy-lazy-4");
    assert_eq!(d_rep.entries[0].symbol_name, "auth_token");

    drop(store);

    // Also verify CLI process succeeds without loading the corrupt GGUF!
    let bin = env!("CARGO_BIN_EXE_lattice");
    for args in [
        vec![
            "--repo",
            repo_dir.path().to_str().unwrap(),
            "query",
            query_str,
            "--rev",
            "HEAD",
            "--top-k",
            "2",
            "--json",
        ],
        vec![
            "--repo",
            repo_dir.path().to_str().unwrap(),
            "drift",
            "HEAD~1..HEAD",
            "--json",
        ],
    ] {
        let out = Command::new(bin)
            .args(&args)
            .env("LATTICE_MODELS_DIR", models_dir.path())
            .env_remove("EMBEDDING_URL")
            .env_remove("LATTICE_NO_LOCAL_MODEL")
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "CLI {:?} unexpectedly attempted GGUF load or failed: {}",
            args,
            String::from_utf8_lossy(&out.stderr)
        );
    }
}

#[test]
fn llama_gguf_model_registry_import_use_remove_and_cpu_metal() {
    let gguf_src = std::env::var("LATTICE_TEST_GGUF")
        .ok()
        .map(std::path::PathBuf::from)
        .filter(|p| p.exists())
        .or_else(|| {
            lattice::model_registry::models_root_dir()
                .ok()
                .map(|r| r.join("bge-small").join("model.gguf"))
                .filter(|p| p.exists())
        });
    let Some(gguf_path) = gguf_src else {
        eprintln!("skipping real-GGUF CLI test (no bge-small/model.gguf installed yet)");
        return;
    };

    let models_dir = TempDir::new().unwrap();
    let repo_dir = init_repo();
    commit_file(
        repo_dir.path(),
        "src/auth.rs",
        b"pub fn auth_token(x: i32) -> i32 { return x; }\npub fn parse_walk(y: i32) -> i32 { return y; }\n",
        "initial",
    );
    commit_file(
        repo_dir.path(),
        "src/auth.rs",
        b"pub fn auth_token(x: i32) -> i32 { if x == 0 { return 1; } return x; }\npub fn parse_walk(y: i32) -> i32 { return y; }\n",
        "update auth_token",
    );

    let bin = env!("CARGO_BIN_EXE_lattice");
    let run_lat = |args: &[&str]| {
        Command::new(bin)
            .args(args)
            .env("LATTICE_MODELS_DIR", models_dir.path())
            .env_remove("EMBEDDING_URL")
            .env_remove("LATTICE_NO_LOCAL_MODEL")
            .output()
            .expect("spawn lattice")
    };

    // 1. `lat model import <gguf> --symlink --dims 256`
    let imp = run_lat(&[
        "model",
        "import",
        gguf_path.to_str().unwrap(),
        "--name",
        "test-bge-q8",
        "--pooling",
        "cls",
        "--dims",
        "256",
        "--symlink",
        "--json",
    ]);
    assert!(
        imp.status.success(),
        "import failed: {}",
        String::from_utf8_lossy(&imp.stderr)
    );
    let imp_json: Value = serde_json::from_slice(&imp.stdout).unwrap();
    assert_eq!(imp_json["name"], "test-bge-q8");
    assert_eq!(imp_json["matryoshka_dims"], 256);
    assert_eq!(imp_json["active"], true);

    // 2. `list` & `use`
    let ls = run_lat(&["model", "list", "--json"]);
    assert!(ls.status.success());
    let listed: Vec<Value> = serde_json::from_slice(&ls.stdout).unwrap();
    assert_eq!(listed.len(), 1);
    assert!(run_lat(&["model", "use", "test-bge-q8"]).status.success());

    // 3. `lat --device cpu query` followed by `lat --device metal query` (or warm cache check) & `lat drift`
    let q_cpu = run_lat(&[
        "--device",
        "cpu",
        "--repo",
        repo_dir.path().to_str().unwrap(),
        "query",
        "auth token",
        "--rev",
        "HEAD",
        "--top-k",
        "2",
        "--json",
    ]);
    assert!(
        q_cpu.status.success(),
        "cpu query failed: {}",
        String::from_utf8_lossy(&q_cpu.stderr)
    );
    let qc_json: Value = serde_json::from_slice(&q_cpu.stdout).unwrap();
    assert_eq!(qc_json["model_id"], "test-bge-q8");
    assert_eq!(qc_json["retrieval_mode"], "exact_neural");

    #[cfg(target_os = "macos")]
    {
        let q_metal = run_lat(&[
            "--device",
            "metal",
            "--repo",
            repo_dir.path().to_str().unwrap(),
            "query",
            "parse walk",
            "--rev",
            "HEAD",
            "--top-k",
            "2",
            "--json",
        ]);
        assert!(
            q_metal.status.success(),
            "metal query failed: {}",
            String::from_utf8_lossy(&q_metal.stderr)
        );
    }

    let d_out = run_lat(&[
        "--repo",
        repo_dir.path().to_str().unwrap(),
        "drift",
        "HEAD~1..HEAD",
        "--json",
    ]);
    assert!(
        d_out.status.success(),
        "drift failed: {}",
        String::from_utf8_lossy(&d_out.stderr)
    );
    let d_json: Value = serde_json::from_slice(&d_out.stdout).unwrap();
    assert_eq!(d_json["model_id"], "test-bge-q8");
    assert_eq!(d_json["entries"][0]["symbol_name"], "auth_token");

    // 4. `remove` falls back cleanly to lexical hashing
    assert!(run_lat(&["model", "remove", "test-bge-q8"])
        .status
        .success());
    let q_fb = run_lat(&[
        "--repo",
        repo_dir.path().to_str().unwrap(),
        "query",
        "auth token",
        "--rev",
        "HEAD",
        "--json",
    ]);
    assert!(q_fb.status.success());
    let q_fb_json: Value = serde_json::from_slice(&q_fb.stdout).unwrap();
    assert_eq!(q_fb_json["model_id"], "det-fhash-v2-256");
    assert_eq!(q_fb_json["retrieval_mode"], "lexical");
}

#[test]
fn corrupt_gguf_import_cleans_up_tmp_dir_and_surfaces_llama_error() {
    let models_dir = TempDir::new().unwrap();
    let src_dir = TempDir::new().unwrap();
    let corrupt_gguf = src_dir.path().join("corrupt.gguf");
    fs::write(&corrupt_gguf, b"NOT_A_VALID_GGUF_FILE").unwrap();

    let bin = env!("CARGO_BIN_EXE_lattice");
    let out = Command::new(bin)
        .args([
            "model",
            "import",
            corrupt_gguf.to_str().unwrap(),
            "--name",
            "broken-gguf",
        ])
        .env("LATTICE_MODELS_DIR", models_dir.path())
        .env_remove("EMBEDDING_URL")
        .env_remove("LATTICE_NO_LOCAL_MODEL")
        .output()
        .expect("spawn lattice");

    assert!(
        !out.status.success(),
        "corrupt GGUF import unexpectedly succeeded"
    );
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("llama.cpp logs:"),
        "expected stderr to surface captured llama.cpp logs, got:\n{stderr}"
    );
    assert!(
        !models_dir.path().join("broken-gguf").exists(),
        "target model directory should not exist after failed import"
    );
    let leftover_tmp: Vec<_> = fs::read_dir(models_dir.path())
        .unwrap()
        .filter_map(|e| e.ok())
        .filter(|e| e.file_name().to_string_lossy().starts_with(".tmp-"))
        .collect();
    assert!(
        leftover_tmp.is_empty(),
        "expected no leftover .tmp-* directories, found: {leftover_tmp:?}"
    );
}

#[cfg(all(
    feature = "lang-rust",
    feature = "lang-python",
    not(feature = "lang-typescript")
))]
#[test]
fn default_build_lists_only_rust_and_python_and_ignores_other_extensions() {
    let bin = env!("CARGO_BIN_EXE_lattice");
    let out = Command::new(bin)
        .args(["languages", "--json"])
        .output()
        .unwrap();
    assert!(out.status.success());
    let json_val: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(json_val["mode"], "default");
    assert_eq!(json_val["language_ids"], json!(["python", "rust"]));

    let dir = init_repo();
    commit_file(
        dir.path(),
        "src/lib.rs",
        b"pub fn alpha() -> i32 { 1 }\n",
        "rs",
    );
    commit_file(
        dir.path(),
        "pkg/app.py",
        b"def beta():\n    return 2\n",
        "py",
    );
    commit_file(
        dir.path(),
        "web/index.ts",
        b"export function gamma() { return 3; }\n",
        "ts",
    );
    commit_file(
        dir.path(),
        "cmd/main.go",
        b"package main\nfunc delta() int { return 4 }\n",
        "go",
    );
    commit_file(
        dir.path(),
        "infra/main.tf",
        b"resource \"null_resource\" \"x\" {}\n",
        "tf",
    );

    let repo = GitRepo::open(dir.path()).unwrap();
    let db_path = repo.ensure_lattice_dir().unwrap();
    let mut store = Store::open(&db_path).unwrap();
    let embedder = DeterministicFeatureHasherEmbedder::new(256);
    let idx = run_index(&repo, &mut store, &embedder, "HEAD", false).unwrap();
    assert_eq!(idx.total_files, 2);
    assert_eq!(idx.total_symbols, 2);
}

#[cfg(feature = "all-languages")]
mod all_languages_tests {
    use super::*;
    use lattice::ast::parse_blob_for_path;
    use std::collections::HashSet;

    fn assert_drift_zero_for_reformat(path: &str, v1: &[u8], v2: &[u8], expected_sym: &str) {
        let dir = init_repo();
        commit_file(dir.path(), path, v1, "v1");
        commit_file(dir.path(), path, v2, "reformat");

        let repo = GitRepo::open(dir.path()).unwrap();
        let db_path = repo.ensure_lattice_dir().unwrap();
        let mut store = Store::open(&db_path).unwrap();
        let embedder = DeterministicFeatureHasherEmbedder::new(256);

        let report = run_drift(&repo, &mut store, &embedder, "HEAD~1..HEAD").unwrap();
        assert_eq!(report.parse_errors, 0, "unexpected parse error for {path}");
        let entry = report
            .entries
            .iter()
            .find(|e| e.symbol_name == expected_sym)
            .unwrap_or_else(|| {
                panic!(
                    "expected symbol '{expected_sym}' in drift for {path}; entries={:?}",
                    report
                        .entries
                        .iter()
                        .map(|e| (&e.symbol_name, &e.status))
                        .collect::<Vec<_>>()
                )
            });
        assert_eq!(
            entry.status,
            DriftStatus::FormattingOnly,
            "expected FormattingOnly for {path}:{expected_sym}, got {:?} (drift={})",
            entry.status,
            entry.semantic_drift
        );
        assert_eq!(entry.semantic_drift, 0.0);
    }

    #[test]
    fn cli_languages_reports_all_25_extractors() {
        let bin = env!("CARGO_BIN_EXE_lattice");
        let out = Command::new(bin)
            .args(["languages", "--json"])
            .output()
            .unwrap();
        assert!(out.status.success());
        let val: Value = serde_json::from_slice(&out.stdout).unwrap();
        assert_eq!(val["mode"], "all-languages");
        let ids: HashSet<String> = val["language_ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap().to_string())
            .collect();
        for expected in [
            "rust",
            "python",
            "typescript",
            "tsx",
            "go",
            "c",
            "cpp",
            "swift",
            "kotlin",
            "dart",
            "java",
            "csharp",
            "php",
            "ruby",
            "scala",
            "sql",
            "proto",
            "graphql",
            "bash",
            "terraform",
            "yaml",
            "json",
            "toml",
            "dockerfile",
            "markdown",
        ] {
            assert!(ids.contains(expected), "missing extractor '{expected}'");
        }
    }

    #[test]
    fn typescript_tsx_and_go_extraction_drift_and_tests() {
        let ts_v1 = br#"
import { Token } from "./types";
export interface AuthConfig { secret: string; }
export type UserId = string;
export enum Role { Admin = "admin", User = "user" }
export function* iterTokens(items: Token[]) { yield* items; }
export const verifyArrow = (a: number, b: number): number => { return a + b; };
export class AuthService {
    verify(tok: string): boolean { return tok.length > 0; }
}
"#;
        let ts_v2 = br#"
import { Token } from "./types";
export interface AuthConfig { secret: string; }
export type UserId = string;
export enum Role { Admin = "admin", User = "user" }
export function* iterTokens(items: Token[]) { yield* items; }
// reformatted arrow function
export const verifyArrow = (
    a: number,
    b: number,
): number => {
    /* inline comment */
    return a + b;
};
export class AuthService {
    verify(tok: string): boolean { return tok.length > 0; }
}
"#;
        let parsed = parse_blob_for_path("src/auth.ts", ts_v1).unwrap();
        assert!(!parsed.had_errors);
        let names: HashSet<&str> = parsed
            .symbols
            .iter()
            .map(|s| s.symbol_name.as_str())
            .collect();
        for n in [
            "AuthConfig",
            "UserId",
            "Role",
            "iterTokens",
            "verifyArrow",
            "AuthService",
            "AuthService.verify",
        ] {
            assert!(names.contains(n), "missing TS symbol {n}: {names:?}");
        }
        assert!(parsed.imports.contains(&"./types".to_string()));
        assert_drift_zero_for_reformat("src/auth.ts", ts_v1, ts_v2, "verifyArrow");

        let tsx = br#"
import React from "react";
export function UserCard({ name }: { name: string }) {
    return <div>{name}</div>;
}
"#;
        let tsx_parsed = parse_blob_for_path("src/UserCard.test.tsx", tsx).unwrap();
        assert!(!tsx_parsed.had_errors);
        assert!(tsx_parsed
            .symbols
            .iter()
            .any(|s| s.symbol_name == "UserCard" && s.is_test));

        let go_v1 = br#"
package server

import (
    "context"
    "myapp/internal/auth"
)

type Server struct { port int }
type Handler interface { Serve(ctx context.Context) error }

func NewServer(port int) *Server {
    return &Server{port: port}
}

func (s *Server) Start(ctx context.Context) error {
    return nil
}
"#;
        let go_v2 = br#"
package server

import (
    "context"
    "myapp/internal/auth"
)

type Server struct { port int }
type Handler interface { Serve(ctx context.Context) error }

// NewServer constructs a Server
func NewServer(
    port int,
) *Server {
    // construct
    return &Server{port: port}
}

func (s *Server) Start(ctx context.Context) error {
    return nil
}
"#;
        let go_parsed = parse_blob_for_path("pkg/server.go", go_v1).unwrap();
        assert!(!go_parsed.had_errors);
        assert!(go_parsed
            .imports
            .contains(&"myapp/internal/auth".to_string()));
        assert!(go_parsed
            .symbols
            .iter()
            .any(|s| s.symbol_name == "Server" && s.kind == "struct"));
        assert!(go_parsed
            .symbols
            .iter()
            .any(|s| s.symbol_name == "Handler" && s.kind == "interface"));
        assert!(go_parsed
            .symbols
            .iter()
            .any(|s| s.symbol_name == "Server.Start" && s.kind == "method"));
        assert_drift_zero_for_reformat("pkg/server.go", go_v1, go_v2, "NewServer");

        let go_test = parse_blob_for_path(
            "pkg/server_test.go",
            b"package server\nfunc TestStart(t *testing.T) {}\n",
        )
        .unwrap();
        assert!(go_test.symbols[0].is_test);
    }

    #[test]
    fn enterprise_mobile_and_systems_languages_extract_symbols_and_imports() {
        // Java
        let java = br#"
import java.util.List;
public class UserRepo {
    public UserRepo() {}
    public List<String> findAll() { return List.of(); }
}
"#;
        let jp = parse_blob_for_path("src/test/java/UserRepoTest.java", java).unwrap();
        assert!(!jp.had_errors);
        assert!(jp.imports.contains(&"java.util.List".to_string()));
        assert!(jp
            .symbols
            .iter()
            .any(|s| s.symbol_name == "UserRepo" && s.is_test));
        assert!(jp
            .symbols
            .iter()
            .any(|s| s.symbol_name == "UserRepo.findAll" && s.kind == "method"));

        // C#
        let csharp = br#"
using System.Collections.Generic;
namespace App.Auth;
public record UserDto(string Name);
public class AuthTests {
    [Fact]
    public void CheckLogin() {}
}
"#;
        let csp = parse_blob_for_path("tests/AuthTests.cs", csharp).unwrap();
        assert!(!csp.had_errors);
        assert!(csp
            .imports
            .contains(&"System.Collections.Generic".to_string()));
        assert!(csp
            .symbols
            .iter()
            .any(|s| s.symbol_name == "App.Auth.UserDto" && s.kind == "record"));
        assert!(csp
            .symbols
            .iter()
            .any(|s| s.symbol_name == "App.Auth.AuthTests.CheckLogin" && s.is_test));

        // Kotlin
        let kt = br#"
import kotlinx.coroutines.flow.Flow
interface TokenStore {
    fun getToken(): String
}
object Registry {
    fun register() {}
}
class AuthTest {
    @Test
    fun verify() {}
}
"#;
        let ktp = parse_blob_for_path("src/AuthTest.kt", kt).unwrap();
        assert!(!ktp.had_errors);
        assert!(ktp
            .imports
            .contains(&"kotlinx.coroutines.flow.Flow".to_string()));
        assert!(ktp
            .symbols
            .iter()
            .any(|s| s.symbol_name == "TokenStore" && s.kind == "interface"));
        assert!(ktp
            .symbols
            .iter()
            .any(|s| s.symbol_name == "Registry" && s.kind == "object"));
        assert!(ktp
            .symbols
            .iter()
            .any(|s| s.symbol_name == "AuthTest.verify" && s.is_test));

        // Swift
        let swift = br#"
import Foundation
protocol Authenticatable { func authenticate() -> Bool }
struct SessionManager {
    init() {}
    func startSession() {}
}
"#;
        let swp = parse_blob_for_path("Sources/Session.swift", swift).unwrap();
        assert!(!swp.had_errors);
        assert!(swp.imports.contains(&"Foundation".to_string()));
        assert!(swp
            .symbols
            .iter()
            .any(|s| s.symbol_name == "Authenticatable" && s.kind == "protocol"));
        assert!(swp
            .symbols
            .iter()
            .any(|s| s.symbol_name == "SessionManager.startSession" && s.kind == "method"));

        // Scala
        let scala = br#"
import scala.concurrent.Future
trait Repo { def load(): Future[String] }
object MainApp { def run(): Unit = () }
class RepoSpec
"#;
        let scp = parse_blob_for_path("src/MainApp.scala", scala).unwrap();
        assert!(!scp.had_errors);
        assert!(scp.imports.contains(&"scala.concurrent.Future".to_string()));
        assert!(scp
            .symbols
            .iter()
            .any(|s| s.symbol_name == "Repo" && s.kind == "trait"));
        assert!(scp
            .symbols
            .iter()
            .any(|s| s.symbol_name == "RepoSpec" && s.is_test));

        // PHP
        let php = br#"<?php
use App\Services\Hasher;
interface AuthInterface { public function check(): bool; }
class Guard implements AuthInterface {
    public function check(): bool { return true; }
}
"#;
        let phpp = parse_blob_for_path("src/Guard.php", php).unwrap();
        assert!(!phpp.had_errors);
        assert!(phpp.imports.contains(&"App\\Services\\Hasher".to_string()));
        assert!(phpp
            .symbols
            .iter()
            .any(|s| s.symbol_name == "AuthInterface" && s.kind == "interface"));
        assert!(phpp
            .symbols
            .iter()
            .any(|s| s.symbol_name == "Guard::check" && s.kind == "method"));

        // Dart
        let dart = br#"
import 'package:http/http.dart';
class ApiClient {
  ApiClient();
  Future<void> fetch() async {}
}
void main() {}
"#;
        let dp = parse_blob_for_path("test/api_client_test.dart", dart).unwrap();
        assert!(!dp.had_errors);
        assert!(dp.imports.contains(&"package:http/http.dart".to_string()));
        assert!(dp
            .symbols
            .iter()
            .any(|s| s.symbol_name == "ApiClient" && s.is_test));
        assert!(dp
            .symbols
            .iter()
            .any(|s| s.symbol_name == "ApiClient.fetch" && s.kind == "method"));
        assert!(dp
            .symbols
            .iter()
            .any(|s| s.symbol_name == "main" && s.kind == "function"));

        // C & C++
        let c_src = br#"
#include "codec.h"
struct Packet { int len; };
int decode_packet(struct Packet *p) { return p->len; }
"#;
        let cp = parse_blob_for_path("src/codec.c", c_src).unwrap();
        assert!(!cp.had_errors);
        assert!(cp.imports.contains(&"codec.h".to_string()));
        assert!(cp
            .symbols
            .iter()
            .any(|s| s.symbol_name == "Packet" && s.kind == "struct"));
        assert!(cp.symbols.iter().any(|s| s.symbol_name == "decode_packet"));

        let cpp_v1 = br#"
#include <vector>
namespace core {
enum class Mode { Fast, Safe };
class Engine {
public:
    int step(int x) { return x + 1; }
};
}
"#;
        let cpp_v2 = br#"
#include <vector>
namespace core {
enum class Mode { Fast, Safe };
class Engine {
public:
    // increment x
    int step(
        int x
    ) {
        return x + 1;
    }
};
}
"#;
        let cppp = parse_blob_for_path("src/engine.cpp", cpp_v1).unwrap();
        assert!(!cppp.had_errors);
        assert!(cppp.imports.contains(&"vector".to_string()));
        assert!(cppp
            .symbols
            .iter()
            .any(|s| s.symbol_name == "core::Engine::step"));
        assert_drift_zero_for_reformat("src/engine.cpp", cpp_v1, cpp_v2, "core::Engine::step");

        // Ruby & Bash
        let rb = br#"
require "json"
require_relative "./helper"
module Billing
  class Invoice
    def self.build(id)
      id
    end
    def total
      42
    end
  end
end
"#;
        let rbp = parse_blob_for_path("spec/invoice_spec.rb", rb).unwrap();
        assert!(!rbp.had_errors);
        assert!(rbp.imports.contains(&"json".to_string()));
        assert!(rbp.imports.contains(&"./helper".to_string()));
        assert!(rbp
            .symbols
            .iter()
            .any(|s| s.symbol_name == "Billing::Invoice::total" && s.is_test));
        assert!(rbp
            .symbols
            .iter()
            .any(|s| s.symbol_name == "Billing::Invoice::self.build"));

        let sh = br#"
#!/usr/bin/env bash
source ./common.sh
. /etc/profile
deploy_app() {
    echo "ok"
}
"#;
        let shp = parse_blob_for_path("scripts/deploy.sh", sh).unwrap();
        assert!(!shp.had_errors);
        assert!(shp.imports.contains(&"./common.sh".to_string()));
        assert!(shp.imports.contains(&"/etc/profile".to_string()));
        assert!(shp.symbols.iter().any(|s| s.symbol_name == "deploy_app"));
    }

    #[test]
    fn sql_proto_graphql_extraction_and_drift() {
        let sql_v1 = br#"
CREATE TABLE users (id INT PRIMARY KEY, email TEXT);
CREATE VIEW active_users AS SELECT id FROM users;
CREATE INDEX idx_users_email ON users (email);
CREATE FUNCTION count_users() RETURNS INT AS $$ SELECT 1; $$ LANGUAGE SQL;
"#;
        let sql_v2 = br#"
CREATE TABLE users (
    id INT PRIMARY KEY,
    email TEXT -- user email
);
CREATE VIEW active_users AS SELECT id FROM users;
CREATE INDEX idx_users_email ON users (email);
CREATE FUNCTION count_users() RETURNS INT AS $$ SELECT 1; $$ LANGUAGE SQL;
"#;
        let sp = parse_blob_for_path("db/schema.sql", sql_v1).unwrap();
        assert!(!sp.had_errors);
        assert!(sp
            .symbols
            .iter()
            .any(|s| s.symbol_name == "users" && s.kind == "table"));
        assert!(sp
            .symbols
            .iter()
            .any(|s| s.symbol_name == "active_users" && s.kind == "view"));
        assert!(sp
            .symbols
            .iter()
            .any(|s| s.symbol_name == "idx_users_email" && s.kind == "index"));
        assert!(sp
            .symbols
            .iter()
            .any(|s| s.symbol_name == "count_users" && s.kind == "function"));
        assert_drift_zero_for_reformat("db/schema.sql", sql_v1, sql_v2, "users");

        let proto = br#"
syntax = "proto3";
import "google/protobuf/timestamp.proto";
enum Status { STATUS_UNSPECIFIED = 0; }
message UserRequest { string id = 1; }
service UserService {
    rpc GetUser (UserRequest) returns (UserRequest);
}
"#;
        let pp = parse_blob_for_path("api/user.proto", proto).unwrap();
        assert!(!pp.had_errors);
        assert!(pp
            .imports
            .contains(&"google/protobuf/timestamp.proto".to_string()));
        assert!(pp
            .symbols
            .iter()
            .any(|s| s.symbol_name == "Status" && s.kind == "enum"));
        assert!(pp
            .symbols
            .iter()
            .any(|s| s.symbol_name == "UserRequest" && s.kind == "message"));
        assert!(pp
            .symbols
            .iter()
            .any(|s| s.symbol_name == "UserService.GetUser" && s.kind == "rpc"));

        let gql = br#"
enum Role { ADMIN MEMBER }
interface Node { id: ID! }
input UserInput { name: String! }
type User implements Node { id: ID! name: String! }
query GetUsers { users { id } }
fragment UserFields on User { id name }
"#;
        let gp = parse_blob_for_path("schema/api.graphql", gql).unwrap();
        assert!(!gp.had_errors);
        for name in [
            "Role",
            "Node",
            "UserInput",
            "User",
            "GetUsers",
            "UserFields",
        ] {
            assert!(
                gp.symbols.iter().any(|s| s.symbol_name == name),
                "missing gql {name}"
            );
        }
    }

    #[test]
    fn terraform_helm_yaml_json_toml_dockerfile_markdown_and_neighbors() {
        // Terraform
        let tf_v1 = br#"
provider "aws" { region = "us-east-1" }
variable "instance_type" { default = "t3.micro" }
output "endpoint" { value = aws_iam_role.worker.arn }
data "aws_ami" "ubuntu" { most_recent = true }
resource "aws_iam_role" "worker" { name = "worker" }
module "vpc" {
  source = "./modules/vpc"
  cidr   = "10.0.0.0/16"
}
locals { env = "prod" }
"#;
        let tf_v2 = br#"
provider "aws" { region = "us-east-1" }
variable "instance_type" { default = "t3.micro" }
output "endpoint" { value = aws_iam_role.worker.arn }
data "aws_ami" "ubuntu" { most_recent = true }
# Worker IAM role
resource "aws_iam_role" "worker" {
  name = "worker"
}
module "vpc" {
  source = "./modules/vpc"
  cidr   = "10.0.0.0/16"
}
locals { env = "prod" }
"#;
        let tfp = parse_blob_for_path("infra/main.tf", tf_v1).unwrap();
        assert!(!tfp.had_errors);
        for name in [
            "provider.aws",
            "variable.instance_type",
            "output.endpoint",
            "data.aws_ami.ubuntu",
            "resource.aws_iam_role.worker",
            "module.vpc",
            "locals",
        ] {
            assert!(
                tfp.symbols.iter().any(|s| s.symbol_name == name),
                "missing tf {name}"
            );
        }
        assert!(tfp.imports.contains(&"./modules/vpc".to_string()));
        assert_drift_zero_for_reformat(
            "infra/main.tf",
            tf_v1,
            tf_v2,
            "resource.aws_iam_role.worker",
        );

        // Helm Chart.yaml, values.yaml, _helpers.tpl, templates/deployment.yaml
        let chart_yaml = br#"
apiVersion: v2
name: api-service
version: 1.0.0
dependencies:
  - name: postgresql
    repository: https://charts.bitnami.com/bitnami
"#;
        let cp = parse_blob_for_path("charts/api/Chart.yaml", chart_yaml).unwrap();
        assert!(!cp.had_errors);
        assert!(cp.imports.contains(&"postgresql".to_string()));

        let values_yaml = br#"
replicaCount: 2
image:
  repository: ghcr.io/acme/api
  tag: "1.0.0"
"#;
        let vp = parse_blob_for_path("charts/api/values.yaml", values_yaml).unwrap();
        assert!(!vp.had_errors);
        assert!(vp
            .symbols
            .iter()
            .any(|s| s.symbol_name == "image.repository"));
        assert!(vp.symbols.iter().any(|s| s.symbol_name == "image.tag"));

        let helpers_tpl = br#"
{{- define "api.fullname" -}}
{{- printf "%s-%s" .Release.Name .Chart.Name | trunc 63 | trimSuffix "-" -}}
{{- end -}}
"#;
        let hp = parse_blob_for_path("charts/api/templates/_helpers.tpl", helpers_tpl).unwrap();
        assert!(!hp.had_errors);
        assert!(hp
            .symbols
            .iter()
            .any(|s| s.symbol_name == "api.fullname" && s.kind == "template"));

        let deploy_v1 = br#"
{{- if .Values.enabled }}
apiVersion: apps/v1
kind: Deployment
metadata:
  name: {{ include "api.fullname" . }}
spec:
  replicas: {{ .Values.replicaCount }}
  template:
    spec:
      containers:
        - name: api
          image: nginx:1.25
{{- end }}
"#;
        let deploy_v2 = br#"
{{- if .Values.enabled }}
# Deployment manifest comment
apiVersion: apps/v1
kind: Deployment
metadata:
  name: {{ include "api.fullname" . }}
spec:
  replicas: {{ .Values.replicaCount }}
  template:
    spec:
      containers:
        - name: api
          # updated whitespace & comment
          image: nginx:1.25
{{- end }}
"#;
        let dp = parse_blob_for_path("charts/api/templates/deployment.yaml", deploy_v1).unwrap();
        assert!(
            !dp.had_errors,
            "Helm template must parse cleanly without errors"
        );
        assert!(dp
            .symbols
            .iter()
            .any(|s| s.symbol_name == "Deployment/api.fullname" && s.kind == "k8s_resource"));
        assert!(dp.imports.contains(&"api.fullname".to_string()));
        assert!(dp.imports.contains(&".Values.enabled".to_string()));
        assert!(dp.imports.contains(&".Values.replicaCount".to_string()));
        assert!(dp.imports.contains(&"nginx:1.25".to_string()));
        assert_drift_zero_for_reformat(
            "charts/api/templates/deployment.yaml",
            deploy_v1,
            deploy_v2,
            "Deployment/api.fullname",
        );

        // JSON
        let pkg_v1 = br#"{
  "name": "lattice-web",
  "scripts": { "build": "tsc" },
  "dependencies": { "zod": "^3.23.0" },
  "schema": { "$ref": "./schemas/config.json" }
}"#;
        let pkg_v2 = br#"{
  "name": "lattice-web",
  "scripts": {
    "build": "tsc"
  },
  "dependencies": { "zod": "^3.23.0" },
  "schema": { "$ref": "./schemas/config.json" }
}"#;
        let jsp = parse_blob_for_path("package.json", pkg_v1).unwrap();
        assert!(!jsp.had_errors);
        assert!(jsp.symbols.iter().any(|s| s.symbol_name == "scripts.build"));
        assert!(jsp
            .symbols
            .iter()
            .any(|s| s.symbol_name == "dependencies.zod"));
        assert!(jsp.imports.contains(&"./schemas/config.json".to_string()));
        assert_drift_zero_for_reformat("package.json", pkg_v1, pkg_v2, "scripts");

        // TOML
        let toml_v1 = br#"
edition = "2021"
[package]
name = "app"
[[bin]]
name = "app-cli"
"#;
        let toml_v2 = br#"
edition = "2021"
# package metadata
[package]
name = "app"

[[bin]]
name = "app-cli"
"#;
        let tp = parse_blob_for_path("Cargo.toml", toml_v1).unwrap();
        assert!(!tp.had_errors);
        assert!(tp
            .symbols
            .iter()
            .any(|s| s.symbol_name == "edition" && s.kind == "config_key"));
        assert!(tp
            .symbols
            .iter()
            .any(|s| s.symbol_name == "package" && s.kind == "table"));
        assert!(tp
            .symbols
            .iter()
            .any(|s| s.symbol_name == "bin" && s.kind == "table_array"));
        assert_drift_zero_for_reformat("Cargo.toml", toml_v1, toml_v2, "package");

        // Dockerfile
        let df_v1 = br#"
FROM rust:1.82 AS builder
ARG TARGETPLATFORM
ENV RUST_LOG=info
FROM debian:bookworm-slim AS runtime
COPY --from=builder /app/lat /usr/local/bin/lat
ENTRYPOINT ["/usr/local/bin/lat"]
CMD ["--help"]
"#;
        let df_v2 = br#"
FROM rust:1.82 AS builder
ARG TARGETPLATFORM
ENV RUST_LOG=info
FROM debian:bookworm-slim AS runtime
# copy binary from builder
COPY --from=builder /app/lat /usr/local/bin/lat
ENTRYPOINT [  "/usr/local/bin/lat"  ]
CMD ["--help"]
"#;
        let dfp = parse_blob_for_path("docker/Dockerfile.prod", df_v1).unwrap();
        assert!(!dfp.had_errors);
        assert!(dfp.imports.contains(&"rust:1.82".to_string()));
        assert!(dfp.imports.contains(&"debian:bookworm-slim".to_string()));
        assert!(dfp.imports.contains(&"builder".to_string()));
        assert!(dfp
            .symbols
            .iter()
            .any(|s| s.symbol_name == "builder" && s.kind == "stage"));
        assert!(dfp
            .symbols
            .iter()
            .any(|s| s.symbol_name == "TARGETPLATFORM" && s.kind == "arg"));
        assert!(dfp
            .symbols
            .iter()
            .any(|s| s.symbol_name == "RUST_LOG" && s.kind == "env"));
        assert!(dfp
            .symbols
            .iter()
            .any(|s| s.symbol_name == "ENTRYPOINT" && s.kind == "entrypoint"));
        assert!(dfp
            .symbols
            .iter()
            .any(|s| s.symbol_name == "CMD" && s.kind == "cmd"));
        assert_drift_zero_for_reformat("docker/Dockerfile.prod", df_v1, df_v2, "ENTRYPOINT");

        // Markdown
        let long_para = "Architecture documentation paragraph token. ".repeat(60);
        let md_v1 = format!(
            "# Overview\n\nSee [Guide](./guide.md#install) and [Ext](https://example.com).\n\n## Details\n\n{long_para}\n"
        );
        let md_v2 = format!(
            "# Overview\n\nSee  [Guide](./guide.md#install)   and [Ext](https://example.com).\n\n## Details\n\n{long_para}\n"
        );
        let mdp = parse_blob_for_path("docs/README.md", md_v1.as_bytes()).unwrap();
        assert!(!mdp.had_errors);
        assert!(mdp.imports.contains(&"./guide.md".to_string()));
        assert!(!mdp.imports.iter().any(|i| i.contains("https://")));
        let details = mdp
            .symbols
            .iter()
            .find(|s| s.symbol_name == "Details")
            .unwrap();
        assert!(details.embed_text.chars().count() <= 1500);
        assert_drift_zero_for_reformat(
            "docs/README.md",
            md_v1.as_bytes(),
            md_v2.as_bytes(),
            "Overview",
        );

        // Multi-language neighbor resolution via run_query
        let dir = init_repo();
        let ts_src = br#"
import { Token } from "./types";
export const verifyArrow = (t: Token): boolean => t.id.length > 0;
export class AuthService {}
"#;
        commit_file(
            dir.path(),
            "src/types.ts",
            b"export interface Token { id: string; }\n",
            "ts types",
        );
        commit_file(dir.path(), "src/auth.ts", ts_src, "ts auth");
        commit_file(
            dir.path(),
            "infra/modules/vpc/main.tf",
            b"variable \"cidr\" {}\n",
            "vpc module",
        );
        commit_file(dir.path(), "infra/main.tf", tf_v1, "main tf");
        commit_file(
            dir.path(),
            "docs/guide.md",
            b"# Install Guide\nRun install.\n",
            "guide",
        );
        commit_file(
            dir.path(),
            "docs/README.md",
            b"# Overview\nRead [Guide](./guide.md).\n",
            "readme",
        );

        let repo = GitRepo::open(dir.path()).unwrap();
        let db_path = repo.ensure_lattice_dir().unwrap();
        let mut store = Store::open(&db_path).unwrap();
        let embedder = DeterministicFeatureHasherEmbedder::new(256);

        let q_ts = run_query(
            &repo,
            &mut store,
            &embedder,
            "verifyArrow AuthService",
            &QueryOptions::default(),
        )
        .unwrap();
        let auth_hit = q_ts
            .results
            .iter()
            .find(|h| h.path == "src/auth.ts")
            .unwrap();
        assert!(auth_hit
            .neighbor_files
            .contains(&"src/types.ts".to_string()));

        let q_tf = run_query(
            &repo,
            &mut store,
            &embedder,
            "module vpc cidr",
            &QueryOptions::default(),
        )
        .unwrap();
        let tf_hit = q_tf
            .results
            .iter()
            .find(|h| h.path == "infra/main.tf")
            .unwrap();
        assert!(tf_hit
            .neighbor_files
            .contains(&"infra/modules/vpc/main.tf".to_string()));

        let q_md = run_query(
            &repo,
            &mut store,
            &embedder,
            "Overview Guide",
            &QueryOptions::default(),
        )
        .unwrap();
        let md_hit = q_md
            .results
            .iter()
            .find(|h| h.path == "docs/README.md")
            .unwrap();
        assert!(md_hit.neighbor_files.contains(&"docs/guide.md".to_string()));
    }
}

#[test]
fn blast_multi_hop_rust_and_python_edges_cli_and_mcp() {
    use lattice::ast::parse_blob;
    use lattice::drift::{run_blast, BlastOptions};

    let dir = init_repo();
    let store_rs = br#"
pub trait Storage {
    fn load(&self) -> i32;
}

pub struct SqlStore;

impl Storage for SqlStore {
    fn load(&self) -> i32 {
        decode_row(1)
    }
}

pub fn decode_row(x: i32) -> i32 {
    validate_crc(x)
}

pub fn validate_crc(x: i32) -> i32 {
    x + 1
}
"#;
    let handler_rs = br#"
use crate::store::{Storage, SqlStore};

pub fn process_request(s: &SqlStore) -> i32 {
    s.load()
}

pub fn handle_http(s: &SqlStore) -> i32 {
    process_request(s)
}

#[test]
fn test_process_request() {
    let s = SqlStore;
    assert_eq!(process_request(&s), 2);
}
"#;
    let py_code = br#"
class BaseHandler:
    pass

class ApiHandler(BaseHandler):
    def handle(self):
        return helper_step()

def helper_step():
    return 42

def run_handler():
    return ApiHandler().handle()

def test_run_handler():
    assert run_handler() == 42
"#;

    commit_file(dir.path(), "src/store.rs", store_rs, "add store");
    commit_file(dir.path(), "src/handler.rs", handler_rs, "add handler");
    commit_file(dir.path(), "pkg/api.py", py_code, "add python");

    // Verify 0.0 formatting-only drift still holds when comments/whitespace change in edge-emitting files
    let store_rs_fmt = br#"
pub trait Storage {
    fn load(&self) -> i32;
}

pub struct SqlStore;

impl Storage for SqlStore {
    // comment inside impl method
    fn load(&self) -> i32 {
        decode_row(
            1,
        )
    }
}

pub fn decode_row(x: i32) -> i32 {
    validate_crc(x)
}

pub fn validate_crc(x: i32) -> i32 {
    x + 1
}
"#;
    let p_a = parse_blob("rust", "src/store.rs", store_rs).unwrap();
    let p_b = parse_blob("rust", "src/store.rs", store_rs_fmt).unwrap();
    let l_a = p_a
        .symbols
        .iter()
        .find(|s| s.symbol_name.ends_with("::load"))
        .unwrap();
    let l_b = p_b
        .symbols
        .iter()
        .find(|s| s.symbol_name.ends_with("::load"))
        .unwrap();
    assert_eq!(l_a.norm_hash, l_b.norm_hash);
    assert!(!p_a.edges.is_empty());

    let repo = GitRepo::open(dir.path()).unwrap();
    let db_path = repo.ensure_lattice_dir().unwrap();
    let mut store = Store::open(&db_path).unwrap();

    // Rust: 2-hop blast around process_request
    let blast = run_blast(
        &repo,
        &mut store,
        "process_request",
        &BlastOptions {
            rev: "HEAD".to_string(),
            hops: 2,
            min_confidence: 0.7,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(blast.target_symbols.len(), 1);
    assert_eq!(blast.target_symbols[0].symbol_name, "process_request");
    assert!(blast
        .upstream_callers
        .iter()
        .any(|h| h.symbol_name == "handle_http" && h.hop == 1));
    assert!(blast
        .covering_tests
        .iter()
        .any(|h| h.symbol_name == "test_process_request" && h.edge_kind == "tested_by"));
    assert!(blast
        .downstream_callees
        .iter()
        .any(|h| h.symbol_name.ends_with("::load") && h.hop == 1));
    assert!(blast
        .downstream_callees
        .iter()
        .any(|h| h.symbol_name == "decode_row" && h.hop == 2));

    // Rust: trait implementations
    let trait_blast = run_blast(&repo, &mut store, "Storage", &BlastOptions::default()).unwrap();
    assert!(trait_blast
        .implementations
        .iter()
        .any(|h| h.symbol_name == "SqlStore" && h.edge_kind == "implemented_by"));

    // Python: class inheritance + covering test
    let py_base_blast =
        run_blast(&repo, &mut store, "BaseHandler", &BlastOptions::default()).unwrap();
    assert!(py_base_blast
        .implementations
        .iter()
        .any(|h| h.symbol_name == "ApiHandler" && h.edge_kind == "implemented_by"));
    let py_run_blast =
        run_blast(&repo, &mut store, "run_handler", &BlastOptions::default()).unwrap();
    assert!(py_run_blast
        .covering_tests
        .iter()
        .any(|h| h.symbol_name == "test_run_handler" && h.edge_kind == "tested_by"));

    drop(store);

    // CLI `lat blast` JSON
    let bin = env!("CARGO_BIN_EXE_lattice");
    let cli_out = Command::new(bin)
        .args([
            "--repo",
            dir.path().to_str().unwrap(),
            "blast",
            "decode_row",
            "--hops",
            "2",
            "--json",
        ])
        .output()
        .unwrap();
    assert!(
        cli_out.status.success(),
        "lat blast failed: {}",
        String::from_utf8_lossy(&cli_out.stderr)
    );
    let cli_json: Value = serde_json::from_slice(&cli_out.stdout).unwrap();
    assert!(cli_json["upstream_callers"]
        .as_array()
        .unwrap()
        .iter()
        .any(|e| e["symbol_name"].as_str().unwrap().ends_with("::load") && e["hop"] == 1));
    assert!(cli_json["upstream_callers"]
        .as_array()
        .unwrap()
        .iter()
        .any(|e| e["symbol_name"] == "process_request" && e["hop"] == 2));
    assert!(cli_json["downstream_callees"]
        .as_array()
        .unwrap()
        .iter()
        .any(|e| e["symbol_name"] == "validate_crc" && e["hop"] == 1));

    // MCP `tools/list` & `tools/call` for `get_symbol_blast_radius`
    let mut child = Command::new(bin)
        .args(["--repo", dir.path().to_str().unwrap(), "mcp"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    {
        let stdin = child.stdin.as_mut().unwrap();
        writeln!(
            stdin,
            "{}",
            json!({"jsonrpc":"2.0","id":1,"method":"tools/list","params":{}})
        )
        .unwrap();
        writeln!(
            stdin,
            "{}",
            json!({
                "jsonrpc":"2.0",
                "id":2,
                "method":"tools/call",
                "params":{
                    "name":"get_symbol_blast_radius",
                    "arguments":{"symbol":"Storage","hops":1}
                }
            })
        )
        .unwrap();
    }
    let mcp_out = child.wait_with_output().unwrap();
    assert!(mcp_out.status.success());
    let lines: Vec<Value> = String::from_utf8_lossy(&mcp_out.stdout)
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    let tools = lines[0]["result"]["tools"].as_array().unwrap();
    assert!(tools.iter().any(|t| t["name"] == "trace_symbols"));
    let blast_text = lines[1]["result"]["content"][0]["text"].as_str().unwrap();
    let blast_payload: Value = serde_json::from_str(blast_text).unwrap();
    assert!(blast_payload["implementations"]
        .as_array()
        .unwrap()
        .iter()
        .any(|e| e["symbol_name"] == "SqlStore"));
}

#[cfg(feature = "all-languages")]
#[test]
fn typed_edges_and_blast_across_ts_go_java_csharp_cpp_terraform_and_helm() {
    use lattice::ast::parse_blob_for_path;
    use lattice::drift::{run_blast, BlastOptions};

    // TypeScript calls + implements
    let ts_src = br#"
interface Guard { check(): boolean; }
class BaseService {}
class AuthService extends BaseService implements Guard {
    check(): boolean { return validateToken(); }
}
function validateToken(): boolean { return true; }
"#;
    let ts_parsed = parse_blob_for_path("src/auth.ts", ts_src).unwrap();
    assert!(ts_parsed.edges.iter().any(|e| {
        e.src_symbol == "AuthService" && e.dst_symbol == "Guard" && e.edge_kind == "implements"
    }));
    assert!(ts_parsed.edges.iter().any(|e| {
        e.src_symbol == "AuthService"
            && e.dst_symbol == "BaseService"
            && e.edge_kind == "implements"
    }));
    assert!(ts_parsed.edges.iter().any(|e| {
        e.src_symbol == "AuthService.check"
            && e.dst_symbol == "validateToken"
            && e.edge_kind == "calls"
    }));

    // Go calls + embedded implements
    let go_src = br#"
package svc
type Base struct{}
type Runner struct { Base }
func (r *Runner) Start() { helperInit() }
func helperInit() {}
"#;
    let go_parsed = parse_blob_for_path("pkg/runner.go", go_src).unwrap();
    assert!(go_parsed.edges.iter().any(|e| {
        e.src_symbol == "Runner" && e.dst_symbol == "Base" && e.edge_kind == "implements"
    }));
    assert!(go_parsed.edges.iter().any(|e| {
        e.src_symbol == "Runner.Start" && e.dst_symbol == "helperInit" && e.edge_kind == "calls"
    }));

    // Java, C#, C++
    let java_parsed = parse_blob_for_path(
        "src/App.java",
        br#"interface Repo {} class SqlRepo implements Repo { void run() { ping(); } void ping() {} }"#,
    )
    .unwrap();
    assert!(java_parsed.edges.iter().any(|e| {
        e.src_symbol == "SqlRepo" && e.dst_symbol == "Repo" && e.edge_kind == "implements"
    }));
    assert!(java_parsed.edges.iter().any(|e| {
        e.src_symbol == "SqlRepo.run" && e.dst_symbol == "ping" && e.edge_kind == "calls"
    }));

    let cs_parsed = parse_blob_for_path(
        "src/App.cs",
        br#"interface IRepo {} class SqlRepo : IRepo { void Run() { Ping(); } void Ping() {} }"#,
    )
    .unwrap();
    assert!(cs_parsed.edges.iter().any(|e| {
        e.src_symbol == "SqlRepo" && e.dst_symbol == "IRepo" && e.edge_kind == "implements"
    }));
    assert!(cs_parsed.edges.iter().any(|e| {
        e.src_symbol == "SqlRepo.Run" && e.dst_symbol == "Ping" && e.edge_kind == "calls"
    }));

    let cpp_parsed = parse_blob_for_path(
        "src/app.cpp",
        br#"class Base {}; class Impl : public Base { void run() { helper(); } };"#,
    )
    .unwrap();
    assert!(cpp_parsed.edges.iter().any(|e| {
        e.src_symbol == "Impl" && e.dst_symbol == "Base" && e.edge_kind == "implements"
    }));
    assert!(cpp_parsed.edges.iter().any(|e| {
        e.src_symbol == "Impl::run" && e.dst_symbol == "helper" && e.edge_kind == "calls"
    }));

    // Terraform & Helm end-to-end blast
    let dir = init_repo();
    commit_file(
        dir.path(),
        "infra/main.tf",
        br#"
variable "vpc_cidr" { default = "10.0.0.0/16" }
module "network" { source = "./modules/net" }
resource "aws_subnet" "main" {
  cidr_block = var.vpc_cidr
  vpc_id     = module.network.vpc_id
}
"#,
        "tf",
    );
    commit_file(
        dir.path(),
        "charts/app/values.yaml",
        b"replicaCount: 3\n",
        "values",
    );
    commit_file(
        dir.path(),
        "charts/app/templates/_helpers.tpl",
        b"{{- define \"app.fullname\" -}}\napp\n{{- end -}}\n",
        "helpers",
    );
    commit_file(
        dir.path(),
        "charts/app/templates/deployment.yaml",
        br#"
apiVersion: apps/v1
kind: Deployment
metadata:
  name: {{ include "app.fullname" . }}
spec:
  replicas: {{ .Values.replicaCount }}
"#,
        "deployment",
    );

    let repo = GitRepo::open(dir.path()).unwrap();
    let db_path = repo.ensure_lattice_dir().unwrap();
    let mut store = Store::open(&db_path).unwrap();

    let tf_blast = run_blast(
        &repo,
        &mut store,
        "variable.vpc_cidr",
        &BlastOptions::default(),
    )
    .unwrap();
    assert!(tf_blast
        .config_links
        .iter()
        .any(|h| h.symbol_name == "resource.aws_subnet.main" && h.edge_kind == "configured_by"));

    let helm_blast =
        run_blast(&repo, &mut store, "replicaCount", &BlastOptions::default()).unwrap();
    assert!(helm_blast
        .config_links
        .iter()
        .any(|h| h.symbol_name == "Deployment/app.fullname" && h.edge_kind == "configured_by"));

    let tpl_blast = run_blast(&repo, &mut store, "app.fullname", &BlastOptions::default()).unwrap();
    assert!(tpl_blast
        .upstream_callers
        .iter()
        .any(|h| h.symbol_name == "Deployment/app.fullname" && h.edge_kind == "calls"));
}

#[test]
fn init_creates_index_exclude_and_idempotent_hooks() {
    let dir = init_repo();
    commit_file(
        dir.path(),
        "src/lib.rs",
        br#"
pub fn helper(x: i32) -> i32 { x + 1 }
pub fn entry(x: i32) -> i32 { helper(x) }
"#,
        "initial commit",
    );

    // Pre-existing post-commit hook should be preserved on append.
    let hooks_dir = dir.path().join(".git/hooks");
    fs::create_dir_all(&hooks_dir).unwrap();
    let post_commit = hooks_dir.join("post-commit");
    fs::write(&post_commit, "#!/bin/sh\necho custom-hook\n").unwrap();

    let bin = env!("CARGO_BIN_EXE_lattice");
    let out1 = Command::new(bin)
        .args(["--repo", dir.path().to_str().unwrap(), "init", "--json"])
        .env("LATTICE_NO_LOCAL_MODEL", "1")
        .env_remove("EMBEDDING_URL")
        .output()
        .expect("run lat init");
    assert!(
        out1.status.success(),
        "lat init failed: {}",
        String::from_utf8_lossy(&out1.stderr)
    );
    let rep1: Value = serde_json::from_slice(&out1.stdout).unwrap();
    assert!(dir.path().join(".lattice/index.db").exists());
    assert_eq!(rep1["exclude_updated"], json!(true));
    assert_eq!(
        rep1["embedding_backend"],
        json!("DeterministicFeatureHasherEmbedder")
    );
    assert!(rep1["install_tip"]
        .as_str()
        .unwrap()
        .contains("lat model install embeddinggemma-2"));
    assert_eq!(rep1["hooks_installed"], json!(true));
    assert_eq!(rep1["index"]["total_files"], json!(1));
    assert!(rep1["index"]["total_symbols"].as_u64().unwrap() >= 2);

    let exclude = fs::read_to_string(dir.path().join(".git/info/exclude")).unwrap();
    assert!(exclude.lines().any(|l| l.trim() == ".lattice/"));

    let pc_body = fs::read_to_string(&post_commit).unwrap();
    assert!(pc_body.contains("echo custom-hook"));
    assert!(pc_body.contains("# lattice-auto-index"));
    assert!(pc_body.contains("lat index --quiet"));

    let post_checkout = hooks_dir.join("post-checkout");
    assert!(post_checkout.exists());
    let pco_body = fs::read_to_string(&post_checkout).unwrap();
    assert!(pco_body.contains("# lattice-auto-index"));

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        assert_ne!(
            fs::metadata(&post_commit).unwrap().permissions().mode() & 0o111,
            0
        );
        assert_ne!(
            fs::metadata(&post_checkout).unwrap().permissions().mode() & 0o111,
            0
        );
    }

    // Re-running init must be idempotent.
    let out2 = Command::new(bin)
        .args(["--repo", dir.path().to_str().unwrap(), "init", "--json"])
        .env("LATTICE_NO_LOCAL_MODEL", "1")
        .env_remove("EMBEDDING_URL")
        .output()
        .unwrap();
    assert!(out2.status.success());
    let rep2: Value = serde_json::from_slice(&out2.stdout).unwrap();
    assert_eq!(rep2["exclude_updated"], json!(false));
    assert_eq!(
        fs::read_to_string(&post_commit)
            .unwrap()
            .matches("# lattice-auto-index")
            .count(),
        1
    );

    // --no-hooks skips hook creation on a fresh repo.
    let dir_no_hooks = init_repo();
    commit_file(
        dir_no_hooks.path(),
        "src/lib.rs",
        b"pub fn one() -> i32 { 1 }\n",
        "init",
    );
    let out_nh = Command::new(bin)
        .args([
            "--repo",
            dir_no_hooks.path().to_str().unwrap(),
            "init",
            "--no-hooks",
            "--json",
        ])
        .env("LATTICE_NO_LOCAL_MODEL", "1")
        .env_remove("EMBEDDING_URL")
        .output()
        .unwrap();
    assert!(out_nh.status.success());
    let rep_nh: Value = serde_json::from_slice(&out_nh.stdout).unwrap();
    assert_eq!(rep_nh["hooks_installed"], json!(false));
    assert!(!dir_no_hooks.path().join(".git/hooks/post-commit").exists());
    assert!(!dir_no_hooks
        .path()
        .join(".git/hooks/post-checkout")
        .exists());
}

#[test]
fn help_and_query_long_help_output_docs() {
    let bin = env!("CARGO_BIN_EXE_lattice");

    let h = Command::new(bin).args(["help"]).output().unwrap();
    assert!(h.status.success());
    let h_out = String::from_utf8_lossy(&h.stdout);
    assert!(h_out.contains("lat init"));
    assert!(h_out.contains("lat init-ai"));
    assert!(h_out.contains("lat status"));
    assert!(h_out.contains("lat map"));
    assert!(h_out.contains("lat query --raw"));
    assert!(h_out.contains("lat trace"));
    assert!(h_out.contains("Tool Selection Matrix"));

    let h_json = Command::new(bin).args(["help", "--json"]).output().unwrap();
    assert!(h_json.status.success());
    let hj: Value = serde_json::from_slice(&h_json.stdout).unwrap();
    assert_eq!(hj["topic"], json!("overview"));
    assert!(!hj["tool_matrix"].as_array().unwrap().is_empty());

    for topic in [
        "map", "query", "raw", "trace", "drift", "status", "model", "init-ai", "init",
    ] {
        let res = Command::new(bin).args(["help", topic]).output().unwrap();
        assert!(res.status.success(), "topic {topic} failed");
    }

    let hm = Command::new(bin).args(["help", "model"]).output().unwrap();
    assert!(hm.status.success());
    let hm_out = String::from_utf8_lossy(&hm.stdout);
    for needle in [
        "embeddinggemma-2",
        "<org>/<repo>/<file.gguf>",
        "--file",
        "lat model install",
        "lat model import",
        "lat model use",
        "LATTICE_MODELS_DIR",
        "EMBEDDING_URL",
        "norm_hash, model_id, dims",
    ] {
        assert!(hm_out.contains(needle), "help model missing {needle}");
    }
    assert!(!hm_out.contains("bge-small"));
    assert!(!hm_out.contains("jina-code"));
    assert!(h_out.contains("lat model"));
    assert!(canonical_skill_has_models_note());

    let qh = Command::new(bin)
        .args(["query", "--help"])
        .output()
        .unwrap();
    assert!(qh.status.success());
    let qh_out = String::from_utf8_lossy(&qh.stdout);
    assert!(qh_out.contains("TEMP.rev_files"));
    assert!(qh_out.contains("parsed_blobs"));
    assert!(qh_out.contains("blob_symbols"));
    assert!(qh_out.contains("blob_edges"));
    assert!(qh_out.contains("file_imports"));
    assert!(qh_out.contains("symbol_vectors"));
    assert!(qh_out.contains("query_vectors"));
    assert!(qh_out.contains("--raw"));
}

#[test]
fn query_raw_joins_rev_files_and_rejects_writes() {
    let dir = init_repo();
    commit_file(
        dir.path(),
        "src/lib.rs",
        br#"
pub fn alpha_core(x: i32) -> i32 { x * 2 }
pub fn beta_entry(x: i32) -> i32 { alpha_core(x) + 1 }

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn test_beta() {
        assert_eq!(beta_entry(3), 7);
    }
}
"#,
        "init raw sql repo",
    );

    let bin = env!("CARGO_BIN_EXE_lattice");
    let init_out = Command::new(bin)
        .args(["--repo", dir.path().to_str().unwrap(), "init", "--no-hooks"])
        .env("LATTICE_NO_LOCAL_MODEL", "1")
        .env_remove("EMBEDDING_URL")
        .output()
        .unwrap();
    assert!(init_out.status.success());

    // JSON query joining TEMP.rev_files with blob_symbols and checking lowercase hex BLOB formatting
    let raw_json = Command::new(bin)
        .args([
            "--repo",
            dir.path().to_str().unwrap(),
            "query",
            "--raw",
            "SELECT rf.path, rf.blob_oid, bs.symbol_name, bs.is_test FROM rev_files rf JOIN blob_symbols bs USING(blob_oid) ORDER BY bs.start_line ASC",
            "--json",
        ])
        .output()
        .unwrap();
    assert!(
        raw_json.status.success(),
        "raw SQL json failed: {}",
        String::from_utf8_lossy(&raw_json.stderr)
    );
    let rows: Vec<Value> = serde_json::from_slice(&raw_json.stdout).unwrap();
    assert!(rows
        .iter()
        .any(|r| r["symbol_name"] == "alpha_core" && r["path"] == "src/lib.rs"));
    let hex_oid = rows[0]["blob_oid"].as_str().unwrap();
    assert!(!hex_oid.is_empty());
    assert!(hex_oid
        .chars()
        .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase()));

    // ASCII table output joining rev_files + blob_edges
    let raw_table = Command::new(bin)
        .args([
            "--repo",
            dir.path().to_str().unwrap(),
            "query",
            "--raw",
            "SELECT rf.path, be.src_symbol, be.dst_symbol FROM rev_files rf JOIN blob_edges be USING(blob_oid) WHERE be.edge_kind='calls' ORDER BY be.src_symbol",
        ])
        .output()
        .unwrap();
    assert!(raw_table.status.success());
    let table_txt = String::from_utf8_lossy(&raw_table.stdout);
    assert!(table_txt.contains("src/lib.rs"));
    assert!(table_txt.contains("beta_entry"));
    assert!(table_txt.contains("alpha_core"));

    // Mutating SQL & PRAGMA mutations must all be rejected in read-only mode
    for bad_sql in [
        "DROP TABLE blob_symbols",
        "INSERT INTO parsed_blobs (blob_oid, language, had_errors) VALUES (X'00', 'rust', 0)",
        "UPDATE blob_symbols SET symbol_name = 'hacked'",
        "DELETE FROM blob_edges",
        "PRAGMA user_version = 99",
    ] {
        let bad = Command::new(bin)
            .args([
                "--repo",
                dir.path().to_str().unwrap(),
                "query",
                "--raw",
                bad_sql,
            ])
            .output()
            .unwrap();
        assert!(
            !bad.status.success(),
            "mutating SQL '{bad_sql}' should fail in --raw read-only mode"
        );
    }

    // Confirm blob_symbols remained intact after rejected writes
    let check_after = Command::new(bin)
        .args([
            "--repo",
            dir.path().to_str().unwrap(),
            "query",
            "--raw",
            "SELECT COUNT(*) AS cnt FROM blob_symbols",
            "--json",
        ])
        .output()
        .unwrap();
    assert!(check_after.status.success());
    let cnt_rows: Vec<Value> = serde_json::from_slice(&check_after.stdout).unwrap();
    assert!(cnt_rows[0]["cnt"].as_i64().unwrap() >= 2);
}

#[test]
fn init_ai_generates_skills_merges_mcp_and_updates_docs_idempotently() {
    let dir = init_repo();
    commit_file(dir.path(), "src/lib.rs", b"pub fn x() {}\n", "init");

    fs::write(
        dir.path().join(".mcp.json"),
        r#"{"mcpServers":{"existing":{"command":"foo","args":["--bar"]}}}"#,
    )
    .unwrap();
    fs::write(
        dir.path().join("AGENTS.md"),
        "# Custom Repo Instructions\n\nAlways run unit tests before committing.\n",
    )
    .unwrap();

    let bin = env!("CARGO_BIN_EXE_lattice");
    let out1 = Command::new(bin)
        .args(["--repo", dir.path().to_str().unwrap(), "init-ai", "--json"])
        .output()
        .expect("run lat init-ai");
    assert!(
        out1.status.success(),
        "lat init-ai failed: {}",
        String::from_utf8_lossy(&out1.stderr)
    );
    let rep1: Value = serde_json::from_slice(&out1.stdout).unwrap();
    assert!(rep1["actions"].as_array().unwrap().len() >= 10);

    for skill_rel in [
        ".agents/skills/lattice/SKILL.md",
        ".claude/skills/lattice/SKILL.md",
        ".cursor/skills/lattice/SKILL.md",
        ".github/skills/lattice/SKILL.md",
    ] {
        let content = fs::read_to_string(dir.path().join(skill_rel)).unwrap();
        assert!(content.starts_with("---\nname: lattice\n"));
        assert!(content.contains("lat query --raw"));
        assert!(content.contains("lat trace"));
        assert!(content.contains("lat map"));
        assert!(content.contains("lat status"));
    }

    for mcp_rel in [".mcp.json", ".cursor/mcp.json"] {
        let val: Value =
            serde_json::from_str(&fs::read_to_string(dir.path().join(mcp_rel)).unwrap()).unwrap();
        assert_eq!(val["mcpServers"]["lattice"]["command"], json!("lat"));
        assert_eq!(val["mcpServers"]["lattice"]["args"], json!(["mcp"]));
    }
    let root_mcp: Value =
        serde_json::from_str(&fs::read_to_string(dir.path().join(".mcp.json")).unwrap()).unwrap();
    assert_eq!(root_mcp["mcpServers"]["existing"]["command"], json!("foo"));
    assert_eq!(root_mcp["mcpServers"]["lattice"]["type"], json!("local"));

    let vscode_mcp: Value =
        serde_json::from_str(&fs::read_to_string(dir.path().join(".vscode/mcp.json")).unwrap())
            .unwrap();
    assert_eq!(vscode_mcp["servers"]["lattice"]["type"], json!("stdio"));
    assert_eq!(vscode_mcp["servers"]["lattice"]["command"], json!("lat"));
    assert_eq!(vscode_mcp["servers"]["lattice"]["args"], json!(["mcp"]));

    let copilot_md =
        fs::read_to_string(dir.path().join(".github/copilot-instructions.md")).unwrap();
    assert_eq!(
        copilot_md.matches("<!-- lattice-routing-rules -->").count(),
        1
    );

    let agents_md = fs::read_to_string(dir.path().join("AGENTS.md")).unwrap();
    assert!(agents_md.contains("Always run unit tests before committing."));
    assert_eq!(
        agents_md.matches("<!-- lattice-routing-rules -->").count(),
        1
    );
    assert!(dir.path().join("CLAUDE.md").exists());

    // Re-running init-ai must be strictly idempotent.
    let out2 = Command::new(bin)
        .args(["--repo", dir.path().to_str().unwrap(), "init-ai", "--json"])
        .output()
        .unwrap();
    assert!(out2.status.success());
    let rep2: Value = serde_json::from_slice(&out2.stdout).unwrap();
    for action in rep2["actions"].as_array().unwrap() {
        assert_eq!(
            action["status"],
            json!("unchanged"),
            "action {action:?} should be unchanged"
        );
    }
}

#[test]
fn version_and_status_reports_git_coverage_and_ping() {
    let bin = env!("CARGO_BIN_EXE_lattice");

    let ver_long = Command::new(bin).args(["--version"]).output().unwrap();
    assert!(ver_long.status.success());
    assert_eq!(
        String::from_utf8_lossy(&ver_long.stdout).trim(),
        "lattice 1.1.0"
    );

    let ver_short = Command::new(bin).args(["-V"]).output().unwrap();
    assert!(ver_short.status.success());
    assert_eq!(
        String::from_utf8_lossy(&ver_short.stdout).trim(),
        "lattice 1.1.0"
    );

    let dir = init_repo();
    commit_file(
        dir.path(),
        "src/lib.rs",
        br#"
pub fn compute_hash(v: i32) -> i32 { v + 42 }
pub fn entry_point(v: i32) -> i32 { compute_hash(v) }
"#,
        "init status repo",
    );

    // Cold `lat status --no-ping --json` auto-bootstraps `.lattice/index.db` + `.git/info/exclude` + HEAD AST
    let pre_status = Command::new(bin)
        .args([
            "--repo",
            dir.path().to_str().unwrap(),
            "status",
            "--no-ping",
            "--json",
        ])
        .env("LATTICE_NO_LOCAL_MODEL", "1")
        .env_remove("EMBEDDING_URL")
        .output()
        .unwrap();
    assert!(
        pre_status.status.success(),
        "pre status failed: {}",
        String::from_utf8_lossy(&pre_status.stderr)
    );
    let pre_json: Value = serde_json::from_slice(&pre_status.stdout).unwrap();
    assert_eq!(pre_json["db_exists"], json!(true));
    assert!(dir.path().join(".lattice/index.db").exists());
    assert_eq!(pre_json["git"]["exclude_configured"], json!(true));
    assert_eq!(pre_json["ping"]["status"], json!("skipped"));
    assert!(pre_json["total_files"].as_u64().unwrap() >= 1);
    assert!(pre_json["total_symbols"].as_u64().unwrap() >= 2);

    // Warm via `lat init` (with hooks) and verify `lat status --json`
    let init_out = Command::new(bin)
        .args(["--repo", dir.path().to_str().unwrap(), "init"])
        .env("LATTICE_NO_LOCAL_MODEL", "1")
        .env_remove("EMBEDDING_URL")
        .output()
        .unwrap();
    assert!(init_out.status.success());

    let post_status = Command::new(bin)
        .args(["--repo", dir.path().to_str().unwrap(), "status", "--json"])
        .env("LATTICE_NO_LOCAL_MODEL", "1")
        .env_remove("EMBEDDING_URL")
        .output()
        .unwrap();
    assert!(post_status.status.success());
    let sj: Value = serde_json::from_slice(&post_status.stdout).unwrap();
    assert_eq!(sj["db_exists"], json!(true));
    assert!(sj["db_size_bytes"].as_u64().unwrap() > 0);
    assert_eq!(sj["git"]["exclude_configured"], json!(true));
    let hooks = sj["git"]["hooks"].as_array().unwrap();
    assert!(hooks
        .iter()
        .any(|h| h["name"] == "post-commit" && h["status"] == "installed"));
    assert!(hooks
        .iter()
        .any(|h| h["name"] == "post-checkout" && h["status"] == "installed"));
    assert_eq!(sj["git"]["dirty_files"], json!(0));
    assert!(sj["total_symbols"].as_u64().unwrap() >= 2);
    assert!(sj["blob_edges"].as_u64().unwrap() >= 1);
    assert_eq!(sj["embedded_symbols"], sj["unique_symbols_for_embedding"]);
    assert!((sj["embedding_coverage_pct"].as_f64().unwrap() - 100.0).abs() < 0.01);
    assert_eq!(
        sj["embedding_backend"],
        json!("DeterministicFeatureHasherEmbedder")
    );
    assert_eq!(sj["ping"]["status"], json!("healthy"));
    let tips = sj["tips"].as_array().unwrap();
    assert!(
        !tips
            .iter()
            .any(|t| t.as_str().unwrap_or("").contains("0 symbols missing")),
        "unexpected 0-missing-embeddings tip: {tips:?}"
    );
}

#[test]
fn init_ai_copilot_generates_github_skills_instructions_and_vscode_mcp() {
    let dir = init_repo();
    commit_file(
        dir.path(),
        "src/lib.rs",
        b"pub fn copilot_ok() {}\n",
        "init",
    );

    fs::create_dir_all(dir.path().join(".vscode")).unwrap();
    fs::write(
        dir.path().join(".vscode/mcp.json"),
        r#"{"inputs":[{"id":"existing_token"}],"servers":{"other":{"type":"stdio","command":"other-mcp"}}}"#,
    )
    .unwrap();
    fs::create_dir_all(dir.path().join(".github")).unwrap();
    fs::write(
        dir.path().join(".github/copilot-instructions.md"),
        "# Existing Copilot Rules\n\nPrefer Result over unwrap.\n",
    )
    .unwrap();
    fs::write(
        dir.path().join(".github/mcp.json"),
        r#"{"mcpServers":{"gh":{"command":"gh-mcp","args":[]}}}"#,
    )
    .unwrap();

    let bin = env!("CARGO_BIN_EXE_lattice");
    let out = Command::new(bin)
        .args([
            "--repo",
            dir.path().to_str().unwrap(),
            "init-ai",
            "--tools",
            "copilot",
            "--json",
        ])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "copilot init-ai failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );

    // Must not create unrelated tool files when `--tools copilot` is passed
    assert!(!dir.path().join(".claude/skills/lattice/SKILL.md").exists());
    assert!(!dir.path().join(".cursor/mcp.json").exists());

    // `.github/skills/lattice/SKILL.md`
    let skill = fs::read_to_string(dir.path().join(".github/skills/lattice/SKILL.md")).unwrap();
    assert!(skill.starts_with("---\nname: lattice\n"));
    assert!(skill.contains("lat map"));
    assert!(skill.contains("lat trace"));

    // `.github/copilot-instructions.md` preserves user prose + injects single marker block
    let instr = fs::read_to_string(dir.path().join(".github/copilot-instructions.md")).unwrap();
    assert!(instr.contains("Prefer Result over unwrap."));
    assert_eq!(instr.matches("<!-- lattice-routing-rules -->").count(), 1);
    assert_eq!(instr.matches("<!-- /lattice-routing-rules -->").count(), 1);

    // `.vscode/mcp.json` preserves inputs and sibling servers while merging `servers.lattice`
    let vscode: Value =
        serde_json::from_str(&fs::read_to_string(dir.path().join(".vscode/mcp.json")).unwrap())
            .unwrap();
    assert_eq!(vscode["inputs"][0]["id"], json!("existing_token"));
    assert_eq!(vscode["servers"]["other"]["command"], json!("other-mcp"));
    assert_eq!(vscode["servers"]["lattice"]["type"], json!("stdio"));
    assert_eq!(vscode["servers"]["lattice"]["command"], json!("lat"));
    assert_eq!(vscode["servers"]["lattice"]["args"], json!(["mcp"]));

    // `.github/mcp.json` merged because it existed
    let gh_mcp: Value =
        serde_json::from_str(&fs::read_to_string(dir.path().join(".github/mcp.json")).unwrap())
            .unwrap();
    assert_eq!(gh_mcp["mcpServers"]["gh"]["command"], json!("gh-mcp"));
    assert_eq!(gh_mcp["mcpServers"]["lattice"]["type"], json!("local"));
    assert_eq!(gh_mcp["mcpServers"]["lattice"]["command"], json!("lat"));

    // Idempotent second run
    let out2 = Command::new(bin)
        .args([
            "--repo",
            dir.path().to_str().unwrap(),
            "init-ai",
            "--tools",
            "copilot",
            "--json",
        ])
        .output()
        .unwrap();
    assert!(out2.status.success());
    let rep2: Value = serde_json::from_slice(&out2.stdout).unwrap();
    for action in rep2["actions"].as_array().unwrap() {
        assert_eq!(action["status"], json!("unchanged"));
    }
}

#[test]
fn universal_worktree_overlay_without_db_pollution() {
    let dir = init_repo();
    commit_file(
        dir.path(),
        "src/lib.rs",
        br#"
pub fn committed_helper() -> i32 { 1 }
pub fn stable_api() -> i32 { committed_helper() }
"#,
        "base commit",
    );

    let bin = env!("CARGO_BIN_EXE_lattice");
    let init_out = Command::new(bin)
        .args(["--repo", dir.path().to_str().unwrap(), "init", "--no-hooks"])
        .env("LATTICE_NO_LOCAL_MODEL", "1")
        .env_remove("EMBEDDING_URL")
        .output()
        .unwrap();
    assert!(init_out.status.success());

    let db_path = dir.path().join(".lattice/index.db");
    let count_blobs = || -> i64 {
        let out = Command::new(bin)
            .args([
                "--repo",
                dir.path().to_str().unwrap(),
                "query",
                "--raw",
                "SELECT COUNT(*) AS cnt FROM parsed_blobs",
                "--no-worktree",
                "--json",
            ])
            .output()
            .unwrap();
        assert!(out.status.success());
        let rows: Vec<Value> = serde_json::from_slice(&out.stdout).unwrap();
        rows[0]["cnt"].as_i64().unwrap()
    };
    let baseline_blobs = count_blobs();
    assert!(db_path.exists());

    // Edit tracked file + create brand-new untracked file (both uncommitted)
    fs::write(
        dir.path().join("src/lib.rs"),
        br#"
pub fn committed_helper() -> i32 { 2 }
pub fn dirty_modified_logic() -> i32 { committed_helper() + 10 }
"#,
    )
    .unwrap();
    fs::write(
        dir.path().join("src/untracked_mod.rs"),
        br#"
pub fn brand_new_untracked_fn() -> i32 { crate::committed_helper() + 99 }
"#,
    )
    .unwrap();

    // 1. Default `lat drift` (no args) automatically inspects HEAD..WORKTREE when dirty
    let drift_out = Command::new(bin)
        .args(["--repo", dir.path().to_str().unwrap(), "drift", "--json"])
        .output()
        .unwrap();
    assert!(
        drift_out.status.success(),
        "auto-worktree drift failed: {}",
        String::from_utf8_lossy(&drift_out.stderr)
    );
    let drift_json: Value = serde_json::from_slice(&drift_out.stdout).unwrap();
    assert_eq!(drift_json["rev_a"], json!("HEAD"));
    assert_eq!(drift_json["rev_b"], json!("WORKTREE"));
    let entries = drift_json["entries"].as_array().unwrap();
    assert!(entries
        .iter()
        .any(|e| e["symbol_name"] == "dirty_modified_logic"));
    assert!(entries
        .iter()
        .any(|e| e["symbol_name"] == "brand_new_untracked_fn"));

    // 2. Default `lat query` sees dirty/untracked symbols while `--no-worktree` ignores them
    let q_wt = Command::new(bin)
        .args([
            "--repo",
            dir.path().to_str().unwrap(),
            "query",
            "brand_new_untracked_fn",
            "--json",
        ])
        .env("LATTICE_NO_LOCAL_MODEL", "1")
        .env_remove("EMBEDDING_URL")
        .output()
        .unwrap();
    assert!(q_wt.status.success());
    let q_wt_json: Value = serde_json::from_slice(&q_wt.stdout).unwrap();
    assert!(q_wt_json["results"]
        .as_array()
        .unwrap()
        .iter()
        .any(|r| r["symbol_name"] == "brand_new_untracked_fn"));

    let q_clean = Command::new(bin)
        .args([
            "--repo",
            dir.path().to_str().unwrap(),
            "query",
            "brand_new_untracked_fn",
            "--no-worktree",
            "--json",
        ])
        .env("LATTICE_NO_LOCAL_MODEL", "1")
        .env_remove("EMBEDDING_URL")
        .output()
        .unwrap();
    assert!(q_clean.status.success());
    let q_clean_json: Value = serde_json::from_slice(&q_clean.stdout).unwrap();
    assert!(!q_clean_json["results"]
        .as_array()
        .unwrap()
        .iter()
        .any(|r| r["symbol_name"] == "brand_new_untracked_fn"));

    // 3. `lat trace` and `lat query --raw` with worktree overlay see untracked file
    let tr_wt = Command::new(bin)
        .args([
            "--repo",
            dir.path().to_str().unwrap(),
            "trace",
            "brand_new_untracked_fn",
            "--json",
        ])
        .output()
        .unwrap();
    assert!(tr_wt.status.success());
    let tr_json: Value = serde_json::from_slice(&tr_wt.stdout).unwrap();
    assert!(tr_json["downstream_callees"]
        .as_array()
        .unwrap()
        .iter()
        .any(|e| e["symbol_name"] == "committed_helper"));

    let raw_wt = Command::new(bin)
        .args([
            "--repo",
            dir.path().to_str().unwrap(),
            "query",
            "--raw",
            "SELECT path FROM rev_files ORDER BY path",
            "--worktree",
            "--json",
        ])
        .output()
        .unwrap();
    assert!(raw_wt.status.success());
    let raw_rows: Vec<Value> = serde_json::from_slice(&raw_wt.stdout).unwrap();
    assert!(raw_rows.iter().any(|r| r["path"] == "src/untracked_mod.rs"));

    // 4. SQLite `parsed_blobs` count must NOT grow from dirty/untracked overlay queries
    assert_eq!(count_blobs(), baseline_blobs);
}

#[test]
fn map_and_unified_trace_radial_path_filters_and_inline_source() {
    let dir = init_repo();
    commit_file(
        dir.path(),
        "src/api/handler.rs",
        br#"
use crate::core::auth::verify_session;

pub fn handle_request(token: &str) -> bool {
    verify_session(token)
}
"#,
        "add api",
    );
    commit_file(
        dir.path(),
        "src/core/auth.rs",
        br#"
use crate::db::store::load_user_row;

pub fn verify_session(token: &str) -> bool {
    load_user_row(token) > 0
}
"#,
        "add auth",
    );
    commit_file(
        dir.path(),
        "src/db/store.rs",
        br#"
pub fn load_user_row(key: &str) -> i32 {
    key.len() as i32
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn test_load_user_row() {
        assert_eq!(load_user_row("abc"), 3);
    }
}
"#,
        "add store",
    );

    let bin = env!("CARGO_BIN_EXE_lattice");
    let init_out = Command::new(bin)
        .args(["--repo", dir.path().to_str().unwrap(), "init", "--no-hooks"])
        .env("LATTICE_NO_LOCAL_MODEL", "1")
        .env_remove("EMBEDDING_URL")
        .output()
        .unwrap();
    assert!(init_out.status.success());

    // 1. `lat map --json` summarizes modules, entrypoints, hub symbols, untested symbols
    let map_out = Command::new(bin)
        .args(["--repo", dir.path().to_str().unwrap(), "map", "--json"])
        .output()
        .unwrap();
    assert!(
        map_out.status.success(),
        "lat map failed: {}",
        String::from_utf8_lossy(&map_out.stderr)
    );
    let mj: Value = serde_json::from_slice(&map_out.stdout).unwrap();
    assert_eq!(mj["total_files"], json!(3));
    assert!(mj["total_symbols"].as_u64().unwrap() >= 4);
    assert!(!mj["top_modules"].as_array().unwrap().is_empty());
    assert!(mj["entrypoints"]
        .as_array()
        .unwrap()
        .iter()
        .any(|e| e["symbol_name"] == "handle_request"));

    // 2. 2-arg `lat trace handle_request load_user_row --include-source --json` finds shortest path with source
    let path_out = Command::new(bin)
        .args([
            "--repo",
            dir.path().to_str().unwrap(),
            "trace",
            "handle_request",
            "load_user_row",
            "--include-source",
            "--max-tokens",
            "2000",
            "--json",
        ])
        .output()
        .unwrap();
    assert!(
        path_out.status.success(),
        "lat trace path failed: {}",
        String::from_utf8_lossy(&path_out.stderr)
    );
    let pj: Value = serde_json::from_slice(&path_out.stdout).unwrap();
    assert_eq!(pj["found"], json!(true));
    assert_eq!(pj["hop_count"], json!(2));
    let hops = pj["hops"].as_array().unwrap();
    assert_eq!(hops[0]["from_symbol"], json!("handle_request"));
    assert_eq!(hops[0]["to_symbol"], json!("verify_session"));
    assert_eq!(hops[1]["from_symbol"], json!("verify_session"));
    assert_eq!(hops[1]["to_symbol"], json!("load_user_row"));
    assert!(hops[0]["from_source"]
        .as_str()
        .unwrap()
        .contains("verify_session"));
    assert!(pj["source_tokens_used"].as_u64().unwrap() > 0);

    // 3. `lat query --path src/core --kind function --include-source --max-tokens 1500 --json`
    let q_filt = Command::new(bin)
        .args([
            "--repo",
            dir.path().to_str().unwrap(),
            "query",
            "verify",
            "--path",
            "src/core",
            "--kind",
            "function",
            "--include-source",
            "--max-tokens",
            "1500",
            "--json",
        ])
        .env("LATTICE_NO_LOCAL_MODEL", "1")
        .env_remove("EMBEDDING_URL")
        .output()
        .unwrap();
    assert!(q_filt.status.success());
    let qfj: Value = serde_json::from_slice(&q_filt.stdout).unwrap();
    let res = qfj["results"].as_array().unwrap();
    assert_eq!(res.len(), 1);
    assert_eq!(res[0]["symbol_name"], json!("verify_session"));
    assert_eq!(res[0]["path"], json!("src/core/auth.rs"));
    assert!(res[0]["source"].as_str().unwrap().contains("load_user_row"));
}

#[test]
fn query_raw_and_mcp_sql_worktree_overlay_without_db_pollution() {
    use std::io::{BufRead, BufReader, Write};
    use std::process::Stdio;

    let dir = init_repo();
    commit_file(
        dir.path(),
        "src/lib.rs",
        br#"
pub fn committed_fn(x: i32) -> i32 { x + 1 }
"#,
        "init",
    );

    let bin = env!("CARGO_BIN_EXE_lattice");
    let init_out = Command::new(bin)
        .args(["--repo", dir.path().to_str().unwrap(), "init", "--no-hooks"])
        .env("LATTICE_NO_LOCAL_MODEL", "1")
        .env_remove("EMBEDDING_URL")
        .output()
        .unwrap();
    assert!(init_out.status.success());

    let db_path = dir.path().join(".lattice").join("index.db");
    let count_parsed_blobs = || -> i64 {
        let out = Command::new(bin)
            .args([
                "--repo",
                dir.path().to_str().unwrap(),
                "query",
                "--raw",
                "SELECT COUNT(*) AS cnt FROM parsed_blobs",
                "--json",
            ])
            .output()
            .unwrap();
        assert!(out.status.success());
        let rows: Vec<Value> = serde_json::from_slice(&out.stdout).unwrap();
        rows[0]["cnt"].as_i64().unwrap()
    };
    let initial_parsed_count = count_parsed_blobs();

    // Modify committed src/lib.rs AND add an untracked src/new_dirty.rs without committing
    std::fs::write(
        dir.path().join("src/lib.rs"),
        br#"
pub fn committed_fn(x: i32) -> i32 { x + 1 }
pub fn dirty_modified_fn(x: i32) -> i32 { committed_fn(x) + 10 }
"#,
    )
    .unwrap();
    std::fs::write(
        dir.path().join("src/new_dirty.rs"),
        br#"
pub fn dirty_untracked_fn(x: i32) -> i32 { crate::dirty_modified_fn(x) }
"#,
    )
    .unwrap();

    // 1. Default `lat query --raw` sees both dirty modified and untracked symbols/edges via v_symbols/v_edges
    let syms_out = Command::new(bin)
        .args([
            "--repo",
            dir.path().to_str().unwrap(),
            "query",
            "--raw",
            "SELECT path, symbol_name FROM v_symbols ORDER BY path, start_line",
            "--json",
        ])
        .output()
        .unwrap();
    assert!(
        syms_out.status.success(),
        "raw SQL v_symbols failed: {}",
        String::from_utf8_lossy(&syms_out.stderr)
    );
    let sym_rows: Vec<Value> = serde_json::from_slice(&syms_out.stdout).unwrap();
    assert!(
        sym_rows
            .iter()
            .any(|r| r["path"] == "src/lib.rs" && r["symbol_name"] == "dirty_modified_fn"),
        "expected dirty_modified_fn in v_symbols: {sym_rows:?}"
    );
    assert!(
        sym_rows
            .iter()
            .any(|r| r["path"] == "src/new_dirty.rs" && r["symbol_name"] == "dirty_untracked_fn"),
        "expected dirty_untracked_fn in v_symbols: {sym_rows:?}"
    );

    let edges_out = Command::new(bin)
        .args([
            "--repo",
            dir.path().to_str().unwrap(),
            "query",
            "--raw",
            "SELECT path, src_symbol, dst_symbol FROM v_edges WHERE edge_kind='calls'",
            "--json",
        ])
        .output()
        .unwrap();
    assert!(edges_out.status.success());
    let edge_rows: Vec<Value> = serde_json::from_slice(&edges_out.stdout).unwrap();
    assert!(
        edge_rows.iter().any(|r| r["path"] == "src/new_dirty.rs"
            && r["src_symbol"] == "dirty_untracked_fn"
            && r["dst_symbol"] == "dirty_modified_fn"),
        "expected dirty call edge in v_edges: {edge_rows:?}"
    );

    // 2. `--no-worktree` excludes uncommitted symbols
    let no_wt_out = Command::new(bin)
        .args([
            "--repo",
            dir.path().to_str().unwrap(),
            "query",
            "--raw",
            "SELECT path, symbol_name FROM v_symbols",
            "--no-worktree",
            "--json",
        ])
        .output()
        .unwrap();
    assert!(no_wt_out.status.success());
    let no_wt_rows: Vec<Value> = serde_json::from_slice(&no_wt_out.stdout).unwrap();
    assert!(!no_wt_rows
        .iter()
        .any(|r| r["symbol_name"] == "dirty_modified_fn"));
    assert!(!no_wt_rows
        .iter()
        .any(|r| r["symbol_name"] == "dirty_untracked_fn"));

    // 3. MCP `query_structural_sql` sees dirty symbols, supports max_rows truncation, and rejects writes
    let mut child = Command::new(bin)
        .args(["--repo", dir.path().to_str().unwrap(), "mcp"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    {
        let mut stdin = child.stdin.take().unwrap();
        for req in [
            json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {
                    "name": "query_structural_sql",
                    "arguments": {
                        "sql": "SELECT path, symbol_name FROM v_symbols ORDER BY path, start_line",
                        "max_rows": 2
                    }
                }
            }),
            json!({
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {
                    "name": "query_structural_sql",
                    "arguments": {
                        "sql": "DELETE FROM blob_symbols"
                    }
                }
            }),
        ] {
            writeln!(stdin, "{req}").unwrap();
        }
    }
    let stdout = child.stdout.take().unwrap();
    let resps: Vec<Value> = BufReader::new(stdout)
        .lines()
        .map(|l| serde_json::from_str(&l.unwrap()).unwrap())
        .collect();
    assert!(child.wait().unwrap().success());
    assert_eq!(resps.len(), 2);

    assert_eq!(resps[0]["result"]["isError"], json!(false));
    let sql_payload: Value =
        serde_json::from_str(resps[0]["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(sql_payload["row_count"], json!(2));
    assert_eq!(sql_payload["truncated"], json!(true));

    assert_eq!(resps[1]["result"]["isError"], json!(true));

    // 4. Verify zero DB pollution from dirty worktree queries
    assert!(db_path.exists());
    assert_eq!(count_parsed_blobs(), initial_parsed_count);
}

#[test]
fn map_two_hop_test_coverage_and_excludes_test_script_noise() {
    let dir = init_repo();
    commit_file(
        dir.path(),
        "src/core.rs",
        br#"
pub fn core_engine(x: i32) -> i32 {
    let a = x + 1;
    let b = a * 2;
    let c = b + 3;
    let d = c * 4;
    d - 5
}
"#,
        "add core",
    );
    commit_file(
        dir.path(),
        "src/service.rs",
        br#"
use crate::core::core_engine;

pub fn run_service(x: i32) -> i32 {
    core_engine(x)
}
"#,
        "add service",
    );
    commit_file(
        dir.path(),
        "tests/app_test.rs",
        br#"
use crate::service::run_service;

fn setup_env() -> i32 { 1 }

#[test]
fn test_service() {
    let a = setup_env();
    let b = setup_env();
    let c = setup_env();
    let d = setup_env();
    let e = setup_env();
    assert_eq!(run_service(a + b + c + d + e), 21);
}
"#,
        "add tests",
    );
    commit_file(
        dir.path(),
        "scripts/bench.py",
        br#"
def run_cmd(x):
    return x + 1

def main():
    total = 0
    total += run_cmd(1)
    total += run_cmd(2)
    total += run_cmd(3)
    total += run_cmd(4)
    total += run_cmd(5)
    return total
"#,
        "add script",
    );

    let bin = env!("CARGO_BIN_EXE_lattice");
    let map_default = Command::new(bin)
        .args(["--repo", dir.path().to_str().unwrap(), "map", "--json"])
        .output()
        .unwrap();
    assert!(map_default.status.success());
    let mj: Value = serde_json::from_slice(&map_default.stdout).unwrap();

    // `core_engine` is covered at hop 2 (`test_service` -> `run_service` -> `core_engine`)
    assert!(
        !mj["largest_untested"]
            .as_array()
            .unwrap()
            .iter()
            .any(|u| u["symbol_name"] == "core_engine"),
        "core_engine should be marked covered at 2 hops: {:?}",
        mj["largest_untested"]
    );

    // Default `hub_symbols` and `entrypoints` exclude test helpers and scripts/
    let hubs = mj["hub_symbols"].as_array().unwrap();
    assert!(!hubs.iter().any(|h| h["symbol_name"] == "setup_env"));
    assert!(!hubs.iter().any(|h| h["symbol_name"] == "run_cmd"));
    let entries = mj["entrypoints"].as_array().unwrap();
    assert!(!entries.iter().any(|e| e["path"] == "scripts/bench.py"));

    // `--include-tests` surfaces test helpers and scripts/
    let map_inc = Command::new(bin)
        .args([
            "--repo",
            dir.path().to_str().unwrap(),
            "map",
            "--include-tests",
            "--json",
        ])
        .output()
        .unwrap();
    assert!(map_inc.status.success());
    let mij: Value = serde_json::from_slice(&map_inc.stdout).unwrap();
    assert!(
        mij["hub_symbols"]
            .as_array()
            .unwrap()
            .iter()
            .any(|h| h["symbol_name"] == "setup_env" || h["symbol_name"] == "run_cmd"),
        "expected test/script hubs when --include-tests is set: {:?}",
        mij["hub_symbols"]
    );
    assert!(mij["entrypoints"]
        .as_array()
        .unwrap()
        .iter()
        .any(|e| e["path"] == "scripts/bench.py"));
}

#[test]
fn trace_ignores_stdlib_and_unimported_bare_method_collisions() {
    let dir = init_repo();
    commit_file(
        dir.path(),
        "src/slab.rs",
        br#"
pub struct MySlab;

impl MySlab {
    pub fn contains_key(&self, k: &str) -> bool {
        !k.is_empty()
    }

    pub fn lookup_custom(&self) -> i32 {
        1
    }
}
"#,
        "add slab",
    );
    commit_file(
        dir.path(),
        "src/other.rs",
        br#"
use std::collections::HashMap;

pub struct LocalBag;
impl LocalBag {
    pub fn lookup_custom(&self) -> i32 { 2 }
}

pub fn check_map(m: &HashMap<String, i32>, x: &LocalBag) -> i32 {
    if m.contains_key("a") {
        x.lookup_custom()
    } else {
        0
    }
}
"#,
        "add other without importing slab",
    );

    let bin = env!("CARGO_BIN_EXE_lattice");

    let trace_check = Command::new(bin)
        .args([
            "--repo",
            dir.path().to_str().unwrap(),
            "trace",
            "check_map",
            "--hops",
            "1",
            "--json",
        ])
        .output()
        .unwrap();
    assert!(trace_check.status.success());
    let cj: Value = serde_json::from_slice(&trace_check.stdout).unwrap();
    let callees = cj["downstream_callees"].as_array().unwrap();
    assert!(
        !callees
            .iter()
            .any(|c| c["symbol_name"] == "MySlab::contains_key"),
        "HashMap::contains_key must not link to MySlab::contains_key: {callees:?}"
    );
    assert!(
        !callees
            .iter()
            .any(|c| c["symbol_name"] == "MySlab::lookup_custom"),
        "unimported cross-file MySlab::lookup_custom must be below min_confidence=0.7: {callees:?}"
    );

    // Lowering `--min-confidence 0.4` still surfaces the downgraded 0.45 candidate on `MySlab::lookup_custom`
    let trace_low = Command::new(bin)
        .args([
            "--repo",
            dir.path().to_str().unwrap(),
            "trace",
            "MySlab::lookup_custom",
            "--hops",
            "1",
            "--min-confidence",
            "0.4",
            "--json",
        ])
        .output()
        .unwrap();
    assert!(trace_low.status.success());
    let lj: Value = serde_json::from_slice(&trace_low.stdout).unwrap();
    assert!(
        lj["upstream_callers"]
            .as_array()
            .unwrap()
            .iter()
            .any(|u| u["symbol_name"] == "check_map" && u["confidence"].as_f64().unwrap() < 0.5),
        "expected downgraded 0.45 collision candidate at min_confidence=0.4: {:?}",
        lj["upstream_callers"]
    );
}

#[test]
fn init_ai_always_on_and_strict_generate_rules_and_merge_claude_hooks() {
    let dir = init_repo();
    commit_file(dir.path(), "src/lib.rs", b"pub fn x() {}\n", "init");
    fs::create_dir_all(dir.path().join(".claude")).unwrap();
    fs::write(
        dir.path().join(".claude/settings.json"),
        r#"{"permissions":{"allow":["Bash(ls)"]},"hooks":{"UserPromptSubmit":[{"hooks":[{"type":"command","command":"echo hi"}]}]}}"#,
    )
    .unwrap();

    let bin = env!("CARGO_BIN_EXE_lattice");
    let run = |flag: &str| {
        let out = Command::new(bin)
            .args([
                "--repo",
                dir.path().to_str().unwrap(),
                "init-ai",
                flag,
                "--json",
            ])
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
    };

    run("--always-on");
    let mdc = fs::read_to_string(dir.path().join(".cursor/rules/lattice.mdc")).unwrap();
    assert!(mdc.contains("alwaysApply: true"));
    let ins = fs::read_to_string(
        dir.path()
            .join(".github/instructions/lattice.instructions.md"),
    )
    .unwrap();
    assert!(ins.contains("applyTo: \"**\""));
    let agents = fs::read_to_string(dir.path().join("CLAUDE.md")).unwrap();
    assert!(agents.contains("MANDATORY: Always query"));
    let settings_text = fs::read_to_string(dir.path().join(".claude/settings.json")).unwrap();
    let settings: Value = serde_json::from_str(&settings_text).unwrap();
    assert_eq!(settings["permissions"]["allow"][0], "Bash(ls)");
    assert_eq!(
        settings["hooks"]["UserPromptSubmit"]
            .as_array()
            .unwrap()
            .len(),
        2
    );
    assert!(settings["hooks"].get("PreToolUse").is_none());

    // Idempotent re-run.
    run("--always-on");
    let again = fs::read_to_string(dir.path().join(".claude/settings.json")).unwrap();
    assert_eq!(settings_text, again);

    run("--strict");
    let strict: Value = serde_json::from_str(
        &fs::read_to_string(dir.path().join(".claude/settings.json")).unwrap(),
    )
    .unwrap();
    let pre = &strict["hooks"]["PreToolUse"][0];
    assert_eq!(pre["matcher"], "Grep|Glob");
    assert_eq!(pre["hooks"][0]["command"], "lat hook pre-tool-use");
    assert_eq!(strict["permissions"]["allow"][0], "Bash(ls)");
    assert_eq!(
        strict["hooks"]["UserPromptSubmit"]
            .as_array()
            .unwrap()
            .len(),
        2
    );
}

#[test]
fn hook_pre_tool_use_denies_grep_until_lat_runs() {
    let dir = init_repo();
    commit_file(dir.path(), "src/lib.rs", b"pub fn x() {}\n", "init");
    fs::create_dir_all(dir.path().join(".lattice")).unwrap();
    fs::write(dir.path().join(".lattice/index.db"), b"").unwrap();
    let bin = env!("CARGO_BIN_EXE_lattice");
    let pid = format!("{}", 900_000 + std::process::id() % 50_000);

    let hook = |event: &str, tool: &str| -> String {
        let mut child = Command::new(bin)
            .args(["--repo", dir.path().to_str().unwrap(), "hook", event])
            .env("LATTICE_SESSION_PID", &pid)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        let payload = json!({"tool_name": tool, "tool_input": {}, "cwd": dir.path()});
        child
            .stdin
            .take()
            .unwrap()
            .write_all(payload.to_string().as_bytes())
            .unwrap();
        let out = child.wait_with_output().unwrap();
        assert!(out.status.success());
        String::from_utf8_lossy(&out.stdout).to_string()
    };

    let prompt = hook("prompt-submit", "");
    assert!(prompt.contains("additionalContext"));

    let denied = hook("pre-tool-use", "Grep");
    let v: Value = serde_json::from_str(denied.trim()).unwrap();
    assert_eq!(v["hookSpecificOutput"]["permissionDecision"], "deny");
    assert!(hook("pre-tool-use", "Read").trim().is_empty());

    let map = Command::new(bin)
        .args(["--repo", dir.path().to_str().unwrap(), "map", "--json"])
        .env("LATTICE_SESSION_PID", &pid)
        .output()
        .unwrap();
    assert!(
        map.status.success(),
        "{}",
        String::from_utf8_lossy(&map.stderr)
    );
    assert!(hook("pre-tool-use", "Grep").trim().is_empty());
    assert!(hook("pre-tool-use", "Glob").trim().is_empty());
}

fn canonical_skill_has_models_note() -> bool {
    lattice::init_ai::canonical_skill_markdown().contains("Models & BYOEmbeddings")
}

#[test]
fn model_alias_embeddinggemma2_and_flexible_hf_target_parsing() {
    use lattice::llama_embed::PoolingStrategy;
    use lattice::model_registry::{parse_hf_install_target, DEFAULT_MODEL_ALIAS};

    assert_eq!(DEFAULT_MODEL_ALIAS, "embeddinggemma-2");
    let def = parse_hf_install_target("embeddinggemma-2", None).unwrap();
    assert_eq!(def.repo_id, "unsloth/embeddinggemma-2-GGUF");
    assert_eq!(
        def.gguf_file.as_deref(),
        Some("embeddinggemma-2-UD-Q4_K_XL.gguf")
    );
    assert_eq!(def.alias_pooling, Some(PoolingStrategy::Mean));
    assert_eq!(def.alias_dims, Some(256));

    assert!(parse_hf_install_target("bge-small", None).is_err());
    assert!(parse_hf_install_target("jina-code", None).is_err());

    let combined = parse_hf_install_target(
        "unsloth/embeddinggemma-2-GGUF/embeddinggemma-2-UD-Q4_K_XL.gguf",
        None,
    )
    .unwrap();
    assert_eq!(combined.repo_id, "unsloth/embeddinggemma-2-GGUF");
    assert_eq!(
        combined.gguf_file.as_deref(),
        Some("embeddinggemma-2-UD-Q4_K_XL.gguf")
    );

    let separate = parse_hf_install_target(
        "unsloth/embeddinggemma-2-GGUF",
        Some("embeddinggemma-2-UD-Q4_K_XL.gguf"),
    )
    .unwrap();
    assert_eq!(separate.repo_id, "unsloth/embeddinggemma-2-GGUF");
    assert_eq!(
        separate.gguf_file.as_deref(),
        Some("embeddinggemma-2-UD-Q4_K_XL.gguf")
    );

    assert!(
        parse_hf_install_target("unsloth/embeddinggemma-2-GGUF/a.gguf", Some("b.gguf")).is_err()
    );

    // Verify CLI rejects removed aliases offline too
    let bin = env!("CARGO_BIN_EXE_lattice");
    let models_dir = TempDir::new().unwrap();
    let bad_alias = Command::new(bin)
        .args(["model", "install", "bge-small"])
        .env("LATTICE_MODELS_DIR", models_dir.path())
        .output()
        .unwrap();
    assert!(!bad_alias.status.success());
}

#[test]
fn cold_auto_bootstrap_and_setup_model_none() {
    let bin = env!("CARGO_BIN_EXE_lattice");

    // 1. Cold `lat query` auto-bootstraps `.lattice/index.db` + exclude + HEAD symbols/edges
    let dir1 = init_repo();
    commit_file(
        dir1.path(),
        "src/lib.rs",
        b"pub fn leaf_fn() -> i32 { 7 }\npub fn caller_fn() -> i32 { leaf_fn() }\n",
        "init",
    );
    assert!(!dir1.path().join(".lattice").exists());

    let q_out = Command::new(bin)
        .args([
            "--repo",
            dir1.path().to_str().unwrap(),
            "query",
            "caller_fn",
            "--json",
        ])
        .env("LATTICE_NO_LOCAL_MODEL", "1")
        .env_remove("EMBEDDING_URL")
        .output()
        .unwrap();
    assert!(
        q_out.status.success(),
        "{}",
        String::from_utf8_lossy(&q_out.stderr)
    );
    assert!(dir1.path().join(".lattice/index.db").exists());
    let q_json: Value = serde_json::from_slice(&q_out.stdout).unwrap();
    assert!(q_json["total_symbols"].as_u64().unwrap() >= 2);

    // 2. Cold `lat mcp` auto-bootstraps `.lattice/index.db` and serves `query_structural_sql`
    let dir2 = init_repo();
    commit_file(
        dir2.path(),
        "src/app.py",
        b"def greet(name):\n    return f'hi {name}'\n",
        "init",
    );
    assert!(!dir2.path().join(".lattice").exists());
    let mut child = Command::new(bin)
        .args(["--repo", dir2.path().to_str().unwrap(), "mcp"])
        .env("LATTICE_NO_LOCAL_MODEL", "1")
        .env_remove("EMBEDDING_URL")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    {
        let stdin = child.stdin.as_mut().unwrap();
        writeln!(
            stdin,
            "{}",
            json!({"jsonrpc":"2.0","id":1,"method":"initialize","params":{}})
        )
        .unwrap();
        writeln!(
            stdin,
            "{}",
            json!({
                "jsonrpc":"2.0",
                "id":2,
                "method":"tools/call",
                "params":{
                    "name":"query_structural_sql",
                    "arguments":{"sql":"SELECT symbol_name FROM v_symbols ORDER BY start_line"}
                }
            })
        )
        .unwrap();
    }
    let mcp_out = child.wait_with_output().unwrap();
    assert!(mcp_out.status.success());
    assert!(dir2.path().join(".lattice/index.db").exists());
    let stdout_str = String::from_utf8_lossy(&mcp_out.stdout);
    assert!(stdout_str.contains("greet"));

    // 3. `lat setup --model none --no-hooks --json`
    let dir3 = init_repo();
    commit_file(
        dir3.path(),
        "src/lib.rs",
        b"pub fn setup_probe() -> i32 { 42 }\n",
        "init",
    );
    let setup_out = Command::new(bin)
        .args([
            "--repo",
            dir3.path().to_str().unwrap(),
            "setup",
            "--model",
            "none",
            "--no-hooks",
            "--json",
        ])
        .env("LATTICE_NO_LOCAL_MODEL", "1")
        .env_remove("EMBEDDING_URL")
        .output()
        .unwrap();
    assert!(
        setup_out.status.success(),
        "{}",
        String::from_utf8_lossy(&setup_out.stderr)
    );
    let sj: Value = serde_json::from_slice(&setup_out.stdout).unwrap();
    assert_eq!(sj["model_action"], "skipped");
    assert_eq!(sj["init"]["hooks_installed"], false);
    assert!(!sj["init_ai"]["actions"].as_array().unwrap().is_empty());
    assert_eq!(sj["status"]["db_exists"], true);
    assert!(dir3.path().join(".agents/skills/lattice/SKILL.md").exists());
}

#[cfg(feature = "all-languages")]
#[test]
fn default_build_supports_all_25_languages_including_ts_go_java_csharp_rust_python() {
    let bin = env!("CARGO_BIN_EXE_lattice");
    let langs_out = Command::new(bin).args(["languages", "--json"]).output().unwrap();
    assert!(langs_out.status.success());
    let lj: Value = serde_json::from_slice(&langs_out.stdout).unwrap();
    assert_eq!(lj["mode"], "all-languages");
    assert_eq!(lj["count"], 25);

    let dir = init_repo();
    commit_file(dir.path(), "src/a.rs", b"pub fn rust_fn() -> i32 { 1 }\n", "rs");
    commit_file(dir.path(), "src/b.py", b"def py_fn():\n    return 2\n", "py");
    commit_file(
        dir.path(),
        "src/c.ts",
        b"export function ts_fn(): number { return 3; }\n",
        "ts",
    );
    commit_file(
        dir.path(),
        "src/d.go",
        b"package main\nfunc goFn() int { return 4 }\n",
        "go",
    );
    commit_file(
        dir.path(),
        "src/E.java",
        b"class E { int javaFn() { return 5; } }\n",
        "java",
    );
    commit_file(
        dir.path(),
        "src/F.cs",
        b"class F { int CsharpFn() { return 6; } }\n",
        "cs",
    );

    let map_out = Command::new(bin)
        .args(["--repo", dir.path().to_str().unwrap(), "map", "--json"])
        .output()
        .unwrap();
    assert!(map_out.status.success());
    let mj: Value = serde_json::from_slice(&map_out.stdout).unwrap();
    assert_eq!(mj["total_files"], 6);
    for lang in ["rust", "python", "typescript", "go", "java", "csharp"] {
        assert!(
            mj["languages"].get(lang).is_some(),
            "missing language {lang} in {}",
            mj["languages"]
        );
    }
}

#[test]
fn mcp_fused_1hop_trace_sql_ddl_token_budget_caller_cap_and_source_trimming() {
    let dir = init_repo();
    let mut lib_body = String::from(
        "pub mod callers;\n/// Validates token integrity.\npub fn validate_core_token(x: i32) -> i32 {\n",
    );
    for i in 0..75 {
        lib_body.push_str(&format!("    let step_{i} = x + {i};\n"));
    }
    lib_body.push_str(
        "    step_74\n}\n\n\
         #[cfg(test)]\nmod tests {\n    use super::*;\n    #[test]\n    fn test_validate_core() { assert_eq!(validate_core_token(1), 75); }\n}\n",
    );
    commit_file(dir.path(), "src/lib.rs", lib_body.as_bytes(), "init lib");

    // Add 18 committed clean callers in src/callers.rs so caller_limit=15 truncates,
    // and give caller_05 high fan-in so centrality ranks it right after the dirty caller.
    let mut callers_body = String::from("use crate::validate_core_token;\n\n");
    for i in 0..18 {
        callers_body.push_str(&format!(
            "pub fn caller_{i:02}(x: i32) -> i32 {{ validate_core_token(x) + {i} }}\n"
        ));
    }
    callers_body.push_str(
        "pub fn hub_invoker_a() -> i32 { caller_05(1) + caller_05(2) }\n\
         pub fn hub_invoker_b() -> i32 { caller_05(3) }\n",
    );
    commit_file(
        dir.path(),
        "src/callers.rs",
        callers_body.as_bytes(),
        "init callers",
    );

    // Modify validate_core_token in src/lib.rs and add a dirty caller in untracked src/dirty_mod.rs
    let dirty_lib = lib_body.replace("step_74", "step_74 + 1");
    fs::write(dir.path().join("src/lib.rs"), dirty_lib).unwrap();
    fs::write(
        dir.path().join("src/dirty_mod.rs"),
        b"use crate::validate_core_token;\npub fn dirty_caller(x: i32) -> i32 { validate_core_token(x) }\n",
    )
    .unwrap();

    let bin = env!("CARGO_BIN_EXE_lattice");
    let mut child = Command::new(bin)
        .args(["--repo", dir.path().to_str().unwrap(), "mcp"])
        .env("LATTICE_NO_LOCAL_MODEL", "1")
        .env_remove("EMBEDDING_URL")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();

    let requests = [
        json!({"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}),
        json!({"jsonrpc":"2.0","id":2,"method":"tools/list","params":{}}),
        json!({
            "jsonrpc":"2.0",
            "id":3,
            "method":"tools/call",
            "params":{
                "name":"query_semantic_graph",
                "arguments":{"query":"Validates token integrity validate_core_token","path":"src/lib.rs","top_k":3,"include_source":true}
            }
        }),
        json!({
            "jsonrpc":"2.0",
            "id":4,
            "method":"tools/call",
            "params":{
                "name":"get_semantic_drift",
                "arguments":{"top":3}
            }
        }),
        json!({
            "jsonrpc":"2.0",
            "id":5,
            "method":"tools/call",
            "params":{
                "name":"trace_symbols",
                "arguments":{"symbol":"validate_core_token","hops":1,"include_source":true}
            }
        }),
        json!({
            "jsonrpc":"2.0",
            "id":6,
            "method":"tools/call",
            "params":{
                "name":"trace_symbols",
                "arguments":{"symbol":"validate_core_token","hops":1,"include_source":true,"full_body":true,"max_tokens":10000}
            }
        }),
        json!({
            "jsonrpc":"2.0",
            "id":7,
            "method":"tools/call",
            "params":{
                "name":"trace_symbols",
                "arguments":{"symbol":"validate_core_token","hops":1,"max_tokens":250}
            }
        }),
    ];
    {
        let stdin = child.stdin.as_mut().unwrap();
        for r in &requests {
            writeln!(stdin, "{r}").unwrap();
        }
    }
    let out = child.wait_with_output().unwrap();
    assert!(out.status.success());
    let lines: Vec<Value> = String::from_utf8_lossy(&out.stdout)
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(lines.len(), 7);

    // Check tools/list query_structural_sql description contains exact view DDLs
    let tools = lines[1]["result"]["tools"].as_array().unwrap();
    let sql_tool = tools
        .iter()
        .find(|t| t["name"] == "query_structural_sql")
        .unwrap();
    let sql_desc = sql_tool["description"].as_str().unwrap();
    assert!(sql_desc.contains("v_symbols(path, language, blob_oid, symbol_name, kind"));
    assert!(sql_desc.contains("v_edges(path, language, blob_oid, src_symbol"));
    assert!(sql_desc.contains("v_imports(path, language, blob_oid, import_target)"));
    assert!(sql_desc.contains("v_parsed_blobs(path, blob_oid, language, had_errors)"));

    // Check query_semantic_graph fuses 1-hop callers & covering_tests + trims >60L body
    let q_txt = lines[2]["result"]["content"][0]["text"].as_str().unwrap();
    let q_val: Value = serde_json::from_str(q_txt).unwrap();
    let hit0 = q_val["results"]
        .as_array()
        .unwrap()
        .iter()
        .find(|r| r["symbol_name"] == "validate_core_token")
        .unwrap();
    assert!(!hit0["callers"].as_array().unwrap().is_empty());
    assert!(!hit0["covering_tests"].as_array().unwrap().is_empty());
    let trimmed_src = hit0["source"].as_str().unwrap();
    assert!(trimmed_src.contains("lines omitted"));
    assert!(trimmed_src.contains("Validates token integrity."));

    // Check get_semantic_drift fuses 1-hop direct_callers & covering_tests
    let d_txt = lines[3]["result"]["content"][0]["text"].as_str().unwrap();
    let d_val: Value = serde_json::from_str(d_txt).unwrap();
    let d_entry = d_val["entries"]
        .as_array()
        .unwrap()
        .iter()
        .find(|e| e["symbol_name"] == "validate_core_token")
        .unwrap();
    assert!(!d_entry["direct_callers"].as_array().unwrap().is_empty());
    assert!(!d_entry["covering_tests"].as_array().unwrap().is_empty());

    // Check trace_symbols caller cap (15), centrality ranking (dirty_caller first, caller_05 second), and trimmed source
    let t_txt = lines[4]["result"]["content"][0]["text"].as_str().unwrap();
    let t_val: Value = serde_json::from_str(t_txt).unwrap();
    assert_eq!(t_val["truncated"], true);
    assert!(t_val["total_callers"].as_u64().unwrap() >= 19);
    let callers = t_val["upstream_callers"].as_array().unwrap();
    assert_eq!(callers.len(), 15);
    assert_eq!(callers[0]["symbol_name"], "dirty_caller");
    assert_eq!(callers[1]["symbol_name"], "caller_05");
    assert!(t_val["target_symbols"][0]["source"]
        .as_str()
        .unwrap()
        .contains("lines omitted"));

    // Check full_body=true returns complete >60L body without omission marker
    let tf_txt = lines[5]["result"]["content"][0]["text"].as_str().unwrap();
    let tf_val: Value = serde_json::from_str(tf_txt).unwrap();
    let full_src = tf_val["target_symbols"][0]["source"].as_str().unwrap();
    assert!(!full_src.contains("lines omitted"));
    assert!(full_src.contains("let step_40"));

    // Check max_tokens=250 enforces strict token budget on serialized output
    let tb_txt = lines[6]["result"]["content"][0]["text"].as_str().unwrap();
    let tb_val: Value = serde_json::from_str(tb_txt).unwrap();
    assert_eq!(tb_val["truncated"], true);
    assert!(tb_txt.len().div_ceil(4) <= 250);
}

#[test]
fn literal_regex_query_and_strict_hook_smart_redirect() {
    let dir = init_repo();
    commit_file(
        dir.path(),
        "src/config.rs",
        b"pub fn database_url() -> String {\n    std::env::var(\"DATABASE_URL\").unwrap_or_default()\n}\n",
        "init",
    );
    commit_file(
        dir.path(),
        ".env.example",
        b"DATABASE_URL=postgres://localhost/lattice\n",
        "env",
    );

    let bin = env!("CARGO_BIN_EXE_lattice");
    let lit = Command::new(bin)
        .args([
            "--repo",
            dir.path().to_str().unwrap(),
            "query",
            "--literal",
            "DATABASE_URL",
            "--json",
        ])
        .output()
        .unwrap();
    assert!(lit.status.success(), "{}", String::from_utf8_lossy(&lit.stderr));
    let lj: Value = serde_json::from_slice(&lit.stdout).unwrap();
    assert_eq!(lj["retrieval_mode"], "literal");
    let res = lj["results"].as_array().unwrap();
    assert!(res.iter().any(|r| {
        r["path"] == "src/config.rs"
            && r["symbol_name"] == "database_url"
            && r["kind"] == "function"
            && r["start_line"] == 2
    }));
    assert!(res.iter().any(|r| {
        r["path"] == ".env.example"
            && r["symbol_name"] == "(top-level)"
            && r["line_text"]
                .as_str()
                .unwrap()
                .contains("postgres://localhost")
    }));

    let rx = Command::new(bin)
        .args([
            "--repo",
            dir.path().to_str().unwrap(),
            "query",
            "--regex",
            "postgres://[a-z]+/",
            "--json",
        ])
        .output()
        .unwrap();
    assert!(rx.status.success());
    let rj: Value = serde_json::from_slice(&rx.stdout).unwrap();
    assert_eq!(rj["retrieval_mode"], "regex");
    assert_eq!(rj["results"][0]["path"], ".env.example");

    // Verify --strict PreToolUse hook suggests exact `lat query --literal` replacement
    let pid = format!("{}", 910_000 + std::process::id() % 50_000);
    let mut child = Command::new(bin)
        .args(["--repo", dir.path().to_str().unwrap(), "hook", "pre-tool-use"])
        .env("LATTICE_SESSION_PID", &pid)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let payload = json!({
        "tool_name": "Grep",
        "tool_input": { "pattern": "DATABASE_URL", "path": "src/" },
        "cwd": dir.path()
    });
    child
        .stdin
        .take()
        .unwrap()
        .write_all(payload.to_string().as_bytes())
        .unwrap();
    let hook_out = child.wait_with_output().unwrap();
    assert!(hook_out.status.success());
    let hv: Value = serde_json::from_slice(&hook_out.stdout).unwrap();
    assert_eq!(hv["hookSpecificOutput"]["permissionDecision"], "deny");
    let reason = hv["hookSpecificOutput"]["permissionDecisionReason"]
        .as_str()
        .unwrap();
    assert!(
        reason.contains("lat query --literal \"DATABASE_URL\" --path src/"),
        "expected smart redirect in reason, got: {reason}"
    );
}

#[test]
fn cross_boundary_contract_edges_check_and_dirty_micro_cache() {
    let dir = init_repo();
    commit_file(
        dir.path(),
        "api/routes.py",
        br#"
import os

def read_secret():
    return os.getenv("JWT_SECRET")

@app.post("/api/orders")
def create_order(db):
    db.execute("INSERT INTO orders (id) VALUES (1)")
    return read_secret()

def client_submit():
    return requests.post("/api/orders")
"#,
        "api",
    );
    commit_file(
        dir.path(),
        "src/core.rs",
        br#"
pub fn core_hub(x: i32) -> i32 { x * 2 }
pub fn c1(x: i32) -> i32 { core_hub(x) }
pub fn c2(x: i32) -> i32 { core_hub(x) }
pub fn c3(x: i32) -> i32 { core_hub(x) }
pub fn c4(x: i32) -> i32 { core_hub(x) }
pub fn c5(x: i32) -> i32 { core_hub(x) }
"#,
        "core",
    );

    let bin = env!("CARGO_BIN_EXE_lattice");

    // 1. Verify contract edges in `v_edges` & `lat trace`
    let sql_out = Command::new(bin)
        .args([
            "--repo",
            dir.path().to_str().unwrap(),
            "query",
            "--raw",
            "SELECT src_symbol, dst_symbol, edge_kind FROM v_edges WHERE edge_kind IN ('reads_env','exposes_route','calls_route','queries_table') ORDER BY edge_kind, src_symbol",
            "--json",
        ])
        .output()
        .unwrap();
    assert!(sql_out.status.success());
    let rows: Vec<Value> = serde_json::from_slice(&sql_out.stdout).unwrap();
    assert!(rows.iter().any(|r| r["edge_kind"] == "reads_env" && r["dst_symbol"] == "env:JWT_SECRET"));
    assert!(rows.iter().any(|r| r["edge_kind"] == "exposes_route" && r["dst_symbol"] == "route:POST /api/orders"));
    assert!(rows.iter().any(|r| r["edge_kind"] == "calls_route" && r["dst_symbol"] == "route:POST /api/orders"));
    assert!(rows.iter().any(|r| r["edge_kind"] == "queries_table" && r["dst_symbol"] == "table:orders"));

    let tr_out = Command::new(bin)
        .args([
            "--repo",
            dir.path().to_str().unwrap(),
            "trace",
            "create_order",
            "--hops",
            "2",
            "--json",
        ])
        .output()
        .unwrap();
    assert!(tr_out.status.success());
    let tr: Value = serde_json::from_slice(&tr_out.stdout).unwrap();
    let cfg = tr["config_links"].as_array().unwrap();
    assert!(cfg.iter().any(|c| c["edge_kind"] == "exposes_route" && c["symbol_name"] == "route:POST /api/orders"));
    assert!(cfg.iter().any(|c| c["edge_kind"] == "queries_table" && c["symbol_name"] == "table:orders"));
    assert!(cfg.iter().any(|c| c["edge_kind"] == "reads_env" && c["symbol_name"] == "env:JWT_SECRET"));
    assert!(cfg.iter().any(|c| c["edge_kind"] == "calls_route" && c["symbol_name"] == "client_submit"));

    // 2. Dirty `core_hub` in worktree -> `lat check --fail-on-risk` flags it (untested + >= 5 callers)
    fs::write(
        dir.path().join("src/core.rs"),
        br#"
pub fn core_hub(x: i32) -> i32 { if x == 0 { return -1; } x * 3 + 7 }
pub fn c1(x: i32) -> i32 { core_hub(x) }
pub fn c2(x: i32) -> i32 { core_hub(x) }
pub fn c3(x: i32) -> i32 { core_hub(x) }
pub fn c4(x: i32) -> i32 { core_hub(x) }
pub fn c5(x: i32) -> i32 { core_hub(x) }
"#,
    )
    .unwrap();

    let check_out = Command::new(bin)
        .args([
            "--repo",
            dir.path().to_str().unwrap(),
            "check",
            "--min-drift",
            "0.01",
            "--min-callers",
            "5",
            "--fail-on-risk",
            "--json",
        ])
        .env("LATTICE_NO_LOCAL_MODEL", "1")
        .env_remove("EMBEDDING_URL")
        .output()
        .unwrap();
    assert!(!check_out.status.success(), "lat check --fail-on-risk should exit non-zero");
    let cj: Value = serde_json::from_slice(&check_out.stdout).unwrap();
    assert_eq!(cj["passed"], false);
    let flagged = cj["risky_entries"]
        .as_array()
        .unwrap()
        .iter()
        .find(|e| e["symbol_name"] == "core_hub")
        .unwrap();
    let reasons = flagged["risk"]["reasons"].as_array().unwrap();
    assert!(reasons.iter().any(|r| r.as_str().unwrap().contains("zero covering tests")));
    assert!(reasons.iter().any(|r| r.as_str().unwrap().contains("transitive callers")));

    // 3. Verify `dirty_blob_cache` hit on second dirty read & cleanup when committed
    let q2 = Command::new(bin)
        .args([
            "--repo",
            dir.path().to_str().unwrap(),
            "query",
            "core_hub",
            "--json",
        ])
        .env("LATTICE_NO_LOCAL_MODEL", "1")
        .env_remove("EMBEDDING_URL")
        .output()
        .unwrap();
    assert!(q2.status.success());
    let q2j: Value = serde_json::from_slice(&q2.stdout).unwrap();
    assert_eq!(q2j["blobs_parsed"], 0, "second dirty query must hit dirty_blob_cache");

    let dirty_rows_before = Command::new(bin)
        .args([
            "--repo",
            dir.path().to_str().unwrap(),
            "query",
            "--raw",
            "SELECT COUNT(*) AS cnt FROM dirty_blob_cache",
            "--json",
        ])
        .output()
        .unwrap();
    let drb: Vec<Value> = serde_json::from_slice(&dirty_rows_before.stdout).unwrap();
    assert!(drb[0]["cnt"].as_i64().unwrap() >= 1);

    // Commit the dirty edit and run `lat index` -> dirty_blob_cache row is pruned
    git(dir.path(), &["add", "src/core.rs"]);
    git(dir.path(), &["commit", "-m", "commit core_hub"]);
    let idx_out = Command::new(bin)
        .args(["--repo", dir.path().to_str().unwrap(), "index"])
        .env("LATTICE_NO_LOCAL_MODEL", "1")
        .env_remove("EMBEDDING_URL")
        .output()
        .unwrap();
    assert!(idx_out.status.success());

    let dirty_rows_after = Command::new(bin)
        .args([
            "--repo",
            dir.path().to_str().unwrap(),
            "query",
            "--raw",
            "SELECT COUNT(*) AS cnt FROM dirty_blob_cache",
            "--json",
        ])
        .output()
        .unwrap();
    let dra: Vec<Value> = serde_json::from_slice(&dirty_rows_after.stdout).unwrap();
    assert_eq!(dra[0]["cnt"].as_i64().unwrap(), 0);
}

#[test]
fn outbound_url_extraction_trace_and_sql_including_dirty_worktree() {
    let dir = init_repo();
    commit_file(
        dir.path(),
        "src/billing.py",
        br#"# Docs: https://docs.stripe.com/api
XML_NS = "http://www.w3.org/2000/svg"
STRIPE_ROOT = "https://api.stripe.com/v1"

def charge_customer(cid):
    return f"https://api.stripe.com/v1/customers/{cid}"

def test_stripe_charge():
    return "https://api.stripe.com/v1/customers/cus_123456"
"#,
        "initial py",
    );
    commit_file(
        dir.path(),
        "src/db.rs",
        br#"pub const PRIMARY_DSN: &str = "postgres://svc:secret@db.internal:5432/billing";

pub fn connect() -> &'static str {
    PRIMARY_DSN
}
"#,
        "initial rs",
    );

    let bin = env!("CARGO_BIN_EXE_lattice");

    // 1. Bare host lookup: `lat trace api.stripe.com --json`
    let tr_host = Command::new(bin)
        .args([
            "--repo",
            dir.path().to_str().unwrap(),
            "trace",
            "api.stripe.com",
            "--json",
        ])
        .env("LATTICE_NO_LOCAL_MODEL", "1")
        .env_remove("EMBEDDING_URL")
        .output()
        .unwrap();
    assert!(
        tr_host.status.success(),
        "{}",
        String::from_utf8_lossy(&tr_host.stderr)
    );
    let trj: Value = serde_json::from_slice(&tr_host.stdout).unwrap();
    let callers: Vec<&str> = trj["upstream_callers"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|c| c["symbol_name"].as_str())
        .collect();
    assert!(callers.contains(&"STRIPE_ROOT"), "callers: {:?}", callers);
    assert!(
        callers.contains(&"charge_customer"),
        "callers: {:?}",
        callers
    );
    let cov_tests: Vec<&str> = trj["covering_tests"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|c| c["symbol_name"].as_str())
        .collect();
    assert!(
        cov_tests.contains(&"test_stripe_charge"),
        "covering_tests: {:?}",
        cov_tests
    );

    // 2. `url:` prefix & normalized full URL trace lookup
    let tr_prefixed = Command::new(bin)
        .args([
            "--repo",
            dir.path().to_str().unwrap(),
            "trace",
            "url:db.internal",
            "--json",
        ])
        .output()
        .unwrap();
    assert!(tr_prefixed.status.success());
    let tpj: Value = serde_json::from_slice(&tr_prefixed.stdout).unwrap();
    assert!(tpj["upstream_callers"]
        .as_array()
        .unwrap()
        .iter()
        .any(|c| c["symbol_name"] == "PRIMARY_DSN"));

    let tr_norm = Command::new(bin)
        .args([
            "--repo",
            dir.path().to_str().unwrap(),
            "trace",
            "https://api.stripe.com/v1/customers/42",
            "--json",
        ])
        .output()
        .unwrap();
    assert!(tr_norm.status.success());
    let tnj: Value = serde_json::from_slice(&tr_norm.stdout).unwrap();
    assert!(tnj["upstream_callers"]
        .as_array()
        .unwrap()
        .iter()
        .any(|c| c["symbol_name"] == "charge_customer"));

    // 3. Function downstream dependencies include normalized `references_url`
    let tr_fn = Command::new(bin)
        .args([
            "--repo",
            dir.path().to_str().unwrap(),
            "trace",
            "charge_customer",
            "--json",
        ])
        .output()
        .unwrap();
    assert!(tr_fn.status.success());
    let tfj: Value = serde_json::from_slice(&tr_fn.stdout).unwrap();
    assert!(tfj["downstream_callees"]
        .as_array()
        .unwrap()
        .iter()
        .any(|c| {
            c["edge_kind"] == "references_url"
                && c["symbol_name"] == "https://api.stripe.com/v1/customers/{id}"
        }));

    // 4. Dirty worktree edit adds Slack webhook + check raw SQL & confidence + w3.org filter
    fs::write(
        dir.path().join("src/billing.py"),
        br#"# Docs: https://docs.stripe.com/api
XML_NS = "http://www.w3.org/2000/svg"
STRIPE_ROOT = "https://api.stripe.com/v1"

def charge_customer(cid):
    return f"https://api.stripe.com/v1/customers/{cid}"

def notify_ops():
    return "https://hooks.slack.com/services/T11111/B22222"

def test_stripe_charge():
    return "https://api.stripe.com/v1/customers/cus_123456"
"#,
    )
    .unwrap();

    let tr_dirty = Command::new(bin)
        .args([
            "--repo",
            dir.path().to_str().unwrap(),
            "trace",
            "hooks.slack.com",
            "--json",
        ])
        .output()
        .unwrap();
    assert!(tr_dirty.status.success());
    let tdj: Value = serde_json::from_slice(&tr_dirty.stdout).unwrap();
    assert!(tdj["upstream_callers"]
        .as_array()
        .unwrap()
        .iter()
        .any(|c| c["symbol_name"] == "notify_ops" && c["is_dirty"] == true));

    let raw_sql = Command::new(bin)
        .args([
            "--repo",
            dir.path().to_str().unwrap(),
            "query",
            "--raw",
            "SELECT path, src_symbol, dst_symbol, confidence FROM v_edges WHERE edge_kind = 'references_url' ORDER BY dst_symbol",
            "--json",
        ])
        .output()
        .unwrap();
    assert!(raw_sql.status.success());
    let rows: Vec<Value> = serde_json::from_slice(&raw_sql.stdout).unwrap();
    assert!(
        !rows
            .iter()
            .any(|r| r["dst_symbol"].as_str().unwrap_or("").contains("w3.org")),
        "w3.org noise must be filtered: {:?}",
        rows
    );
    let docs_row = rows
        .iter()
        .find(|r| r["dst_symbol"] == "https://docs.stripe.com/api")
        .expect("comment doc URL row");
    assert!((docs_row["confidence"].as_f64().unwrap() - 0.85).abs() < 1e-4);
    let slack_row = rows
        .iter()
        .find(|r| r["dst_symbol"] == "https://hooks.slack.com/services/T11111/B22222")
        .expect("dirty Slack webhook row");
    assert!((slack_row["confidence"].as_f64().unwrap() - 1.0).abs() < 1e-4);

    // 5. MCP `query_structural_sql` can query `references_url` in v_edges
    let mut child = Command::new(bin)
        .args(["--repo", dir.path().to_str().unwrap(), "mcp"])
        .env("LATTICE_NO_LOCAL_MODEL", "1")
        .env_remove("EMBEDDING_URL")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let reqs = format!(
        "{}\n{}\n",
        json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": { "protocolVersion": "2024-11-05", "capabilities": {}, "clientInfo": { "name": "t", "version": "1" } }
        }),
        json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {
                "name": "query_structural_sql",
                "arguments": {
                    "sql": "SELECT src_symbol, dst_symbol FROM v_edges WHERE edge_kind = 'references_url' AND dst_symbol LIKE '%hooks.slack.com%'"
                }
            }
        })
    );
    child
        .stdin
        .take()
        .unwrap()
        .write_all(reqs.as_bytes())
        .unwrap();
    let out = child.wait_with_output().unwrap();
    assert!(out.status.success());
    let stdout = String::from_utf8(out.stdout).unwrap();
    let lines: Vec<Value> = stdout
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(lines.len(), 2);
    let mcp_text = lines[1]["result"]["content"][0]["text"].as_str().unwrap();
    let mcp_payload: Value = serde_json::from_str(mcp_text).unwrap();
    assert!(mcp_payload["rows"]
        .as_array()
        .unwrap()
        .iter()
        .any(|r| r["src_symbol"] == "notify_ops"));
}
