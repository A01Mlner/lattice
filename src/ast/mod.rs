use std::borrow::Cow;
use std::cell::RefCell;
use std::collections::HashMap;

use anyhow::{anyhow, Result};
use serde::{Deserialize, Serialize};

macro_rules! define_extractor {
    (
        $struct_name:ident, $static_name:ident,
        id: $id:literal,
        patterns: $patterns:expr,
        language: $lang:expr,
        extract: $extract_fn:expr $(,)?
    ) => {
        pub struct $struct_name;
        pub static $static_name: $struct_name = $struct_name;
        impl super::LanguageExtractor for $struct_name {
            fn id(&self) -> &'static str {
                $id
            }
            fn matches_path(&self, path: &str) -> bool {
                super::matches_file_patterns(path, $patterns)
            }
            fn file_patterns(&self) -> &'static [&'static str] {
                $patterns
            }
            fn language(&self) -> tree_sitter::Language {
                $lang
            }
            fn extract(
                &self,
                tree: &tree_sitter::Tree,
                src: &[u8],
                path: &str,
            ) -> super::ExtractedFile {
                ($extract_fn)(tree, src, path)
            }
        }
    };
    (
        $struct_name:ident, $static_name:ident,
        id: $id:literal,
        patterns: $patterns:expr,
        language: $lang:expr,
        preprocess: $pre:expr,
        extract: $extract_fn:expr $(,)?
    ) => {
        pub struct $struct_name;
        pub static $static_name: $struct_name = $struct_name;
        impl super::LanguageExtractor for $struct_name {
            fn id(&self) -> &'static str {
                $id
            }
            fn matches_path(&self, path: &str) -> bool {
                super::matches_file_patterns(path, $patterns)
            }
            fn file_patterns(&self) -> &'static [&'static str] {
                $patterns
            }
            fn language(&self) -> tree_sitter::Language {
                $lang
            }
            fn preprocess<'a>(&self, path: &str, src: &'a [u8]) -> std::borrow::Cow<'a, [u8]> {
                ($pre)(path, src)
            }
            fn extract(
                &self,
                tree: &tree_sitter::Tree,
                src: &[u8],
                path: &str,
            ) -> super::ExtractedFile {
                ($extract_fn)(tree, src, path)
            }
        }
    };
}

pub mod common;

#[cfg(feature = "lang-bash")]
pub mod bash;
#[cfg(feature = "lang-c")]
pub mod c;
#[cfg(feature = "lang-cpp")]
pub mod cpp;
#[cfg(feature = "lang-csharp")]
pub mod csharp;
#[cfg(feature = "lang-dart")]
pub mod dart;
#[cfg(feature = "lang-dockerfile")]
pub mod dockerfile;
#[cfg(feature = "lang-go")]
pub mod go;
#[cfg(feature = "lang-graphql")]
pub mod graphql;
#[cfg(feature = "lang-java")]
pub mod java;
#[cfg(feature = "lang-json")]
pub mod json;
#[cfg(feature = "lang-kotlin")]
pub mod kotlin;
#[cfg(feature = "lang-markdown")]
pub mod markdown;
#[cfg(feature = "lang-php")]
pub mod php;
#[cfg(feature = "lang-proto")]
pub mod proto;
#[cfg(feature = "lang-python")]
pub mod python;
#[cfg(feature = "lang-ruby")]
pub mod ruby;
#[cfg(feature = "lang-rust")]
pub mod rust;
#[cfg(feature = "lang-scala")]
pub mod scala;
#[cfg(feature = "lang-sql")]
pub mod sql;
#[cfg(feature = "lang-swift")]
pub mod swift;
#[cfg(feature = "lang-terraform")]
pub mod terraform;
#[cfg(feature = "lang-toml")]
pub mod toml;
#[cfg(feature = "lang-typescript")]
pub mod typescript;
#[cfg(feature = "lang-yaml")]
pub mod yaml;

/// Extracted sub-file symbol with raw/normalized BLAKE3 hashes, compact embed payload, and test flag.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExtractedSymbol {
    pub symbol_name: String,
    pub kind: String,
    pub start_line: usize,
    pub end_line: usize,
    pub start_byte: usize,
    pub end_byte: usize,
    pub raw_hash: String,
    pub norm_hash: String,
    pub embed_text: String,
    pub is_test: bool,
}

/// Typed edge relationship kind extracted from AST nodes and cross-boundary contracts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum EdgeKind {
    Calls,
    Implements,
    TestedBy,
    Configures,
    ReadsEnv,
    ExposesRoute,
    CallsRoute,
    QueriesTable,
    ReferencesUrl,
}

impl EdgeKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Calls => "calls",
            Self::Implements => "implements",
            Self::TestedBy => "tested_by",
            Self::Configures => "configures",
            Self::ReadsEnv => "reads_env",
            Self::ExposesRoute => "exposes_route",
            Self::CallsRoute => "calls_route",
            Self::QueriesTable => "queries_table",
            Self::ReferencesUrl => "references_url",
        }
    }

    pub fn from_str_opt(s: &str) -> Option<Self> {
        match s {
            "calls" => Some(Self::Calls),
            "implements" => Some(Self::Implements),
            "tested_by" => Some(Self::TestedBy),
            "configures" => Some(Self::Configures),
            "reads_env" => Some(Self::ReadsEnv),
            "exposes_route" => Some(Self::ExposesRoute),
            "calls_route" => Some(Self::CallsRoute),
            "queries_table" => Some(Self::QueriesTable),
            "references_url" => Some(Self::ReferencesUrl),
            _ => None,
        }
    }

    pub const fn is_contract(self) -> bool {
        matches!(
            self,
            Self::ReadsEnv
                | Self::ExposesRoute
                | Self::CallsRoute
                | Self::QueriesTable
                | Self::ReferencesUrl
        )
    }
}

impl std::fmt::Display for EdgeKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl Serialize for EdgeKind {
    fn serialize<S: serde::Serializer>(
        &self,
        serializer: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        serializer.serialize_str(self.as_str())
    }
}

impl<'de> Deserialize<'de> for EdgeKind {
    fn deserialize<D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<Self, D::Error> {
        let s = String::deserialize(deserializer)?;
        Self::from_str_opt(&s)
            .ok_or_else(|| serde::de::Error::custom(format!("unknown edge_kind: {s}")))
    }
}

impl PartialEq<&str> for EdgeKind {
    fn eq(&self, other: &&str) -> bool {
        self.as_str() == *other
    }
}

impl PartialEq<str> for EdgeKind {
    fn eq(&self, other: &str) -> bool {
        self.as_str() == other
    }
}

/// Typed intra-file/cross-file dependency edge extracted from AST nodes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExtractedEdge {
    pub src_symbol: String,
    pub src_start_line: usize,
    pub dst_symbol: String,
    pub edge_kind: EdgeKind,
    pub confidence: f32,
}

/// Result of extracting symbols, import edges, and typed symbol edges from a source file.
#[derive(Debug, Clone, Default)]
pub struct ExtractedFile {
    pub symbols: Vec<ExtractedSymbol>,
    pub imports: Vec<String>,
    pub edges: Vec<ExtractedEdge>,
    pub had_errors: bool,
}

/// Plugin trait implemented by every feature-gated language/format extractor.
pub trait LanguageExtractor: Send + Sync {
    fn id(&self) -> &'static str;
    fn matches_path(&self, path: &str) -> bool;
    fn language(&self) -> tree_sitter::Language;
    fn extract(&self, tree: &tree_sitter::Tree, src: &[u8], path: &str) -> ExtractedFile;

    /// Human-readable file patterns displayed by `lat languages`.
    fn file_patterns(&self) -> &'static [&'static str] {
        &[]
    }

    /// Optional same-byte-length source preprocessing before Tree-sitter parsing.
    fn preprocess<'a>(&self, _path: &str, src: &'a [u8]) -> Cow<'a, [u8]> {
        Cow::Borrowed(src)
    }
}

/// Compile-time registry of enabled language extractors.
pub static EXTRACTOR_REGISTRY: &[&dyn LanguageExtractor] = &[
    #[cfg(feature = "lang-rust")]
    &rust::RUST_EXTRACTOR,
    #[cfg(feature = "lang-python")]
    &python::PYTHON_EXTRACTOR,
    #[cfg(feature = "lang-typescript")]
    &typescript::TSX_EXTRACTOR,
    #[cfg(feature = "lang-typescript")]
    &typescript::TYPESCRIPT_EXTRACTOR,
    #[cfg(feature = "lang-go")]
    &go::GO_EXTRACTOR,
    #[cfg(feature = "lang-c")]
    &c::C_EXTRACTOR,
    #[cfg(feature = "lang-cpp")]
    &cpp::CPP_EXTRACTOR,
    #[cfg(feature = "lang-swift")]
    &swift::SWIFT_EXTRACTOR,
    #[cfg(feature = "lang-kotlin")]
    &kotlin::KOTLIN_EXTRACTOR,
    #[cfg(feature = "lang-dart")]
    &dart::DART_EXTRACTOR,
    #[cfg(feature = "lang-java")]
    &java::JAVA_EXTRACTOR,
    #[cfg(feature = "lang-csharp")]
    &csharp::CSHARP_EXTRACTOR,
    #[cfg(feature = "lang-php")]
    &php::PHP_EXTRACTOR,
    #[cfg(feature = "lang-ruby")]
    &ruby::RUBY_EXTRACTOR,
    #[cfg(feature = "lang-scala")]
    &scala::SCALA_EXTRACTOR,
    #[cfg(feature = "lang-sql")]
    &sql::SQL_EXTRACTOR,
    #[cfg(feature = "lang-proto")]
    &proto::PROTO_EXTRACTOR,
    #[cfg(feature = "lang-graphql")]
    &graphql::GRAPHQL_EXTRACTOR,
    #[cfg(feature = "lang-bash")]
    &bash::BASH_EXTRACTOR,
    #[cfg(feature = "lang-terraform")]
    &terraform::TERRAFORM_EXTRACTOR,
    #[cfg(feature = "lang-yaml")]
    &yaml::YAML_EXTRACTOR,
    #[cfg(feature = "lang-json")]
    &json::JSON_EXTRACTOR,
    #[cfg(feature = "lang-toml")]
    &toml::TOML_EXTRACTOR,
    #[cfg(feature = "lang-dockerfile")]
    &dockerfile::DOCKERFILE_EXTRACTOR,
    #[cfg(feature = "lang-markdown")]
    &markdown::MARKDOWN_EXTRACTOR,
];

thread_local! {
    static THREAD_PARSERS: RefCell<HashMap<&'static str, tree_sitter::Parser>> =
        RefCell::new(HashMap::new());
}

/// Look up the compiled extractor matching `path`.
pub fn extractor_for_path(path: &str) -> Option<&'static dyn LanguageExtractor> {
    EXTRACTOR_REGISTRY
        .iter()
        .copied()
        .find(|ext| ext.matches_path(path))
}

/// Look up a compiled extractor by its canonical `id` (e.g., `"rust"`, `"typescript"`, `"yaml"`).
pub fn extractor_by_id(id: &str) -> Option<&'static dyn LanguageExtractor> {
    EXTRACTOR_REGISTRY
        .iter()
        .copied()
        .find(|ext| ext.id() == id)
}

/// Metadata entry returned by `compiled_languages()` for `lat languages`.
#[derive(Debug, Clone, Serialize)]
pub struct LanguageInfo {
    pub id: &'static str,
    pub patterns: Vec<&'static str>,
}

/// Return all compiled extractors sorted alphabetically by `id`.
pub fn compiled_languages() -> Vec<LanguageInfo> {
    let mut infos: Vec<LanguageInfo> = EXTRACTOR_REGISTRY
        .iter()
        .map(|ext| LanguageInfo {
            id: ext.id(),
            patterns: ext.file_patterns().to_vec(),
        })
        .collect();
    infos.sort_by(|a, b| a.id.cmp(b.id));
    infos
}

/// Match a repository path against declarative file patterns (`*.ext`, `Dockerfile`, `Dockerfile.*`, exact basenames).
pub fn matches_file_patterns(path: &str, patterns: &[&str]) -> bool {
    let base = common::file_basename(path);
    patterns.iter().any(|&pat| {
        if let Some(ext) = pat.strip_prefix('*') {
            if ext.eq_ignore_ascii_case(".dockerfile") {
                path.to_ascii_lowercase().ends_with(".dockerfile")
            } else {
                path.ends_with(ext)
            }
        } else if pat == "Dockerfile" {
            base.eq_ignore_ascii_case("dockerfile")
        } else if pat == "Dockerfile.*" {
            base.as_bytes()
                .get(..11)
                .is_some_and(|p| p.eq_ignore_ascii_case(b"dockerfile."))
                && base.len() > 11
        } else {
            base == pat
        }
    })
}

/// Return `"all-languages"`, `"default"`, or `"custom"` based on compiled Cargo features.
pub fn active_feature_mode() -> &'static str {
    match EXTRACTOR_REGISTRY.len() {
        25 => "all-languages",
        2 if cfg!(all(feature = "lang-rust", feature = "lang-python")) => "default",
        _ => "custom",
    }
}

/// Return true if a repository-relative path represents a test file or test directory.
pub fn is_test_path(path: &str) -> bool {
    let norm = common::normalize_path_slashes(path);
    if norm.starts_with("tests/")
        || norm.starts_with("test/")
        || norm.starts_with("__tests__/")
        || norm.starts_with("src/test/")
        || norm.starts_with("spec/")
        || norm.contains("/tests/")
        || norm.contains("/test/")
        || norm.contains("/__tests__/")
        || norm.contains("/src/test/")
        || norm.contains("/spec/")
    {
        return true;
    }
    let file = norm.rsplit('/').next().unwrap_or(&norm);
    file.ends_with("_test.rs")
        || file.ends_with("_test.py")
        || (file.starts_with("test_") && file.ends_with(".py"))
        || file.ends_with(".test.ts")
        || file.ends_with(".spec.ts")
        || file.ends_with(".test.tsx")
        || file.ends_with(".spec.tsx")
        || file.ends_with(".test.js")
        || file.ends_with(".spec.js")
        || file.ends_with(".test.jsx")
        || file.ends_with(".spec.jsx")
        || file.ends_with("_test.go")
        || file.ends_with("Test.java")
        || file.ends_with("Tests.java")
        || file.ends_with("IT.java")
        || file.ends_with("Test.cs")
        || file.ends_with("Tests.cs")
        || file.ends_with("Test.kt")
        || file.ends_with("Tests.kt")
        || file.ends_with("Test.swift")
        || file.ends_with("Tests.swift")
        || file.ends_with("Spec.scala")
        || file.ends_with("Test.scala")
        || file.ends_with("_test.dart")
        || file.ends_with("_spec.rb")
        || (file.starts_with("test_") && file.ends_with(".rb"))
        || file.ends_with("_test.rb")
        || file.ends_with("Test.php")
        || file.ends_with("_test.c")
        || file.ends_with("_test.cpp")
        || file.ends_with("_test.cc")
}

/// Parse a blob using a specific extractor and the thread-local lazy `Parser` cache.
pub fn parse_with_extractor(
    extractor: &'static dyn LanguageExtractor,
    path: &str,
    bytes: &[u8],
) -> Result<ExtractedFile> {
    if bytes.contains(&0) {
        return Ok(ExtractedFile {
            symbols: Vec::new(),
            imports: Vec::new(),
            edges: Vec::new(),
            had_errors: true,
        });
    }

    let preprocessed = extractor.preprocess(path, bytes);
    let tree = THREAD_PARSERS.with(|cell| -> Result<Option<tree_sitter::Tree>> {
        let mut map = cell.borrow_mut();
        let parser = match map.get_mut(extractor.id()) {
            Some(p) => p,
            None => {
                let mut p = tree_sitter::Parser::new();
                p.set_language(&extractor.language()).map_err(|e| {
                    anyhow!(
                        "failed to set tree-sitter language '{}': {e}",
                        extractor.id()
                    )
                })?;
                map.entry(extractor.id()).or_insert(p)
            }
        };
        Ok(parser.parse(preprocessed.as_ref(), None))
    })?;

    let Some(tree) = tree else {
        return Ok(ExtractedFile {
            symbols: Vec::new(),
            imports: Vec::new(),
            edges: Vec::new(),
            had_errors: true,
        });
    };

    let mut extracted = extractor.extract(&tree, bytes, path);
    extracted.had_errors = extracted.had_errors || std::str::from_utf8(bytes).is_err();
    common::extract_contract_edges(
        extractor.id(),
        bytes,
        &extracted.symbols,
        &mut extracted.edges,
    );
    common::extract_url_edges(
        &tree,
        bytes,
        path,
        &extracted.symbols,
        &mut extracted.edges,
    );
    common::deduplicate_imports(&mut extracted.imports);
    common::deduplicate_edges(&mut extracted.edges);
    Ok(extracted)
}

/// Parse a blob by looking up its extractor by canonical `lang_id` (e.g. `"rust"`, `"yaml"`).
pub fn parse_blob(lang_id: &str, path: &str, bytes: &[u8]) -> Result<ExtractedFile> {
    let extractor = extractor_by_id(lang_id)
        .ok_or_else(|| anyhow!("language extractor '{lang_id}' is not enabled in this build"))?;
    parse_with_extractor(extractor, path, bytes)
}

/// Parse a blob by automatically matching `path` against `EXTRACTOR_REGISTRY`.
pub fn parse_blob_for_path(path: &str, bytes: &[u8]) -> Result<ExtractedFile> {
    let extractor = extractor_for_path(path)
        .ok_or_else(|| anyhow!("no compiled language extractor matches path '{path}'"))?;
    parse_with_extractor(extractor, path, bytes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use common::MAX_EMBED_CHARS;

    #[cfg(feature = "lang-rust")]
    #[test]
    fn rust_formatting_and_attributes_normalize_identically() {
        let a = r#"
#[inline]
#[cfg(not(test))]
fn compute(x: i32, y: i32) -> i32 {
    if x > y {
        return x + y;
    }
    y
}
"#;
        let b = r#"
#[inline]
/// Computes sum when x > y.
#[cfg(not(test))]
fn   compute(
    x: i32,
    y: i32,
) -> i32 {
    // check ordering
    if x > y {
        return x + y; /* inline comment */
    }
    y
}
"#;
        let pa = parse_blob("rust", "", a.as_bytes()).unwrap();
        let pb = parse_blob("rust", "", b.as_bytes()).unwrap();
        assert_eq!(pa.symbols.len(), 1);
        assert_eq!(pb.symbols.len(), 1);
        assert_eq!(pa.symbols[0].start_line, 2);
        assert_ne!(pa.symbols[0].raw_hash, pb.symbols[0].raw_hash);
        assert_eq!(pa.symbols[0].norm_hash, pb.symbols[0].norm_hash);
    }

    #[cfg(feature = "lang-python")]
    #[test]
    fn python_formatting_and_decorators_normalize() {
        let a = r#"
import os
from pkg.mod import helper

@staticmethod
def greet(name: str, count: int) -> str:
    return 'hello ' + name
"#;
        let b = r#"
import os
from pkg.mod import helper

@staticmethod
def greet(
    name: str,
    count: int,
) -> str:
    # greeting message
    return "hello " + name
"#;
        let pa = parse_blob("python", "", a.as_bytes()).unwrap();
        let pb = parse_blob("python", "", b.as_bytes()).unwrap();
        assert_eq!(pa.symbols.len(), 1);
        assert_eq!(pb.symbols.len(), 1);
        assert_eq!(pa.symbols[0].symbol_name, "greet");
        assert_eq!(pa.symbols[0].start_line, 5);
        assert_ne!(pa.symbols[0].raw_hash, pb.symbols[0].raw_hash);
        assert_eq!(pa.symbols[0].norm_hash, pb.symbols[0].norm_hash);
        assert!(pa.imports.contains(&"os".to_string()));
        assert!(pa.imports.contains(&"pkg.mod.helper".to_string()));
    }

    #[cfg(all(feature = "lang-rust", feature = "lang-python"))]
    #[test]
    fn container_summarization_capping_and_test_tagging() {
        let huge_body = "    let secret_body_token_xyz = 123;\n".repeat(120);
        let rs_code = format!(
            r#"
/// Handles walker configuration.
impl Walker {{
    pub fn walk_tree(&self, hidden: bool) -> usize {{
{huge_body}
        42
    }}
}}

#[test]
fn test_walker_unit() {{
    assert_eq!(1, 1);
}}
"#
        );
        let parsed = parse_blob("rust", "src/walker.rs", rs_code.as_bytes()).unwrap();
        let impl_sym = parsed.symbols.iter().find(|s| s.kind == "impl").unwrap();
        assert!(!impl_sym.is_test);
        assert!(impl_sym
            .embed_text
            .starts_with("// src/walker.rs :: Walker\n"));
        assert!(impl_sym.embed_text.contains("Handles walker configuration"));
        assert!(impl_sym
            .embed_text
            .contains("pub fn walk_tree(&self, hidden: bool) -> usize;"));
        assert!(
            !impl_sym.embed_text.contains("secret_body_token_xyz"),
            "container embed_text must omit method body internals"
        );
        assert!(impl_sym.embed_text.chars().count() <= MAX_EMBED_CHARS);

        let method_sym = parsed.symbols.iter().find(|s| s.kind == "method").unwrap();
        assert!(method_sym.embed_text.chars().count() <= MAX_EMBED_CHARS);
        assert!(
            method_sym.embed_text.contains("42"),
            "leaf tail must be retained"
        );

        let test_sym = parsed
            .symbols
            .iter()
            .find(|s| s.symbol_name == "test_walker_unit")
            .unwrap();
        assert!(test_sym.is_test);

        let rs_code_mod = rs_code.replace("42", "99");
        let parsed_mod = parse_blob("rust", "src/walker.rs", rs_code_mod.as_bytes()).unwrap();
        let impl_mod = parsed_mod
            .symbols
            .iter()
            .find(|s| s.kind == "impl")
            .unwrap();
        assert_ne!(impl_sym.norm_hash, impl_mod.norm_hash);

        let py_code = r#"
class MyService:
    """Service docstring."""
    timeout: int = 30

    def handle_request(self, req):
        py_secret_inner_var = 999
        return py_secret_inner_var

class TestMyService:
    def check_case(self):
        return True
"#;
        let py_parsed = parse_blob("python", "pkg/service.py", py_code.as_bytes()).unwrap();
        let cls = py_parsed
            .symbols
            .iter()
            .find(|s| s.symbol_name == "MyService")
            .unwrap();
        assert!(!cls.is_test);
        assert!(cls.embed_text.contains("Service docstring."));
        assert!(cls.embed_text.contains("def handle_request(self, req):"));
        assert!(!cls.embed_text.contains("py_secret_inner_var"));

        let test_cls = py_parsed
            .symbols
            .iter()
            .find(|s| s.symbol_name == "TestMyService")
            .unwrap();
        let test_method = py_parsed
            .symbols
            .iter()
            .find(|s| s.symbol_name == "TestMyService.check_case")
            .unwrap();
        assert!(test_cls.is_test);
        assert!(test_method.is_test);
    }

    #[cfg(all(feature = "lang-rust", feature = "lang-python"))]
    #[test]
    fn syntax_errors_and_binary_blobs_do_not_panic() {
        let broken_rs = b"fn broken(x: i32 { let y = ;;; }";
        let res = parse_blob("rust", "", broken_rs).unwrap();
        assert!(res.had_errors);

        let invalid_utf8 = b"def ok():\n    x = b'\xff\xfe'\n    return 1\n";
        let res2 = parse_blob("python", "", invalid_utf8).unwrap();
        assert!(res2.had_errors);
        assert_eq!(res2.symbols.len(), 1);

        let nul_blob = b"\x00\x01\x02fn fake() {}";
        let res3 = parse_blob("rust", "", nul_blob).unwrap();
        assert!(res3.had_errors);
        assert!(res3.symbols.is_empty());
    }
}
