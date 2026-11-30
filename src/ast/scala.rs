use tree_sitter::{Language, Node, Tree};

use super::common::{
    NormOptions, build_standard_symbol, compact_ws, is_comment_kind, node_text, qualify_dot,
    summarize_brace_container,
};
use super::{ExtractedFile, ExtractedSymbol, LanguageExtractor, is_test_path};

pub struct ScalaExtractor;

pub static SCALA_EXTRACTOR: ScalaExtractor = ScalaExtractor;

impl LanguageExtractor for ScalaExtractor {
    fn id(&self) -> &'static str {
        "scala"
    }

    fn matches_path(&self, path: &str) -> bool {
        path.ends_with(".scala") || path.ends_with(".sc")
    }

    fn file_patterns(&self) -> &'static [&'static str] {
        &["*.scala", "*.sc"]
    }

    fn language(&self) -> Language {
        tree_sitter_scala::LANGUAGE.into()
    }

    fn extract(&self, tree: &Tree, src: &[u8], path: &str) -> ExtractedFile {
        let mut symbols = Vec::new();
        let mut imports = Vec::new();
        let path_is_test = is_test_path(path);
        walk_scala(
            tree.root_node(),
            path,
            src,
            &[],
            path_is_test,
            &mut symbols,
            &mut imports,
        );
        ExtractedFile {
            symbols,
            imports,
            edges: Vec::new(),
            had_errors: tree.root_node().has_error(),
        }
    }
}

fn walk_scala(
    node: Node<'_>,
    path: &str,
    bytes: &[u8],
    scope: &[String],
    in_test: bool,
    symbols: &mut Vec<ExtractedSymbol>,
    imports: &mut Vec<String>,
) {
    let opts = NormOptions::default();
    let mut cursor = node.walk();
    for child in node.children(&mut cursor) {
        if child.is_extra() || is_comment_kind(child.kind()) {
            continue;
        }
        match child.kind() {
            "import_declaration" => {
                let raw = compact_ws(&node_text(child, bytes));
                let cleaned = raw.trim_start_matches("import").trim().to_string();
                if !cleaned.is_empty() {
                    imports.push(cleaned);
                }
            }
            "class_definition"
            | "trait_definition"
            | "object_definition"
            | "enum_definition" => {
                let kind = match child.kind() {
                    "trait_definition" => "trait",
                    "object_definition" => "object",
                    "enum_definition" => "enum",
                    _ => "class",
                };
                let name = child
                    .child_by_field_name("name")
                    .map(|n| node_text(n, bytes))
                    .unwrap_or_else(|| format!("AnonType_{}", child.start_position().row + 1));
                let full_name = qualify_dot(scope, &name);
                let is_test = in_test || name.ends_with("Spec") || name.ends_with("Test");
                let summary = child.child_by_field_name("body").map(|body| {
                    summarize_brace_container(
                        path,
                        &full_name,
                        child,
                        body,
                        &["function_definition", "function_declaration", "val_definition"],
                        "body",
                        bytes,
                    )
                });
                symbols.push(build_standard_symbol(
                    path,
                    child,
                    bytes,
                    full_name,
                    kind,
                    is_test,
                    opts,
                    summary,
                ));
                if let Some(body) = child.child_by_field_name("body") {
                    let mut next_scope = scope.to_vec();
                    next_scope.push(name);
                    walk_scala(body, path, bytes, &next_scope, is_test, symbols, imports);
                }
            }
            "function_definition" | "function_declaration" => {
                let name = child
                    .child_by_field_name("name")
                    .map(|n| node_text(n, bytes))
                    .unwrap_or_else(|| format!("anon_fn_{}", child.start_position().row + 1));
                let full_name = qualify_dot(scope, &name);
                let kind = if scope.is_empty() { "function" } else { "method" };
                symbols.push(build_standard_symbol(
                    path, child, bytes, full_name, kind, in_test, opts, None,
                ));
            }
            _ => {
                if child.named_child_count() > 0 {
                    walk_scala(child, path, bytes, scope, in_test, symbols, imports);
                }
            }
        }
    }
}
