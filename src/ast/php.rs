use tree_sitter::{Language, Node, Tree};

use super::common::{
    NormOptions, build_standard_symbol, compact_ws, is_comment_kind, node_text, qualify_colons,
    summarize_brace_container,
};
use super::{ExtractedFile, ExtractedSymbol, LanguageExtractor, is_test_path};

pub struct PhpExtractor;

pub static PHP_EXTRACTOR: PhpExtractor = PhpExtractor;

impl LanguageExtractor for PhpExtractor {
    fn id(&self) -> &'static str {
        "php"
    }

    fn matches_path(&self, path: &str) -> bool {
        path.ends_with(".php") || path.ends_with(".phtml")
    }

    fn file_patterns(&self) -> &'static [&'static str] {
        &["*.php", "*.phtml"]
    }

    fn language(&self) -> Language {
        tree_sitter_php::LANGUAGE_PHP.into()
    }

    fn extract(&self, tree: &Tree, src: &[u8], path: &str) -> ExtractedFile {
        let mut symbols = Vec::new();
        let mut imports = Vec::new();
        let path_is_test = is_test_path(path);
        walk_php(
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

fn walk_php(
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
            "namespace_use_declaration" => {
                let mut uc = child.walk();
                for sub in child.named_children(&mut uc) {
                    if sub.kind() == "namespace_use_clause" {
                        let txt = compact_ws(&node_text(sub, bytes));
                        let clean = txt.split(" as ").next().unwrap_or(&txt).trim().to_string();
                        if !clean.is_empty() {
                            imports.push(clean);
                        }
                    }
                }
            }
            "class_declaration"
            | "interface_declaration"
            | "trait_declaration"
            | "enum_declaration" => {
                let kind = match child.kind() {
                    "interface_declaration" => "interface",
                    "trait_declaration" => "trait",
                    "enum_declaration" => "enum",
                    _ => "class",
                };
                let name = child
                    .child_by_field_name("name")
                    .map(|n| node_text(n, bytes))
                    .unwrap_or_else(|| format!("AnonType_{}", child.start_position().row + 1));
                let full_name = qualify_colons(scope, &name);
                let is_test = in_test || name.ends_with("Test");
                let summary = child.child_by_field_name("body").map(|body| {
                    summarize_brace_container(
                        path,
                        &full_name,
                        child,
                        body,
                        &["method_declaration", "property_declaration"],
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
                    walk_php(body, path, bytes, &next_scope, is_test, symbols, imports);
                }
            }
            "function_definition" | "method_declaration" => {
                let kind = if child.kind() == "method_declaration" {
                    "method"
                } else {
                    "function"
                };
                let name = child
                    .child_by_field_name("name")
                    .map(|n| node_text(n, bytes))
                    .unwrap_or_else(|| format!("anon_fn_{}", child.start_position().row + 1));
                let full_name = qualify_colons(scope, &name);
                let is_test = in_test || name.starts_with("test");
                symbols.push(build_standard_symbol(
                    path, child, bytes, full_name, kind, is_test, opts, None,
                ));
            }
            _ => {
                if child.named_child_count() > 0 {
                    walk_php(child, path, bytes, scope, in_test, symbols, imports);
                }
            }
        }
    }
}
