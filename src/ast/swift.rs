use tree_sitter::{Language, Node, Tree};

use super::common::{
    NormOptions, build_standard_symbol, compact_ws, is_comment_kind, node_text, qualify_dot,
    strip_generic_args, summarize_brace_container,
};
use super::{ExtractedEdge, ExtractedFile, ExtractedSymbol, LanguageExtractor, is_test_path};

pub struct SwiftExtractor;

pub static SWIFT_EXTRACTOR: SwiftExtractor = SwiftExtractor;

impl LanguageExtractor for SwiftExtractor {
    fn id(&self) -> &'static str {
        "swift"
    }

    fn matches_path(&self, path: &str) -> bool {
        path.ends_with(".swift")
    }

    fn file_patterns(&self) -> &'static [&'static str] {
        &["*.swift"]
    }

    fn language(&self) -> Language {
        tree_sitter_swift::LANGUAGE.into()
    }

    fn extract(&self, tree: &Tree, src: &[u8], path: &str) -> ExtractedFile {
        let mut symbols = Vec::new();
        let mut imports = Vec::new();
        let mut edges = Vec::new();
        let path_is_test = is_test_path(path);
        walk_swift(
            tree.root_node(),
            path,
            src,
            &[],
            path_is_test,
            &mut symbols,
            &mut imports,
            &mut edges,
        );
        ExtractedFile {
            symbols,
            imports,
            edges,
            had_errors: tree.root_node().has_error(),
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn walk_swift(
    node: Node<'_>,
    path: &str,
    bytes: &[u8],
    scope: &[String],
    in_test: bool,
    symbols: &mut Vec<ExtractedSymbol>,
    imports: &mut Vec<String>,
    edges: &mut Vec<ExtractedEdge>,
) {
    let opts = NormOptions::default();
    let mut cursor = node.walk();
    for child in node.children(&mut cursor) {
        if child.is_extra() || is_comment_kind(child.kind()) {
            continue;
        }
        match child.kind() {
            "import_declaration" => {
                let mut ic = child.walk();
                for sub in child.named_children(&mut ic) {
                    if sub.kind() == "identifier" {
                        let target = compact_ws(&node_text(sub, bytes));
                        if !target.is_empty() {
                            imports.push(target);
                        }
                    }
                }
            }
            "class_declaration" | "protocol_declaration" => {
                let kind = if child.kind() == "protocol_declaration" {
                    "protocol".to_string()
                } else {
                    child
                        .child_by_field_name("declaration_kind")
                        .map(|n| node_text(n, bytes))
                        .unwrap_or_else(|| "class".to_string())
                };
                let name = child
                    .child_by_field_name("name")
                    .map(|n| compact_ws(&node_text(n, bytes)))
                    .unwrap_or_else(|| format!("AnonType_{}", child.start_position().row + 1));
                let full_name = qualify_dot(scope, &name);
                let is_test = in_test || name.ends_with("Tests") || name.ends_with("Test");
                let summary = child.child_by_field_name("body").map(|body| {
                    summarize_brace_container(
                        path,
                        &full_name,
                        child,
                        body,
                        &[
                            "function_declaration",
                            "protocol_function_declaration",
                            "init_declaration",
                            "property_declaration",
                        ],
                        "body",
                        bytes,
                    )
                });
                let sym = build_standard_symbol(
                    path, child, bytes, full_name, &kind, is_test, opts, summary,
                );
                collect_swift_inheritance(child, bytes, &sym.symbol_name, sym.start_line, edges);
                symbols.push(sym);
                if let Some(body) = child.child_by_field_name("body") {
                    let mut next_scope = scope.to_vec();
                    next_scope.push(name);
                    walk_swift(
                        body,
                        path,
                        bytes,
                        &next_scope,
                        is_test,
                        symbols,
                        imports,
                        edges,
                    );
                }
            }
            "function_declaration" | "protocol_function_declaration" | "init_declaration" => {
                let name = child
                    .child_by_field_name("name")
                    .map(|n| node_text(n, bytes))
                    .unwrap_or_else(|| {
                        if child.kind() == "init_declaration" {
                            "init".to_string()
                        } else {
                            format!("anon_fn_{}", child.start_position().row + 1)
                        }
                    });
                let full_name = qualify_dot(scope, &name);
                let kind = if child.kind() == "init_declaration" {
                    "constructor"
                } else if scope.is_empty() {
                    "function"
                } else {
                    "method"
                };
                let is_test = in_test || name.starts_with("test");
                symbols.push(build_standard_symbol(
                    path, child, bytes, full_name, kind, is_test, opts, None,
                ));
            }
            _ => {
                if child.named_child_count() > 0 {
                    walk_swift(child, path, bytes, scope, in_test, symbols, imports, edges);
                }
            }
        }
    }
}

fn collect_swift_inheritance(
    node: Node<'_>,
    bytes: &[u8],
    src_symbol: &str,
    src_start_line: usize,
    edges: &mut Vec<ExtractedEdge>,
) {
    let mut cursor = node.walk();
    for child in node.named_children(&mut cursor) {
        if child.kind() == "inheritance_specifier" {
            let raw = strip_generic_args(&node_text(child, bytes));
            let base = raw.rsplit('.').next().unwrap_or(&raw).trim().to_string();
            if !base.is_empty() {
                edges.push(ExtractedEdge {
                    src_symbol: src_symbol.to_string(),
                    src_start_line,
                    dst_symbol: base,
                    edge_kind: "implements".to_string(),
                    confidence: 1.0,
                });
            }
        }
    }
}
