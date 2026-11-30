use tree_sitter::{Language, Node, Tree};

use super::common::{
    NormOptions, build_standard_symbol, compact_ws, is_comment_kind, node_text, qualify_dot,
    strip_generic_args, summarize_brace_container,
};
use super::{ExtractedEdge, ExtractedFile, ExtractedSymbol, LanguageExtractor, is_test_path};

pub struct KotlinExtractor;

pub static KOTLIN_EXTRACTOR: KotlinExtractor = KotlinExtractor;

impl LanguageExtractor for KotlinExtractor {
    fn id(&self) -> &'static str {
        "kotlin"
    }

    fn matches_path(&self, path: &str) -> bool {
        path.ends_with(".kt") || path.ends_with(".kts")
    }

    fn file_patterns(&self) -> &'static [&'static str] {
        &["*.kt", "*.kts"]
    }

    fn language(&self) -> Language {
        tree_sitter_kotlin_sg::LANGUAGE.into()
    }

    fn extract(&self, tree: &Tree, src: &[u8], path: &str) -> ExtractedFile {
        let mut symbols = Vec::new();
        let mut imports = Vec::new();
        let mut edges = Vec::new();
        let path_is_test = is_test_path(path);
        walk_kotlin(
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

fn first_child_of_kind<'a>(node: Node<'a>, kind: &str) -> Option<Node<'a>> {
    let mut cursor = node.walk();
    for child in node.children(&mut cursor) {
        if child.kind() == kind {
            return Some(child);
        }
    }
    None
}

fn kt_has_test_annotation(node: Node<'_>, bytes: &[u8]) -> bool {
    if let Some(mods) = first_child_of_kind(node, "modifiers") {
        let txt = compact_ws(&node_text(mods, bytes));
        return txt.contains("@Test");
    }
    false
}

#[allow(clippy::too_many_arguments)]
fn walk_kotlin(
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
            "import_header" => {
                if let Some(ident) = first_child_of_kind(child, "identifier") {
                    let target = compact_ws(&node_text(ident, bytes));
                    if !target.is_empty() {
                        imports.push(target);
                    }
                }
            }
            "class_declaration" | "object_declaration" => {
                let name = first_child_of_kind(child, "type_identifier")
                    .map(|n| node_text(n, bytes))
                    .unwrap_or_else(|| format!("AnonType_{}", child.start_position().row + 1));
                let body = first_child_of_kind(child, "class_body")
                    .or_else(|| first_child_of_kind(child, "enum_class_body"));
                let header_end = body.map(|b| b.start_byte()).unwrap_or(child.end_byte());
                let header = String::from_utf8_lossy(&bytes[child.start_byte()..header_end]);
                let kind = if child.kind() == "object_declaration" {
                    "object"
                } else if header.contains("interface ") {
                    "interface"
                } else if header.contains("enum class ") {
                    "enum"
                } else {
                    "class"
                };
                let full_name = qualify_dot(scope, &name);
                let is_test = in_test || name.ends_with("Test") || name.ends_with("Tests");
                let summary = body.map(|b| {
                    summarize_brace_container(
                        path,
                        &full_name,
                        child,
                        b,
                        &[
                            "function_declaration",
                            "secondary_constructor",
                            "property_declaration",
                        ],
                        "function_body",
                        bytes,
                    )
                });
                let sym = build_standard_symbol(
                    path, child, bytes, full_name, kind, is_test, opts, summary,
                );
                collect_kotlin_delegation(child, bytes, &sym.symbol_name, sym.start_line, edges);
                symbols.push(sym);
                if let Some(b) = body {
                    let mut next_scope = scope.to_vec();
                    next_scope.push(name);
                    walk_kotlin(
                        b,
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
            "function_declaration" => {
                let raw_name = first_child_of_kind(child, "simple_identifier")
                    .map(|n| node_text(n, bytes))
                    .unwrap_or_else(|| format!("anon_fn_{}", child.start_position().row + 1));
                let recv = child
                    .child_by_field_name("receiver")
                    .map(|r| compact_ws(&node_text(r, bytes)));
                let name = match recv {
                    Some(r) if !r.is_empty() => format!("{r}.{raw_name}"),
                    _ => raw_name,
                };
                let full_name = qualify_dot(scope, &name);
                let kind = if scope.is_empty() { "function" } else { "method" };
                let is_test = in_test || kt_has_test_annotation(child, bytes);
                symbols.push(build_standard_symbol(
                    path, child, bytes, full_name, kind, is_test, opts, None,
                ));
            }
            "secondary_constructor" => {
                let full_name = qualify_dot(scope, "constructor");
                symbols.push(build_standard_symbol(
                    path,
                    child,
                    bytes,
                    full_name,
                    "constructor",
                    in_test,
                    opts,
                    None,
                ));
            }
            _ => {
                if child.named_child_count() > 0 {
                    walk_kotlin(child, path, bytes, scope, in_test, symbols, imports, edges);
                }
            }
        }
    }
}

fn collect_kotlin_delegation(
    node: Node<'_>,
    bytes: &[u8],
    src_symbol: &str,
    src_start_line: usize,
    edges: &mut Vec<ExtractedEdge>,
) {
    let mut cursor = node.walk();
    for child in node.named_children(&mut cursor) {
        if child.kind() == "delegation_specifier" {
            let raw = strip_generic_args(&node_text(child, bytes));
            let base = raw
                .split('(')
                .next()
                .unwrap_or(&raw)
                .rsplit('.')
                .next()
                .unwrap_or(&raw)
                .trim()
                .to_string();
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
