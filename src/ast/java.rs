use tree_sitter::{Language, Node, Tree};

use super::common::{
    NormOptions, build_standard_symbol, compact_ws, is_comment_kind, is_noise_callee, node_text,
    qualify_dot, strip_generic_args, summarize_brace_container,
};
use super::{ExtractedEdge, ExtractedFile, ExtractedSymbol, LanguageExtractor, is_test_path};

pub struct JavaExtractor;

pub static JAVA_EXTRACTOR: JavaExtractor = JavaExtractor;

impl LanguageExtractor for JavaExtractor {
    fn id(&self) -> &'static str {
        "java"
    }

    fn matches_path(&self, path: &str) -> bool {
        path.ends_with(".java")
    }

    fn file_patterns(&self) -> &'static [&'static str] {
        &["*.java"]
    }

    fn language(&self) -> Language {
        tree_sitter_java::LANGUAGE.into()
    }

    fn extract(&self, tree: &Tree, src: &[u8], path: &str) -> ExtractedFile {
        let mut symbols = Vec::new();
        let mut imports = Vec::new();
        let mut edges = Vec::new();
        let path_is_test = is_test_path(path);
        walk_java(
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

fn java_has_test_annotation(node: Node<'_>, bytes: &[u8]) -> bool {
    let mut cursor = node.walk();
    for child in node.children(&mut cursor) {
        if child.kind() == "modifiers" {
            let txt = compact_ws(&node_text(child, bytes));
            if txt.contains("@Test")
                || txt.contains("@ParameterizedTest")
                || txt.contains("@RepeatedTest")
            {
                return true;
            }
        }
    }
    false
}

#[allow(clippy::too_many_arguments)]
fn walk_java(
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
                let raw = node_text(child, bytes);
                let cleaned = raw
                    .trim()
                    .trim_start_matches("import")
                    .trim()
                    .trim_start_matches("static")
                    .trim()
                    .trim_end_matches(';')
                    .trim()
                    .to_string();
                if !cleaned.is_empty() {
                    imports.push(cleaned);
                }
            }
            "class_declaration"
            | "interface_declaration"
            | "enum_declaration"
            | "record_declaration" => {
                let kind = match child.kind() {
                    "interface_declaration" => "interface",
                    "enum_declaration" => "enum",
                    "record_declaration" => "record",
                    _ => "class",
                };
                let name = child
                    .child_by_field_name("name")
                    .map(|n| node_text(n, bytes))
                    .unwrap_or_else(|| format!("AnonType_{}", child.start_position().row + 1));
                let full_name = qualify_dot(scope, &name);
                let is_test = in_test || name.ends_with("Test") || name.ends_with("Tests");
                let summary = child.child_by_field_name("body").map(|body| {
                    summarize_brace_container(
                        path,
                        &full_name,
                        child,
                        body,
                        &[
                            "method_declaration",
                            "constructor_declaration",
                            "field_declaration",
                        ],
                        "body",
                        bytes,
                    )
                });
                let sym = build_standard_symbol(
                    path, child, bytes, full_name, kind, is_test, opts, summary,
                );
                collect_java_implements(child, bytes, &sym.symbol_name, sym.start_line, edges);
                symbols.push(sym);
                if let Some(body) = child.child_by_field_name("body") {
                    let mut next_scope = scope.to_vec();
                    next_scope.push(name);
                    walk_java(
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
            "method_declaration" | "constructor_declaration" => {
                let kind = if child.kind() == "constructor_declaration" {
                    "constructor"
                } else {
                    "method"
                };
                let name = child
                    .child_by_field_name("name")
                    .map(|n| node_text(n, bytes))
                    .unwrap_or_else(|| format!("anon_method_{}", child.start_position().row + 1));
                let full_name = qualify_dot(scope, &name);
                let is_test = in_test || java_has_test_annotation(child, bytes);
                let sym = build_standard_symbol(
                    path, child, bytes, full_name, kind, is_test, opts, None,
                );
                if let Some(body) = child.child_by_field_name("body") {
                    let owner = scope.last().map(String::as_str);
                    collect_java_calls(body, bytes, &sym.symbol_name, sym.start_line, owner, edges);
                }
                symbols.push(sym);
            }
            _ => {
                if child.named_child_count() > 0 {
                    walk_java(child, path, bytes, scope, in_test, symbols, imports, edges);
                }
            }
        }
    }
}

fn collect_java_implements(
    type_node: Node<'_>,
    bytes: &[u8],
    src_symbol: &str,
    src_start_line: usize,
    edges: &mut Vec<ExtractedEdge>,
) {
    let mut cursor = type_node.walk();
    for child in type_node.named_children(&mut cursor) {
        if matches!(
            child.kind(),
            "superclass" | "super_interfaces" | "extends_interfaces"
        ) {
            collect_java_type_list(child, bytes, src_symbol, src_start_line, edges);
        }
    }
}

fn collect_java_type_list(
    node: Node<'_>,
    bytes: &[u8],
    src_symbol: &str,
    src_start_line: usize,
    edges: &mut Vec<ExtractedEdge>,
) {
    match node.kind() {
        "type_identifier" | "scoped_type_identifier" => {
            let raw = strip_generic_args(&node_text(node, bytes));
            let clean = raw.rsplit('.').next().unwrap_or(&raw).trim().to_string();
            if !clean.is_empty() {
                edges.push(ExtractedEdge {
                    src_symbol: src_symbol.to_string(),
                    src_start_line,
                    dst_symbol: clean,
                    edge_kind: "implements".to_string(),
                    confidence: 1.0,
                });
            }
        }
        "generic_type" => {
            let raw = strip_generic_args(&node_text(node, bytes));
            let clean = raw.rsplit('.').next().unwrap_or(&raw).trim().to_string();
            if !clean.is_empty() {
                edges.push(ExtractedEdge {
                    src_symbol: src_symbol.to_string(),
                    src_start_line,
                    dst_symbol: clean,
                    edge_kind: "implements".to_string(),
                    confidence: 1.0,
                });
            }
        }
        _ => {
            let mut cursor = node.walk();
            for child in node.named_children(&mut cursor) {
                collect_java_type_list(child, bytes, src_symbol, src_start_line, edges);
            }
        }
    }
}

fn collect_java_calls(
    node: Node<'_>,
    bytes: &[u8],
    src_symbol: &str,
    src_start_line: usize,
    owner: Option<&str>,
    edges: &mut Vec<ExtractedEdge>,
) {
    match node.kind() {
        "method_invocation" => {
            if let Some(name_node) = node.child_by_field_name("name") {
                let method = node_text(name_node, bytes);
                let obj = node
                    .child_by_field_name("object")
                    .map(|n| node_text(n, bytes));
                let dst = match (obj.as_deref().map(str::trim), owner) {
                    (Some("this"), Some(cls)) => format!("{cls}.{method}"),
                    (None, Some(cls)) if !is_noise_callee(&method) => {
                        edges.push(ExtractedEdge {
                            src_symbol: src_symbol.to_string(),
                            src_start_line,
                            dst_symbol: format!("{cls}.{method}"),
                            edge_kind: "calls".to_string(),
                            confidence: 1.0,
                        });
                        method
                    }
                    _ => method,
                };
                if !is_noise_callee(&dst) {
                    edges.push(ExtractedEdge {
                        src_symbol: src_symbol.to_string(),
                        src_start_line,
                        dst_symbol: dst,
                        edge_kind: "calls".to_string(),
                        confidence: 1.0,
                    });
                }
            }
        }
        "object_creation_expression" => {
            if let Some(ty) = node.child_by_field_name("type") {
                let raw = strip_generic_args(&node_text(ty, bytes));
                let clean = raw.rsplit('.').next().unwrap_or(&raw).trim().to_string();
                if !clean.is_empty() && !is_noise_callee(&clean) {
                    edges.push(ExtractedEdge {
                        src_symbol: src_symbol.to_string(),
                        src_start_line,
                        dst_symbol: clean,
                        edge_kind: "calls".to_string(),
                        confidence: 1.0,
                    });
                }
            }
        }
        _ => {}
    }
    let mut cursor = node.walk();
    for child in node.named_children(&mut cursor) {
        if !matches!(
            child.kind(),
            "class_declaration" | "method_declaration" | "constructor_declaration"
        ) {
            collect_java_calls(child, bytes, src_symbol, src_start_line, owner, edges);
        }
    }
}
