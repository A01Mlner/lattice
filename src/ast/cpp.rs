use tree_sitter::{Language, Node, Tree};

use super::common::{
    NormOptions, build_standard_symbol, is_comment_kind, is_noise_callee, node_text,
    qualify_colons, strip_generic_args, summarize_brace_container, unquote_string,
};
use super::{ExtractedEdge, ExtractedFile, ExtractedSymbol, LanguageExtractor, is_test_path};

pub struct CppExtractor;

pub static CPP_EXTRACTOR: CppExtractor = CppExtractor;

impl LanguageExtractor for CppExtractor {
    fn id(&self) -> &'static str {
        "cpp"
    }

    fn matches_path(&self, path: &str) -> bool {
        path.ends_with(".cpp")
            || path.ends_with(".cc")
            || path.ends_with(".cxx")
            || path.ends_with(".hpp")
            || path.ends_with(".hh")
            || path.ends_with(".hxx")
    }

    fn file_patterns(&self) -> &'static [&'static str] {
        &["*.cpp", "*.cc", "*.cxx", "*.hpp", "*.hh", "*.hxx"]
    }

    fn language(&self) -> Language {
        tree_sitter_cpp::LANGUAGE.into()
    }

    fn extract(&self, tree: &Tree, src: &[u8], path: &str) -> ExtractedFile {
        let mut symbols = Vec::new();
        let mut imports = Vec::new();
        let mut edges = Vec::new();
        let path_is_test = is_test_path(path);
        walk_cpp(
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

fn extract_cpp_declarator_name(node: Node<'_>, bytes: &[u8]) -> Option<String> {
    let mut cur = node.child_by_field_name("declarator")?;
    for _ in 0..12 {
        match cur.kind() {
            "identifier" | "field_identifier" | "type_identifier" | "destructor_name"
            | "operator_name" | "qualified_identifier" => {
                return Some(node_text(cur, bytes));
            }
            _ => {
                if let Some(inner) = cur.child_by_field_name("declarator") {
                    cur = inner;
                } else {
                    break;
                }
            }
        }
    }
    None
}

#[allow(clippy::too_many_arguments)]
fn walk_cpp(
    node: Node<'_>,
    path: &str,
    bytes: &[u8],
    scope: &[String],
    in_test: bool,
    symbols: &mut Vec<ExtractedSymbol>,
    imports: &mut Vec<String>,
    edges: &mut Vec<ExtractedEdge>,
) {
    let mut cursor = node.walk();
    for child in node.children(&mut cursor) {
        if child.is_extra() || is_comment_kind(child.kind()) {
            continue;
        }
        match child.kind() {
            "preproc_include" => {
                if let Some(p) = child.child_by_field_name("path") {
                    let target = unquote_string(&node_text(p, bytes));
                    if !target.is_empty() {
                        imports.push(target);
                    }
                }
            }
            "namespace_definition" => {
                let ns_name = child
                    .child_by_field_name("name")
                    .map(|n| node_text(n, bytes))
                    .unwrap_or_default();
                if let Some(body) = child.child_by_field_name("body") {
                    let mut next_scope = scope.to_vec();
                    if !ns_name.is_empty() {
                        next_scope.push(ns_name);
                    }
                    walk_cpp(
                        body,
                        path,
                        bytes,
                        &next_scope,
                        in_test,
                        symbols,
                        imports,
                        edges,
                    );
                }
            }
            "template_declaration" => {
                let mut tc = child.walk();
                for sub in child.named_children(&mut tc) {
                    if matches!(
                        sub.kind(),
                        "function_definition" | "class_specifier" | "struct_specifier"
                    ) {
                        handle_cpp_item(
                            child, sub, path, bytes, scope, in_test, symbols, imports, edges,
                        );
                        break;
                    }
                }
            }
            "function_definition" | "class_specifier" | "struct_specifier" | "enum_specifier" => {
                handle_cpp_item(
                    child, child, path, bytes, scope, in_test, symbols, imports, edges,
                );
            }
            _ => {
                if child.named_child_count() > 0 {
                    walk_cpp(child, path, bytes, scope, in_test, symbols, imports, edges);
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn handle_cpp_item(
    hash_node: Node<'_>,
    def_node: Node<'_>,
    path: &str,
    bytes: &[u8],
    scope: &[String],
    in_test: bool,
    symbols: &mut Vec<ExtractedSymbol>,
    imports: &mut Vec<String>,
    edges: &mut Vec<ExtractedEdge>,
) {
    let opts = NormOptions::default();
    match def_node.kind() {
        "function_definition" => {
            let name = extract_cpp_declarator_name(def_node, bytes)
                .unwrap_or_else(|| format!("anon_fn_{}", def_node.start_position().row + 1));
            let full_name = qualify_colons(scope, &name);
            let kind = if scope.is_empty() || name.contains("::") {
                "function"
            } else {
                "method"
            };
            let sym = build_standard_symbol(
                path, hash_node, bytes, full_name, kind, in_test, opts, None,
            );
            if let Some(body) = def_node.child_by_field_name("body") {
                collect_cpp_calls(body, bytes, &sym.symbol_name, sym.start_line, edges);
            }
            symbols.push(sym);
        }
        "class_specifier" | "struct_specifier" => {
            if let Some(body) = def_node.child_by_field_name("body") {
                let kind = if def_node.kind() == "class_specifier" {
                    "class"
                } else {
                    "struct"
                };
                let name = def_node
                    .child_by_field_name("name")
                    .map(|n| node_text(n, bytes))
                    .unwrap_or_else(|| format!("Anon_{}", def_node.start_position().row + 1));
                let full_name = qualify_colons(scope, &name);
                let summary = summarize_brace_container(
                    path,
                    &full_name,
                    hash_node,
                    body,
                    &["function_definition", "declaration", "field_declaration"],
                    "body",
                    bytes,
                );
                let sym = build_standard_symbol(
                    path,
                    hash_node,
                    bytes,
                    full_name,
                    kind,
                    in_test,
                    opts,
                    Some(summary),
                );
                collect_cpp_bases(def_node, bytes, &sym.symbol_name, sym.start_line, edges);
                symbols.push(sym);
                let mut next_scope = scope.to_vec();
                next_scope.push(name);
                walk_cpp(
                    body,
                    path,
                    bytes,
                    &next_scope,
                    in_test,
                    symbols,
                    imports,
                    edges,
                );
            }
        }
        "enum_specifier" => {
            if def_node.child_by_field_name("body").is_some() {
                let name = def_node
                    .child_by_field_name("name")
                    .map(|n| node_text(n, bytes))
                    .unwrap_or_else(|| format!("AnonEnum_{}", def_node.start_position().row + 1));
                let full_name = qualify_colons(scope, &name);
                symbols.push(build_standard_symbol(
                    path, hash_node, bytes, full_name, "enum", in_test, opts, None,
                ));
            }
        }
        _ => {}
    }
}

fn collect_cpp_bases(
    class_node: Node<'_>,
    bytes: &[u8],
    src_symbol: &str,
    src_start_line: usize,
    edges: &mut Vec<ExtractedEdge>,
) {
    let mut cursor = class_node.walk();
    for child in class_node.named_children(&mut cursor) {
        if child.kind() == "base_class_clause" {
            let mut bc = child.walk();
            for sub in child.named_children(&mut bc) {
                if matches!(
                    sub.kind(),
                    "type_identifier" | "qualified_identifier" | "template_type"
                ) {
                    let raw = strip_generic_args(&node_text(sub, bytes));
                    let bare = raw.rsplit("::").next().unwrap_or(&raw).trim().to_string();
                    if !bare.is_empty() {
                        edges.push(ExtractedEdge {
                            src_symbol: src_symbol.to_string(),
                            src_start_line,
                            dst_symbol: bare,
                            edge_kind: "implements".to_string(),
                            confidence: 1.0,
                        });
                    }
                }
            }
        }
    }
}

fn collect_cpp_calls(
    node: Node<'_>,
    bytes: &[u8],
    src_symbol: &str,
    src_start_line: usize,
    edges: &mut Vec<ExtractedEdge>,
) {
    if node.kind() == "call_expression" {
        if let Some(func) = node.child_by_field_name("function") {
            let dst = match func.kind() {
                "identifier" => Some(node_text(func, bytes)),
                "qualified_identifier" => {
                    let raw = strip_generic_args(&node_text(func, bytes));
                    Some(raw.rsplit("::").next().unwrap_or(&raw).trim().to_string())
                }
                "field_expression" => func.child_by_field_name("field").map(|n| node_text(n, bytes)),
                _ => None,
            };
            if let Some(d) = dst {
                if !d.is_empty() && !is_noise_callee(&d) {
                    edges.push(ExtractedEdge {
                        src_symbol: src_symbol.to_string(),
                        src_start_line,
                        dst_symbol: d,
                        edge_kind: "calls".to_string(),
                        confidence: 1.0,
                    });
                }
            }
        }
    }
    let mut cursor = node.walk();
    for child in node.named_children(&mut cursor) {
        if !matches!(
            child.kind(),
            "function_definition" | "class_specifier" | "struct_specifier"
        ) {
            collect_cpp_calls(child, bytes, src_symbol, src_start_line, edges);
        }
    }
}
