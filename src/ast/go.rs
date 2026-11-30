use tree_sitter::{Language, Node, Tree};

use super::common::{
    NormOptions, build_standard_symbol, compact_ws, is_comment_kind, is_noise_callee, node_text,
    unquote_string,
};
use super::{ExtractedEdge, ExtractedFile, ExtractedSymbol, LanguageExtractor, is_test_path};

pub struct GoExtractor;

pub static GO_EXTRACTOR: GoExtractor = GoExtractor;

impl LanguageExtractor for GoExtractor {
    fn id(&self) -> &'static str {
        "go"
    }

    fn matches_path(&self, path: &str) -> bool {
        path.ends_with(".go")
    }

    fn file_patterns(&self) -> &'static [&'static str] {
        &["*.go"]
    }

    fn language(&self) -> Language {
        tree_sitter_go::LANGUAGE.into()
    }

    fn extract(&self, tree: &Tree, src: &[u8], path: &str) -> ExtractedFile {
        let mut symbols = Vec::new();
        let mut imports = Vec::new();
        let mut edges = Vec::new();
        let path_is_test = is_test_path(path);
        walk_go(
            tree.root_node(),
            path,
            src,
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

fn walk_go(
    node: Node<'_>,
    path: &str,
    bytes: &[u8],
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
            "import_spec" => {
                if let Some(p) = child.child_by_field_name("path") {
                    let target = unquote_string(&node_text(p, bytes));
                    if !target.is_empty() {
                        imports.push(target);
                    }
                }
            }
            "function_declaration" => {
                let name = child
                    .child_by_field_name("name")
                    .map(|n| node_text(n, bytes))
                    .unwrap_or_else(|| format!("anon_fn_{}", child.start_position().row + 1));
                let is_test = in_test || name.starts_with("Test") || name.starts_with("Benchmark");
                let sym = build_standard_symbol(
                    path, child, bytes, name, "function", is_test, opts, None,
                );
                if let Some(body) = child.child_by_field_name("body") {
                    collect_go_calls(body, bytes, &sym.symbol_name, sym.start_line, None, edges);
                }
                symbols.push(sym);
            }
            "method_declaration" => {
                let method_name = child
                    .child_by_field_name("name")
                    .map(|n| node_text(n, bytes))
                    .unwrap_or_else(|| format!("anon_method_{}", child.start_position().row + 1));
                let (recv_var, recv_type) = child
                    .child_by_field_name("receiver")
                    .map(|r| extract_go_receiver_info(r, bytes))
                    .unwrap_or_default();
                let full_name = if recv_type.is_empty() {
                    method_name
                } else {
                    format!("{recv_type}.{method_name}")
                };
                let sym = build_standard_symbol(
                    path, child, bytes, full_name, "method", in_test, opts, None,
                );
                if let Some(body) = child.child_by_field_name("body") {
                    let recv_ctx = (!recv_var.is_empty() && !recv_type.is_empty())
                        .then_some((recv_var.as_str(), recv_type.as_str()));
                    collect_go_calls(
                        body,
                        bytes,
                        &sym.symbol_name,
                        sym.start_line,
                        recv_ctx,
                        edges,
                    );
                }
                symbols.push(sym);
            }
            "type_spec" => {
                let name = child
                    .child_by_field_name("name")
                    .map(|n| node_text(n, bytes))
                    .unwrap_or_else(|| format!("AnonType_{}", child.start_position().row + 1));
                let type_node = child.child_by_field_name("type");
                let kind = match type_node.map(|t| t.kind()) {
                    Some("struct_type") => "struct",
                    Some("interface_type") => "interface",
                    _ => "type",
                };
                let sym = build_standard_symbol(
                    path, child, bytes, name, kind, in_test, opts, None,
                );
                if let Some(tn) = type_node {
                    collect_go_embedded(tn, bytes, &sym.symbol_name, sym.start_line, edges);
                }
                symbols.push(sym);
            }
            _ => {
                if child.named_child_count() > 0 {
                    walk_go(child, path, bytes, in_test, symbols, imports, edges);
                }
            }
        }
    }
}

fn extract_go_receiver_info(recv: Node<'_>, bytes: &[u8]) -> (String, String) {
    let mut cursor = recv.walk();
    for child in recv.named_children(&mut cursor) {
        if child.kind() == "parameter_declaration" {
            let var_name = child
                .child_by_field_name("name")
                .map(|n| node_text(n, bytes))
                .unwrap_or_default();
            let type_name = child
                .child_by_field_name("type")
                .map(|ty| clean_go_type_name(&node_text(ty, bytes)))
                .unwrap_or_default();
            return (var_name, type_name);
        }
    }
    (String::new(), String::new())
}

fn collect_go_embedded(
    type_node: Node<'_>,
    bytes: &[u8],
    src_symbol: &str,
    src_start_line: usize,
    edges: &mut Vec<ExtractedEdge>,
) {
    match type_node.kind() {
        "struct_type" => {
            let mut cursor = type_node.walk();
            for child in type_node.named_children(&mut cursor) {
                if child.kind() == "field_declaration_list" {
                    let mut fc = child.walk();
                    for f in child.named_children(&mut fc) {
                        if f.kind() == "field_declaration" && f.child_by_field_name("name").is_none()
                        {
                            if let Some(ty) = f.child_by_field_name("type") {
                                let base = clean_go_type_name(&node_text(ty, bytes));
                                let bare = base.rsplit('.').next().unwrap_or(&base).trim().to_string();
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
        }
        "interface_type" => {
            let mut cursor = type_node.walk();
            for child in type_node.named_children(&mut cursor) {
                if matches!(child.kind(), "type_elem" | "type_identifier" | "qualified_type") {
                    let raw = clean_go_type_name(&node_text(child, bytes));
                    let bare = raw.rsplit('.').next().unwrap_or(&raw).trim().to_string();
                    if !bare.is_empty() && !bare.contains(' ') {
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
        _ => {}
    }
}

fn collect_go_calls(
    node: Node<'_>,
    bytes: &[u8],
    src_symbol: &str,
    src_start_line: usize,
    recv_ctx: Option<(&str, &str)>,
    edges: &mut Vec<ExtractedEdge>,
) {
    match node.kind() {
        "call_expression" => {
            if let Some(func) = node.child_by_field_name("function") {
                let dst = match func.kind() {
                    "identifier" => Some(node_text(func, bytes)),
                    "selector_expression" => {
                        let field = func
                            .child_by_field_name("field")
                            .map(|n| node_text(n, bytes));
                        let operand = func
                            .child_by_field_name("operand")
                            .map(|n| node_text(n, bytes));
                        match (operand.as_deref().map(str::trim), field, recv_ctx) {
                            (Some(op), Some(f), Some((rvar, rtype))) if op == rvar => {
                                Some(format!("{rtype}.{f}"))
                            }
                            (Some(op), Some(f), _)
                                if op.chars().next().is_some_and(|c| c.is_ascii_lowercase())
                                    && matches!(op, "fmt") =>
                            {
                                Some(format!("{op}.{f}"))
                            }
                            (_, Some(f), _) => Some(f),
                            _ => None,
                        }
                    }
                    _ => None,
                };
                if let Some(d) = dst {
                    if !is_noise_callee(&d) {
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
        "composite_literal" => {
            if let Some(ty) = node.child_by_field_name("type") {
                let raw = clean_go_type_name(&node_text(ty, bytes));
                let bare = raw.rsplit('.').next().unwrap_or(&raw).trim().to_string();
                if !bare.is_empty()
                    && bare.chars().next().is_some_and(|c| c.is_ascii_uppercase())
                    && !is_noise_callee(&bare)
                {
                    edges.push(ExtractedEdge {
                        src_symbol: src_symbol.to_string(),
                        src_start_line,
                        dst_symbol: bare,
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
        collect_go_calls(child, bytes, src_symbol, src_start_line, recv_ctx, edges);
    }
}

fn clean_go_type_name(raw: &str) -> String {
    let compact = compact_ws(raw);
    let stripped = compact.trim().trim_start_matches('*').trim();
    match stripped.find('[') {
        Some(idx) => stripped[..idx].trim().to_string(),
        None => stripped.to_string(),
    }
}
