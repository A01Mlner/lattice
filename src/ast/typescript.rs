use tree_sitter::{Language, Node, Tree};

use super::common::{
    NormOptions, build_standard_symbol, is_comment_kind, is_noise_callee, node_text, qualify_dot,
    strip_generic_args, summarize_brace_container, unquote_string,
};
use super::{ExtractedEdge, ExtractedFile, ExtractedSymbol, LanguageExtractor, is_test_path};

pub struct TypeScriptExtractor;
pub struct TsxExtractor;

pub static TYPESCRIPT_EXTRACTOR: TypeScriptExtractor = TypeScriptExtractor;
pub static TSX_EXTRACTOR: TsxExtractor = TsxExtractor;

impl LanguageExtractor for TypeScriptExtractor {
    fn id(&self) -> &'static str {
        "typescript"
    }

    fn matches_path(&self, path: &str) -> bool {
        path.ends_with(".ts")
            || path.ends_with(".js")
            || path.ends_with(".mjs")
            || path.ends_with(".cjs")
            || path.ends_with(".mts")
            || path.ends_with(".cts")
    }

    fn file_patterns(&self) -> &'static [&'static str] {
        &["*.ts", "*.js", "*.mjs", "*.cjs", "*.mts", "*.cts"]
    }

    fn language(&self) -> Language {
        tree_sitter_typescript::LANGUAGE_TYPESCRIPT.into()
    }

    fn extract(&self, tree: &Tree, src: &[u8], path: &str) -> ExtractedFile {
        extract_ts(tree, src, path)
    }
}

impl LanguageExtractor for TsxExtractor {
    fn id(&self) -> &'static str {
        "tsx"
    }

    fn matches_path(&self, path: &str) -> bool {
        path.ends_with(".tsx") || path.ends_with(".jsx")
    }

    fn file_patterns(&self) -> &'static [&'static str] {
        &["*.tsx", "*.jsx"]
    }

    fn language(&self) -> Language {
        tree_sitter_typescript::LANGUAGE_TSX.into()
    }

    fn extract(&self, tree: &Tree, src: &[u8], path: &str) -> ExtractedFile {
        extract_ts(tree, src, path)
    }
}

fn extract_ts(tree: &Tree, src: &[u8], path: &str) -> ExtractedFile {
    let mut symbols = Vec::new();
    let mut imports = Vec::new();
    let mut edges = Vec::new();
    let path_is_test = is_test_path(path);
    walk_ts(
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

#[allow(clippy::too_many_arguments)]
fn walk_ts(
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
            "import_statement" | "export_statement" => {
                if let Some(src_node) = child.child_by_field_name("source") {
                    let target = unquote_string(&node_text(src_node, bytes));
                    if !target.is_empty() {
                        imports.push(target);
                    }
                }
                if child.kind() == "export_statement" {
                    walk_ts(child, path, bytes, scope, in_test, symbols, imports, edges);
                }
            }
            "function_declaration" | "generator_function_declaration" => {
                let name = child
                    .child_by_field_name("name")
                    .map(|n| node_text(n, bytes))
                    .unwrap_or_else(|| format!("anon_fn_{}", child.start_position().row + 1));
                let full_name = qualify_dot(scope, &name);
                let sym = build_standard_symbol(
                    path, child, bytes, full_name, "function", in_test, opts, None,
                );
                if let Some(body) = child.child_by_field_name("body") {
                    collect_ts_calls(body, bytes, &sym.symbol_name, sym.start_line, None, edges);
                }
                symbols.push(sym);
            }
            "lexical_declaration" | "variable_declaration" => {
                let mut dc = child.walk();
                for decl in child.children(&mut dc) {
                    if decl.kind() == "variable_declarator" {
                        if let (Some(name_node), Some(val_node)) = (
                            decl.child_by_field_name("name"),
                            decl.child_by_field_name("value"),
                        ) {
                            if matches!(
                                val_node.kind(),
                                "arrow_function" | "function_expression" | "generator_function"
                            ) {
                                let name = node_text(name_node, bytes);
                                let full_name = qualify_dot(scope, &name);
                                let sym = build_standard_symbol(
                                    path, child, bytes, full_name, "function", in_test, opts, None,
                                );
                                if let Some(body) = val_node.child_by_field_name("body") {
                                    collect_ts_calls(
                                        body,
                                        bytes,
                                        &sym.symbol_name,
                                        sym.start_line,
                                        None,
                                        edges,
                                    );
                                }
                                symbols.push(sym);
                            }
                        }
                    }
                }
            }
            "class_declaration" | "abstract_class_declaration" => {
                let name = child
                    .child_by_field_name("name")
                    .map(|n| node_text(n, bytes))
                    .unwrap_or_else(|| format!("AnonClass_{}", child.start_position().row + 1));
                let full_name = qualify_dot(scope, &name);
                let summary = child.child_by_field_name("body").map(|body| {
                    summarize_brace_container(
                        path,
                        &full_name,
                        child,
                        body,
                        &[
                            "method_definition",
                            "abstract_method_signature",
                            "public_field_definition",
                        ],
                        "body",
                        bytes,
                    )
                });
                let sym = build_standard_symbol(
                    path, child, bytes, full_name, "class", in_test, opts, summary,
                );
                collect_ts_heritage(child, bytes, &sym.symbol_name, sym.start_line, edges);
                symbols.push(sym);
                if let Some(body) = child.child_by_field_name("body") {
                    let mut next_scope = scope.to_vec();
                    next_scope.push(name);
                    walk_ts(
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
            "method_definition" => {
                let name = child
                    .child_by_field_name("name")
                    .map(|n| node_text(n, bytes))
                    .unwrap_or_else(|| format!("anon_method_{}", child.start_position().row + 1));
                let full_name = qualify_dot(scope, &name);
                let sym = build_standard_symbol(
                    path, child, bytes, full_name, "method", in_test, opts, None,
                );
                if let Some(body) = child.child_by_field_name("body") {
                    let owner = scope.last().map(String::as_str);
                    collect_ts_calls(body, bytes, &sym.symbol_name, sym.start_line, owner, edges);
                }
                symbols.push(sym);
            }
            "interface_declaration" => {
                let name = child
                    .child_by_field_name("name")
                    .map(|n| node_text(n, bytes))
                    .unwrap_or_else(|| {
                        format!("AnonInterface_{}", child.start_position().row + 1)
                    });
                let full_name = qualify_dot(scope, &name);
                let sym = build_standard_symbol(
                    path,
                    child,
                    bytes,
                    full_name,
                    "interface",
                    in_test,
                    opts,
                    None,
                );
                collect_ts_heritage(child, bytes, &sym.symbol_name, sym.start_line, edges);
                symbols.push(sym);
            }
            "type_alias_declaration" => {
                let name = child
                    .child_by_field_name("name")
                    .map(|n| node_text(n, bytes))
                    .unwrap_or_else(|| format!("AnonType_{}", child.start_position().row + 1));
                let full_name = qualify_dot(scope, &name);
                symbols.push(build_standard_symbol(
                    path, child, bytes, full_name, "type", in_test, opts, None,
                ));
            }
            "enum_declaration" => {
                let name = child
                    .child_by_field_name("name")
                    .map(|n| node_text(n, bytes))
                    .unwrap_or_else(|| format!("AnonEnum_{}", child.start_position().row + 1));
                let full_name = qualify_dot(scope, &name);
                symbols.push(build_standard_symbol(
                    path, child, bytes, full_name, "enum", in_test, opts, None,
                ));
            }
            _ => {
                if child.named_child_count() > 0 {
                    walk_ts(child, path, bytes, scope, in_test, symbols, imports, edges);
                }
            }
        }
    }
}

fn collect_ts_heritage(
    class_node: Node<'_>,
    bytes: &[u8],
    src_symbol: &str,
    src_start_line: usize,
    edges: &mut Vec<ExtractedEdge>,
) {
    let mut cursor = class_node.walk();
    for child in class_node.named_children(&mut cursor) {
        if matches!(
            child.kind(),
            "class_heritage" | "extends_clause" | "implements_clause" | "extends_type_clause"
        ) {
            collect_ts_heritage_targets(child, bytes, src_symbol, src_start_line, edges);
        }
    }
}

fn collect_ts_heritage_targets(
    node: Node<'_>,
    bytes: &[u8],
    src_symbol: &str,
    src_start_line: usize,
    edges: &mut Vec<ExtractedEdge>,
) {
    let mut cursor = node.walk();
    for child in node.named_children(&mut cursor) {
        match child.kind() {
            "extends_clause" | "implements_clause" | "extends_type_clause" => {
                collect_ts_heritage_targets(child, bytes, src_symbol, src_start_line, edges);
            }
            "identifier" | "type_identifier" | "generic_type" | "member_expression" => {
                let raw = strip_generic_args(&node_text(child, bytes));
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
            _ => {}
        }
    }
}

fn collect_ts_calls(
    node: Node<'_>,
    bytes: &[u8],
    src_symbol: &str,
    src_start_line: usize,
    owner: Option<&str>,
    edges: &mut Vec<ExtractedEdge>,
) {
    match node.kind() {
        "call_expression" => {
            if let Some(func) = node.child_by_field_name("function") {
                let dst = match func.kind() {
                    "identifier" => Some(node_text(func, bytes)),
                    "member_expression" => {
                        let prop = func
                            .child_by_field_name("property")
                            .map(|n| node_text(n, bytes));
                        let obj = func.child_by_field_name("object").map(|n| node_text(n, bytes));
                        match (obj.as_deref().map(str::trim), prop, owner) {
                            (Some("this"), Some(p), Some(cls)) => Some(format!("{cls}.{p}")),
                            (Some("console"), Some(p), _) => Some(format!("console.{p}")),
                            (Some("JSON"), Some(p), _) => Some(format!("JSON.{p}")),
                            (_, Some(p), _) => Some(p),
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
        "new_expression" => {
            if let Some(ctor) = node.child_by_field_name("constructor") {
                let raw = strip_generic_args(&node_text(ctor, bytes));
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
            "function_declaration"
                | "generator_function_declaration"
                | "class_declaration"
                | "abstract_class_declaration"
                | "method_definition"
        ) {
            collect_ts_calls(child, bytes, src_symbol, src_start_line, owner, edges);
        }
    }
}
