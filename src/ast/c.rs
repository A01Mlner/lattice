use tree_sitter::{Language, Node, Tree};

use super::common::{
    NormOptions, build_standard_symbol, is_comment_kind, is_noise_callee, node_text,
    qualify_colons, unquote_string,
};
use super::{ExtractedEdge, ExtractedFile, ExtractedSymbol, LanguageExtractor, is_test_path};

pub struct CExtractor;

pub static C_EXTRACTOR: CExtractor = CExtractor;

impl LanguageExtractor for CExtractor {
    fn id(&self) -> &'static str {
        "c"
    }

    fn matches_path(&self, path: &str) -> bool {
        path.ends_with(".c") || path.ends_with(".h")
    }

    fn file_patterns(&self) -> &'static [&'static str] {
        &["*.c", "*.h"]
    }

    fn language(&self) -> Language {
        tree_sitter_c::LANGUAGE.into()
    }

    fn extract(&self, tree: &Tree, src: &[u8], path: &str) -> ExtractedFile {
        let mut symbols = Vec::new();
        let mut imports = Vec::new();
        let mut edges = Vec::new();
        let path_is_test = is_test_path(path);
        walk_c(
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
fn walk_c(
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
            "preproc_include" => {
                if let Some(p) = child.child_by_field_name("path") {
                    let target = unquote_string(&node_text(p, bytes));
                    if !target.is_empty() {
                        imports.push(target);
                    }
                }
            }
            "function_definition" => {
                let name = extract_c_declarator_name(child, bytes)
                    .unwrap_or_else(|| format!("anon_fn_{}", child.start_position().row + 1));
                let full_name = qualify_colons(scope, &name);
                let sym = build_standard_symbol(
                    path, child, bytes, full_name, "function", in_test, opts, None,
                );
                if let Some(body) = child.child_by_field_name("body") {
                    collect_c_calls(body, bytes, &sym.symbol_name, sym.start_line, edges);
                }
                symbols.push(sym);
            }
            "struct_specifier" => {
                if child.child_by_field_name("body").is_some() {
                    let name = child
                        .child_by_field_name("name")
                        .map(|n| node_text(n, bytes))
                        .unwrap_or_else(|| format!("anon_struct_{}", child.start_position().row + 1));
                    let full_name = qualify_colons(scope, &name);
                    symbols.push(build_standard_symbol(
                        path, child, bytes, full_name, "struct", in_test, opts, None,
                    ));
                }
            }
            "enum_specifier" => {
                if child.child_by_field_name("body").is_some() {
                    let name = child
                        .child_by_field_name("name")
                        .map(|n| node_text(n, bytes))
                        .unwrap_or_else(|| format!("anon_enum_{}", child.start_position().row + 1));
                    let full_name = qualify_colons(scope, &name);
                    symbols.push(build_standard_symbol(
                        path, child, bytes, full_name, "enum", in_test, opts, None,
                    ));
                }
            }
            _ => {
                if child.named_child_count() > 0 {
                    walk_c(child, path, bytes, scope, in_test, symbols, imports, edges);
                }
            }
        }
    }
}

fn collect_c_calls(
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
                "field_expression" => func.child_by_field_name("field").map(|n| node_text(n, bytes)),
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
    let mut cursor = node.walk();
    for child in node.named_children(&mut cursor) {
        collect_c_calls(child, bytes, src_symbol, src_start_line, edges);
    }
}

pub(crate) fn extract_c_declarator_name(node: Node<'_>, bytes: &[u8]) -> Option<String> {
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
