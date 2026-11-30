use tree_sitter::{Language, Node, Tree};

use super::common::{
    NormOptions, build_standard_symbol, compact_ws, is_comment_kind, node_text, qualify_dot,
    summarize_brace_container,
};
use super::{ExtractedFile, ExtractedSymbol, LanguageExtractor, is_test_path};

pub struct CSharpExtractor;

pub static CSHARP_EXTRACTOR: CSharpExtractor = CSharpExtractor;

impl LanguageExtractor for CSharpExtractor {
    fn id(&self) -> &'static str {
        "csharp"
    }

    fn matches_path(&self, path: &str) -> bool {
        path.ends_with(".cs")
    }

    fn file_patterns(&self) -> &'static [&'static str] {
        &["*.cs"]
    }

    fn language(&self) -> Language {
        tree_sitter_c_sharp::LANGUAGE.into()
    }

    fn extract(&self, tree: &Tree, src: &[u8], path: &str) -> ExtractedFile {
        let mut symbols = Vec::new();
        let mut imports = Vec::new();
        let path_is_test = is_test_path(path);
        walk_csharp(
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
            had_errors: tree.root_node().has_error(),
        }
    }
}

fn cs_has_test_attr(node: Node<'_>, bytes: &[u8]) -> bool {
    let mut cursor = node.walk();
    for child in node.children(&mut cursor) {
        if child.kind() == "attribute_list" {
            let txt = compact_ws(&node_text(child, bytes));
            if txt.contains("Fact")
                || txt.contains("Theory")
                || txt.contains("Test")
                || txt.contains("TestMethod")
            {
                return true;
            }
        }
    }
    false
}

fn walk_csharp(
    node: Node<'_>,
    path: &str,
    bytes: &[u8],
    scope: &[String],
    in_test: bool,
    symbols: &mut Vec<ExtractedSymbol>,
    imports: &mut Vec<String>,
) {
    let opts = NormOptions::default();
    let mut active_scope = scope.to_vec();
    let mut cursor = node.walk();
    for child in node.children(&mut cursor) {
        if child.is_extra() || is_comment_kind(child.kind()) {
            continue;
        }
        match child.kind() {
            "using_directive" => {
                if let Some(name_node) = child.child_by_field_name("name") {
                    let target = compact_ws(&node_text(name_node, bytes));
                    if !target.is_empty() {
                        imports.push(target);
                    }
                } else {
                    let raw = node_text(child, bytes);
                    let cleaned = raw
                        .trim()
                        .trim_start_matches("global")
                        .trim()
                        .trim_start_matches("using")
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
            }
            "file_scoped_namespace_declaration" => {
                if let Some(ns_node) = child.child_by_field_name("name") {
                    let ns_name = compact_ws(&node_text(ns_node, bytes));
                    if !ns_name.is_empty() {
                        active_scope = scope.to_vec();
                        active_scope.push(ns_name);
                    }
                }
                walk_csharp(child, path, bytes, &active_scope, in_test, symbols, imports);
            }
            "namespace_declaration" => {
                let ns_name = child
                    .child_by_field_name("name")
                    .map(|n| compact_ws(&node_text(n, bytes)))
                    .unwrap_or_default();
                let mut next_scope = active_scope.clone();
                if !ns_name.is_empty() {
                    next_scope.push(ns_name);
                }
                if let Some(body) = child.child_by_field_name("body") {
                    walk_csharp(body, path, bytes, &next_scope, in_test, symbols, imports);
                } else {
                    walk_csharp(child, path, bytes, &next_scope, in_test, symbols, imports);
                }
            }
            "class_declaration"
            | "struct_declaration"
            | "interface_declaration"
            | "enum_declaration"
            | "record_declaration" => {
                let kind = match child.kind() {
                    "struct_declaration" => "struct",
                    "interface_declaration" => "interface",
                    "enum_declaration" => "enum",
                    "record_declaration" => "record",
                    _ => "class",
                };
                let name = child
                    .child_by_field_name("name")
                    .map(|n| node_text(n, bytes))
                    .unwrap_or_else(|| format!("AnonType_{}", child.start_position().row + 1));
                let full_name = qualify_dot(&active_scope, &name);
                let is_test = in_test
                    || name.ends_with("Test")
                    || name.ends_with("Tests")
                    || cs_has_test_attr(child, bytes);
                let summary = child.child_by_field_name("body").map(|body| {
                    summarize_brace_container(
                        path,
                        &full_name,
                        child,
                        body,
                        &[
                            "method_declaration",
                            "constructor_declaration",
                            "property_declaration",
                            "field_declaration",
                        ],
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
                    let mut next_scope = active_scope.clone();
                    next_scope.push(name);
                    walk_csharp(body, path, bytes, &next_scope, is_test, symbols, imports);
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
                let full_name = qualify_dot(&active_scope, &name);
                let is_test = in_test || cs_has_test_attr(child, bytes);
                symbols.push(build_standard_symbol(
                    path, child, bytes, full_name, kind, is_test, opts, None,
                ));
            }
            _ => {
                if child.named_child_count() > 0 {
                    walk_csharp(child, path, bytes, &active_scope, in_test, symbols, imports);
                }
            }
        }
    }
}
