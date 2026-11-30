use tree_sitter::{Language, Node, Tree};

use super::common::{
    NormOptions, build_standard_symbol, is_comment_kind, node_text, qualify_dot, unquote_string,
};
use super::{ExtractedFile, ExtractedSymbol, LanguageExtractor, is_test_path};

pub struct ProtoExtractor;

pub static PROTO_EXTRACTOR: ProtoExtractor = ProtoExtractor;

impl LanguageExtractor for ProtoExtractor {
    fn id(&self) -> &'static str {
        "proto"
    }

    fn matches_path(&self, path: &str) -> bool {
        path.ends_with(".proto")
    }

    fn file_patterns(&self) -> &'static [&'static str] {
        &["*.proto"]
    }

    fn language(&self) -> Language {
        tree_sitter_proto::LANGUAGE.into()
    }

    fn extract(&self, tree: &Tree, src: &[u8], path: &str) -> ExtractedFile {
        let mut symbols = Vec::new();
        let mut imports = Vec::new();
        let path_is_test = is_test_path(path);
        walk_proto(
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

fn find_child_kind<'a>(node: Node<'a>, kind: &str) -> Option<Node<'a>> {
    let mut cursor = node.walk();
    for child in node.named_children(&mut cursor) {
        if child.kind() == kind {
            return Some(child);
        }
    }
    None
}

fn walk_proto(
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
            "import" => {
                if let Some(p) = child
                    .child_by_field_name("path")
                    .or_else(|| find_child_kind(child, "string"))
                {
                    let target = unquote_string(&node_text(p, bytes));
                    if !target.is_empty() {
                        imports.push(target);
                    }
                }
            }
            "message" => {
                let name = find_child_kind(child, "message_name")
                    .map(|n| node_text(n, bytes))
                    .unwrap_or_else(|| format!("AnonMessage_{}", child.start_position().row + 1));
                let full_name = qualify_dot(scope, &name);
                symbols.push(build_standard_symbol(
                    path, child, bytes, full_name, "message", in_test, opts, None,
                ));
                if let Some(body) = find_child_kind(child, "message_body") {
                    let mut next_scope = scope.to_vec();
                    next_scope.push(name);
                    walk_proto(body, path, bytes, &next_scope, in_test, symbols, imports);
                }
            }
            "service" => {
                let name = find_child_kind(child, "service_name")
                    .map(|n| node_text(n, bytes))
                    .unwrap_or_else(|| format!("AnonService_{}", child.start_position().row + 1));
                let full_name = qualify_dot(scope, &name);
                symbols.push(build_standard_symbol(
                    path, child, bytes, full_name, "service", in_test, opts, None,
                ));
                let mut next_scope = scope.to_vec();
                next_scope.push(name);
                walk_proto(child, path, bytes, &next_scope, in_test, symbols, imports);
            }
            "rpc" => {
                let name = find_child_kind(child, "rpc_name")
                    .map(|n| node_text(n, bytes))
                    .unwrap_or_else(|| format!("anon_rpc_{}", child.start_position().row + 1));
                let full_name = qualify_dot(scope, &name);
                symbols.push(build_standard_symbol(
                    path, child, bytes, full_name, "rpc", in_test, opts, None,
                ));
            }
            "enum" => {
                let name = find_child_kind(child, "enum_name")
                    .map(|n| node_text(n, bytes))
                    .unwrap_or_else(|| format!("AnonEnum_{}", child.start_position().row + 1));
                let full_name = qualify_dot(scope, &name);
                symbols.push(build_standard_symbol(
                    path, child, bytes, full_name, "enum", in_test, opts, None,
                ));
            }
            _ => {
                if child.named_child_count() > 0 {
                    walk_proto(child, path, bytes, scope, in_test, symbols, imports);
                }
            }
        }
    }
}
