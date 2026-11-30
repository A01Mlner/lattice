use tree_sitter::{Language, Node, Tree};

use super::common::{NormOptions, build_standard_symbol, is_comment_kind, node_text};
use super::{ExtractedFile, ExtractedSymbol, LanguageExtractor, is_test_path};

pub struct GraphqlExtractor;

pub static GRAPHQL_EXTRACTOR: GraphqlExtractor = GraphqlExtractor;

impl LanguageExtractor for GraphqlExtractor {
    fn id(&self) -> &'static str {
        "graphql"
    }

    fn matches_path(&self, path: &str) -> bool {
        path.ends_with(".graphql") || path.ends_with(".gql")
    }

    fn file_patterns(&self) -> &'static [&'static str] {
        &["*.graphql", "*.gql"]
    }

    fn language(&self) -> Language {
        tree_sitter_graphql::LANGUAGE.into()
    }

    fn extract(&self, tree: &Tree, src: &[u8], path: &str) -> ExtractedFile {
        let mut symbols = Vec::new();
        let path_is_test = is_test_path(path);
        walk_graphql(tree.root_node(), path, src, path_is_test, &mut symbols);
        ExtractedFile {
            symbols,
            imports: Vec::new(),
            edges: Vec::new(),
            had_errors: tree.root_node().has_error(),
        }
    }
}

fn find_gql_child<'a>(node: Node<'a>, kind: &str) -> Option<Node<'a>> {
    let mut cursor = node.walk();
    for child in node.named_children(&mut cursor) {
        if child.kind() == kind {
            return Some(child);
        }
    }
    None
}

fn walk_graphql(
    node: Node<'_>,
    path: &str,
    bytes: &[u8],
    in_test: bool,
    symbols: &mut Vec<ExtractedSymbol>,
) {
    let opts = NormOptions::default();
    let mut cursor = node.walk();
    for child in node.children(&mut cursor) {
        if child.is_extra() || is_comment_kind(child.kind()) {
            continue;
        }
        match child.kind() {
            "object_type_definition" => {
                let name = find_gql_child(child, "name")
                    .map(|n| node_text(n, bytes))
                    .unwrap_or_else(|| format!("AnonType_{}", child.start_position().row + 1));
                symbols.push(build_standard_symbol(
                    path, child, bytes, name, "type", in_test, opts, None,
                ));
            }
            "input_object_type_definition" => {
                let name = find_gql_child(child, "name")
                    .map(|n| node_text(n, bytes))
                    .unwrap_or_else(|| format!("AnonInput_{}", child.start_position().row + 1));
                symbols.push(build_standard_symbol(
                    path, child, bytes, name, "input", in_test, opts, None,
                ));
            }
            "interface_type_definition" => {
                let name = find_gql_child(child, "name")
                    .map(|n| node_text(n, bytes))
                    .unwrap_or_else(|| format!("AnonInterface_{}", child.start_position().row + 1));
                symbols.push(build_standard_symbol(
                    path, child, bytes, name, "interface", in_test, opts, None,
                ));
            }
            "enum_type_definition" => {
                let name = find_gql_child(child, "name")
                    .map(|n| node_text(n, bytes))
                    .unwrap_or_else(|| format!("AnonEnum_{}", child.start_position().row + 1));
                symbols.push(build_standard_symbol(
                    path, child, bytes, name, "enum", in_test, opts, None,
                ));
            }
            "operation_definition" => {
                let op_type = find_gql_child(child, "operation_type")
                    .map(|n| node_text(n, bytes))
                    .unwrap_or_else(|| "query".to_string());
                let name = find_gql_child(child, "name")
                    .map(|n| node_text(n, bytes))
                    .unwrap_or_else(|| {
                        format!("{op_type}_{}", child.start_position().row + 1)
                    });
                symbols.push(build_standard_symbol(
                    path, child, bytes, name, &op_type, in_test, opts, None,
                ));
            }
            "fragment_definition" => {
                let name = find_gql_child(child, "fragment_name")
                    .map(|n| node_text(n, bytes))
                    .unwrap_or_else(|| format!("anon_fragment_{}", child.start_position().row + 1));
                symbols.push(build_standard_symbol(
                    path, child, bytes, name, "fragment", in_test, opts, None,
                ));
            }
            _ => {
                if child.named_child_count() > 0 {
                    walk_graphql(child, path, bytes, in_test, symbols);
                }
            }
        }
    }
}
