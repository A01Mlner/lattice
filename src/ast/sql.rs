use tree_sitter::{Language, Node, Tree};

use super::common::{NormOptions, build_standard_symbol, compact_ws, is_comment_kind, node_text};
use super::{ExtractedFile, ExtractedSymbol, LanguageExtractor, is_test_path};

pub struct SqlExtractor;

pub static SQL_EXTRACTOR: SqlExtractor = SqlExtractor;

impl LanguageExtractor for SqlExtractor {
    fn id(&self) -> &'static str {
        "sql"
    }

    fn matches_path(&self, path: &str) -> bool {
        path.ends_with(".sql")
    }

    fn file_patterns(&self) -> &'static [&'static str] {
        &["*.sql"]
    }

    fn language(&self) -> Language {
        tree_sitter_sequel::LANGUAGE.into()
    }

    fn extract(&self, tree: &Tree, src: &[u8], path: &str) -> ExtractedFile {
        let mut symbols = Vec::new();
        let path_is_test = is_test_path(path);
        walk_sql(tree.root_node(), path, src, path_is_test, &mut symbols);
        ExtractedFile {
            symbols,
            imports: Vec::new(),
            edges: Vec::new(),
            had_errors: tree.root_node().has_error(),
        }
    }
}

fn find_sql_object_name(node: Node<'_>, bytes: &[u8]) -> Option<String> {
    let mut cursor = node.walk();
    for child in node.named_children(&mut cursor) {
        if child.kind() == "object_reference" {
            return Some(compact_ws(&node_text(child, bytes)));
        }
        if child.kind() == "identifier" {
            return Some(node_text(child, bytes));
        }
    }
    None
}

fn walk_sql(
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
        let kind_label = match child.kind() {
            "create_table" => Some("table"),
            "create_view" => Some("view"),
            "create_materialized_view" => Some("materialized_view"),
            "create_function" => Some("function"),
            "create_procedure" => Some("procedure"),
            "create_trigger" => Some("trigger"),
            "create_index" => Some("index"),
            _ => None,
        };
        if let Some(kind) = kind_label {
            let name = find_sql_object_name(child, bytes)
                .unwrap_or_else(|| format!("{kind}_{}", child.start_position().row + 1));
            symbols.push(build_standard_symbol(
                path, child, bytes, name, kind, in_test, opts, None,
            ));
        } else if child.named_child_count() > 0 {
            walk_sql(child, path, bytes, in_test, symbols);
        }
    }
}
