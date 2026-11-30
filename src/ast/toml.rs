use tree_sitter::{Language, Node, Tree};

use super::common::{
    NormOptions, build_standard_symbol, is_comment_kind, node_text, unquote_string,
};
use super::{ExtractedFile, ExtractedSymbol, LanguageExtractor, is_test_path};

pub struct TomlExtractor;

pub static TOML_EXTRACTOR: TomlExtractor = TomlExtractor;

impl LanguageExtractor for TomlExtractor {
    fn id(&self) -> &'static str {
        "toml"
    }

    fn matches_path(&self, path: &str) -> bool {
        path.ends_with(".toml")
    }

    fn file_patterns(&self) -> &'static [&'static str] {
        &["*.toml"]
    }

    fn language(&self) -> Language {
        tree_sitter_toml_ng::LANGUAGE.into()
    }

    fn extract(&self, tree: &Tree, src: &[u8], path: &str) -> ExtractedFile {
        let mut symbols = Vec::new();
        let path_is_test = is_test_path(path);
        walk_toml(tree.root_node(), path, src, path_is_test, &mut symbols);
        ExtractedFile {
            symbols,
            imports: Vec::new(),
            edges: Vec::new(),
            had_errors: tree.root_node().has_error(),
        }
    }
}

fn find_toml_header_name(node: Node<'_>, bytes: &[u8]) -> Option<String> {
    let mut cursor = node.walk();
    for child in node.named_children(&mut cursor) {
        if matches!(child.kind(), "bare_key" | "dotted_key" | "quoted_key") {
            return Some(unquote_string(&node_text(child, bytes)));
        }
    }
    None
}

fn walk_toml(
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
            "table" => {
                let name = find_toml_header_name(child, bytes)
                    .unwrap_or_else(|| format!("table_{}", child.start_position().row + 1));
                symbols.push(build_standard_symbol(
                    path, child, bytes, name, "table", in_test, opts, None,
                ));
            }
            "table_array_element" => {
                let name = find_toml_header_name(child, bytes)
                    .unwrap_or_else(|| format!("table_array_{}", child.start_position().row + 1));
                symbols.push(build_standard_symbol(
                    path,
                    child,
                    bytes,
                    name,
                    "table_array",
                    in_test,
                    opts,
                    None,
                ));
            }
            "pair" => {
                if let Some(name) = find_toml_header_name(child, bytes) {
                    symbols.push(build_standard_symbol(
                        path,
                        child,
                        bytes,
                        name,
                        "config_key",
                        in_test,
                        opts,
                        None,
                    ));
                }
            }
            _ => {}
        }
    }
}
