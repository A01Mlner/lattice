use tree_sitter::{Language, Node, Tree};

use super::common::{
    NormOptions, build_standard_symbol, is_comment_kind, node_text, unquote_string,
};
use super::{ExtractedFile, ExtractedSymbol, LanguageExtractor, is_test_path};

pub struct BashExtractor;

pub static BASH_EXTRACTOR: BashExtractor = BashExtractor;

impl LanguageExtractor for BashExtractor {
    fn id(&self) -> &'static str {
        "bash"
    }

    fn matches_path(&self, path: &str) -> bool {
        path.ends_with(".sh") || path.ends_with(".bash") || path.ends_with(".zsh")
    }

    fn file_patterns(&self) -> &'static [&'static str] {
        &["*.sh", "*.bash", "*.zsh"]
    }

    fn language(&self) -> Language {
        tree_sitter_bash::LANGUAGE.into()
    }

    fn extract(&self, tree: &Tree, src: &[u8], path: &str) -> ExtractedFile {
        let mut symbols = Vec::new();
        let mut imports = Vec::new();
        let path_is_test = is_test_path(path);
        walk_bash(
            tree.root_node(),
            path,
            src,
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

fn walk_bash(
    node: Node<'_>,
    path: &str,
    bytes: &[u8],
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
            "function_definition" => {
                let name = child
                    .child_by_field_name("name")
                    .map(|n| node_text(n, bytes))
                    .unwrap_or_else(|| format!("anon_fn_{}", child.start_position().row + 1));
                symbols.push(build_standard_symbol(
                    path, child, bytes, name, "function", in_test, opts, None,
                ));
            }
            "command" => {
                if let Some(cmd_name) = child.child_by_field_name("name") {
                    let cname = node_text(cmd_name, bytes);
                    if cname == "source" || cname == "." {
                        if let Some(arg) = child.child_by_field_name("argument") {
                            let target = unquote_string(&node_text(arg, bytes));
                            if !target.is_empty() {
                                imports.push(target);
                            }
                        }
                    }
                }
            }
            _ => {
                if child.named_child_count() > 0 {
                    walk_bash(child, path, bytes, in_test, symbols, imports);
                }
            }
        }
    }
}
