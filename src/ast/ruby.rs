use tree_sitter::{Language, Node, Tree};

use super::common::{
    NormOptions, build_standard_symbol, is_comment_kind, node_text, qualify_colons, unquote_string,
};
use super::{ExtractedFile, ExtractedSymbol, LanguageExtractor, is_test_path};

pub struct RubyExtractor;

pub static RUBY_EXTRACTOR: RubyExtractor = RubyExtractor;

impl LanguageExtractor for RubyExtractor {
    fn id(&self) -> &'static str {
        "ruby"
    }

    fn matches_path(&self, path: &str) -> bool {
        let base = super::common::file_basename(path);
        path.ends_with(".rb") || path.ends_with(".rake") || base == "Rakefile" || base == "Gemfile"
    }

    fn file_patterns(&self) -> &'static [&'static str] {
        &["*.rb", "*.rake", "Rakefile", "Gemfile"]
    }

    fn language(&self) -> Language {
        tree_sitter_ruby::LANGUAGE.into()
    }

    fn extract(&self, tree: &Tree, src: &[u8], path: &str) -> ExtractedFile {
        let mut symbols = Vec::new();
        let mut imports = Vec::new();
        let path_is_test = is_test_path(path);
        walk_ruby(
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

fn walk_ruby(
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
            "call" => {
                if let Some(m) = child.child_by_field_name("method") {
                    let mname = node_text(m, bytes);
                    if mname == "require" || mname == "require_relative" {
                        if let Some(args) = child.child_by_field_name("arguments") {
                            let mut ac = args.walk();
                            for arg in args.named_children(&mut ac) {
                                if arg.kind() == "string" {
                                    let target = unquote_string(&node_text(arg, bytes));
                                    if !target.is_empty() {
                                        imports.push(target);
                                    }
                                }
                            }
                        }
                    }
                }
            }
            "class" | "module" => {
                let kind = child.kind();
                let name = child
                    .child_by_field_name("name")
                    .map(|n| node_text(n, bytes))
                    .unwrap_or_else(|| format!("Anon_{}", child.start_position().row + 1));
                let full_name = qualify_colons(scope, &name);
                symbols.push(build_standard_symbol(
                    path, child, bytes, full_name, kind, in_test, opts, None,
                ));
                if let Some(body) = child.child_by_field_name("body") {
                    let mut next_scope = scope.to_vec();
                    next_scope.push(name);
                    walk_ruby(body, path, bytes, &next_scope, in_test, symbols, imports);
                }
            }
            "method" => {
                let name = child
                    .child_by_field_name("name")
                    .map(|n| node_text(n, bytes))
                    .unwrap_or_else(|| format!("anon_method_{}", child.start_position().row + 1));
                let full_name = qualify_colons(scope, &name);
                let kind = if scope.is_empty() { "function" } else { "method" };
                let is_test = in_test || name.starts_with("test_");
                symbols.push(build_standard_symbol(
                    path, child, bytes, full_name, kind, is_test, opts, None,
                ));
            }
            "singleton_method" => {
                let name = child
                    .child_by_field_name("name")
                    .map(|n| node_text(n, bytes))
                    .unwrap_or_else(|| format!("anon_singleton_{}", child.start_position().row + 1));
                let obj = child
                    .child_by_field_name("object")
                    .map(|n| node_text(n, bytes))
                    .unwrap_or_default();
                let combined = if obj.is_empty() || obj == "self" {
                    format!("self.{name}")
                } else {
                    format!("{obj}.{name}")
                };
                let full_name = qualify_colons(scope, &combined);
                symbols.push(build_standard_symbol(
                    path, child, bytes, full_name, "method", in_test, opts, None,
                ));
            }
            _ => {
                if child.named_child_count() > 0 {
                    walk_ruby(child, path, bytes, scope, in_test, symbols, imports);
                }
            }
        }
    }
}
