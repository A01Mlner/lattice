use tree_sitter::{Language, Node, Tree};

use super::common::{
    NormOptions, build_standard_symbol, compact_ws, is_comment_kind, node_text, qualify_dot,
    summarize_brace_container,
};
use super::{ExtractedFile, ExtractedSymbol, LanguageExtractor, is_test_path};

pub struct JavaExtractor;

pub static JAVA_EXTRACTOR: JavaExtractor = JavaExtractor;

impl LanguageExtractor for JavaExtractor {
    fn id(&self) -> &'static str {
        "java"
    }

    fn matches_path(&self, path: &str) -> bool {
        path.ends_with(".java")
    }

    fn file_patterns(&self) -> &'static [&'static str] {
        &["*.java"]
    }

    fn language(&self) -> Language {
        tree_sitter_java::LANGUAGE.into()
    }

    fn extract(&self, tree: &Tree, src: &[u8], path: &str) -> ExtractedFile {
        let mut symbols = Vec::new();
        let mut imports = Vec::new();
        let path_is_test = is_test_path(path);
        walk_java(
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

fn java_has_test_annotation(node: Node<'_>, bytes: &[u8]) -> bool {
    let mut cursor = node.walk();
    for child in node.children(&mut cursor) {
        if child.kind() == "modifiers" {
            let txt = compact_ws(&node_text(child, bytes));
            if txt.contains("@Test")
                || txt.contains("@ParameterizedTest")
                || txt.contains("@RepeatedTest")
            {
                return true;
            }
        }
    }
    false
}

fn walk_java(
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
            "import_declaration" => {
                let raw = node_text(child, bytes);
                let cleaned = raw
                    .trim()
                    .trim_start_matches("import")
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
            "class_declaration"
            | "interface_declaration"
            | "enum_declaration"
            | "record_declaration" => {
                let kind = match child.kind() {
                    "interface_declaration" => "interface",
                    "enum_declaration" => "enum",
                    "record_declaration" => "record",
                    _ => "class",
                };
                let name = child
                    .child_by_field_name("name")
                    .map(|n| node_text(n, bytes))
                    .unwrap_or_else(|| format!("AnonType_{}", child.start_position().row + 1));
                let full_name = qualify_dot(scope, &name);
                let is_test = in_test || name.ends_with("Test") || name.ends_with("Tests");
                let summary = child.child_by_field_name("body").map(|body| {
                    summarize_brace_container(
                        path,
                        &full_name,
                        child,
                        body,
                        &[
                            "method_declaration",
                            "constructor_declaration",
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
                    let mut next_scope = scope.to_vec();
                    next_scope.push(name);
                    walk_java(body, path, bytes, &next_scope, is_test, symbols, imports);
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
                let full_name = qualify_dot(scope, &name);
                let is_test = in_test || java_has_test_annotation(child, bytes);
                symbols.push(build_standard_symbol(
                    path, child, bytes, full_name, kind, is_test, opts, None,
                ));
            }
            _ => {
                if child.named_child_count() > 0 {
                    walk_java(child, path, bytes, scope, in_test, symbols, imports);
                }
            }
        }
    }
}
