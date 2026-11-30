use tree_sitter::{Language, Node, Tree};

use super::common::{
    NormOptions, build_standard_symbol, is_comment_kind, node_text, qualify_dot,
    summarize_brace_container, unquote_string,
};
use super::{ExtractedFile, ExtractedSymbol, LanguageExtractor, is_test_path};

pub struct DartExtractor;

pub static DART_EXTRACTOR: DartExtractor = DartExtractor;

impl LanguageExtractor for DartExtractor {
    fn id(&self) -> &'static str {
        "dart"
    }

    fn matches_path(&self, path: &str) -> bool {
        path.ends_with(".dart")
    }

    fn file_patterns(&self) -> &'static [&'static str] {
        &["*.dart"]
    }

    fn language(&self) -> Language {
        tree_sitter_dart::LANGUAGE.into()
    }

    fn extract(&self, tree: &Tree, src: &[u8], path: &str) -> ExtractedFile {
        let mut symbols = Vec::new();
        let mut imports = Vec::new();
        let path_is_test = is_test_path(path);
        walk_dart(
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

fn extract_dart_uri(node: Node<'_>, bytes: &[u8]) -> Option<String> {
    if node.kind() == "uri" || node.kind() == "string_literal" {
        let txt = unquote_string(&node_text(node, bytes));
        if !txt.is_empty() {
            return Some(txt);
        }
    }
    let mut cursor = node.walk();
    for child in node.named_children(&mut cursor) {
        if let Some(found) = extract_dart_uri(child, bytes) {
            return Some(found);
        }
    }
    None
}

fn extract_dart_method_name(sig: Node<'_>, bytes: &[u8]) -> Option<(String, &'static str)> {
    let mut cursor = sig.walk();
    for child in sig.named_children(&mut cursor) {
        match child.kind() {
            "constructor_signature" | "factory_constructor_signature"
            | "constant_constructor_signature" | "redirecting_factory_constructor_signature" => {
                let name = child
                    .child_by_field_name("name")
                    .map(|n| node_text(n, bytes))
                    .unwrap_or_else(|| "constructor".to_string());
                return Some((name, "constructor"));
            }
            "function_signature" => {
                if let Some(n) = child.child_by_field_name("name") {
                    return Some((node_text(n, bytes), "method"));
                }
            }
            "getter_signature" | "setter_signature" => {
                if let Some(n) = child.child_by_field_name("name") {
                    return Some((node_text(n, bytes), "method"));
                }
            }
            _ => {}
        }
    }
    sig.child_by_field_name("name")
        .map(|n| (node_text(n, bytes), "method"))
}

fn walk_dart(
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
            "import_or_export" => {
                if let Some(uri) = extract_dart_uri(child, bytes) {
                    imports.push(uri);
                }
            }
            "class_declaration"
            | "mixin_declaration"
            | "enum_declaration"
            | "extension_declaration" => {
                let kind = match child.kind() {
                    "mixin_declaration" => "mixin",
                    "enum_declaration" => "enum",
                    "extension_declaration" => "extension",
                    _ => "class",
                };
                let name = child
                    .child_by_field_name("name")
                    .map(|n| node_text(n, bytes))
                    .unwrap_or_else(|| format!("AnonType_{}", child.start_position().row + 1));
                let full_name = qualify_dot(scope, &name);
                let summary = child.child_by_field_name("body").map(|body| {
                    summarize_brace_container(
                        path,
                        &full_name,
                        child,
                        body,
                        &["declaration", "method_signature"],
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
                    in_test,
                    opts,
                    summary,
                ));
                if let Some(body) = child.child_by_field_name("body") {
                    let mut next_scope = scope.to_vec();
                    next_scope.push(name);
                    walk_dart(body, path, bytes, &next_scope, in_test, symbols, imports);
                }
            }
            "function_declaration" => {
                let name = child
                    .child_by_field_name("signature")
                    .and_then(|s| s.child_by_field_name("name"))
                    .map(|n| node_text(n, bytes))
                    .unwrap_or_else(|| format!("anon_fn_{}", child.start_position().row + 1));
                let full_name = qualify_dot(scope, &name);
                symbols.push(build_standard_symbol(
                    path, child, bytes, full_name, "function", in_test, opts, None,
                ));
            }
            "method_declaration" => {
                if let Some(sig) = child.child_by_field_name("signature") {
                    let (name, kind) = extract_dart_method_name(sig, bytes)
                        .unwrap_or_else(|| (format!("anon_method_{}", child.start_position().row + 1), "method"));
                    let full_name = qualify_dot(scope, &name);
                    symbols.push(build_standard_symbol(
                        path, child, bytes, full_name, kind, in_test, opts, None,
                    ));
                }
            }
            "declaration" => {
                // Inside class_body, declarations wrap method_signature / function_signature / constructor_signature
                if let Some((name, kind)) = extract_dart_method_name(child, bytes) {
                    let full_name = qualify_dot(scope, &name);
                    symbols.push(build_standard_symbol(
                        path, child, bytes, full_name, kind, in_test, opts, None,
                    ));
                } else if child.named_child_count() > 0 {
                    walk_dart(child, path, bytes, scope, in_test, symbols, imports);
                }
            }
            _ => {
                if child.named_child_count() > 0 {
                    walk_dart(child, path, bytes, scope, in_test, symbols, imports);
                }
            }
        }
    }
}
