use tree_sitter::{Language, Node, Tree};

use super::common::{
    NormOptions, build_standard_symbol, compact_ws, is_comment_kind, node_text, unquote_string,
};
use super::{ExtractedFile, ExtractedSymbol, LanguageExtractor, is_test_path};

pub struct GoExtractor;

pub static GO_EXTRACTOR: GoExtractor = GoExtractor;

impl LanguageExtractor for GoExtractor {
    fn id(&self) -> &'static str {
        "go"
    }

    fn matches_path(&self, path: &str) -> bool {
        path.ends_with(".go")
    }

    fn file_patterns(&self) -> &'static [&'static str] {
        &["*.go"]
    }

    fn language(&self) -> Language {
        tree_sitter_go::LANGUAGE.into()
    }

    fn extract(&self, tree: &Tree, src: &[u8], path: &str) -> ExtractedFile {
        let mut symbols = Vec::new();
        let mut imports = Vec::new();
        let path_is_test = is_test_path(path);
        walk_go(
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
            had_errors: tree.root_node().has_error(),
        }
    }
}

fn walk_go(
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
            "import_spec" => {
                if let Some(p) = child.child_by_field_name("path") {
                    let target = unquote_string(&node_text(p, bytes));
                    if !target.is_empty() {
                        imports.push(target);
                    }
                }
            }
            "function_declaration" => {
                let name = child
                    .child_by_field_name("name")
                    .map(|n| node_text(n, bytes))
                    .unwrap_or_else(|| format!("anon_fn_{}", child.start_position().row + 1));
                let is_test = in_test || name.starts_with("Test") || name.starts_with("Benchmark");
                symbols.push(build_standard_symbol(
                    path, child, bytes, name, "function", is_test, opts, None,
                ));
            }
            "method_declaration" => {
                let method_name = child
                    .child_by_field_name("name")
                    .map(|n| node_text(n, bytes))
                    .unwrap_or_else(|| format!("anon_method_{}", child.start_position().row + 1));
                let recv_type = child
                    .child_by_field_name("receiver")
                    .map(|r| extract_go_receiver_type(r, bytes))
                    .unwrap_or_default();
                let full_name = if recv_type.is_empty() {
                    method_name
                } else {
                    format!("{recv_type}.{method_name}")
                };
                symbols.push(build_standard_symbol(
                    path, child, bytes, full_name, "method", in_test, opts, None,
                ));
            }
            "type_spec" => {
                let name = child
                    .child_by_field_name("name")
                    .map(|n| node_text(n, bytes))
                    .unwrap_or_else(|| format!("AnonType_{}", child.start_position().row + 1));
                let kind = match child.child_by_field_name("type").map(|t| t.kind()) {
                    Some("struct_type") => "struct",
                    Some("interface_type") => "interface",
                    _ => "type",
                };
                symbols.push(build_standard_symbol(
                    path, child, bytes, name, kind, in_test, opts, None,
                ));
            }
            _ => {
                if child.named_child_count() > 0 {
                    walk_go(child, path, bytes, in_test, symbols, imports);
                }
            }
        }
    }
}

fn extract_go_receiver_type(recv: Node<'_>, bytes: &[u8]) -> String {
    let mut cursor = recv.walk();
    for child in recv.named_children(&mut cursor) {
        if child.kind() == "parameter_declaration" {
            if let Some(ty) = child.child_by_field_name("type") {
                return clean_go_type_name(&node_text(ty, bytes));
            }
        }
    }
    String::new()
}

fn clean_go_type_name(raw: &str) -> String {
    let compact = compact_ws(raw);
    let stripped = compact.trim().trim_start_matches('*').trim();
    match stripped.find('[') {
        Some(idx) => stripped[..idx].trim().to_string(),
        None => stripped.to_string(),
    }
}
