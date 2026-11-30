use tree_sitter::{Node, Tree};

use super::common::{
    build_standard_symbol, is_comment_kind, node_text, unquote_string, NormOptions,
};
use super::{is_test_path, ExtractedFile, ExtractedSymbol};

define_extractor!(
    JsonExtractor,
    JSON_EXTRACTOR,
    id: "json",
    patterns: &["*.json", "*.jsonc"],
    language: tree_sitter_json::LANGUAGE.into(),
    extract: extract_json,
);

const MANIFEST_DEPTH2_SECTIONS: &[&str] = &[
    "scripts",
    "dependencies",
    "devDependencies",
    "peerDependencies",
    "optionalDependencies",
    "compilerOptions",
    "paths",
    "components",
    "definitions",
    "$defs",
];

fn extract_json(tree: &Tree, src: &[u8], path: &str) -> ExtractedFile {
    let mut symbols = Vec::new();
    let mut imports = Vec::new();
    let path_is_test = is_test_path(path);
    let root = tree.root_node();

    collect_json_refs(root, src, &mut imports);
    if let Some(top_obj) = find_top_object(root) {
        extract_json_object(top_obj, path, src, None, 1, path_is_test, &mut symbols);
    }

    ExtractedFile {
        symbols,
        imports,
        edges: Vec::new(),
        had_errors: root.has_error(),
    }
}

fn find_top_object(node: Node<'_>) -> Option<Node<'_>> {
    let mut cursor = node.walk();
    let res = node
        .named_children(&mut cursor)
        .find(|&child| child.kind() == "object");
    res
}

fn extract_json_object(
    obj: Node<'_>,
    path: &str,
    bytes: &[u8],
    prefix: Option<&str>,
    depth: usize,
    in_test: bool,
    symbols: &mut Vec<ExtractedSymbol>,
) {
    let opts = NormOptions::default();
    let mut cursor = obj.walk();
    for child in obj.named_children(&mut cursor) {
        if child.is_extra() || is_comment_kind(child.kind()) {
            continue;
        }
        if child.kind() != "pair" {
            continue;
        }
        let Some(key_node) = child.child_by_field_name("key") else {
            continue;
        };
        let key = unquote_string(&node_text(key_node, bytes));
        if key.is_empty() {
            continue;
        }
        let full_name = match prefix {
            Some(p) => format!("{p}.{key}"),
            None => key.clone(),
        };
        symbols.push(build_standard_symbol(
            path,
            child,
            bytes,
            full_name.clone(),
            "config_key",
            in_test,
            opts,
            None,
        ));

        if depth == 1 && MANIFEST_DEPTH2_SECTIONS.contains(&key.as_str()) {
            if let Some(val) = child.child_by_field_name("value") {
                if val.kind() == "object" {
                    extract_json_object(val, path, bytes, Some(&full_name), 2, in_test, symbols);
                }
            }
        }
    }
}

fn collect_json_refs(node: Node<'_>, bytes: &[u8], imports: &mut Vec<String>) {
    if node.kind() == "pair" {
        if let (Some(k), Some(v)) = (
            node.child_by_field_name("key"),
            node.child_by_field_name("value"),
        ) {
            if unquote_string(&node_text(k, bytes)) == "$ref" && v.kind() == "string" {
                let target = unquote_string(&node_text(v, bytes));
                if !target.is_empty() {
                    imports.push(target);
                }
            }
        }
    }
    let mut cursor = node.walk();
    for child in node.named_children(&mut cursor) {
        collect_json_refs(child, bytes, imports);
    }
}
