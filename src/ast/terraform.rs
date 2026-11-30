use tree_sitter::{Language, Node, Tree};

use super::common::{
    NormOptions, build_standard_symbol, is_comment_kind, node_text, unquote_string,
};
use super::{ExtractedEdge, ExtractedFile, ExtractedSymbol, LanguageExtractor, is_test_path};

pub struct TerraformExtractor;

pub static TERRAFORM_EXTRACTOR: TerraformExtractor = TerraformExtractor;

impl LanguageExtractor for TerraformExtractor {
    fn id(&self) -> &'static str {
        "terraform"
    }

    fn matches_path(&self, path: &str) -> bool {
        path.ends_with(".tf") || path.ends_with(".tfvars") || path.ends_with(".hcl")
    }

    fn file_patterns(&self) -> &'static [&'static str] {
        &["*.tf", "*.tfvars", "*.hcl"]
    }

    fn language(&self) -> Language {
        tree_sitter_hcl::LANGUAGE.into()
    }

    fn extract(&self, tree: &Tree, src: &[u8], path: &str) -> ExtractedFile {
        let mut symbols = Vec::new();
        let mut imports = Vec::new();
        let mut edges = Vec::new();
        let path_is_test = is_test_path(path) || path.ends_with(".tftest.hcl");
        walk_hcl(
            tree.root_node(),
            path,
            src,
            path_is_test,
            &mut symbols,
            &mut imports,
            &mut edges,
        );
        ExtractedFile {
            symbols,
            imports,
            edges,
            had_errors: tree.root_node().has_error(),
        }
    }
}

fn walk_hcl(
    node: Node<'_>,
    path: &str,
    bytes: &[u8],
    in_test: bool,
    symbols: &mut Vec<ExtractedSymbol>,
    imports: &mut Vec<String>,
    edges: &mut Vec<ExtractedEdge>,
) {
    let opts = NormOptions::default();
    let mut cursor = node.walk();
    for child in node.children(&mut cursor) {
        if child.is_extra() || is_comment_kind(child.kind()) {
            continue;
        }
        match child.kind() {
            "block" => {
                let mut parts: Vec<String> = Vec::new();
                let mut bc = child.walk();
                let mut block_body: Option<Node<'_>> = None;
                for bchild in child.named_children(&mut bc) {
                    match bchild.kind() {
                        "identifier" | "string_lit" => {
                            let label = unquote_string(&node_text(bchild, bytes));
                            if !label.is_empty() {
                                parts.push(label);
                            }
                        }
                        "body" => {
                            block_body = Some(bchild);
                        }
                        _ => {}
                    }
                }
                let block_type = parts.first().cloned().unwrap_or_else(|| "block".to_string());
                let symbol_name = if parts.is_empty() {
                    format!("block_{}", child.start_position().row + 1)
                } else {
                    parts.join(".")
                };
                if block_type == "module" {
                    if let Some(body) = block_body {
                        collect_hcl_module_sources(body, bytes, imports);
                    }
                }
                let sym = build_standard_symbol(
                    path,
                    child,
                    bytes,
                    symbol_name,
                    &block_type,
                    in_test,
                    opts,
                    None,
                );
                if let Some(body) = block_body {
                    collect_hcl_config_edges(body, bytes, &sym.symbol_name, sym.start_line, edges);
                }
                symbols.push(sym);
            }
            "attribute" => {
                // Top-level attributes (e.g., .tfvars assignments)
                if path.ends_with(".tfvars") {
                    if let Some(ident) = find_hcl_attr_name(child, bytes) {
                        symbols.push(build_standard_symbol(
                            path,
                            child,
                            bytes,
                            ident,
                            "config_key",
                            in_test,
                            opts,
                            None,
                        ));
                    }
                }
            }
            _ => {
                if child.named_child_count() > 0 {
                    walk_hcl(child, path, bytes, in_test, symbols, imports, edges);
                }
            }
        }
    }
}

fn collect_hcl_config_edges(
    body: Node<'_>,
    bytes: &[u8],
    src_symbol: &str,
    src_start_line: usize,
    edges: &mut Vec<ExtractedEdge>,
) {
    let text = String::from_utf8_lossy(&bytes[body.start_byte()..body.end_byte()]);
    for (prefix, dst_prefix) in [
        ("var.", "variable."),
        ("module.", "module."),
        ("local.", "locals"),
    ] {
        let mut rest = text.as_ref();
        while let Some(pos) = rest.find(prefix) {
            let before_ok = pos == 0
                || !rest[..pos]
                    .chars()
                    .next_back()
                    .is_some_and(|c| c.is_alphanumeric() || c == '_' || c == '.');
            let tail = &rest[pos + prefix.len()..];
            let len = tail
                .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_' || c == '-'))
                .unwrap_or(tail.len());
            if before_ok && len > 0 {
                let ident = &tail[..len];
                let dst = if dst_prefix == "locals" {
                    "locals".to_string()
                } else {
                    format!("{dst_prefix}{ident}")
                };
                if dst != src_symbol {
                    edges.push(ExtractedEdge {
                        src_symbol: src_symbol.to_string(),
                        src_start_line,
                        dst_symbol: dst,
                        edge_kind: "configures".to_string(),
                        confidence: 1.0,
                    });
                }
            }
            rest = &tail[len..];
        }
    }
}

fn find_hcl_attr_name(attr: Node<'_>, bytes: &[u8]) -> Option<String> {
    let mut cursor = attr.walk();
    for child in attr.named_children(&mut cursor) {
        if child.kind() == "identifier" {
            return Some(node_text(child, bytes));
        }
    }
    None
}

fn collect_hcl_module_sources(body: Node<'_>, bytes: &[u8], imports: &mut Vec<String>) {
    let mut cursor = body.walk();
    for child in body.named_children(&mut cursor) {
        if child.kind() == "attribute" {
            let Some(name) = find_hcl_attr_name(child, bytes) else {
                continue;
            };
            if name == "source" {
                if let Some(val) = find_hcl_string_lit(child, bytes) {
                    if !val.is_empty() {
                        imports.push(val);
                    }
                }
            }
        }
    }
}

fn find_hcl_string_lit(node: Node<'_>, bytes: &[u8]) -> Option<String> {
    if node.kind() == "string_lit" {
        return Some(unquote_string(&node_text(node, bytes)));
    }
    let mut cursor = node.walk();
    for child in node.named_children(&mut cursor) {
        if let Some(found) = find_hcl_string_lit(child, bytes) {
            return Some(found);
        }
    }
    None
}
