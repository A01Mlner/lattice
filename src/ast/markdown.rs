use tree_sitter::{Language, Node, Tree};

use super::common::{build_span_symbol, compact_ws, node_text};
use super::{ExtractedFile, ExtractedSymbol, LanguageExtractor, is_test_path};

pub struct MarkdownExtractor;

pub static MARKDOWN_EXTRACTOR: MarkdownExtractor = MarkdownExtractor;

impl LanguageExtractor for MarkdownExtractor {
    fn id(&self) -> &'static str {
        "markdown"
    }

    fn matches_path(&self, path: &str) -> bool {
        path.ends_with(".md") || path.ends_with(".mdx") || path.ends_with(".markdown")
    }

    fn file_patterns(&self) -> &'static [&'static str] {
        &["*.md", "*.mdx", "*.markdown"]
    }

    fn language(&self) -> Language {
        tree_sitter_md::LANGUAGE.into()
    }

    fn extract(&self, tree: &Tree, src: &[u8], path: &str) -> ExtractedFile {
        let mut symbols = Vec::new();
        let mut imports = Vec::new();
        let path_is_test = is_test_path(path);
        walk_markdown(
            tree.root_node(),
            path,
            src,
            path_is_test,
            &mut symbols,
        );
        extract_relative_md_links(src, &mut imports);
        ExtractedFile {
            symbols,
            imports,
            edges: Vec::new(),
            had_errors: tree.root_node().has_error(),
        }
    }
}

fn walk_markdown(
    node: Node<'_>,
    path: &str,
    bytes: &[u8],
    in_test: bool,
    symbols: &mut Vec<ExtractedSymbol>,
) {
    let mut cursor = node.walk();
    for child in node.named_children(&mut cursor) {
        if child.kind() == "section" {
            if let Some((heading_node, title)) = extract_section_heading(child, bytes) {
                let _ = heading_node;
                let norm_bytes = normalize_markdown_section(&bytes[child.start_byte()..child.end_byte()]);
                symbols.push(build_span_symbol(
                    path,
                    child.start_byte(),
                    child.end_byte(),
                    child.start_position().row + 1,
                    child.end_position().row + 1,
                    bytes,
                    title,
                    "section",
                    in_test,
                    &norm_bytes,
                ));
            }
            walk_markdown(child, path, bytes, in_test, symbols);
        } else if child.named_child_count() > 0 {
            walk_markdown(child, path, bytes, in_test, symbols);
        }
    }
}

fn extract_section_heading<'a>(
    section: Node<'a>,
    bytes: &[u8],
) -> Option<(Node<'a>, String)> {
    let mut cursor = section.walk();
    for child in section.named_children(&mut cursor) {
        if child.kind() == "atx_heading" {
            let mut hc = child.walk();
            let mut is_h1_to_h3 = false;
            let mut title = None;
            for sub in child.named_children(&mut hc) {
                match sub.kind() {
                    "atx_h1_marker" | "atx_h2_marker" | "atx_h3_marker" => {
                        is_h1_to_h3 = true;
                    }
                    "heading_content" | "inline" => {
                        title = Some(compact_ws(&node_text(sub, bytes)));
                    }
                    _ => {}
                }
            }
            if is_h1_to_h3 {
                if let Some(t) = title.filter(|s| !s.is_empty()) {
                    return Some((child, t));
                }
            }
            return None;
        }
        if child.kind() == "setext_heading" {
            if let Some(content) = child.child_by_field_name("heading_content") {
                let t = compact_ws(&node_text(content, bytes));
                if !t.is_empty() {
                    return Some((child, t));
                }
            }
            return None;
        }
    }
    None
}

fn normalize_markdown_section(slice: &[u8]) -> Vec<u8> {
    let text = String::from_utf8_lossy(slice);
    compact_ws(&text).into_bytes()
}

fn extract_relative_md_links(src: &[u8], imports: &mut Vec<String>) {
    let text = String::from_utf8_lossy(src);
    let mut in_fence = false;
    for line in text.lines() {
        let trimmed = line.trim_start();
        if trimmed.starts_with("```") || trimmed.starts_with("~~~") {
            in_fence = !in_fence;
            continue;
        }
        if in_fence {
            continue;
        }
        let mut rest = line;
        while let Some(mid) = rest.find("](") {
            let after = &rest[mid + 2..];
            if let Some(close) = after.find(')') {
                let target_raw = after[..close].trim();
                let target = target_raw
                    .split_whitespace()
                    .next()
                    .unwrap_or("")
                    .trim_matches(|c| c == '<' || c == '>');
                if !target.is_empty()
                    && !target.starts_with("http://")
                    && !target.starts_with("https://")
                    && !target.starts_with("mailto:")
                    && !target.starts_with('#')
                    && !target.starts_with("data:")
                {
                    let clean = target.split('#').next().unwrap_or(target);
                    if !clean.is_empty() {
                        imports.push(clean.to_string());
                    }
                }
                rest = &after[close + 1..];
            } else {
                break;
            }
        }
    }
}
