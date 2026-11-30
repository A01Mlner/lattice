use std::borrow::Cow;

use tree_sitter::{Language, Node, Tree};

use super::common::{
    NormOptions, build_span_symbol, build_standard_symbol, compact_ws, file_basename,
    is_comment_kind, node_text, unquote_string,
};
use super::{ExtractedEdge, ExtractedFile, ExtractedSymbol, LanguageExtractor, is_test_path};

pub struct YamlExtractor;

pub static YAML_EXTRACTOR: YamlExtractor = YamlExtractor;

const DEPTH2_PARENT_KEYS: &[&str] = &["services", "jobs", "env", "dependencies", "data"];

impl LanguageExtractor for YamlExtractor {
    fn id(&self) -> &'static str {
        "yaml"
    }

    fn matches_path(&self, path: &str) -> bool {
        path.ends_with(".yaml") || path.ends_with(".yml") || path.ends_with(".tpl")
    }

    fn file_patterns(&self) -> &'static [&'static str] {
        &["*.yaml", "*.yml", "*.tpl"]
    }

    fn language(&self) -> Language {
        tree_sitter_yaml::LANGUAGE.into()
    }

    fn preprocess<'a>(&self, path: &str, src: &'a [u8]) -> Cow<'a, [u8]> {
        if is_helm_source(path, src) {
            Cow::Owned(mask_helm_directives_same_len(src))
        } else {
            Cow::Borrowed(src)
        }
    }

    fn extract(&self, tree: &Tree, src: &[u8], path: &str) -> ExtractedFile {
        let mut symbols = Vec::new();
        let mut imports = Vec::new();
        let mut edges = Vec::new();
        let path_is_test = is_test_path(path);
        let is_helm = is_helm_source(path, src);
        let is_values = is_values_yaml(path);
        let is_chart = file_basename(path).eq_ignore_ascii_case("Chart.yaml")
            || file_basename(path).eq_ignore_ascii_case("Chart.yml");

        if is_helm {
            extract_helm_defines_and_refs(src, path, path_is_test, &mut symbols, &mut imports);
        }

        let opts = NormOptions {
            normalize_python_quotes: false,
            preserve_helm_directives: is_helm,
        };

        let root = tree.root_node();
        if !path.ends_with(".tpl") {
            let mut cursor = root.walk();
            for doc in root.named_children(&mut cursor) {
                if doc.kind() == "document" {
                    extract_yaml_document(
                        doc,
                        path,
                        src,
                        is_helm,
                        is_values,
                        is_chart,
                        path_is_test,
                        opts,
                        &mut symbols,
                        &mut imports,
                        &mut edges,
                    );
                }
            }
        }

        ExtractedFile {
            symbols,
            imports,
            edges,
            had_errors: !path.ends_with(".tpl") && root.has_error(),
        }
    }
}

fn is_helm_source(path: &str, src: &[u8]) -> bool {
    path.ends_with(".tpl") || src.windows(2).any(|w| w == b"{{")
}

fn is_values_yaml(path: &str) -> bool {
    let base = file_basename(path);
    base.starts_with("values") && (base.ends_with(".yaml") || base.ends_with(".yml"))
}

/// Find all `{{ ... }}` directive spans `[start, end)` in `src`.
fn find_helm_spans(src: &[u8]) -> Vec<(usize, usize)> {
    let mut spans = Vec::new();
    let mut i = 0;
    while i + 1 < src.len() {
        if src[i] == b'{' && src[i + 1] == b'{' {
            let start = i;
            i += 2;
            let mut in_dq = false;
            let mut in_sq = false;
            while i + 1 < src.len() {
                let b = src[i];
                if b == b'\\' && in_dq {
                    i += 2;
                    continue;
                }
                if b == b'"' && !in_sq {
                    in_dq = !in_dq;
                } else if b == b'\'' && !in_dq {
                    in_sq = !in_sq;
                } else if !in_dq && !in_sq && b == b'}' && src[i + 1] == b'}' {
                    i += 2;
                    break;
                }
                i += 1;
            }
            if i > start + 2 && i <= src.len() {
                spans.push((start, i));
            }
        } else {
            i += 1;
        }
    }
    spans
}

/// Mask `{{ ... }}` expressions with YAML-safe tokens of exact identical byte length and line count.
fn mask_helm_directives_same_len(src: &[u8]) -> Vec<u8> {
    let spans = find_helm_spans(src);
    if spans.is_empty() {
        return src.to_vec();
    }

    let mut in_span = vec![false; src.len()];
    for &(s, e) in &spans {
        for flag in &mut in_span[s..e] {
            *flag = true;
        }
    }

    // Determine whether each line has any non-whitespace byte outside `{{ ... }}`.
    let mut line_is_directive_only = vec![false; src.len()];
    let mut line_start = 0usize;
    while line_start < src.len() {
        let mut line_end = line_start;
        while line_end < src.len() && src[line_end] != b'\n' {
            line_end += 1;
        }
        let mut has_yaml_token = false;
        for idx in line_start..line_end {
            if !in_span[idx] && !matches!(src[idx], b' ' | b'\t' | b'\r') {
                if src[idx] == b'#' {
                    break;
                }
                has_yaml_token = true;
                break;
            }
        }
        if !has_yaml_token {
            for flag in &mut line_is_directive_only[line_start..line_end] {
                *flag = true;
            }
        }
        line_start = if line_end < src.len() {
            line_end + 1
        } else {
            src.len()
        };
    }

    let mut out = src.to_vec();
    for (s, e) in spans {
        let mut at_line_start = true;
        for idx in s..e {
            let b = src[idx];
            if b == b'\n' || b == b'\r' {
                at_line_start = true;
                continue;
            }
            if line_is_directive_only[idx] {
                out[idx] = if at_line_start { b'#' } else { b' ' };
                at_line_start = false;
            } else {
                out[idx] = if idx == s { b'h' } else { b'_' };
                at_line_start = false;
            }
        }
    }
    out
}

fn extract_helm_defines_and_refs(
    src: &[u8],
    path: &str,
    in_test: bool,
    symbols: &mut Vec<ExtractedSymbol>,
    imports: &mut Vec<String>,
) {
    let spans = find_helm_spans(src);
    let text = String::from_utf8_lossy(src);

    // Extract `.Values.<path>` and `include`/`template` references across all spans.
    for &(s, e) in &spans {
        let inner = &text[s..e];
        extract_quoted_template_calls(inner, "include", imports);
        extract_quoted_template_calls(inner, "template", imports);
        extract_values_refs(inner, imports);
    }

    // Track `{{- define "name" -}} ... {{- end -}}` blocks.
    let mut stack: Vec<(Option<String>, usize)> = Vec::new();
    for &(s, e) in &spans {
        let raw = &text[s..e];
        let trimmed = raw
            .trim_start_matches("{{")
            .trim_start_matches('-')
            .trim_end_matches("}}")
            .trim_end_matches('-')
            .trim();
        if trimmed.starts_with("/*") {
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("define").filter(|r| {
            r.is_empty() || r.starts_with(char::is_whitespace) || r.starts_with('"')
        }) {
            let name = parse_first_quoted_str(rest).unwrap_or_else(|| "define".to_string());
            stack.push((Some(name), s));
        } else if is_block_opener(trimmed) {
            stack.push((None, s));
        } else if trimmed == "end" {
            if let Some((Some(def_name), def_start)) = stack.pop() {
                let start_line = src[..def_start].iter().filter(|&&b| b == b'\n').count() + 1;
                let end_line = src[..e].iter().filter(|&&b| b == b'\n').count() + 1;
                let norm_bytes = normalize_helm_define_bytes(&src[def_start..e]);
                symbols.push(build_span_symbol(
                    path,
                    def_start,
                    e,
                    start_line,
                    end_line,
                    src,
                    def_name,
                    "template",
                    in_test,
                    &norm_bytes,
                ));
            }
        }
    }
}

fn is_block_opener(trimmed: &str) -> bool {
    let first = trimmed.split_whitespace().next().unwrap_or("");
    matches!(first, "if" | "range" | "with" | "block")
}

fn parse_first_quoted_str(s: &str) -> Option<String> {
    let start = s.find('"')? + 1;
    let end = start + s[start..].find('"')?;
    Some(s[start..end].to_string())
}

fn extract_quoted_template_calls(inner: &str, keyword: &str, imports: &mut Vec<String>) {
    let mut rest = inner;
    while let Some(pos) = rest.find(keyword) {
        let before_ok = pos == 0
            || !rest[..pos]
                .chars()
                .next_back()
                .is_some_and(|c| c.is_alphanumeric() || c == '_');
        let after = &rest[pos + keyword.len()..];
        let after_ok = after.starts_with(char::is_whitespace);
        if before_ok && after_ok {
            if let Some(name) = parse_first_quoted_str(after) {
                if !name.is_empty() {
                    imports.push(name);
                }
            }
        }
        rest = after;
    }
}

fn extract_values_refs(inner: &str, imports: &mut Vec<String>) {
    let mut rest = inner;
    while let Some(pos) = rest.find(".Values.") {
        let tail = &rest[pos + 8..];
        let len = tail
            .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_' || c == '.' || c == '-'))
            .unwrap_or(tail.len());
        let val_path = tail[..len].trim_end_matches('.');
        if !val_path.is_empty() {
            imports.push(format!(".Values.{val_path}"));
        }
        rest = &tail[len..];
    }
}

fn normalize_helm_define_bytes(slice: &[u8]) -> Vec<u8> {
    let text = String::from_utf8_lossy(slice);
    let mut cleaned = String::with_capacity(text.len());
    for line in text.lines() {
        let mut line_part = line;
        if let Some(pos) = line_part.find("{{/*") {
            if let Some(end) = line_part[pos..].find("*/}}") {
                let before = &line_part[..pos];
                let after = &line_part[pos + end + 4..];
                cleaned.push_str(before.trim());
                cleaned.push(' ');
                cleaned.push_str(after.trim());
                cleaned.push(' ');
                continue;
            }
        }
        if line_part.trim_start().starts_with('#') {
            continue;
        }
        line_part = line_part.trim();
        if !line_part.is_empty() {
            cleaned.push_str(line_part);
            cleaned.push(' ');
        }
    }
    compact_ws(&cleaned).into_bytes()
}

#[allow(clippy::too_many_arguments)]
fn extract_yaml_document(
    doc: Node<'_>,
    path: &str,
    src: &[u8],
    is_helm: bool,
    is_values: bool,
    is_chart: bool,
    in_test: bool,
    opts: NormOptions,
    symbols: &mut Vec<ExtractedSymbol>,
    imports: &mut Vec<String>,
    edges: &mut Vec<ExtractedEdge>,
) {
    let Some(mapping) = find_root_block_mapping(doc) else {
        return;
    };

    let mut kind_val: Option<String> = None;
    let mut metadata_name: Option<String> = None;

    let mut cursor = mapping.walk();
    for pair in mapping.named_children(&mut cursor) {
        if pair.kind() != "block_mapping_pair" {
            continue;
        }
        let Some(key_node) = pair.child_by_field_name("key") else {
            continue;
        };
        let key = unquote_string(&node_text(key_node, src));
        if key.is_empty() {
            continue;
        }
        let val_node = pair.child_by_field_name("value");

        if key == "kind" {
            if let Some(v) = val_node {
                let txt = clean_yaml_scalar(&node_text(v, src));
                if !txt.is_empty() {
                    kind_val = Some(txt);
                }
            }
        } else if key == "metadata" {
            if let Some(v) = val_node {
                metadata_name = find_mapping_key_scalar(v, "name", src);
            }
        }

        symbols.push(build_standard_symbol(
            path,
            pair,
            src,
            key.clone(),
            "config_key",
            in_test,
            opts,
            None,
        ));

        if is_values || DEPTH2_PARENT_KEYS.contains(&key.as_str()) {
            if let Some(v) = val_node {
                if let Some(sub_map) = unwrap_block_mapping(v) {
                    let mut sc = sub_map.walk();
                    for sub_pair in sub_map.named_children(&mut sc) {
                        if sub_pair.kind() == "block_mapping_pair" {
                            if let Some(sk) = sub_pair.child_by_field_name("key") {
                                let sk_name = unquote_string(&node_text(sk, src));
                                if !sk_name.is_empty() {
                                    symbols.push(build_standard_symbol(
                                        path,
                                        sub_pair,
                                        src,
                                        format!("{key}.{sk_name}"),
                                        "config_key",
                                        in_test,
                                        opts,
                                        None,
                                    ));
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    if let (Some(k), Some(name)) = (kind_val, metadata_name) {
        let sym = build_standard_symbol(
            path,
            doc,
            src,
            format!("{k}/{name}"),
            "k8s_resource",
            in_test,
            opts,
            None,
        );
        if is_helm {
            let doc_slice = &src[doc.start_byte()..doc.end_byte()];
            let doc_text = String::from_utf8_lossy(doc_slice);
            let mut val_refs = Vec::new();
            let mut tpl_refs = Vec::new();
            for &(s, e) in &find_helm_spans(doc_slice) {
                let inner = &doc_text[s..e];
                extract_values_refs(inner, &mut val_refs);
                extract_quoted_template_calls(inner, "include", &mut tpl_refs);
                extract_quoted_template_calls(inner, "template", &mut tpl_refs);
            }
            for vr in val_refs {
                let key_name = vr.strip_prefix(".Values.").unwrap_or(&vr).to_string();
                if !key_name.is_empty() {
                    edges.push(ExtractedEdge {
                        src_symbol: sym.symbol_name.clone(),
                        src_start_line: sym.start_line,
                        dst_symbol: key_name,
                        edge_kind: "configures".to_string(),
                        confidence: 1.0,
                    });
                }
            }
            for tr in tpl_refs {
                edges.push(ExtractedEdge {
                    src_symbol: sym.symbol_name.clone(),
                    src_start_line: sym.start_line,
                    dst_symbol: tr,
                    edge_kind: "calls".to_string(),
                    confidence: 1.0,
                });
            }
        }
        symbols.push(sym);
    }

    collect_yaml_refs(mapping, src, is_chart, imports);
}

fn find_root_block_mapping(doc: Node<'_>) -> Option<Node<'_>> {
    let mut cursor = doc.walk();
    for child in doc.named_children(&mut cursor) {
        if let Some(m) = unwrap_block_mapping(child) {
            return Some(m);
        }
    }
    None
}

fn unwrap_block_mapping(node: Node<'_>) -> Option<Node<'_>> {
    if node.kind() == "block_mapping" {
        return Some(node);
    }
    if node.kind() == "block_node" {
        let mut cursor = node.walk();
        for child in node.named_children(&mut cursor) {
            if child.kind() == "block_mapping" {
                return Some(child);
            }
        }
    }
    None
}

fn find_mapping_key_scalar(node: Node<'_>, target_key: &str, src: &[u8]) -> Option<String> {
    let map = unwrap_block_mapping(node)?;
    let mut cursor = map.walk();
    for pair in map.named_children(&mut cursor) {
        if pair.kind() == "block_mapping_pair" {
            if let (Some(k), Some(v)) = (
                pair.child_by_field_name("key"),
                pair.child_by_field_name("value"),
            ) {
                if unquote_string(&node_text(k, src)) == target_key {
                    let raw = node_text(v, src);
                    if raw.contains("{{") {
                        if let Some(included) = parse_first_quoted_str(&raw) {
                            return Some(included);
                        }
                    }
                    let cleaned = clean_yaml_scalar(&raw);
                    if !cleaned.is_empty() {
                        return Some(cleaned);
                    }
                }
            }
        }
    }
    None
}

fn clean_yaml_scalar(raw: &str) -> String {
    let first_line = raw.lines().next().unwrap_or("").trim();
    let no_comment = if !first_line.starts_with('"') && !first_line.starts_with('\'') {
        first_line.split(" #").next().unwrap_or(first_line).trim()
    } else {
        first_line
    };
    unquote_string(no_comment)
}

fn collect_yaml_refs(node: Node<'_>, src: &[u8], is_chart: bool, imports: &mut Vec<String>) {
    if node.is_extra() || is_comment_kind(node.kind()) {
        return;
    }
    if node.kind() == "block_mapping_pair" {
        if let (Some(k), Some(v)) = (
            node.child_by_field_name("key"),
            node.child_by_field_name("value"),
        ) {
            let key = unquote_string(&node_text(k, src));
            let val_raw = node_text(v, src);
            if matches!(key.as_str(), "image" | "chart") && !val_raw.contains('\n') {
                let cleaned = clean_yaml_scalar(&val_raw);
                if !cleaned.is_empty() && !cleaned.contains("{{") {
                    imports.push(cleaned);
                }
            } else if is_chart && key == "dependencies" {
                collect_chart_deps(v, src, imports);
            }
        }
    }
    let mut cursor = node.walk();
    for child in node.named_children(&mut cursor) {
        collect_yaml_refs(child, src, is_chart, imports);
    }
}

fn collect_chart_deps(node: Node<'_>, src: &[u8], imports: &mut Vec<String>) {
    if node.kind() == "block_mapping_pair" {
        if let (Some(k), Some(v)) = (
            node.child_by_field_name("key"),
            node.child_by_field_name("value"),
        ) {
            let key = unquote_string(&node_text(k, src));
            if matches!(key.as_str(), "name" | "repository") {
                let cleaned = clean_yaml_scalar(&node_text(v, src));
                if !cleaned.is_empty() {
                    imports.push(cleaned);
                }
            }
        }
    }
    let mut cursor = node.walk();
    for child in node.named_children(&mut cursor) {
        collect_chart_deps(child, src, imports);
    }
}
