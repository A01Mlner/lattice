use std::borrow::Cow;
use std::collections::{HashMap, HashSet};

use tree_sitter::Node;

use super::{ExtractedEdge, ExtractedSymbol};

pub const MAX_EMBED_CHARS: usize = 1500;

#[derive(Debug, Clone, Copy, Default)]
pub struct NormOptions {
    pub normalize_python_quotes: bool,
    pub preserve_helm_directives: bool,
}

#[inline]
pub fn is_comment_kind(kind: &str) -> bool {
    matches!(
        kind,
        "comment"
            | "line_comment"
            | "block_comment"
            | "doc_comment"
            | "multiline_comment"
            | "documentation_comment"
            | "documentation_block_comment"
            | "xml_comment"
            | "html_comment"
            | "marginalia"
    )
}

#[inline]
pub fn node_text(node: Node<'_>, bytes: &[u8]) -> String {
    String::from_utf8_lossy(&bytes[node.start_byte()..node.end_byte()]).into_owned()
}

pub fn compact_ws(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

pub fn unquote_string(s: &str) -> String {
    let t = s.trim();
    if t.len() >= 2 {
        let bytes = t.as_bytes();
        let first = bytes[0];
        let last = bytes[t.len() - 1];
        if (first == b'"' && last == b'"')
            || (first == b'\'' && last == b'\'')
            || (first == b'`' && last == b'`')
            || (first == b'<' && last == b'>')
        {
            return t[1..t.len() - 1].to_string();
        }
    }
    t.to_string()
}

pub fn normalize_path_slashes(path: &str) -> Cow<'_, str> {
    if path.contains('\\') {
        Cow::Owned(path.replace('\\', "/"))
    } else {
        Cow::Borrowed(path)
    }
}

pub fn file_basename(path: &str) -> &str {
    let norm_start = path.rfind(['/', '\\']).map(|i| i + 1).unwrap_or(0);
    &path[norm_start..]
}

pub fn push_header_and_docs(
    out: &mut String,
    path: &str,
    symbol_name: &str,
    docs: &[Node<'_>],
    bytes: &[u8],
) {
    if path.is_empty() {
        out.push_str("// ");
        out.push_str(symbol_name);
        out.push('\n');
    } else {
        out.push_str("// ");
        out.push_str(path);
        out.push_str(" :: ");
        out.push_str(symbol_name);
        out.push('\n');
    }
    for &d in docs.iter().take(6) {
        let s = String::from_utf8_lossy(&bytes[d.start_byte()..d.end_byte()]);
        out.push_str(s.trim());
        out.push('\n');
    }
}

/// Cap `embed_text` to at most `max_chars` UTF-8 characters while preserving header + tail.
pub fn cap_embed_text(text: &str, max_chars: usize) -> String {
    let total_chars = text.chars().count();
    if total_chars <= max_chars {
        return text.to_string();
    }

    const MARKER: &str = "\n// ... [truncated] ...\n";
    let marker_chars = MARKER.chars().count();
    let budget = max_chars.saturating_sub(marker_chars);
    let head_budget = (budget * 3) / 4;
    let tail_budget = budget - head_budget;

    let mut head_end_byte = text.len();
    for (idx, (byte_i, _)) in text.char_indices().enumerate() {
        if idx == head_budget {
            head_end_byte = byte_i;
            break;
        }
    }
    let mut head_slice = &text[..head_end_byte];
    if let Some(nl) = head_slice.rfind('\n') {
        if text[..nl].chars().count() >= head_budget / 2 {
            head_slice = &text[..nl];
        }
    }

    let tail_start_char = total_chars.saturating_sub(tail_budget);
    let mut tail_start_byte = text.len();
    for (idx, (byte_i, _)) in text.char_indices().enumerate() {
        if idx == tail_start_char {
            tail_start_byte = byte_i;
            break;
        }
    }
    let mut tail_slice = &text[tail_start_byte..];
    if let Some(nl) = tail_slice.find('\n') {
        let after = &tail_slice[nl + 1..];
        if !after.is_empty() && after.chars().count() >= tail_budget / 3 {
            tail_slice = after;
        }
    }

    let mut capped = String::with_capacity(head_slice.len() + MARKER.len() + tail_slice.len());
    capped.push_str(head_slice);
    capped.push_str(MARKER);
    capped.push_str(tail_slice);
    capped
}

/// Recursively serialize a symbol's AST without comments or insignificant whitespace.
pub fn serialize_normalized_ast(
    opts: NormOptions,
    node: Node<'_>,
    bytes: &[u8],
    norm_buf: &mut Vec<u8>,
) {
    if opts.preserve_helm_directives && node.kind() == "comment" {
        let raw = &bytes[node.start_byte()..node.end_byte()];
        if raw.starts_with(b"{{") && !raw.starts_with(b"{{/*") {
            let compact = compact_ws(&String::from_utf8_lossy(raw));
            norm_buf.push_str_or_bytes(b"<helm_directive:", compact.as_bytes(), b'>');
            return;
        }
    }

    if node.is_extra() || is_comment_kind(node.kind()) {
        return;
    }

    let child_count = node.child_count();
    if child_count == 0 {
        let mut text = &bytes[node.start_byte()..node.end_byte()];
        let mut owned_quote = false;
        if opts.normalize_python_quotes
            && (node.kind() == "string_start" || node.kind() == "string_end")
            && text == b"'"
        {
            if let Some(parent) = node.parent() {
                if parent.kind() == "string"
                    && !bytes[parent.start_byte()..parent.end_byte()].contains(&b'"')
                {
                    owned_quote = true;
                }
            }
        }
        if owned_quote {
            text = b"\"";
        }

        norm_buf.push(b'<');
        norm_buf.extend_from_slice(node.kind().as_bytes());
        norm_buf.push(b':');
        norm_buf.extend_from_slice(text);
        norm_buf.push(b'>');
        return;
    }

    norm_buf.push(b'(');
    norm_buf.extend_from_slice(node.kind().as_bytes());

    let mut cursor = node.walk();
    let mut prev: Option<Node<'_>> = None;
    for c in node.children(&mut cursor) {
        if opts.preserve_helm_directives && c.kind() == "comment" {
            let raw = &bytes[c.start_byte()..c.end_byte()];
            if raw.starts_with(b"{{") && !raw.starts_with(b"{{/*") {
                if let Some(p) = prev {
                    norm_buf.push(b' ');
                    serialize_normalized_ast(opts, p, bytes, norm_buf);
                }
                prev = Some(c);
                continue;
            }
        }
        if c.is_extra() || is_comment_kind(c.kind()) {
            continue;
        }
        if let Some(p) = prev {
            let skip_trailing_comma = !p.is_named()
                && p.kind() == ","
                && matches!(c.kind(), ")" | "]" | "}");
            if !skip_trailing_comma {
                norm_buf.push(b' ');
                serialize_normalized_ast(opts, p, bytes, norm_buf);
            }
        }
        prev = Some(c);
    }
    if let Some(p) = prev {
        norm_buf.push(b' ');
        serialize_normalized_ast(opts, p, bytes, norm_buf);
    }

    norm_buf.push(b')');
}

trait BufPushExt {
    fn push_str_or_bytes(&mut self, prefix: &[u8], body: &[u8], suffix: u8);
}

impl BufPushExt for Vec<u8> {
    fn push_str_or_bytes(&mut self, prefix: &[u8], body: &[u8], suffix: u8) {
        self.extend_from_slice(prefix);
        self.extend_from_slice(body);
        self.push(suffix);
    }
}

#[allow(clippy::too_many_arguments)]
pub fn build_standard_symbol(
    path: &str,
    node: Node<'_>,
    bytes: &[u8],
    symbol_name: String,
    kind: &str,
    is_test: bool,
    norm_opts: NormOptions,
    embed_override: Option<String>,
) -> ExtractedSymbol {
    let start_byte = node.start_byte();
    let end_byte = node.end_byte();
    let start_line = node.start_position().row + 1;
    let end_line = node.end_position().row + 1;

    let raw_slice = &bytes[start_byte..end_byte];
    let raw_hash = blake3::hash(raw_slice).to_hex().to_string();

    let mut norm_buf = Vec::with_capacity(raw_slice.len().min(4096));
    serialize_normalized_ast(norm_opts, node, bytes, &mut norm_buf);
    let norm_hash = blake3::hash(&norm_buf).to_hex().to_string();

    let embed_text = match embed_override {
        Some(text) => cap_embed_text(&text, MAX_EMBED_CHARS),
        None => {
            let mut out = String::with_capacity(512);
            push_header_and_docs(&mut out, path, &symbol_name, &[], bytes);
            out.push_str(&String::from_utf8_lossy(raw_slice));
            cap_embed_text(&out, MAX_EMBED_CHARS)
        }
    };

    ExtractedSymbol {
        symbol_name,
        kind: kind.to_string(),
        start_line,
        end_line,
        start_byte,
        end_byte,
        raw_hash,
        norm_hash,
        embed_text,
        is_test,
    }
}

pub fn build_span_symbol(
    path: &str,
    start_byte: usize,
    end_byte: usize,
    start_line: usize,
    end_line: usize,
    bytes: &[u8],
    symbol_name: String,
    kind: &str,
    is_test: bool,
    norm_bytes: &[u8],
) -> ExtractedSymbol {
    let raw_slice = &bytes[start_byte..end_byte];
    let raw_hash = blake3::hash(raw_slice).to_hex().to_string();
    let norm_hash = blake3::hash(norm_bytes).to_hex().to_string();

    let mut out = String::with_capacity(512);
    push_header_and_docs(&mut out, path, &symbol_name, &[], bytes);
    out.push_str(&String::from_utf8_lossy(raw_slice));
    let embed_text = cap_embed_text(&out, MAX_EMBED_CHARS);

    ExtractedSymbol {
        symbol_name,
        kind: kind.to_string(),
        start_line,
        end_line,
        start_byte,
        end_byte,
        raw_hash,
        norm_hash,
        embed_text,
        is_test,
    }
}

#[allow(clippy::too_many_arguments)]
pub fn summarize_brace_container(
    path: &str,
    symbol_name: &str,
    container_node: Node<'_>,
    body_node: Node<'_>,
    member_kinds: &[&str],
    member_body_field: &str,
    bytes: &[u8],
) -> String {
    let mut out = String::with_capacity(512);
    push_header_and_docs(&mut out, path, symbol_name, &[], bytes);

    let header = String::from_utf8_lossy(&bytes[container_node.start_byte()..body_node.start_byte()]);
    out.push_str(header.trim_end());
    out.push_str(" {\n");

    let mut cursor = body_node.walk();
    for child in body_node.children(&mut cursor) {
        if child.is_extra() || is_comment_kind(child.kind()) {
            continue;
        }
        if member_kinds.contains(&child.kind()) {
            let sig_end = child
                .child_by_field_name(member_body_field)
                .map(|b| b.start_byte())
                .unwrap_or_else(|| child.end_byte());
            let sig = String::from_utf8_lossy(&bytes[child.start_byte()..sig_end]);
            let compact = compact_ws(sig.trim());
            if !compact.is_empty() {
                out.push_str("    ");
                out.push_str(&compact);
                if !compact.ends_with(';') && !compact.ends_with('{') {
                    out.push(';');
                }
                out.push('\n');
            }
        }
        if out.chars().count() >= MAX_EMBED_CHARS + 128 {
            break;
        }
    }
    out.push('}');
    cap_embed_text(&out, MAX_EMBED_CHARS)
}

pub fn qualify_dot(scope: &[String], name: &str) -> String {
    if scope.is_empty() {
        name.to_string()
    } else {
        format!("{}.{name}", scope.join("."))
    }
}

pub fn qualify_colons(scope: &[String], name: &str) -> String {
    if scope.is_empty() {
        name.to_string()
    } else {
        format!("{}::{name}", scope.join("::"))
    }
}

pub fn collect_preceding_comments<'a>(node: Node<'a>, bytes: &[u8]) -> Vec<Node<'a>> {
    let mut docs = Vec::new();
    let mut cur = node.prev_sibling();
    while let Some(prev) = cur {
        if is_comment_kind(prev.kind()) {
            let txt = &bytes[prev.start_byte()..prev.end_byte()];
            if txt.starts_with(b"///")
                || txt.starts_with(b"/**")
                || txt.starts_with(b"//!")
                || txt.starts_with(b"#")
            {
                docs.push(prev);
                cur = prev.prev_sibling();
                continue;
            }
        }
        break;
    }
    docs.reverse();
    docs
}

pub fn deduplicate_imports(imports: &mut Vec<String>) {
    let mut seen = HashSet::with_capacity(imports.len());
    imports.retain(|s| !s.is_empty() && seen.insert(s.clone()));
    imports.sort();
}

/// Strip trailing generic parameters (`<...>`) and whitespace from a type/symbol name.
pub fn strip_generic_args(s: &str) -> String {
    let trimmed = compact_ws(s);
    match trimmed.find('<') {
        Some(idx) => trimmed[..idx].trim().to_string(),
        None => trimmed,
    }
}

/// Return true for common language builtins, macros, and stdlib noise that shouldn't pollute `blob_edges`.
pub fn is_noise_callee(name: &str) -> bool {
    let bare = name
        .rsplit("::")
        .next()
        .unwrap_or(name)
        .rsplit('.')
        .next()
        .unwrap_or(name);
    matches!(
        name,
        "console.log"
            | "console.error"
            | "console.warn"
            | "console.info"
            | "JSON.stringify"
            | "JSON.parse"
            | "std::mem::take"
            | "std::mem::replace"
            | "std::mem::drop"
            | "String::new"
            | "String::from"
            | "String::with_capacity"
            | "Vec::new"
            | "Vec::with_capacity"
            | "HashMap::new"
            | "HashMap::with_capacity"
            | "HashSet::new"
            | "HashSet::with_capacity"
            | "fmt.Sprintf"
            | "fmt.Println"
            | "fmt.Printf"
            | "fmt.Errorf"
    ) || matches!(
        bare,
        "println"
            | "eprintln"
            | "print"
            | "eprint"
            | "format"
            | "panic"
            | "assert"
            | "assert_eq"
            | "assert_ne"
            | "debug_assert"
            | "vec"
            | "Ok"
            | "Err"
            | "Some"
            | "None"
            | "len"
            | "str"
            | "int"
            | "float"
            | "bool"
            | "list"
            | "dict"
            | "set"
            | "tuple"
            | "range"
            | "enumerate"
            | "zip"
            | "isinstance"
            | "issubclass"
            | "hasattr"
            | "getattr"
            | "setattr"
            | "super"
            | "type"
            | "repr"
            | "min"
            | "max"
            | "sum"
            | "any"
            | "all"
            | "sorted"
            | "reversed"
            | "map"
            | "filter"
            | "require"
            | "setTimeout"
            | "clearTimeout"
            | "setInterval"
            | "make"
            | "append"
            | "cap"
            | "close"
            | "copy"
            | "delete"
            | "printf"
            | "fprintf"
            | "sprintf"
            | "snprintf"
            | "malloc"
            | "calloc"
            | "realloc"
            | "free"
            | "memcpy"
            | "memset"
            | "sizeof"
            | "to_string"
            | "to_owned"
            | "clone"
            | "unwrap"
            | "expect"
            | "unwrap_or"
            | "unwrap_or_else"
            | "unwrap_or_default"
            | "into"
            | "as_str"
            | "as_bytes"
            | "as_ref"
            | "as_mut"
            | "is_empty"
            | "is_some"
            | "is_none"
            | "is_ok"
            | "is_err"
            | "push"
            | "pop"
            | "insert"
            | "get"
            | "contains"
            | "iter"
            | "into_iter"
            | "collect"
            | "trim"
            | "split"
            | "join"
            | "chars"
            | "bytes"
            | "lines"
            | "find"
            | "strip"
            | "replace"
            | "starts_with"
            | "ends_with"
            | "to_vec"
            | "copied"
            | "cloned"
            | "ok"
            | "err"
            | "map_err"
            | "and_then"
            | "or_else"
            | "ok_or"
            | "ok_or_else"
            | "with_context"
            | "context"
            | "anyhow"
            | "from"
            | "default"
            | "new"
    )
}

/// Deduplicate extracted edges keeping the highest confidence for identical keys, sorted deterministically.
pub fn deduplicate_edges(edges: &mut Vec<ExtractedEdge>) {
    let mut best: HashMap<(String, usize, String, String), f32> = HashMap::with_capacity(edges.len());
    for e in edges.drain(..) {
        if e.src_symbol.is_empty() || e.dst_symbol.is_empty() {
            continue;
        }
        let key = (e.src_symbol, e.src_start_line, e.dst_symbol, e.edge_kind);
        best.entry(key)
            .and_modify(|conf| {
                if e.confidence > *conf {
                    *conf = e.confidence;
                }
            })
            .or_insert(e.confidence);
    }
    edges.extend(best.into_iter().map(
        |((src_symbol, src_start_line, dst_symbol, edge_kind), confidence)| ExtractedEdge {
            src_symbol,
            src_start_line,
            dst_symbol,
            edge_kind,
            confidence,
        },
    ));
    edges.sort_by(|a, b| {
        a.src_start_line
            .cmp(&b.src_start_line)
            .then_with(|| a.src_symbol.cmp(&b.src_symbol))
            .then_with(|| a.edge_kind.cmp(&b.edge_kind))
            .then_with(|| a.dst_symbol.cmp(&b.dst_symbol))
    });
}
