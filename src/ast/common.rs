use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::sync::OnceLock;

use regex::Regex;
use tree_sitter::{Node, Tree};

use super::{is_test_path, EdgeKind, ExtractedEdge, ExtractedFile, ExtractedSymbol};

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
            norm_buf.extend_from_slice(b"<helm_directive:");
            norm_buf.extend_from_slice(compact.as_bytes());
            norm_buf.push(b'>');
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
            let skip_trailing_comma =
                !p.is_named() && p.kind() == "," && matches!(c.kind(), ")" | "]" | "}");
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

#[allow(clippy::too_many_arguments)]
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

    let header =
        String::from_utf8_lossy(&bytes[container_node.start_byte()..body_node.start_byte()]);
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

    if matches!(
        bare,
        "new"
            | "default"
            | "from"
            | "get"
            | "len"
            | "insert"
            | "contains_key"
            | "as_slice"
            | "extend"
            | "retain"
            | "drain"
            | "entry"
            | "or_insert"
            | "or_default"
    ) {
        if bare == name {
            return true;
        }
        return name.starts_with("std::")
            || name.starts_with("core::")
            || name.starts_with("alloc::")
            || name.starts_with("Vec::")
            || name.starts_with("String::")
            || name.starts_with("HashMap::")
            || name.starts_with("HashSet::")
            || name.starts_with("BTreeMap::")
            || name.starts_with("BTreeSet::")
            || name.starts_with("Box::")
            || name.starts_with("Arc::")
            || name.starts_with("Rc::")
            || name.starts_with("PathBuf::")
            || name.starts_with("Path::")
            || name.starts_with("Option::")
            || name.starts_with("Result::");
    }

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
            | "String::with_capacity"
            | "Vec::with_capacity"
            | "HashMap::with_capacity"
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
    )
}

/// Deduplicate extracted edges keeping the highest confidence for identical keys, sorted deterministically.
pub fn deduplicate_edges(edges: &mut Vec<ExtractedEdge>) {
    let mut best: HashMap<(String, usize, String, EdgeKind), f32> =
        HashMap::with_capacity(edges.len());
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

/// Shared mutable traversal state for declarative AST extractors.
pub struct WalkCtx<'a> {
    pub path: &'a str,
    pub bytes: &'a [u8],
    pub scope: Vec<String>,
    pub symbols: Vec<ExtractedSymbol>,
    pub imports: Vec<String>,
    pub edges: Vec<ExtractedEdge>,
    pub opts: NormOptions,
}

impl<'a> WalkCtx<'a> {
    pub fn new(path: &'a str, bytes: &'a [u8]) -> Self {
        Self {
            path,
            bytes,
            scope: Vec::new(),
            symbols: Vec::new(),
            imports: Vec::new(),
            edges: Vec::new(),
            opts: NormOptions::default(),
        }
    }

    pub fn qualify(&self, name: &str, use_colons: bool) -> String {
        if use_colons {
            qualify_colons(&self.scope, name)
        } else {
            qualify_dot(&self.scope, name)
        }
    }

    pub fn push_edge(
        &mut self,
        src_symbol: &str,
        src_start_line: usize,
        dst_symbol: String,
        edge_kind: EdgeKind,
    ) {
        self.edges.push(ExtractedEdge {
            src_symbol: src_symbol.to_string(),
            src_start_line,
            dst_symbol,
            edge_kind,
            confidence: 1.0,
        });
    }

    pub fn with_scope(&mut self, name: String, f: impl FnOnce(&mut Self)) {
        if name.is_empty() {
            f(self);
        } else {
            self.scope.push(name);
            f(self);
            self.scope.pop();
        }
    }

    pub fn into_file(self, tree: &Tree) -> ExtractedFile {
        ExtractedFile {
            symbols: self.symbols,
            imports: self.imports,
            edges: self.edges,
            had_errors: tree.root_node().has_error(),
        }
    }
}

/// Action returned by `DeclarativeSpec::custom_node` hooks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VisitAction {
    Continue,
    Done,
}

/// Scoped container symbol rule (e.g., class, struct, interface, module, service).
pub struct ContainerRule {
    pub node_kinds: &'static [&'static str],
    pub symbol_kind: &'static str,
    pub name_field: Option<&'static str>,
    pub body_field: Option<&'static str>,
    pub body_child_kind: Option<&'static str>,
    pub summary_members: &'static [&'static str],
    pub fallback_prefix: &'static str,
}

/// Leaf symbol rule (e.g., function, method, constructor, rpc, table).
pub struct LeafRule {
    pub node_kinds: &'static [&'static str],
    pub symbol_kind: &'static str,
    pub method_when_scoped: bool,
    pub name_field: Option<&'static str>,
    pub fallback_prefix: &'static str,
}

/// Declarative AST extractor specification shared across uniform tree-sitter grammars.
pub struct DeclarativeSpec {
    pub use_colons: bool,
    pub containers: &'static [ContainerRule],
    pub leaves: &'static [LeafRule],
    pub custom_node: Option<fn(&mut WalkCtx<'_>, Node<'_>, bool) -> VisitAction>,
    pub resolve_name: Option<fn(&WalkCtx<'_>, Node<'_>) -> Option<String>>,
    pub is_test_node: Option<fn(&WalkCtx<'_>, Node<'_>, &str) -> bool>,
    pub on_container: Option<fn(&mut WalkCtx<'_>, Node<'_>, &ExtractedSymbol)>,
    pub on_leaf: Option<fn(&mut WalkCtx<'_>, Node<'_>, &ExtractedSymbol)>,
}

impl DeclarativeSpec {
    pub const DEFAULT: Self = Self {
        use_colons: false,
        containers: &[],
        leaves: &[],
        custom_node: None,
        resolve_name: None,
        is_test_node: None,
        on_container: None,
        on_leaf: None,
    };
}

pub fn find_named_child<'a>(node: Node<'a>, kind: &str) -> Option<Node<'a>> {
    let mut cursor = node.walk();
    let res = node.named_children(&mut cursor).find(|&c| c.kind() == kind);
    res
}

fn resolve_rule_name(
    ctx: &WalkCtx<'_>,
    node: Node<'_>,
    name_field: Option<&'static str>,
    fallback_prefix: &'static str,
    spec: &DeclarativeSpec,
) -> String {
    if let Some(f) = spec.resolve_name {
        if let Some(n) = f(ctx, node) {
            return n;
        }
    }
    if let Some(field) = name_field {
        if let Some(n) = node.child_by_field_name(field) {
            return node_text(n, ctx.bytes);
        }
    }
    format!("{fallback_prefix}_{}", node.start_position().row + 1)
}

/// Walk a parsed Tree-sitter AST according to `spec` and return an `ExtractedFile`.
pub fn walk_declarative(
    tree: &Tree,
    src: &[u8],
    path: &str,
    spec: &DeclarativeSpec,
) -> ExtractedFile {
    let mut ctx = WalkCtx::new(path, src);
    let path_is_test = is_test_path(path);
    walk_declarative_node(tree.root_node(), &mut ctx, path_is_test, spec);
    ctx.into_file(tree)
}

pub fn walk_declarative_node(
    node: Node<'_>,
    ctx: &mut WalkCtx<'_>,
    in_test: bool,
    spec: &DeclarativeSpec,
) {
    let mut cursor = node.walk();
    for child in node.children(&mut cursor) {
        if child.is_extra() || is_comment_kind(child.kind()) {
            continue;
        }
        if let Some(custom) = spec.custom_node {
            if custom(ctx, child, in_test) == VisitAction::Done {
                continue;
            }
        }
        let ckind = child.kind();
        if let Some(rule) = spec
            .containers
            .iter()
            .find(|r| r.node_kinds.contains(&ckind))
        {
            let name = resolve_rule_name(ctx, child, rule.name_field, rule.fallback_prefix, spec);
            let full_name = ctx.qualify(&name, spec.use_colons);
            let is_test = in_test || spec.is_test_node.is_some_and(|f| f(ctx, child, &name));
            let body = rule
                .body_field
                .and_then(|f| child.child_by_field_name(f))
                .or_else(|| {
                    rule.body_child_kind
                        .and_then(|k| find_named_child(child, k))
                });
            let summary = if rule.summary_members.is_empty() {
                None
            } else {
                body.map(|b| {
                    let body_label = rule.body_field.or(rule.body_child_kind).unwrap_or("body");
                    summarize_brace_container(
                        ctx.path,
                        &full_name,
                        child,
                        b,
                        rule.summary_members,
                        body_label,
                        ctx.bytes,
                    )
                })
            };
            let sym = build_standard_symbol(
                ctx.path,
                child,
                ctx.bytes,
                full_name,
                rule.symbol_kind,
                is_test,
                ctx.opts,
                summary,
            );
            if let Some(cb) = spec.on_container {
                cb(ctx, child, &sym);
            }
            ctx.symbols.push(sym);
            let recurse_node = if rule.body_field.is_none() && rule.body_child_kind.is_none() {
                Some(child)
            } else {
                body
            };
            if let Some(b) = recurse_node {
                ctx.with_scope(name, |c| walk_declarative_node(b, c, is_test, spec));
            }
        } else if let Some(rule) = spec.leaves.iter().find(|r| r.node_kinds.contains(&ckind)) {
            let name = resolve_rule_name(ctx, child, rule.name_field, rule.fallback_prefix, spec);
            let full_name = ctx.qualify(&name, spec.use_colons);
            let kind = if rule.method_when_scoped && !ctx.scope.is_empty() {
                "method"
            } else {
                rule.symbol_kind
            };
            let is_test = in_test || spec.is_test_node.is_some_and(|f| f(ctx, child, &name));
            let sym = build_standard_symbol(
                ctx.path, child, ctx.bytes, full_name, kind, is_test, ctx.opts, None,
            );
            if let Some(cb) = spec.on_leaf {
                cb(ctx, child, &sym);
            }
            ctx.symbols.push(sym);
        } else if child.named_child_count() > 0 {
            walk_declarative_node(child, ctx, in_test, spec);
        }
    }
}

struct ContractPatterns {
    env_rust_fn: Regex,
    env_rust_macro: Regex,
    env_py_getenv: Regex,
    env_py_environ: Regex,
    env_js_prop: Regex,
    env_js_bracket: Regex,
    env_go: Regex,
    env_generic_fn: Regex,
    env_ruby: Regex,
    route_py: Regex,
    route_rust_method: Regex,
    route_rust_attr: Regex,
    route_go_handle: Regex,
    route_go_method: Regex,
    route_js: Regex,
    route_java: Regex,
    call_fetch: Regex,
    call_fetch_method: Regex,
    call_client: Regex,
    sql_select_delete: Regex,
    sql_insert: Regex,
    sql_update: Regex,
}

fn contract_patterns() -> &'static ContractPatterns {
    static PATS: OnceLock<ContractPatterns> = OnceLock::new();
    PATS.get_or_init(|| ContractPatterns {
        env_rust_fn: Regex::new(r#"(?:std::)?env::var(?:_os)?\s*\(\s*"([A-Za-z_][A-Za-z0-9_]*)""#)
            .unwrap(),
        env_rust_macro: Regex::new(r#"(?:option_)?env!\s*\(\s*"([A-Za-z_][A-Za-z0-9_]*)""#)
            .unwrap(),
        env_py_getenv: Regex::new(r#"os\.getenv\s*\(\s*["']([A-Za-z_][A-Za-z0-9_]*)["']"#)
            .unwrap(),
        env_py_environ: Regex::new(
            r#"os\.environ(?:\.get\s*\(|\[)\s*["']([A-Za-z_][A-Za-z0-9_]*)["']"#,
        )
        .unwrap(),
        env_js_prop: Regex::new(r#"(?:process|import\.meta)\.env\.([A-Za-z_][A-Za-z0-9_]*)"#)
            .unwrap(),
        env_js_bracket: Regex::new(
            r#"process\.env\[\s*["']([A-Za-z_][A-Za-z0-9_]*)["']\s*\]"#,
        )
        .unwrap(),
        env_go: Regex::new(r#"os\.(?:Getenv|LookupEnv)\s*\(\s*"([A-Za-z_][A-Za-z0-9_]*)""#)
            .unwrap(),
        env_generic_fn: Regex::new(
            r#"(?:System\.getenv|Environment\.GetEnvironmentVariable|\bgetenv)\s*\(\s*["']([A-Za-z_][A-Za-z0-9_]*)["']"#,
        )
        .unwrap(),
        env_ruby: Regex::new(r#"\bENV\[\s*["']([A-Za-z_][A-Za-z0-9_]*)["']\s*\]"#).unwrap(),
        route_py: Regex::new(
            r#"@[A-Za-z_][A-Za-z0-9_.]*\.(get|post|put|patch|delete|options|head|route|api_route)\s*\(\s*["'](/[^"']*)["']"#,
        )
        .unwrap(),
        route_rust_method: Regex::new(r#"\.route\s*\(\s*"(/[^"]*)""#).unwrap(),
        route_rust_attr: Regex::new(r#"#\[\s*(get|post|put|patch|delete)\s*\(\s*"(/[^"]*)""#)
            .unwrap(),
        route_go_handle: Regex::new(r#"(?:HandleFunc|Handle)\s*\(\s*"(/[^"]*)""#).unwrap(),
        route_go_method: Regex::new(
            r#"\.(GET|POST|PUT|PATCH|DELETE|Get|Post|Put|Patch|Delete)\s*\(\s*"(/[^"]*)""#,
        )
        .unwrap(),
        route_js: Regex::new(
            r#"\b(?:app|router|server|route)\.(get|post|put|patch|delete|all)\s*\(\s*["'](/[^"']*)["']"#,
        )
        .unwrap(),
        route_java: Regex::new(
            r#"@(Get|Post|Put|Patch|Delete|Request)Mapping\s*\(\s*(?:value\s*=\s*)?"(/[^"]*)""#,
        )
        .unwrap(),
        call_fetch: Regex::new(r##"\bfetch\s*\(\s*["'`]((?:https?://[^/"'`]+)?/[^"'`?#]*)"##)
            .unwrap(),
        call_fetch_method: Regex::new(
            r#"(?i)method\s*:\s*["'](GET|POST|PUT|PATCH|DELETE|HEAD|OPTIONS)["']"#,
        )
        .unwrap(),
        call_client: Regex::new(
            r##"\b(?:axios|requests|httpx|httpClient|apiClient|client)\.(get|post|put|patch|delete)\s*\(\s*["'`]((?:https?://[^/"'`]+)?/[^"'`?#]*)"##,
        )
        .unwrap(),
        sql_select_delete: Regex::new(
            r##"(?i)\b(?:SELECT\b[^;\n]{0,200}?\bFROM|DELETE\s+FROM)\s+["'`\[]?(?:[A-Za-z_][A-Za-z0-9_]*\.)?([A-Za-z_][A-Za-z0-9_]*)["'`\]]?"##,
        )
        .unwrap(),
        sql_insert: Regex::new(
            r##"(?i)\bINSERT\s+(?:OR\s+[A-Z]+\s+)?INTO\s+["'`\[]?(?:[A-Za-z_][A-Za-z0-9_]*\.)?([A-Za-z_][A-Za-z0-9_]*)["'`\]]?"##,
        )
        .unwrap(),
        sql_update: Regex::new(
            r##"(?i)\bUPDATE\s+["'`\[]?(?:[A-Za-z_][A-Za-z0-9_]*\.)?([A-Za-z_][A-Za-z0-9_]*)["'`\]]?\s+SET\b"##,
        )
        .unwrap(),
    })
}

fn find_enclosing_symbol(symbols: &[ExtractedSymbol], byte_offset: usize) -> Option<&ExtractedSymbol> {
    symbols
        .iter()
        .filter(|s| s.start_byte <= byte_offset && byte_offset < s.end_byte)
        .min_by_key(|s| {
            let span = s.end_byte.saturating_sub(s.start_byte);
            let is_container = matches!(
                s.kind.as_str(),
                "impl" | "class" | "struct" | "trait" | "interface" | "module" | "namespace" | "file"
            );
            (span, usize::from(is_container))
        })
}

fn strip_url_host(raw: &str) -> &str {
    if let Some(rest) = raw
        .strip_prefix("http://")
        .or_else(|| raw.strip_prefix("https://"))
    {
        rest.find('/').map(|i| &rest[i..]).unwrap_or("/")
    } else {
        raw
    }
}

fn is_sql_table_stopword(name: &str) -> bool {
    matches!(
        name.to_ascii_lowercase().as_str(),
        "select"
            | "where"
            | "values"
            | "set"
            | "from"
            | "into"
            | "dual"
            | "temp"
            | "main"
            | "as"
            | "on"
            | "the"
            | "a"
            | "an"
            | "this"
            | "that"
            | "lateral"
            | "unnest"
    )
}

/// Extract lightweight rule-based cross-boundary contract edges (`reads_env`, `exposes_route`,
/// `calls_route`, `queries_table`) enclosed within extracted symbol spans across all languages.
pub fn extract_contract_edges(
    lang_id: &str,
    bytes: &[u8],
    symbols: &[ExtractedSymbol],
    edges: &mut Vec<ExtractedEdge>,
) {
    if symbols.is_empty() || lang_id == "markdown" {
        return;
    }
    let text = String::from_utf8_lossy(bytes);
    let pats = contract_patterns();

    let mut push_contract = |byte_offset: usize, dst: String, kind: EdgeKind, confidence: f32| {
        if let Some(sym) = find_enclosing_symbol(symbols, byte_offset) {
            edges.push(ExtractedEdge {
                src_symbol: sym.symbol_name.clone(),
                src_start_line: sym.start_line,
                dst_symbol: dst,
                edge_kind: kind,
                confidence,
            });
        }
    };

    for re in [
        &pats.env_rust_fn,
        &pats.env_rust_macro,
        &pats.env_py_getenv,
        &pats.env_py_environ,
        &pats.env_js_prop,
        &pats.env_js_bracket,
        &pats.env_go,
        &pats.env_generic_fn,
        &pats.env_ruby,
    ] {
        for cap in re.captures_iter(&text) {
            if let (Some(m), Some(var)) = (cap.get(0), cap.get(1)) {
                push_contract(
                    m.start(),
                    format!("env:{}", var.as_str()),
                    EdgeKind::ReadsEnv,
                    0.95,
                );
            }
        }
    }

    for cap in pats.route_py.captures_iter(&text) {
        if let (Some(m), Some(method), Some(path)) = (cap.get(0), cap.get(1), cap.get(2)) {
            let meth = method.as_str().to_ascii_lowercase();
            let dst = if matches!(meth.as_str(), "route" | "api_route") {
                format!("route:{}", path.as_str())
            } else {
                format!("route:{} {}", meth.to_ascii_uppercase(), path.as_str())
            };
            push_contract(m.start(), dst, EdgeKind::ExposesRoute, 0.90);
        }
    }
    for cap in pats.route_rust_method.captures_iter(&text) {
        if let (Some(m), Some(path)) = (cap.get(0), cap.get(1)) {
            push_contract(
                m.start(),
                format!("route:{}", path.as_str()),
                EdgeKind::ExposesRoute,
                0.90,
            );
        }
    }
    for cap in pats.route_rust_attr.captures_iter(&text) {
        if let (Some(m), Some(method), Some(path)) = (cap.get(0), cap.get(1), cap.get(2)) {
            push_contract(
                m.start(),
                format!("route:{} {}", method.as_str().to_ascii_uppercase(), path.as_str()),
                EdgeKind::ExposesRoute,
                0.90,
            );
        }
    }
    for cap in pats.route_go_handle.captures_iter(&text) {
        if let (Some(m), Some(path)) = (cap.get(0), cap.get(1)) {
            push_contract(
                m.start(),
                format!("route:{}", path.as_str()),
                EdgeKind::ExposesRoute,
                0.90,
            );
        }
    }
    for cap in pats.route_go_method.captures_iter(&text) {
        if let (Some(m), Some(method), Some(path)) = (cap.get(0), cap.get(1), cap.get(2)) {
            push_contract(
                m.start(),
                format!("route:{} {}", method.as_str().to_ascii_uppercase(), path.as_str()),
                EdgeKind::ExposesRoute,
                0.90,
            );
        }
    }
    for cap in pats.route_js.captures_iter(&text) {
        if let (Some(m), Some(method), Some(path)) = (cap.get(0), cap.get(1), cap.get(2)) {
            let meth = method.as_str().to_ascii_lowercase();
            let dst = if meth == "all" {
                format!("route:{}", path.as_str())
            } else {
                format!("route:{} {}", meth.to_ascii_uppercase(), path.as_str())
            };
            push_contract(m.start(), dst, EdgeKind::ExposesRoute, 0.90);
        }
    }
    for cap in pats.route_java.captures_iter(&text) {
        if let (Some(m), Some(method), Some(path)) = (cap.get(0), cap.get(1), cap.get(2)) {
            let meth = method.as_str().to_ascii_lowercase();
            let dst = if meth == "request" {
                format!("route:{}", path.as_str())
            } else {
                format!("route:{} {}", meth.to_ascii_uppercase(), path.as_str())
            };
            push_contract(m.start(), dst, EdgeKind::ExposesRoute, 0.90);
        }
    }

    for cap in pats.call_fetch.captures_iter(&text) {
        if let (Some(m), Some(raw_url)) = (cap.get(0), cap.get(1)) {
            let route_path = strip_url_host(raw_url.as_str());
            let tail_end = (m.end() + 140).min(text.len());
            let tail = text.get(m.end()..tail_end).unwrap_or("");
            let dst = if let Some(mc) = pats.call_fetch_method.captures(tail) {
                format!(
                    "route:{} {route_path}",
                    mc.get(1).unwrap().as_str().to_ascii_uppercase()
                )
            } else {
                format!("route:{route_path}")
            };
            push_contract(m.start(), dst, EdgeKind::CallsRoute, 0.85);
        }
    }
    for cap in pats.call_client.captures_iter(&text) {
        if let (Some(m), Some(method), Some(raw_url)) = (cap.get(0), cap.get(1), cap.get(2)) {
            let route_path = strip_url_host(raw_url.as_str());
            push_contract(
                m.start(),
                format!("route:{} {route_path}", method.as_str().to_ascii_uppercase()),
                EdgeKind::CallsRoute,
                0.85,
            );
        }
    }

    for re in [&pats.sql_select_delete, &pats.sql_insert, &pats.sql_update] {
        for cap in re.captures_iter(&text) {
            if let (Some(m), Some(tbl)) = (cap.get(0), cap.get(1)) {
                let table_name = tbl.as_str();
                if !is_sql_table_stopword(table_name) {
                    push_contract(
                        m.start(),
                        format!("table:{table_name}"),
                        EdgeKind::QueriesTable,
                        0.85,
                    );
                }
            }
        }
    }
}

#[cfg(test)]
mod contract_tests {
    use super::*;

    #[test]
    fn extracts_env_route_and_table_contracts_into_enclosing_symbols() {
        let src = br#"
def load_cfg():
    secret = os.getenv("JWT_SECRET")
    return secret

@app.post("/api/orders")
def create_order():
    db.execute("INSERT INTO orders (id) VALUES (1)")
    axios.post("/api/audit", {})
"#;
        let sym1_start = src
            .windows(b"def load_cfg".len())
            .position(|w| w == b"def load_cfg")
            .unwrap();
        let sym2_start = src
            .windows(b"@app.post".len())
            .position(|w| w == b"@app.post")
            .unwrap();
        let syms = vec![
            ExtractedSymbol {
                symbol_name: "load_cfg".to_string(),
                kind: "function".to_string(),
                start_line: 2,
                end_line: 4,
                start_byte: sym1_start,
                end_byte: sym2_start - 1,
                raw_hash: "a".repeat(64),
                norm_hash: "b".repeat(64),
                embed_text: String::new(),
                is_test: false,
            },
            ExtractedSymbol {
                symbol_name: "create_order".to_string(),
                kind: "function".to_string(),
                start_line: 6,
                end_line: 9,
                start_byte: sym2_start,
                end_byte: src.len(),
                raw_hash: "c".repeat(64),
                norm_hash: "d".repeat(64),
                embed_text: String::new(),
                is_test: false,
            },
        ];
        let mut edges = Vec::new();
        extract_contract_edges("python", src, &syms, &mut edges);
        deduplicate_edges(&mut edges);
        assert!(edges.iter().any(|e| {
            e.src_symbol == "load_cfg"
                && e.edge_kind == EdgeKind::ReadsEnv
                && e.dst_symbol == "env:JWT_SECRET"
        }));
        assert!(edges.iter().any(|e| {
            e.src_symbol == "create_order"
                && e.edge_kind == EdgeKind::ExposesRoute
                && e.dst_symbol == "route:POST /api/orders"
        }));
        assert!(edges.iter().any(|e| {
            e.src_symbol == "create_order"
                && e.edge_kind == EdgeKind::QueriesTable
                && e.dst_symbol == "table:orders"
        }));
        assert!(edges.iter().any(|e| {
            e.src_symbol == "create_order"
                && e.edge_kind == EdgeKind::CallsRoute
                && e.dst_symbol == "route:POST /api/audit"
        }));
    }
}

fn raw_url_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r#"[a-zA-Z][a-zA-Z0-9+.-]{1,15}://[^\s"'`<>|\\\x00-\x1f]+"#)
            .expect("valid URL regex")
    })
}

fn template_interp_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"\$\{[^}]*\}|\{\{[^}]*\}\}|\{[^}]*\}|%[svdw]").expect("valid template regex")
    })
}

fn is_url_string_kind(kind: &str, text: &str) -> bool {
    matches!(
        kind,
        "string_literal"
            | "raw_string_literal"
            | "interpreted_string_literal"
            | "string"
            | "template_string"
            | "string_content"
            | "literal"
            | "verbatim_string_literal"
            | "interpolated_string_expression"
            | "text_block"
            | "heredoc_body"
            | "encapsed_string"
            | "heredoc"
            | "line_string_literal"
            | "multi_line_string_literal"
            | "raw_string"
            | "ansi_c_string"
            | "string_scalar"
            | "double_quote_scalar"
            | "single_quote_scalar"
            | "block_scalar"
            | "plain_scalar"
            | "string_lit"
            | "heredoc_template"
            | "quoted_template"
            | "attribute_value"
            | "quoted_attribute_value"
            | "string_value"
            | "uri"
    ) || (kind == "word" && text.contains("://"))
}

fn is_container_symbol_kind(kind: &str) -> bool {
    matches!(
        kind,
        "class" | "struct" | "enum" | "trait" | "interface" | "impl" | "mod" | "module"
            | "namespace" | "object"
    )
}

fn is_noise_schema_host(host: &str) -> bool {
    const NOISE_HOSTS: &[&str] = &[
        "w3.org",
        "schemas.xmlsoap.org",
        "schemas.openxmlformats.org",
    ];
    NOISE_HOSTS.iter().any(|noise| {
        host == *noise
            || (host.len() > noise.len()
                && host.ends_with(noise)
                && host.as_bytes()[host.len() - noise.len() - 1] == b'.')
    })
}

fn is_prefixed_dynamic_token(seg: &str) -> bool {
    let Some((prefix, rest)) = seg.split_once('_') else {
        return false;
    };
    if !(2..=8).contains(&prefix.len()) || !prefix.bytes().all(|b| b.is_ascii_lowercase()) {
        return false;
    }
    if rest.len() < 6 || !rest.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_') {
        return false;
    }
    rest.bytes().any(|b| b.is_ascii_digit() || b.is_ascii_uppercase())
}

fn is_uuid_segment(seg: &str) -> bool {
    if seg.len() != 36 {
        return false;
    }
    for (i, b) in seg.bytes().enumerate() {
        let is_dash_pos = matches!(i, 8 | 13 | 18 | 23);
        if is_dash_pos {
            if b != b'-' {
                return false;
            }
        } else if !b.is_ascii_hexdigit() {
            return false;
        }
    }
    true
}

fn normalize_path_segment(raw_seg: &str) -> Cow<'_, str> {
    if raw_seg.is_empty() {
        return Cow::Borrowed("");
    }
    let collapsed = template_interp_regex().replace_all(raw_seg, "{}");
    let seg = collapsed.as_ref();
    if seg == "{}" {
        return Cow::Borrowed("{id}");
    }
    if seg.bytes().all(|b| b.is_ascii_digit())
        || is_uuid_segment(seg)
        || (seg.len() >= 24 && seg.bytes().all(|b| b.is_ascii_hexdigit()))
        || is_prefixed_dynamic_token(seg)
    {
        return Cow::Borrowed("{id}");
    }
    Cow::Owned(collapsed.into_owned())
}

/// Normalize an extracted URI into a canonical lowercase-scheme/host edge target.
pub fn normalize_url(raw: &str) -> Option<String> {
    let mut s = raw.trim().trim_matches(['"', '\'', '`']);

    loop {
        let prev = s;
        s = s.trim_end_matches([',', ';', '.', '>', '\'', '"', '`']);
        for (open, close) in [('(', ')'), ('[', ']'), ('{', '}')] {
            if s.ends_with(close) && s.matches(close).count() > s.matches(open).count() {
                s = &s[..s.len() - 1];
            }
        }
        if s == prev {
            break;
        }
    }

    let (scheme_raw, rest) = s.split_once("://")?;
    if !(2..=16).contains(&scheme_raw.len()) {
        return None;
    }
    let scheme = scheme_raw.to_ascii_lowercase();
    if scheme == "file" {
        return None;
    }

    // Strip query string and fragment before authority/path parsing.
    let before_qf = match rest.find(['?', '#']) {
        Some(idx) => &rest[..idx],
        None => rest,
    };
    let (authority_raw, path_raw) = match before_qf.find('/') {
        Some(idx) => (&before_qf[..idx], &before_qf[idx..]),
        None => (before_qf, ""),
    };

    let host_port_raw = match authority_raw.rsplit_once('@') {
        Some((_, hp)) => hp,
        None => authority_raw,
    };
    let host_port_collapsed = template_interp_regex().replace_all(host_port_raw, "{}");
    let host_port_lower = host_port_collapsed.to_ascii_lowercase();

    let (host_only, port_opt) = if host_port_lower.starts_with('[') {
        let close = host_port_lower.find(']')?;
        let h = &host_port_lower[..=close];
        let p = host_port_lower[close + 1..].strip_prefix(':');
        (h, p)
    } else if let Some((h, p)) = host_port_lower.rsplit_once(':') {
        if !p.is_empty() && (p.bytes().all(|b| b.is_ascii_digit()) || p == "{}") {
            (h, Some(p))
        } else {
            (host_port_lower.as_str(), None)
        }
    } else {
        (host_port_lower.as_str(), None)
    };

    if host_only.is_empty()
        || host_only == "."
        || host_only == ".."
        || (!host_only.starts_with('[')
            && !host_only
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | '_' | '{' | '}')))
    {
        return None;
    }

    if is_noise_schema_host(host_only) {
        return None;
    }

    let keep_port = match (scheme.as_str(), port_opt) {
        ("http" | "ws", Some("80")) | ("https" | "wss", Some("443")) => None,
        (_, Some(p)) if !p.is_empty() => Some(p),
        _ => None,
    };

    let mut out = String::with_capacity(s.len());
    out.push_str(&scheme);
    out.push_str("://");
    out.push_str(host_only);
    if let Some(port) = keep_port {
        out.push(':');
        out.push_str(port);
    }

    if !path_raw.is_empty() {
        let mut norm_segs = Vec::new();
        for seg in path_raw.split('/') {
            if seg.is_empty() {
                continue;
            }
            norm_segs.push(normalize_path_segment(seg));
        }
        for seg in norm_segs {
            out.push('/');
            out.push_str(&seg);
        }
    }

    Some(out)
}

fn extract_url_host(url: &str) -> Option<&str> {
    let (_, rest) = url.split_once("://")?;
    let authority = rest.split(['/', '?', '#']).next()?;
    let hp = authority.rsplit_once('@').map(|(_, h)| h).unwrap_or(authority);
    if hp.starts_with('[') {
        hp.find(']').map(|i| &hp[..=i])
    } else {
        Some(hp.rsplit_once(':').map(|(h, _)| h).unwrap_or(hp))
    }
}

/// Match an extracted `references_url` edge destination against a `lat trace` target.
pub fn url_matches_target(edge_dst: &str, query: &str) -> bool {
    let q = query.trim();
    if q.is_empty() {
        return false;
    }
    let (explicit_url, target) = match q.strip_prefix("url:") {
        Some(rest) => (true, rest.trim()),
        None => (false, q),
    };
    if target.is_empty() {
        return false;
    }

    if target.contains("://") {
        if let Some(norm_target) = normalize_url(target) {
            return edge_dst == norm_target
                || edge_dst
                    .strip_prefix(&norm_target)
                    .is_some_and(|rest| rest.starts_with('/'));
        }
        return edge_dst.eq_ignore_ascii_case(target);
    }

    let q_host = target
        .split(['/', '?', '#'])
        .next()
        .unwrap_or(target)
        .rsplit_once(':')
        .map(|(h, _)| h)
        .unwrap_or(target)
        .to_ascii_lowercase();

    if q_host.contains(char::is_whitespace) || q_host.is_empty() {
        return false;
    }
    if !explicit_url && !q_host.contains('.') && q_host != "localhost" {
        return false;
    }

    let Some(edge_host) = extract_url_host(edge_dst) else {
        return false;
    };
    edge_host == q_host
        || (edge_host.len() > q_host.len()
            && edge_host.ends_with(&q_host)
            && edge_host.as_bytes()[edge_host.len() - q_host.len() - 1] == b'.')
}

fn find_identifier_in_node<'a>(node: Node<'a>, bytes: &[u8]) -> Option<String> {
    let kind = node.kind();
    if matches!(
        kind,
        "identifier" | "type_identifier" | "field_identifier" | "constant" | "word"
    ) {
        let txt = node_text(node, bytes);
        let trimmed = txt.trim();
        if !trimmed.is_empty() {
            return Some(trimmed.to_string());
        }
    }
    let mut cursor = node.walk();
    for child in node.named_children(&mut cursor) {
        if matches!(
            child.kind(),
            "identifier" | "type_identifier" | "field_identifier" | "constant"
        ) {
            let txt = node_text(child, bytes);
            let trimmed = txt.trim();
            if !trimmed.is_empty() {
                return Some(trimmed.to_string());
            }
        }
    }
    None
}

fn resolve_enclosing_const_binding(start_node: Node<'_>, bytes: &[u8]) -> Option<(String, usize)> {
    let mut cur = start_node.parent();
    while let Some(n) = cur {
        let kind = n.kind();
        if matches!(
            kind,
            "function_item"
                | "function_declaration"
                | "function_definition"
                | "method_definition"
                | "method_declaration"
                | "arrow_function"
                | "function_expression"
        ) {
            return None;
        }

        let name = match kind {
            "const_item" | "static_item" | "const_spec" | "var_spec" | "variable_declarator" => {
                n.child_by_field_name("name")
                    .and_then(|c| find_identifier_in_node(c, bytes))
            }
            "assignment" | "augmented_assignment" => n
                .child_by_field_name("left")
                .and_then(|c| find_identifier_in_node(c, bytes)),
            "lexical_declaration" | "variable_declaration" | "field_declaration" => {
                let mut cursor = n.walk();
                let found = n.named_children(&mut cursor).find_map(|child| {
                    if child.kind() == "variable_declarator" {
                        child
                            .child_by_field_name("name")
                            .and_then(|c| find_identifier_in_node(c, bytes))
                            .or_else(|| find_identifier_in_node(child, bytes))
                    } else if matches!(child.kind(), "variable_declaration") {
                        let mut c2 = child.walk();
                        let inner = child.named_children(&mut c2).find_map(|vd| {
                            if vd.kind() == "variable_declarator" {
                                vd.child_by_field_name("name")
                                    .and_then(|c| find_identifier_in_node(c, bytes))
                                    .or_else(|| find_identifier_in_node(vd, bytes))
                            } else {
                                None
                            }
                        });
                        inner
                    } else {
                        None
                    }
                });
                found
            }
            "block_mapping_pair" | "flow_pair" | "pair" => n
                .child_by_field_name("key")
                .map(|c| unquote_string(&node_text(c, bytes)))
                .filter(|s| !s.is_empty()),
            "attribute" => {
                let mut cursor = n.walk();
                let found = n
                    .named_children(&mut cursor)
                    .next()
                    .and_then(|c| find_identifier_in_node(c, bytes));
                found
            }
            _ => None,
        };

        if let Some(ident) = name {
            return Some((ident, n.start_position().row + 1));
        }
        cur = n.parent();
    }
    None
}

fn attribute_url_owner(
    node: Node<'_>,
    bytes: &[u8],
    path: &str,
    match_line: usize,
    symbols: &[ExtractedSymbol],
) -> (String, usize) {
    let mut best_leaf: Option<&ExtractedSymbol> = None;
    let mut best_container: Option<&ExtractedSymbol> = None;

    for s in symbols {
        if s.start_line <= match_line && match_line <= s.end_line {
            let slot = if is_container_symbol_kind(&s.kind) {
                &mut best_container
            } else {
                &mut best_leaf
            };
            let span = s.end_line.saturating_sub(s.start_line);
            let replace = match slot {
                None => true,
                Some(prev) => {
                    let prev_span = prev.end_line.saturating_sub(prev.start_line);
                    span < prev_span || (span == prev_span && s.start_line > prev.start_line)
                }
            };
            if replace {
                *slot = Some(s);
            }
        }
    }

    if let Some(leaf) = best_leaf {
        return (leaf.symbol_name.clone(), leaf.start_line);
    }
    if let Some((const_name, const_line)) = resolve_enclosing_const_binding(node, bytes) {
        return (const_name, const_line);
    }
    if let Some(container) = best_container {
        return (container.symbol_name.clone(), container.start_line);
    }
    (format!("file:{path}"), 1)
}

/// Shared AST post-pass across all 25 Tree-sitter extractors to emit `references_url` edges.
pub fn extract_url_edges(
    tree: &Tree,
    bytes: &[u8],
    path: &str,
    symbols: &[ExtractedSymbol],
    edges: &mut Vec<ExtractedEdge>,
) {
    let re = raw_url_regex();
    let mut stack = vec![tree.root_node()];

    while let Some(node) = stack.pop() {
        let kind = node.kind();
        let is_comment = is_comment_kind(kind);

        let inspect_slice = &bytes[node.start_byte()..node.end_byte()];
        let maybe_text = if is_comment || kind == "word" {
            std::str::from_utf8(inspect_slice).ok()
        } else {
            None
        };

        let is_string = !is_comment && is_url_string_kind(kind, maybe_text.unwrap_or(""));

        if is_comment || is_string {
            let confidence = if is_comment { 0.85 } else { 1.0 };
            let text = maybe_text.unwrap_or_else(|| std::str::from_utf8(inspect_slice).unwrap_or(""));
            if !text.is_empty() {
                for mat in re.find_iter(text) {
                    if let Some(norm) = normalize_url(mat.as_str()) {
                        let byte_off = node.start_byte() + mat.start();
                        let line_num = bytes[..byte_off.min(bytes.len())]
                            .iter()
                            .filter(|&&b| b == b'\n')
                            .count()
                            + 1;
                        let (src_symbol, src_start_line) =
                            attribute_url_owner(node, bytes, path, line_num, symbols);
                        edges.push(ExtractedEdge {
                            src_symbol,
                            src_start_line,
                            dst_symbol: norm,
                            edge_kind: EdgeKind::ReferencesUrl,
                            confidence,
                        });
                    }
                }
            }
            continue;
        }

        let mut cursor = node.walk();
        let mut children: Vec<Node<'_>> = node.children(&mut cursor).collect();
        children.reverse();
        stack.extend(children);
    }
}

#[cfg(test)]
mod url_tests {
    use super::*;
    use crate::ast::parse_blob;

    #[test]
    fn normalizes_schemes_ports_templates_dynamic_ids_and_filters_xml_noise() {
        assert_eq!(
            normalize_url("HTTPS://Api.Stripe.COM:443/v1/Charges/?expand=data#frag).").as_deref(),
            Some("https://api.stripe.com/v1/Charges")
        );
        assert_eq!(
            normalize_url("http://internal.svc:80/health/").as_deref(),
            Some("http://internal.svc/health")
        );
        assert_eq!(
            normalize_url("wss://stream.example.com:8443/ws/").as_deref(),
            Some("wss://stream.example.com:8443/ws")
        );
        assert_eq!(
            normalize_url("postgres://user:secret@prod-db.internal:5432/orders").as_deref(),
            Some("postgres://prod-db.internal:5432/orders")
        );
        assert_eq!(
            normalize_url("s3://my-bucket/exports/daily/").as_deref(),
            Some("s3://my-bucket/exports/daily")
        );
        assert_eq!(
            normalize_url("grpc://payments.internal:50051/Payments/Charge").as_deref(),
            Some("grpc://payments.internal:50051/Payments/Charge")
        );

        let a = normalize_url("https://api.stripe.com/v1/customers/${id}");
        let b = normalize_url("https://api.stripe.com/v1/customers/42");
        let c = normalize_url("https://api.stripe.com/v1/customers/550e8400-e29b-41d4-a716-446655440000");
        let d = normalize_url("https://api.stripe.com/v1/customers/cus_NffrFeUfNV2Hib");
        assert_eq!(a.as_deref(), Some("https://api.stripe.com/v1/customers/{id}"));
        assert_eq!(a, b);
        assert_eq!(a, c);
        assert_eq!(a, d);

        assert_eq!(
            normalize_url("https://hooks.slack.com/services/{workspace}/%s").as_deref(),
            Some("https://hooks.slack.com/services/{id}/{id}")
        );
        assert_eq!(
            normalize_url("https://api.example.com/v1/user_profile/settings").as_deref(),
            Some("https://api.example.com/v1/user_profile/settings")
        );

        assert_eq!(normalize_url("http://www.w3.org/2000/svg"), None);
        assert_eq!(normalize_url("http://schemas.xmlsoap.org/soap/envelope/"), None);
        assert_eq!(normalize_url("https://schemas.openxmlformats.org/spreadsheetml/2006/main"), None);
        assert_eq!(normalize_url("file:///Users/alice/test.txt"), None);
    }

    #[test]
    fn url_matches_target_supports_full_url_prefixed_and_bare_hosts() {
        let edge = "https://api.stripe.com/v1/customers/{id}";
        assert!(url_matches_target(edge, "api.stripe.com"));
        assert!(url_matches_target(edge, "stripe.com"));
        assert!(url_matches_target(edge, "url:api.stripe.com"));
        assert!(url_matches_target(edge, "https://api.stripe.com/v1/customers/42"));
        assert!(url_matches_target(edge, "https://api.stripe.com/v1"));
        assert!(!url_matches_target(edge, "hooks.slack.com"));
        assert!(!url_matches_target(edge, "charge_card"));
    }

    #[test]
    fn extracts_url_edges_across_languages_with_confidence_and_owner_attribution() {
        let py_src = br#"
# Docs: https://docs.stripe.com/api/charges
SLACK_WEBHOOK = "https://hooks.slack.com/services/T00012345/B00012345"

def charge_customer(cid):
    url = f"https://api.stripe.com/v1/customers/{cid}"
    return url
"#;
        let parsed = parse_blob("python", "billing.py", py_src).expect("python extracted");
        let url_edges: Vec<_> = parsed
            .edges
            .iter()
            .filter(|e| e.edge_kind == EdgeKind::ReferencesUrl)
            .collect();

        assert!(url_edges.iter().any(|e| {
            e.src_symbol == "file:billing.py"
                && e.dst_symbol == "https://docs.stripe.com/api/charges"
                && (e.confidence - 0.85).abs() < 1e-6
        }));
        assert!(url_edges.iter().any(|e| {
            e.src_symbol == "SLACK_WEBHOOK"
                && e.dst_symbol == "https://hooks.slack.com/services/T00012345/B00012345"
                && (e.confidence - 1.0).abs() < 1e-6
        }));
        assert!(url_edges.iter().any(|e| {
            e.src_symbol == "charge_customer"
                && e.dst_symbol == "https://api.stripe.com/v1/customers/{id}"
                && (e.confidence - 1.0).abs() < 1e-6
        }));

        let rs_src = br#"
// Upstream webhook: https://status.example.org/hook
pub const STRIPE_BASE: &str = "https://api.stripe.com/v1";

pub fn call_db() -> &'static str {
    "postgres://app:pw@db.internal:5432/prod"
}
"#;
        let rs_parsed = parse_blob("rust", "src/client.rs", rs_src).expect("rust extracted");
        let rs_urls: Vec<_> = rs_parsed
            .edges
            .iter()
            .filter(|e| e.edge_kind == EdgeKind::ReferencesUrl)
            .collect();
        assert!(rs_urls.iter().any(|e| {
            e.src_symbol == "file:src/client.rs"
                && e.dst_symbol == "https://status.example.org/hook"
                && (e.confidence - 0.85).abs() < 1e-6
        }));
        assert!(rs_urls.iter().any(|e| {
            e.src_symbol == "STRIPE_BASE"
                && e.dst_symbol == "https://api.stripe.com/v1"
                && (e.confidence - 1.0).abs() < 1e-6
        }));
        assert!(rs_urls.iter().any(|e| {
            e.src_symbol == "call_db"
                && e.dst_symbol == "postgres://db.internal:5432/prod"
                && (e.confidence - 1.0).abs() < 1e-6
        }));
    }

    #[cfg(feature = "lang-typescript")]
    #[test]
    fn extracts_ts_template_urls_and_const_attribution() {
        let ts_src = br#"
export const BILLING_API = "https://api.stripe.com/v1";

export async function fetchCustomer(id: string) {
  return fetch(`https://api.stripe.com/v1/customers/${id}`);
}
"#;
        let parsed = parse_blob("typescript", "src/billing.ts", ts_src).expect("ts extracted");
        let urls: Vec<_> = parsed
            .edges
            .iter()
            .filter(|e| e.edge_kind == EdgeKind::ReferencesUrl)
            .collect();
        assert!(urls.iter().any(|e| {
            e.src_symbol == "BILLING_API" && e.dst_symbol == "https://api.stripe.com/v1"
        }));
        assert!(urls.iter().any(|e| {
            e.src_symbol == "fetchCustomer"
                && e.dst_symbol == "https://api.stripe.com/v1/customers/{id}"
        }));
    }
}
