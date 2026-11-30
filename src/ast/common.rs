use std::borrow::Cow;
use std::collections::{HashMap, HashSet};

use tree_sitter::{Node, Tree};

use super::{EdgeKind, ExtractedEdge, ExtractedFile, ExtractedSymbol, is_test_path};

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
    let mut best: HashMap<(String, usize, String, EdgeKind), f32> = HashMap::with_capacity(edges.len());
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
            let is_test =
                in_test || spec.is_test_node.is_some_and(|f| f(ctx, child, &name));
            let body = rule
                .body_field
                .and_then(|f| child.child_by_field_name(f))
                .or_else(|| rule.body_child_kind.and_then(|k| find_named_child(child, k)));
            let summary = if rule.summary_members.is_empty() {
                None
            } else {
                body.map(|b| {
                    let body_label = rule
                        .body_field
                        .or(rule.body_child_kind)
                        .unwrap_or("body");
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
            let is_test =
                in_test || spec.is_test_node.is_some_and(|f| f(ctx, child, &name));
            let sym = build_standard_symbol(
                ctx.path,
                child,
                ctx.bytes,
                full_name,
                kind,
                is_test,
                ctx.opts,
                None,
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
