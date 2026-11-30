use tree_sitter::{Node, Tree};

use super::common::{
    cap_embed_text, compact_ws, is_comment_kind, is_noise_callee, node_text, push_header_and_docs,
    qualify_colons, serialize_normalized_ast, strip_generic_args, NormOptions, MAX_EMBED_CHARS,
};
use super::{is_test_path, EdgeKind, ExtractedEdge, ExtractedFile, ExtractedSymbol};

define_extractor!(
    RustExtractor,
    RUST_EXTRACTOR,
    id: "rust",
    patterns: &["*.rs"],
    language: tree_sitter_rust::LANGUAGE.into(),
    extract: extract_rust,
);

fn extract_rust(tree: &Tree, src: &[u8], path: &str) -> ExtractedFile {
    let mut symbols = Vec::new();
    let mut imports = Vec::new();
    let mut edges = Vec::new();
    let mut scope = Vec::new();
    let path_is_test = is_test_path(path);
    extract_rust_node(
        tree.root_node(),
        path,
        src,
        &mut scope,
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

fn rust_attrs_indicate_test(attrs: &[Node<'_>], bytes: &[u8]) -> bool {
    attrs.iter().any(|a| {
        let txt = String::from_utf8_lossy(&bytes[a.start_byte()..a.end_byte()]);
        let compact: String = txt.chars().filter(|c| !c.is_whitespace()).collect();
        compact == "#[test]"
            || compact.contains("::test]")
            || compact.contains("::test(")
            || compact.contains("cfg(test)")
            || compact.contains("cfg(any(test")
    })
}

#[allow(clippy::too_many_arguments)]
fn extract_rust_node(
    node: Node<'_>,
    path: &str,
    bytes: &[u8],
    scope: &mut Vec<String>,
    in_test_scope: bool,
    symbols: &mut Vec<ExtractedSymbol>,
    imports: &mut Vec<String>,
    edges: &mut Vec<ExtractedEdge>,
) {
    let mut cursor = node.walk();
    let mut pending_attrs: Vec<Node<'_>> = Vec::new();
    let mut pending_docs: Vec<Node<'_>> = Vec::new();

    for child in node.children(&mut cursor) {
        let kind = child.kind();
        if kind == "attribute_item" {
            pending_attrs.push(child);
            continue;
        }
        if is_comment_kind(kind) {
            let txt = &bytes[child.start_byte()..child.end_byte()];
            if txt.starts_with(b"///") || txt.starts_with(b"/**") {
                pending_docs.push(child);
            }
            continue;
        }
        if child.is_extra() {
            continue;
        }

        match kind {
            "use_declaration" => {
                pending_attrs.clear();
                pending_docs.clear();
                collect_rust_use(child, bytes, imports);
            }
            "mod_item" => {
                let attrs = std::mem::take(&mut pending_attrs);
                pending_docs.clear();
                let name = child
                    .child_by_field_name("name")
                    .map(|n| node_text(n, bytes))
                    .unwrap_or_else(|| "mod".to_string());
                if let Some(body) = child.child_by_field_name("body") {
                    let mod_is_test = in_test_scope
                        || name == "tests"
                        || name == "test"
                        || rust_attrs_indicate_test(&attrs, bytes);
                    scope.push(name);
                    extract_rust_node(
                        body,
                        path,
                        bytes,
                        scope,
                        mod_is_test,
                        symbols,
                        imports,
                        edges,
                    );
                    scope.pop();
                } else {
                    imports.push(name);
                }
            }
            "function_item" => {
                let attrs = std::mem::take(&mut pending_attrs);
                let docs = std::mem::take(&mut pending_docs);
                let is_test = in_test_scope || rust_attrs_indicate_test(&attrs, bytes);
                let name = child
                    .child_by_field_name("name")
                    .map(|n| node_text(n, bytes))
                    .unwrap_or_else(|| format!("anon_fn_{}", child.start_position().row + 1));
                let full_name = qualify_colons(scope, &name);
                let sym = build_rust_symbol(
                    path, &attrs, &docs, child, bytes, full_name, "function", is_test,
                );
                if let Some(body) = child.child_by_field_name("body") {
                    collect_rust_calls(body, bytes, &sym.symbol_name, sym.start_line, None, edges);
                }
                symbols.push(sym);
            }
            "struct_item" => {
                let attrs = std::mem::take(&mut pending_attrs);
                let docs = std::mem::take(&mut pending_docs);
                let is_test = in_test_scope || rust_attrs_indicate_test(&attrs, bytes);
                let name = child
                    .child_by_field_name("name")
                    .map(|n| node_text(n, bytes))
                    .unwrap_or_else(|| format!("anon_struct_{}", child.start_position().row + 1));
                let full_name = qualify_colons(scope, &name);
                symbols.push(build_rust_symbol(
                    path, &attrs, &docs, child, bytes, full_name, "struct", is_test,
                ));
            }
            "enum_item" => {
                let attrs = std::mem::take(&mut pending_attrs);
                let docs = std::mem::take(&mut pending_docs);
                let is_test = in_test_scope || rust_attrs_indicate_test(&attrs, bytes);
                let name = child
                    .child_by_field_name("name")
                    .map(|n| node_text(n, bytes))
                    .unwrap_or_else(|| format!("anon_enum_{}", child.start_position().row + 1));
                let full_name = qualify_colons(scope, &name);
                symbols.push(build_rust_symbol(
                    path, &attrs, &docs, child, bytes, full_name, "enum", is_test,
                ));
            }
            "trait_item" => {
                let attrs = std::mem::take(&mut pending_attrs);
                let docs = std::mem::take(&mut pending_docs);
                let is_test = in_test_scope || rust_attrs_indicate_test(&attrs, bytes);
                let name = child
                    .child_by_field_name("name")
                    .map(|n| node_text(n, bytes))
                    .unwrap_or_else(|| format!("anon_trait_{}", child.start_position().row + 1));
                let full_name = qualify_colons(scope, &name);
                symbols.push(build_rust_symbol(
                    path,
                    &attrs,
                    &docs,
                    child,
                    bytes,
                    full_name.clone(),
                    "trait",
                    is_test,
                ));
                if let Some(body) = child.child_by_field_name("body") {
                    extract_rust_methods(
                        path,
                        body,
                        bytes,
                        &full_name,
                        Some(&name),
                        is_test,
                        symbols,
                        edges,
                    );
                }
            }
            "impl_item" => {
                let attrs = std::mem::take(&mut pending_attrs);
                let docs = std::mem::take(&mut pending_docs);
                let is_test = in_test_scope || rust_attrs_indicate_test(&attrs, bytes);
                let ty = child
                    .child_by_field_name("type")
                    .map(|n| compact_ws(&node_text(n, bytes)))
                    .unwrap_or_else(|| "Unknown".to_string());
                let trait_name = child
                    .child_by_field_name("trait")
                    .map(|tr| compact_ws(&node_text(tr, bytes)));
                let impl_label = match &trait_name {
                    Some(tr) => format!("{tr} for {ty}"),
                    None => ty.clone(),
                };
                let full_name = qualify_colons(scope, &impl_label);
                let sym = build_rust_symbol(
                    path, &attrs, &docs, child, bytes, full_name, "impl", is_test,
                );
                if let Some(ref tr) = trait_name {
                    let clean_ty = strip_generic_args(&ty);
                    let clean_tr = strip_generic_args(tr);
                    let clean_ty_bare = clean_ty
                        .rsplit("::")
                        .next()
                        .unwrap_or(&clean_ty)
                        .to_string();
                    let clean_tr_bare = clean_tr
                        .rsplit("::")
                        .next()
                        .unwrap_or(&clean_tr)
                        .to_string();
                    edges.push(ExtractedEdge {
                        src_symbol: clean_ty_bare,
                        src_start_line: sym.start_line,
                        dst_symbol: clean_tr_bare,
                        edge_kind: EdgeKind::Implements,
                        confidence: 1.0,
                    });
                }
                symbols.push(sym);
                if let Some(body) = child.child_by_field_name("body") {
                    let method_owner = qualify_colons(scope, &ty);
                    let bare_owner = strip_generic_args(&ty);
                    let method_scope = match &trait_name {
                        Some(tr) => format!("{method_owner}::{tr}"),
                        None => method_owner,
                    };
                    extract_rust_methods(
                        path,
                        body,
                        bytes,
                        &method_scope,
                        Some(&bare_owner),
                        is_test,
                        symbols,
                        edges,
                    );
                }
            }
            _ => {
                pending_attrs.clear();
                pending_docs.clear();
                if child.named_child_count() > 0 {
                    extract_rust_node(
                        child,
                        path,
                        bytes,
                        scope,
                        in_test_scope,
                        symbols,
                        imports,
                        edges,
                    );
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn extract_rust_methods(
    path: &str,
    body: Node<'_>,
    bytes: &[u8],
    owner_name: &str,
    owner_bare: Option<&str>,
    in_test_scope: bool,
    symbols: &mut Vec<ExtractedSymbol>,
    edges: &mut Vec<ExtractedEdge>,
) {
    let mut cursor = body.walk();
    let mut pending_attrs: Vec<Node<'_>> = Vec::new();
    let mut pending_docs: Vec<Node<'_>> = Vec::new();
    for child in body.children(&mut cursor) {
        let kind = child.kind();
        if kind == "attribute_item" {
            pending_attrs.push(child);
            continue;
        }
        if is_comment_kind(kind) {
            let txt = &bytes[child.start_byte()..child.end_byte()];
            if txt.starts_with(b"///") || txt.starts_with(b"/**") {
                pending_docs.push(child);
            }
            continue;
        }
        if child.is_extra() {
            continue;
        }
        if kind == "function_item" {
            let attrs = std::mem::take(&mut pending_attrs);
            let docs = std::mem::take(&mut pending_docs);
            let is_test = in_test_scope || rust_attrs_indicate_test(&attrs, bytes);
            let name = child
                .child_by_field_name("name")
                .map(|n| node_text(n, bytes))
                .unwrap_or_else(|| format!("anon_method_{}", child.start_position().row + 1));
            let qualified = format!("{owner_name}::{name}");
            let sym = build_rust_symbol(
                path, &attrs, &docs, child, bytes, qualified, "method", is_test,
            );
            if let Some(mbody) = child.child_by_field_name("body") {
                collect_rust_calls(
                    mbody,
                    bytes,
                    &sym.symbol_name,
                    sym.start_line,
                    owner_bare,
                    edges,
                );
            }
            symbols.push(sym);
        } else {
            pending_attrs.clear();
            pending_docs.clear();
        }
    }
}

fn collect_rust_calls(
    node: Node<'_>,
    bytes: &[u8],
    src_symbol: &str,
    src_start_line: usize,
    owner_bare: Option<&str>,
    edges: &mut Vec<ExtractedEdge>,
) {
    match node.kind() {
        "call_expression" => {
            if let Some(func) = node.child_by_field_name("function") {
                if let Some(dst) = extract_rust_callee(func, bytes, owner_bare) {
                    if !is_noise_callee(&dst) {
                        edges.push(ExtractedEdge {
                            src_symbol: src_symbol.to_string(),
                            src_start_line,
                            dst_symbol: dst,
                            edge_kind: EdgeKind::Calls,
                            confidence: 1.0,
                        });
                    }
                }
            }
        }
        "struct_expression" => {
            if let Some(name_node) = node.child_by_field_name("name") {
                let raw = strip_generic_args(&node_text(name_node, bytes));
                let bare = raw.rsplit("::").next().unwrap_or(&raw).trim().to_string();
                if !bare.is_empty() && bare != "Self" && !is_noise_callee(&bare) {
                    edges.push(ExtractedEdge {
                        src_symbol: src_symbol.to_string(),
                        src_start_line,
                        dst_symbol: bare,
                        edge_kind: EdgeKind::Calls,
                        confidence: 1.0,
                    });
                }
            }
        }
        "macro_invocation" => {
            collect_rust_token_tree_calls(
                node,
                bytes,
                src_symbol,
                src_start_line,
                owner_bare,
                edges,
            );
            return;
        }
        _ => {}
    }

    let mut cursor = node.walk();
    for child in node.named_children(&mut cursor) {
        if !matches!(
            child.kind(),
            "function_item" | "impl_item" | "trait_item" | "mod_item"
        ) {
            collect_rust_calls(child, bytes, src_symbol, src_start_line, owner_bare, edges);
        }
    }
}

fn collect_rust_token_tree_calls(
    node: Node<'_>,
    bytes: &[u8],
    src_symbol: &str,
    src_start_line: usize,
    _owner_bare: Option<&str>,
    edges: &mut Vec<ExtractedEdge>,
) {
    let mut cursor = node.walk();
    let children: Vec<Node<'_>> = node.children(&mut cursor).collect();
    for i in 0..children.len() {
        let cur = children[i];
        if cur.kind() == "token_tree" {
            collect_rust_token_tree_calls(
                cur,
                bytes,
                src_symbol,
                src_start_line,
                _owner_bare,
                edges,
            );
        }
        if i + 1 < children.len() {
            let next = children[i + 1];
            let next_starts_paren = next.kind() == "token_tree"
                && bytes[next.start_byte()..next.end_byte()].starts_with(b"(");
            if next_starts_paren && cur.kind() == "identifier" {
                let name = node_text(cur, bytes);
                if !is_noise_callee(&name) {
                    edges.push(ExtractedEdge {
                        src_symbol: src_symbol.to_string(),
                        src_start_line,
                        dst_symbol: name,
                        edge_kind: EdgeKind::Calls,
                        confidence: 1.0,
                    });
                }
            }
        }
    }
}

fn extract_rust_callee(
    mut func: Node<'_>,
    bytes: &[u8],
    owner_bare: Option<&str>,
) -> Option<String> {
    if func.kind() == "generic_function" {
        func = func.child_by_field_name("function")?;
    }
    match func.kind() {
        "identifier" => Some(node_text(func, bytes)),
        "scoped_identifier" => {
            let raw = strip_generic_args(&node_text(func, bytes));
            let parts: Vec<&str> = raw
                .split("::")
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .collect();
            if parts.is_empty() {
                return None;
            }
            if parts.len() >= 2 {
                let prev = parts[parts.len() - 2];
                let last = parts[parts.len() - 1];
                if prev == "Self" {
                    return Some(match owner_bare {
                        Some(o) => format!("{o}::{last}"),
                        None => last.to_string(),
                    });
                }
                if prev.chars().next().is_some_and(|c| c.is_ascii_uppercase()) {
                    return Some(format!("{prev}::{last}"));
                }
            }
            Some(parts.last().copied().unwrap_or("").to_string())
        }
        "field_expression" => {
            let field = func
                .child_by_field_name("field")
                .map(|n| node_text(n, bytes))?;
            if let Some(val) = func.child_by_field_name("value") {
                if node_text(val, bytes).trim() == "self" {
                    if let Some(o) = owner_bare {
                        return Some(format!("{o}::{field}"));
                    }
                }
            }
            Some(field)
        }
        _ => None,
    }
}

fn collect_rust_use(node: Node<'_>, bytes: &[u8], imports: &mut Vec<String>) {
    if let Some(arg) = node.child_by_field_name("argument") {
        let raw = compact_ws(&node_text(arg, bytes));
        expand_rust_use_path(&raw, imports);
    }
}

fn expand_rust_use_path(raw: &str, out: &mut Vec<String>) {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return;
    }
    if let (Some(open), Some(close)) = (trimmed.find('{'), trimmed.rfind('}')) {
        if close > open && !trimmed[open + 1..close].contains('{') {
            let prefix = trimmed[..open].trim().trim_end_matches("::");
            let inner = &trimmed[open + 1..close];
            for part in inner.split(',') {
                let item = part.trim();
                if item.is_empty() {
                    continue;
                }
                let item_clean = item.split(" as ").next().unwrap_or(item).trim();
                if item_clean == "self" {
                    if !prefix.is_empty() {
                        out.push(prefix.to_string());
                    }
                } else if prefix.is_empty() {
                    out.push(item_clean.to_string());
                } else {
                    out.push(format!("{prefix}::{item_clean}"));
                }
            }
            return;
        }
    }
    let clean = trimmed.split(" as ").next().unwrap_or(trimmed).trim();
    if !clean.is_empty() {
        out.push(clean.to_string());
    }
}

#[allow(clippy::too_many_arguments)]
fn build_rust_symbol(
    path: &str,
    attrs: &[Node<'_>],
    docs: &[Node<'_>],
    node: Node<'_>,
    bytes: &[u8],
    symbol_name: String,
    kind: &str,
    is_test: bool,
) -> ExtractedSymbol {
    let start_byte = attrs
        .first()
        .map(|a| a.start_byte())
        .unwrap_or_else(|| node.start_byte());
    let start_line = attrs
        .first()
        .map(|a| a.start_position().row + 1)
        .unwrap_or_else(|| node.start_position().row + 1);
    let end_byte = node.end_byte();
    let end_line = node.end_position().row + 1;

    let raw_slice = &bytes[start_byte..end_byte];
    let raw_hash = blake3::hash(raw_slice).to_hex().to_string();

    let opts = NormOptions::default();
    let mut norm_buf = Vec::with_capacity(raw_slice.len().min(4096));
    for &attr in attrs {
        if !norm_buf.is_empty() {
            norm_buf.push(b' ');
        }
        serialize_normalized_ast(opts, attr, bytes, &mut norm_buf);
    }
    if !norm_buf.is_empty() {
        norm_buf.push(b' ');
    }
    serialize_normalized_ast(opts, node, bytes, &mut norm_buf);
    let norm_hash = blake3::hash(&norm_buf).to_hex().to_string();

    let embed_text = build_rust_embed_text(path, &symbol_name, kind, start_byte, docs, node, bytes);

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

fn build_rust_embed_text(
    path: &str,
    symbol_name: &str,
    kind: &str,
    start_byte: usize,
    docs: &[Node<'_>],
    node: Node<'_>,
    bytes: &[u8],
) -> String {
    let mut out = String::with_capacity(512);
    push_header_and_docs(&mut out, path, symbol_name, docs, bytes);

    if matches!(kind, "impl" | "trait") {
        if let Some(body) = node.child_by_field_name("body") {
            let header = String::from_utf8_lossy(&bytes[start_byte..body.start_byte()]);
            out.push_str(header.trim_end());
            out.push_str(" {\n");

            let mut cursor = body.walk();
            for child in body.children(&mut cursor) {
                match child.kind() {
                    "function_item" | "function_signature_item" => {
                        let sig_end = child
                            .child_by_field_name("body")
                            .map(|b| b.start_byte())
                            .unwrap_or_else(|| child.end_byte());
                        let sig = String::from_utf8_lossy(&bytes[child.start_byte()..sig_end]);
                        let compact = compact_ws(sig.trim());
                        if !compact.is_empty() {
                            out.push_str("    ");
                            out.push_str(&compact);
                            if !compact.ends_with(';') {
                                out.push(';');
                            }
                            out.push('\n');
                        }
                    }
                    "associated_type" | "type_item" | "const_item" => {
                        let decl =
                            String::from_utf8_lossy(&bytes[child.start_byte()..child.end_byte()]);
                        let compact = compact_ws(decl.trim());
                        if !compact.is_empty() {
                            out.push_str("    ");
                            out.push_str(&compact);
                            out.push('\n');
                        }
                    }
                    _ => {}
                }
                if out.chars().count() >= MAX_EMBED_CHARS + 128 {
                    break;
                }
            }
            out.push('}');
            return cap_embed_text(&out, MAX_EMBED_CHARS);
        }
    }

    let body_src = String::from_utf8_lossy(&bytes[start_byte..node.end_byte()]);
    out.push_str(&body_src);
    cap_embed_text(&out, MAX_EMBED_CHARS)
}
