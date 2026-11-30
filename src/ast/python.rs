use tree_sitter::{Language, Node, Tree};

use super::common::{
    MAX_EMBED_CHARS, NormOptions, cap_embed_text, compact_ws, is_comment_kind, node_text,
    push_header_and_docs, qualify_dot, serialize_normalized_ast,
};
use super::{ExtractedFile, ExtractedSymbol, LanguageExtractor, is_test_path};

pub struct PythonExtractor;

pub static PYTHON_EXTRACTOR: PythonExtractor = PythonExtractor;

impl LanguageExtractor for PythonExtractor {
    fn id(&self) -> &'static str {
        "python"
    }

    fn matches_path(&self, path: &str) -> bool {
        path.ends_with(".py") || path.ends_with(".pyi")
    }

    fn file_patterns(&self) -> &'static [&'static str] {
        &["*.py", "*.pyi"]
    }

    fn language(&self) -> Language {
        tree_sitter_python::LANGUAGE.into()
    }

    fn extract(&self, tree: &Tree, src: &[u8], path: &str) -> ExtractedFile {
        let mut symbols = Vec::new();
        let mut imports = Vec::new();
        let path_is_test = is_test_path(path);
        extract_python_node(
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
            had_errors: tree.root_node().has_error(),
        }
    }
}

fn extract_python_node(
    node: Node<'_>,
    path: &str,
    bytes: &[u8],
    class_scope: &[String],
    in_test_scope: bool,
    symbols: &mut Vec<ExtractedSymbol>,
    imports: &mut Vec<String>,
) {
    let mut cursor = node.walk();
    for child in node.children(&mut cursor) {
        match child.kind() {
            "import_statement" => {
                let mut c = child.walk();
                for sub in child.children_by_field_name("name", &mut c) {
                    let target = compact_ws(&node_text(sub, bytes));
                    let clean = target.split(" as ").next().unwrap_or(&target).trim();
                    if !clean.is_empty() {
                        imports.push(clean.to_string());
                    }
                }
            }
            "import_from_statement" => {
                let module = child
                    .child_by_field_name("module_name")
                    .map(|n| compact_ws(&node_text(n, bytes)))
                    .unwrap_or_default();
                let mut c = child.walk();
                let mut found_names = false;
                for sub in child.children_by_field_name("name", &mut c) {
                    found_names = true;
                    let name = compact_ws(&node_text(sub, bytes));
                    let clean = name.split(" as ").next().unwrap_or(&name).trim();
                    if clean.is_empty() {
                        continue;
                    }
                    if module.is_empty() {
                        imports.push(clean.to_string());
                    } else {
                        imports.push(format!("{module}.{clean}"));
                    }
                }
                if !found_names && !module.is_empty() {
                    imports.push(module);
                }
            }
            "decorated_definition" => {
                if let Some(def) = child.child_by_field_name("definition") {
                    handle_python_definition(
                        path,
                        child,
                        def,
                        bytes,
                        class_scope,
                        in_test_scope,
                        symbols,
                        imports,
                    );
                }
            }
            "class_definition" | "function_definition" => {
                handle_python_definition(
                    path,
                    child,
                    child,
                    bytes,
                    class_scope,
                    in_test_scope,
                    symbols,
                    imports,
                );
            }
            _ => {
                if child.named_child_count() > 0 && !is_comment_kind(child.kind()) {
                    extract_python_node(
                        child,
                        path,
                        bytes,
                        class_scope,
                        in_test_scope,
                        symbols,
                        imports,
                    );
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn handle_python_definition(
    path: &str,
    hash_node: Node<'_>,
    def_node: Node<'_>,
    bytes: &[u8],
    class_scope: &[String],
    in_test_scope: bool,
    symbols: &mut Vec<ExtractedSymbol>,
    imports: &mut Vec<String>,
) {
    match def_node.kind() {
        "class_definition" => {
            let name = def_node
                .child_by_field_name("name")
                .map(|n| node_text(n, bytes))
                .unwrap_or_else(|| format!("AnonClass_{}", def_node.start_position().row + 1));
            let full_name = qualify_dot(class_scope, &name);
            let is_test = in_test_scope || name.starts_with("Test");
            symbols.push(build_python_symbol(
                path, hash_node, def_node, bytes, full_name, "class", is_test,
            ));
            if let Some(body) = def_node.child_by_field_name("body") {
                let mut next_scope = class_scope.to_vec();
                next_scope.push(name);
                extract_python_node(body, path, bytes, &next_scope, is_test, symbols, imports);
            }
        }
        "function_definition" => {
            let name = def_node
                .child_by_field_name("name")
                .map(|n| node_text(n, bytes))
                .unwrap_or_else(|| format!("anon_fn_{}", def_node.start_position().row + 1));
            let is_test = in_test_scope || name.starts_with("test_");
            let (full_name, kind) = if class_scope.is_empty() {
                (name, "function")
            } else {
                (qualify_dot(class_scope, &name), "method")
            };
            symbols.push(build_python_symbol(
                path, hash_node, def_node, bytes, full_name, kind, is_test,
            ));
        }
        _ => {}
    }
}

#[allow(clippy::too_many_arguments)]
fn build_python_symbol(
    path: &str,
    hash_node: Node<'_>,
    def_node: Node<'_>,
    bytes: &[u8],
    symbol_name: String,
    kind: &str,
    is_test: bool,
) -> ExtractedSymbol {
    let start_byte = hash_node.start_byte();
    let end_byte = hash_node.end_byte();
    let start_line = hash_node.start_position().row + 1;
    let end_line = hash_node.end_position().row + 1;

    let raw_slice = &bytes[start_byte..end_byte];
    let raw_hash = blake3::hash(raw_slice).to_hex().to_string();

    let opts = NormOptions {
        normalize_python_quotes: true,
        preserve_helm_directives: false,
    };
    let mut norm_buf = Vec::with_capacity(raw_slice.len().min(4096));
    serialize_normalized_ast(opts, hash_node, bytes, &mut norm_buf);
    let norm_hash = blake3::hash(&norm_buf).to_hex().to_string();

    let embed_text = build_python_embed_text(path, &symbol_name, kind, hash_node, def_node, bytes);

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

fn build_python_embed_text(
    path: &str,
    symbol_name: &str,
    kind: &str,
    hash_node: Node<'_>,
    def_node: Node<'_>,
    bytes: &[u8],
) -> String {
    let mut out = String::with_capacity(512);
    push_header_and_docs(&mut out, path, symbol_name, &[], bytes);

    if kind == "class" {
        if let Some(body) = def_node.child_by_field_name("body") {
            let header = String::from_utf8_lossy(&bytes[hash_node.start_byte()..body.start_byte()]);
            out.push_str(header.trim_end());
            out.push('\n');

            let mut cursor = body.walk();
            let mut checked_docstring = false;
            for child in body.children(&mut cursor) {
                if child.is_extra() || is_comment_kind(child.kind()) {
                    continue;
                }
                if !checked_docstring {
                    checked_docstring = true;
                    if child.kind() == "expression_statement"
                        && child
                            .named_child(0)
                            .is_some_and(|n| n.kind() == "string")
                    {
                        let ds = String::from_utf8_lossy(&bytes[child.start_byte()..child.end_byte()]);
                        out.push_str("    ");
                        out.push_str(ds.trim());
                        out.push('\n');
                        continue;
                    }
                }
                match child.kind() {
                    "decorated_definition" => {
                        if let Some(inner) = child.child_by_field_name("definition") {
                            if inner.kind() == "function_definition" {
                                let sig_end = inner
                                    .child_by_field_name("body")
                                    .map(|b| b.start_byte())
                                    .unwrap_or_else(|| inner.end_byte());
                                let sig =
                                    String::from_utf8_lossy(&bytes[child.start_byte()..sig_end]);
                                out.push_str("    ");
                                out.push_str(&compact_ws(sig.trim()));
                                out.push('\n');
                            }
                        }
                    }
                    "function_definition" => {
                        let sig_end = child
                            .child_by_field_name("body")
                            .map(|b| b.start_byte())
                            .unwrap_or_else(|| child.end_byte());
                        let sig = String::from_utf8_lossy(&bytes[child.start_byte()..sig_end]);
                        out.push_str("    ");
                        out.push_str(&compact_ws(sig.trim()));
                        out.push('\n');
                    }
                    "expression_statement" => {
                        let stmt =
                            String::from_utf8_lossy(&bytes[child.start_byte()..child.end_byte()]);
                        let trimmed = stmt.trim();
                        if !trimmed.contains('\n') && trimmed.len() <= 160 {
                            out.push_str("    ");
                            out.push_str(trimmed);
                            out.push('\n');
                        }
                    }
                    _ => {}
                }
                if out.chars().count() >= MAX_EMBED_CHARS + 128 {
                    break;
                }
            }
            return cap_embed_text(&out, MAX_EMBED_CHARS);
        }
    }

    let body_src = String::from_utf8_lossy(&bytes[hash_node.start_byte()..hash_node.end_byte()]);
    out.push_str(&body_src);
    cap_embed_text(&out, MAX_EMBED_CHARS)
}
