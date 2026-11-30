use tree_sitter::Node;

use super::common::{
    build_standard_symbol, node_text, unquote_string, walk_declarative, ContainerRule,
    DeclarativeSpec, VisitAction, WalkCtx,
};

define_extractor!(
    DartExtractor,
    DART_EXTRACTOR,
    id: "dart",
    patterns: &["*.dart"],
    language: tree_sitter_dart::LANGUAGE.into(),
    extract: |tree, src, path| walk_declarative(tree, src, path, &DART_SPEC),
);

const DART_MEMBERS: &[&str] = &["declaration", "method_signature"];

const DART_CONTAINERS: &[ContainerRule] = &[
    ContainerRule {
        node_kinds: &["class_declaration"],
        symbol_kind: "class",
        name_field: Some("name"),
        body_field: Some("body"),
        body_child_kind: None,
        summary_members: DART_MEMBERS,
        fallback_prefix: "AnonType",
    },
    ContainerRule {
        node_kinds: &["mixin_declaration"],
        symbol_kind: "mixin",
        name_field: Some("name"),
        body_field: Some("body"),
        body_child_kind: None,
        summary_members: DART_MEMBERS,
        fallback_prefix: "AnonType",
    },
    ContainerRule {
        node_kinds: &["enum_declaration"],
        symbol_kind: "enum",
        name_field: Some("name"),
        body_field: Some("body"),
        body_child_kind: None,
        summary_members: DART_MEMBERS,
        fallback_prefix: "AnonType",
    },
    ContainerRule {
        node_kinds: &["extension_declaration"],
        symbol_kind: "extension",
        name_field: Some("name"),
        body_field: Some("body"),
        body_child_kind: None,
        summary_members: DART_MEMBERS,
        fallback_prefix: "AnonType",
    },
];

static DART_SPEC: DeclarativeSpec = DeclarativeSpec {
    containers: DART_CONTAINERS,
    custom_node: Some(dart_custom_node),
    ..DeclarativeSpec::DEFAULT
};

fn dart_custom_node(ctx: &mut WalkCtx<'_>, child: Node<'_>, in_test: bool) -> VisitAction {
    match child.kind() {
        "import_or_export" => {
            if let Some(uri) = extract_dart_uri(child, ctx.bytes) {
                ctx.imports.push(uri);
            }
            VisitAction::Done
        }
        "function_declaration" => {
            let name = child
                .child_by_field_name("signature")
                .and_then(|s| s.child_by_field_name("name"))
                .map(|n| node_text(n, ctx.bytes))
                .unwrap_or_else(|| format!("anon_fn_{}", child.start_position().row + 1));
            let full_name = ctx.qualify(&name, false);
            ctx.symbols.push(build_standard_symbol(
                ctx.path, child, ctx.bytes, full_name, "function", in_test, ctx.opts, None,
            ));
            VisitAction::Done
        }
        "method_declaration" => {
            if let Some(sig) = child.child_by_field_name("signature") {
                let (name, kind) = extract_dart_method_name(sig, ctx.bytes).unwrap_or_else(|| {
                    (
                        format!("anon_method_{}", child.start_position().row + 1),
                        "method",
                    )
                });
                let full_name = ctx.qualify(&name, false);
                ctx.symbols.push(build_standard_symbol(
                    ctx.path, child, ctx.bytes, full_name, kind, in_test, ctx.opts, None,
                ));
            }
            VisitAction::Done
        }
        "declaration" => {
            if let Some((name, kind)) = extract_dart_method_name(child, ctx.bytes) {
                let full_name = ctx.qualify(&name, false);
                ctx.symbols.push(build_standard_symbol(
                    ctx.path, child, ctx.bytes, full_name, kind, in_test, ctx.opts, None,
                ));
                VisitAction::Done
            } else {
                VisitAction::Continue
            }
        }
        _ => VisitAction::Continue,
    }
}

fn extract_dart_uri(node: Node<'_>, bytes: &[u8]) -> Option<String> {
    if node.kind() == "uri" || node.kind() == "string_literal" {
        let txt = unquote_string(&node_text(node, bytes));
        if !txt.is_empty() {
            return Some(txt);
        }
    }
    let mut cursor = node.walk();
    for child in node.named_children(&mut cursor) {
        if let Some(found) = extract_dart_uri(child, bytes) {
            return Some(found);
        }
    }
    None
}

fn extract_dart_method_name(sig: Node<'_>, bytes: &[u8]) -> Option<(String, &'static str)> {
    let mut cursor = sig.walk();
    for child in sig.named_children(&mut cursor) {
        match child.kind() {
            "constructor_signature"
            | "factory_constructor_signature"
            | "constant_constructor_signature"
            | "redirecting_factory_constructor_signature" => {
                let name = child
                    .child_by_field_name("name")
                    .map(|n| node_text(n, bytes))
                    .unwrap_or_else(|| "constructor".to_string());
                return Some((name, "constructor"));
            }
            "function_signature" => {
                if let Some(n) = child.child_by_field_name("name") {
                    return Some((node_text(n, bytes), "method"));
                }
            }
            "getter_signature" | "setter_signature" => {
                if let Some(n) = child.child_by_field_name("name") {
                    return Some((node_text(n, bytes), "method"));
                }
            }
            _ => {}
        }
    }
    sig.child_by_field_name("name")
        .map(|n| (node_text(n, bytes), "method"))
}
