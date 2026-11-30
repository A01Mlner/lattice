use tree_sitter::Node;

use super::common::{
    compact_ws, is_noise_callee, node_text, strip_generic_args, walk_declarative,
    walk_declarative_node, ContainerRule, DeclarativeSpec, LeafRule, VisitAction, WalkCtx,
};
use super::{EdgeKind, ExtractedEdge, ExtractedSymbol};

define_extractor!(
    CSharpExtractor,
    CSHARP_EXTRACTOR,
    id: "csharp",
    patterns: &["*.cs"],
    language: tree_sitter_c_sharp::LANGUAGE.into(),
    extract: |tree, src, path| walk_declarative(tree, src, path, &CSHARP_SPEC),
);

const CS_MEMBERS: &[&str] = &[
    "method_declaration",
    "constructor_declaration",
    "property_declaration",
    "field_declaration",
];

const CS_CONTAINERS: &[ContainerRule] = &[
    ContainerRule {
        node_kinds: &["class_declaration"],
        symbol_kind: "class",
        name_field: Some("name"),
        body_field: Some("body"),
        body_child_kind: None,
        summary_members: CS_MEMBERS,
        fallback_prefix: "AnonType",
    },
    ContainerRule {
        node_kinds: &["struct_declaration"],
        symbol_kind: "struct",
        name_field: Some("name"),
        body_field: Some("body"),
        body_child_kind: None,
        summary_members: CS_MEMBERS,
        fallback_prefix: "AnonType",
    },
    ContainerRule {
        node_kinds: &["interface_declaration"],
        symbol_kind: "interface",
        name_field: Some("name"),
        body_field: Some("body"),
        body_child_kind: None,
        summary_members: CS_MEMBERS,
        fallback_prefix: "AnonType",
    },
    ContainerRule {
        node_kinds: &["enum_declaration"],
        symbol_kind: "enum",
        name_field: Some("name"),
        body_field: Some("body"),
        body_child_kind: None,
        summary_members: CS_MEMBERS,
        fallback_prefix: "AnonType",
    },
    ContainerRule {
        node_kinds: &["record_declaration"],
        symbol_kind: "record",
        name_field: Some("name"),
        body_field: Some("body"),
        body_child_kind: None,
        summary_members: CS_MEMBERS,
        fallback_prefix: "AnonType",
    },
];

const CS_LEAVES: &[LeafRule] = &[
    LeafRule {
        node_kinds: &["method_declaration"],
        symbol_kind: "method",
        method_when_scoped: false,
        name_field: Some("name"),
        fallback_prefix: "anon_method",
    },
    LeafRule {
        node_kinds: &["constructor_declaration"],
        symbol_kind: "constructor",
        method_when_scoped: false,
        name_field: Some("name"),
        fallback_prefix: "anon_method",
    },
];

static CSHARP_SPEC: DeclarativeSpec = DeclarativeSpec {
    containers: CS_CONTAINERS,
    leaves: CS_LEAVES,
    custom_node: Some(cs_custom_node),
    is_test_node: Some(|ctx: &WalkCtx<'_>, node: Node<'_>, name: &str| {
        let is_container = !matches!(
            node.kind(),
            "method_declaration" | "constructor_declaration"
        );
        (is_container && (name.ends_with("Test") || name.ends_with("Tests")))
            || cs_has_test_attr(node, ctx.bytes)
    }),
    on_container: Some(
        |ctx: &mut WalkCtx<'_>, node: Node<'_>, sym: &ExtractedSymbol| {
            collect_cs_base_list(
                node,
                ctx.bytes,
                &sym.symbol_name,
                sym.start_line,
                &mut ctx.edges,
            );
        },
    ),
    on_leaf: Some(
        |ctx: &mut WalkCtx<'_>, node: Node<'_>, sym: &ExtractedSymbol| {
            if let Some(body) = node.child_by_field_name("body") {
                collect_cs_calls(
                    body,
                    ctx.bytes,
                    &sym.symbol_name,
                    sym.start_line,
                    &mut ctx.edges,
                );
            }
        },
    ),
    ..DeclarativeSpec::DEFAULT
};

fn cs_custom_node(ctx: &mut WalkCtx<'_>, child: Node<'_>, in_test: bool) -> VisitAction {
    match child.kind() {
        "using_directive" => {
            if let Some(name_node) = child.child_by_field_name("name") {
                let target = compact_ws(&node_text(name_node, ctx.bytes));
                if !target.is_empty() {
                    ctx.imports.push(target);
                }
            } else {
                let raw = node_text(child, ctx.bytes);
                let cleaned = raw
                    .trim()
                    .trim_start_matches("global")
                    .trim()
                    .trim_start_matches("using")
                    .trim()
                    .trim_start_matches("static")
                    .trim()
                    .trim_end_matches(';')
                    .trim()
                    .to_string();
                if !cleaned.is_empty() {
                    ctx.imports.push(cleaned);
                }
            }
            VisitAction::Done
        }
        "file_scoped_namespace_declaration" => {
            if let Some(ns_node) = child.child_by_field_name("name") {
                let ns_name = compact_ws(&node_text(ns_node, ctx.bytes));
                if !ns_name.is_empty() {
                    ctx.scope.push(ns_name);
                }
            }
            walk_declarative_node(child, ctx, in_test, &CSHARP_SPEC);
            VisitAction::Done
        }
        "namespace_declaration" => {
            let ns_name = child
                .child_by_field_name("name")
                .map(|n| compact_ws(&node_text(n, ctx.bytes)))
                .unwrap_or_default();
            let target = child.child_by_field_name("body").unwrap_or(child);
            ctx.with_scope(ns_name, |c| {
                walk_declarative_node(target, c, in_test, &CSHARP_SPEC)
            });
            VisitAction::Done
        }
        _ => VisitAction::Continue,
    }
}

fn cs_has_test_attr(node: Node<'_>, bytes: &[u8]) -> bool {
    let mut cursor = node.walk();
    for child in node.children(&mut cursor) {
        if child.kind() == "attribute_list" {
            let txt = compact_ws(&node_text(child, bytes));
            if txt.contains("Fact")
                || txt.contains("Theory")
                || txt.contains("Test")
                || txt.contains("TestMethod")
            {
                return true;
            }
        }
    }
    false
}

fn collect_cs_base_list(
    type_node: Node<'_>,
    bytes: &[u8],
    src_symbol: &str,
    src_start_line: usize,
    edges: &mut Vec<ExtractedEdge>,
) {
    let mut cursor = type_node.walk();
    for child in type_node.named_children(&mut cursor) {
        if child.kind() == "base_list" {
            let mut bc = child.walk();
            for sub in child.named_children(&mut bc) {
                let raw = strip_generic_args(&node_text(sub, bytes));
                let clean = raw
                    .split('(')
                    .next()
                    .unwrap_or(&raw)
                    .rsplit('.')
                    .next()
                    .unwrap_or(&raw)
                    .trim()
                    .to_string();
                if !clean.is_empty() {
                    edges.push(ExtractedEdge {
                        src_symbol: src_symbol.to_string(),
                        src_start_line,
                        dst_symbol: clean,
                        edge_kind: EdgeKind::Implements,
                        confidence: 1.0,
                    });
                }
            }
        }
    }
}

fn collect_cs_calls(
    node: Node<'_>,
    bytes: &[u8],
    src_symbol: &str,
    src_start_line: usize,
    edges: &mut Vec<ExtractedEdge>,
) {
    match node.kind() {
        "invocation_expression" => {
            if let Some(func) = node.child_by_field_name("function") {
                let dst = match func.kind() {
                    "identifier" => Some(node_text(func, bytes)),
                    "member_access_expression" => func
                        .child_by_field_name("name")
                        .map(|n| node_text(n, bytes)),
                    _ => None,
                };
                if let Some(d) = dst {
                    if !is_noise_callee(&d) {
                        edges.push(ExtractedEdge {
                            src_symbol: src_symbol.to_string(),
                            src_start_line,
                            dst_symbol: d,
                            edge_kind: EdgeKind::Calls,
                            confidence: 1.0,
                        });
                    }
                }
            }
        }
        "object_creation_expression" => {
            if let Some(ty) = node.child_by_field_name("type") {
                let raw = strip_generic_args(&node_text(ty, bytes));
                let clean = raw.rsplit('.').next().unwrap_or(&raw).trim().to_string();
                if !clean.is_empty() && !is_noise_callee(&clean) {
                    edges.push(ExtractedEdge {
                        src_symbol: src_symbol.to_string(),
                        src_start_line,
                        dst_symbol: clean,
                        edge_kind: EdgeKind::Calls,
                        confidence: 1.0,
                    });
                }
            }
        }
        _ => {}
    }
    let mut cursor = node.walk();
    for child in node.named_children(&mut cursor) {
        if !matches!(
            child.kind(),
            "class_declaration" | "method_declaration" | "constructor_declaration"
        ) {
            collect_cs_calls(child, bytes, src_symbol, src_start_line, edges);
        }
    }
}
