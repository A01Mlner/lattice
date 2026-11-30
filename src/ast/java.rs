use tree_sitter::Node;

use super::common::{
    compact_ws, is_noise_callee, node_text, strip_generic_args, walk_declarative, ContainerRule,
    DeclarativeSpec, LeafRule, VisitAction, WalkCtx,
};
use super::{EdgeKind, ExtractedEdge, ExtractedSymbol};

define_extractor!(
    JavaExtractor,
    JAVA_EXTRACTOR,
    id: "java",
    patterns: &["*.java"],
    language: tree_sitter_java::LANGUAGE.into(),
    extract: |tree, src, path| walk_declarative(tree, src, path, &JAVA_SPEC),
);

const JAVA_MEMBERS: &[&str] = &[
    "method_declaration",
    "constructor_declaration",
    "field_declaration",
];

const JAVA_CONTAINERS: &[ContainerRule] = &[
    ContainerRule {
        node_kinds: &["class_declaration"],
        symbol_kind: "class",
        name_field: Some("name"),
        body_field: Some("body"),
        body_child_kind: None,
        summary_members: JAVA_MEMBERS,
        fallback_prefix: "AnonType",
    },
    ContainerRule {
        node_kinds: &["interface_declaration"],
        symbol_kind: "interface",
        name_field: Some("name"),
        body_field: Some("body"),
        body_child_kind: None,
        summary_members: JAVA_MEMBERS,
        fallback_prefix: "AnonType",
    },
    ContainerRule {
        node_kinds: &["enum_declaration"],
        symbol_kind: "enum",
        name_field: Some("name"),
        body_field: Some("body"),
        body_child_kind: None,
        summary_members: JAVA_MEMBERS,
        fallback_prefix: "AnonType",
    },
    ContainerRule {
        node_kinds: &["record_declaration"],
        symbol_kind: "record",
        name_field: Some("name"),
        body_field: Some("body"),
        body_child_kind: None,
        summary_members: JAVA_MEMBERS,
        fallback_prefix: "AnonType",
    },
];

const JAVA_LEAVES: &[LeafRule] = &[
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

static JAVA_SPEC: DeclarativeSpec = DeclarativeSpec {
    containers: JAVA_CONTAINERS,
    leaves: JAVA_LEAVES,
    custom_node: Some(|ctx: &mut WalkCtx<'_>, child: Node<'_>, _in_test: bool| {
        if child.kind() != "import_declaration" {
            return VisitAction::Continue;
        }
        let raw = node_text(child, ctx.bytes);
        let cleaned = raw
            .trim()
            .trim_start_matches("import")
            .trim()
            .trim_start_matches("static")
            .trim()
            .trim_end_matches(';')
            .trim()
            .to_string();
        if !cleaned.is_empty() {
            ctx.imports.push(cleaned);
        }
        VisitAction::Done
    }),
    is_test_node: Some(|ctx: &WalkCtx<'_>, node: Node<'_>, name: &str| {
        if matches!(
            node.kind(),
            "method_declaration" | "constructor_declaration"
        ) {
            java_has_test_annotation(node, ctx.bytes)
        } else {
            name.ends_with("Test") || name.ends_with("Tests")
        }
    }),
    on_container: Some(
        |ctx: &mut WalkCtx<'_>, node: Node<'_>, sym: &ExtractedSymbol| {
            collect_java_implements(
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
                let owner = ctx.scope.last().map(String::as_str);
                collect_java_calls(
                    body,
                    ctx.bytes,
                    &sym.symbol_name,
                    sym.start_line,
                    owner,
                    &mut ctx.edges,
                );
            }
        },
    ),
    ..DeclarativeSpec::DEFAULT
};

fn java_has_test_annotation(node: Node<'_>, bytes: &[u8]) -> bool {
    let mut cursor = node.walk();
    for child in node.children(&mut cursor) {
        if child.kind() == "modifiers" {
            let txt = compact_ws(&node_text(child, bytes));
            if txt.contains("@Test")
                || txt.contains("@ParameterizedTest")
                || txt.contains("@RepeatedTest")
            {
                return true;
            }
        }
    }
    false
}

fn collect_java_implements(
    type_node: Node<'_>,
    bytes: &[u8],
    src_symbol: &str,
    src_start_line: usize,
    edges: &mut Vec<ExtractedEdge>,
) {
    let mut cursor = type_node.walk();
    for child in type_node.named_children(&mut cursor) {
        if matches!(
            child.kind(),
            "superclass" | "super_interfaces" | "extends_interfaces"
        ) {
            collect_java_type_list(child, bytes, src_symbol, src_start_line, edges);
        }
    }
}

fn collect_java_type_list(
    node: Node<'_>,
    bytes: &[u8],
    src_symbol: &str,
    src_start_line: usize,
    edges: &mut Vec<ExtractedEdge>,
) {
    match node.kind() {
        "type_identifier" | "scoped_type_identifier" | "generic_type" => {
            let raw = strip_generic_args(&node_text(node, bytes));
            let clean = raw.rsplit('.').next().unwrap_or(&raw).trim().to_string();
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
        _ => {
            let mut cursor = node.walk();
            for child in node.named_children(&mut cursor) {
                collect_java_type_list(child, bytes, src_symbol, src_start_line, edges);
            }
        }
    }
}

fn collect_java_calls(
    node: Node<'_>,
    bytes: &[u8],
    src_symbol: &str,
    src_start_line: usize,
    owner: Option<&str>,
    edges: &mut Vec<ExtractedEdge>,
) {
    match node.kind() {
        "method_invocation" => {
            if let Some(name_node) = node.child_by_field_name("name") {
                let method = node_text(name_node, bytes);
                let obj = node
                    .child_by_field_name("object")
                    .map(|n| node_text(n, bytes));
                let dst = match (obj.as_deref().map(str::trim), owner) {
                    (Some("this"), Some(cls)) => format!("{cls}.{method}"),
                    (None, Some(cls)) if !is_noise_callee(&method) => {
                        edges.push(ExtractedEdge {
                            src_symbol: src_symbol.to_string(),
                            src_start_line,
                            dst_symbol: format!("{cls}.{method}"),
                            edge_kind: EdgeKind::Calls,
                            confidence: 1.0,
                        });
                        method
                    }
                    _ => method,
                };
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
            collect_java_calls(child, bytes, src_symbol, src_start_line, owner, edges);
        }
    }
}
