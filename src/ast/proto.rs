use tree_sitter::Node;

use super::common::{
    find_named_child, node_text, unquote_string, walk_declarative, ContainerRule, DeclarativeSpec,
    LeafRule, VisitAction, WalkCtx,
};

define_extractor!(
    ProtoExtractor,
    PROTO_EXTRACTOR,
    id: "proto",
    patterns: &["*.proto"],
    language: tree_sitter_proto::LANGUAGE.into(),
    extract: |tree, src, path| walk_declarative(tree, src, path, &PROTO_SPEC),
);

const PROTO_CONTAINERS: &[ContainerRule] = &[
    ContainerRule {
        node_kinds: &["message"],
        symbol_kind: "message",
        name_field: None,
        body_field: None,
        body_child_kind: Some("message_body"),
        summary_members: &[],
        fallback_prefix: "AnonMessage",
    },
    ContainerRule {
        node_kinds: &["service"],
        symbol_kind: "service",
        name_field: None,
        body_field: None,
        body_child_kind: None,
        summary_members: &[],
        fallback_prefix: "AnonService",
    },
];

const PROTO_LEAVES: &[LeafRule] = &[
    LeafRule {
        node_kinds: &["rpc"],
        symbol_kind: "rpc",
        method_when_scoped: false,
        name_field: None,
        fallback_prefix: "anon_rpc",
    },
    LeafRule {
        node_kinds: &["enum"],
        symbol_kind: "enum",
        method_when_scoped: false,
        name_field: None,
        fallback_prefix: "AnonEnum",
    },
];

static PROTO_SPEC: DeclarativeSpec = DeclarativeSpec {
    containers: PROTO_CONTAINERS,
    leaves: PROTO_LEAVES,
    custom_node: Some(|ctx: &mut WalkCtx<'_>, node: Node<'_>, _in_test: bool| {
        if node.kind() != "import" {
            return VisitAction::Continue;
        }
        if let Some(p) = node
            .child_by_field_name("path")
            .or_else(|| find_named_child(node, "string"))
        {
            let target = unquote_string(&node_text(p, ctx.bytes));
            if !target.is_empty() {
                ctx.imports.push(target);
            }
        }
        VisitAction::Done
    }),
    resolve_name: Some(|ctx: &WalkCtx<'_>, node: Node<'_>| {
        let name_kind = match node.kind() {
            "message" => "message_name",
            "service" => "service_name",
            "rpc" => "rpc_name",
            "enum" => "enum_name",
            _ => return None,
        };
        find_named_child(node, name_kind).map(|n| node_text(n, ctx.bytes))
    }),
    ..DeclarativeSpec::DEFAULT
};
