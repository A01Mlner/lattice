use tree_sitter::Node;

use super::common::{
    build_standard_symbol, find_named_child, node_text, walk_declarative, DeclarativeSpec,
    LeafRule, VisitAction, WalkCtx,
};

define_extractor!(
    GraphqlExtractor,
    GRAPHQL_EXTRACTOR,
    id: "graphql",
    patterns: &["*.graphql", "*.gql"],
    language: tree_sitter_graphql::LANGUAGE.into(),
    extract: |tree, src, path| walk_declarative(tree, src, path, &GRAPHQL_SPEC),
);

const GRAPHQL_LEAVES: &[LeafRule] = &[
    LeafRule {
        node_kinds: &["object_type_definition"],
        symbol_kind: "type",
        method_when_scoped: false,
        name_field: None,
        fallback_prefix: "AnonType",
    },
    LeafRule {
        node_kinds: &["input_object_type_definition"],
        symbol_kind: "input",
        method_when_scoped: false,
        name_field: None,
        fallback_prefix: "AnonInput",
    },
    LeafRule {
        node_kinds: &["interface_type_definition"],
        symbol_kind: "interface",
        method_when_scoped: false,
        name_field: None,
        fallback_prefix: "AnonInterface",
    },
    LeafRule {
        node_kinds: &["enum_type_definition"],
        symbol_kind: "enum",
        method_when_scoped: false,
        name_field: None,
        fallback_prefix: "AnonEnum",
    },
    LeafRule {
        node_kinds: &["fragment_definition"],
        symbol_kind: "fragment",
        method_when_scoped: false,
        name_field: None,
        fallback_prefix: "anon_fragment",
    },
];

static GRAPHQL_SPEC: DeclarativeSpec = DeclarativeSpec {
    leaves: GRAPHQL_LEAVES,
    custom_node: Some(|ctx: &mut WalkCtx<'_>, node: Node<'_>, in_test: bool| {
        if node.kind() != "operation_definition" {
            return VisitAction::Continue;
        }
        let op_type = find_named_child(node, "operation_type")
            .map(|n| node_text(n, ctx.bytes))
            .unwrap_or_else(|| "query".to_string());
        let name = find_named_child(node, "name")
            .map(|n| node_text(n, ctx.bytes))
            .unwrap_or_else(|| format!("{op_type}_{}", node.start_position().row + 1));
        ctx.symbols.push(build_standard_symbol(
            ctx.path, node, ctx.bytes, name, &op_type, in_test, ctx.opts, None,
        ));
        VisitAction::Done
    }),
    resolve_name: Some(|ctx: &WalkCtx<'_>, node: Node<'_>| {
        let target = if node.kind() == "fragment_definition" {
            "fragment_name"
        } else {
            "name"
        };
        find_named_child(node, target).map(|n| node_text(n, ctx.bytes))
    }),
    ..DeclarativeSpec::DEFAULT
};
