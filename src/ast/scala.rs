use tree_sitter::Node;

use super::common::{
    compact_ws, node_text, walk_declarative, ContainerRule, DeclarativeSpec, LeafRule, VisitAction,
    WalkCtx,
};

define_extractor!(
    ScalaExtractor,
    SCALA_EXTRACTOR,
    id: "scala",
    patterns: &["*.scala", "*.sc"],
    language: tree_sitter_scala::LANGUAGE.into(),
    extract: |tree, src, path| walk_declarative(tree, src, path, &SCALA_SPEC),
);

const SCALA_MEMBERS: &[&str] = &[
    "function_definition",
    "function_declaration",
    "val_definition",
];

const SCALA_CONTAINERS: &[ContainerRule] = &[
    ContainerRule {
        node_kinds: &["class_definition"],
        symbol_kind: "class",
        name_field: Some("name"),
        body_field: Some("body"),
        body_child_kind: None,
        summary_members: SCALA_MEMBERS,
        fallback_prefix: "AnonType",
    },
    ContainerRule {
        node_kinds: &["trait_definition"],
        symbol_kind: "trait",
        name_field: Some("name"),
        body_field: Some("body"),
        body_child_kind: None,
        summary_members: SCALA_MEMBERS,
        fallback_prefix: "AnonType",
    },
    ContainerRule {
        node_kinds: &["object_definition"],
        symbol_kind: "object",
        name_field: Some("name"),
        body_field: Some("body"),
        body_child_kind: None,
        summary_members: SCALA_MEMBERS,
        fallback_prefix: "AnonType",
    },
    ContainerRule {
        node_kinds: &["enum_definition"],
        symbol_kind: "enum",
        name_field: Some("name"),
        body_field: Some("body"),
        body_child_kind: None,
        summary_members: SCALA_MEMBERS,
        fallback_prefix: "AnonType",
    },
];

const SCALA_LEAVES: &[LeafRule] = &[LeafRule {
    node_kinds: &["function_definition", "function_declaration"],
    symbol_kind: "function",
    method_when_scoped: true,
    name_field: Some("name"),
    fallback_prefix: "anon_fn",
}];

static SCALA_SPEC: DeclarativeSpec = DeclarativeSpec {
    containers: SCALA_CONTAINERS,
    leaves: SCALA_LEAVES,
    custom_node: Some(|ctx: &mut WalkCtx<'_>, child: Node<'_>, _in_test: bool| {
        if child.kind() != "import_declaration" {
            return VisitAction::Continue;
        }
        let raw = compact_ws(&node_text(child, ctx.bytes));
        let cleaned = raw.trim_start_matches("import").trim().to_string();
        if !cleaned.is_empty() {
            ctx.imports.push(cleaned);
        }
        VisitAction::Done
    }),
    is_test_node: Some(|_ctx: &WalkCtx<'_>, node: Node<'_>, name: &str| {
        !matches!(node.kind(), "function_definition" | "function_declaration")
            && (name.ends_with("Spec") || name.ends_with("Test"))
    }),
    ..DeclarativeSpec::DEFAULT
};
