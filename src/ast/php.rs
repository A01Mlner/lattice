use tree_sitter::Node;

use super::common::{
    compact_ws, node_text, walk_declarative, ContainerRule, DeclarativeSpec, LeafRule, VisitAction,
    WalkCtx,
};

define_extractor!(
    PhpExtractor,
    PHP_EXTRACTOR,
    id: "php",
    patterns: &["*.php", "*.phtml"],
    language: tree_sitter_php::LANGUAGE_PHP.into(),
    extract: |tree, src, path| walk_declarative(tree, src, path, &PHP_SPEC),
);

const PHP_MEMBERS: &[&str] = &["method_declaration", "property_declaration"];

const PHP_CONTAINERS: &[ContainerRule] = &[
    ContainerRule {
        node_kinds: &["class_declaration"],
        symbol_kind: "class",
        name_field: Some("name"),
        body_field: Some("body"),
        body_child_kind: None,
        summary_members: PHP_MEMBERS,
        fallback_prefix: "AnonType",
    },
    ContainerRule {
        node_kinds: &["interface_declaration"],
        symbol_kind: "interface",
        name_field: Some("name"),
        body_field: Some("body"),
        body_child_kind: None,
        summary_members: PHP_MEMBERS,
        fallback_prefix: "AnonType",
    },
    ContainerRule {
        node_kinds: &["trait_declaration"],
        symbol_kind: "trait",
        name_field: Some("name"),
        body_field: Some("body"),
        body_child_kind: None,
        summary_members: PHP_MEMBERS,
        fallback_prefix: "AnonType",
    },
    ContainerRule {
        node_kinds: &["enum_declaration"],
        symbol_kind: "enum",
        name_field: Some("name"),
        body_field: Some("body"),
        body_child_kind: None,
        summary_members: PHP_MEMBERS,
        fallback_prefix: "AnonType",
    },
];

const PHP_LEAVES: &[LeafRule] = &[
    LeafRule {
        node_kinds: &["function_definition"],
        symbol_kind: "function",
        method_when_scoped: false,
        name_field: Some("name"),
        fallback_prefix: "anon_fn",
    },
    LeafRule {
        node_kinds: &["method_declaration"],
        symbol_kind: "method",
        method_when_scoped: false,
        name_field: Some("name"),
        fallback_prefix: "anon_fn",
    },
];

static PHP_SPEC: DeclarativeSpec = DeclarativeSpec {
    use_colons: true,
    containers: PHP_CONTAINERS,
    leaves: PHP_LEAVES,
    custom_node: Some(|ctx: &mut WalkCtx<'_>, child: Node<'_>, _in_test: bool| {
        if child.kind() != "namespace_use_declaration" {
            return VisitAction::Continue;
        }
        let mut uc = child.walk();
        for sub in child.named_children(&mut uc) {
            if sub.kind() == "namespace_use_clause" {
                let txt = compact_ws(&node_text(sub, ctx.bytes));
                let clean = txt.split(" as ").next().unwrap_or(&txt).trim().to_string();
                if !clean.is_empty() {
                    ctx.imports.push(clean);
                }
            }
        }
        VisitAction::Done
    }),
    is_test_node: Some(|_ctx: &WalkCtx<'_>, node: Node<'_>, name: &str| {
        if matches!(node.kind(), "function_definition" | "method_declaration") {
            name.starts_with("test")
        } else {
            name.ends_with("Test")
        }
    }),
    ..DeclarativeSpec::DEFAULT
};
