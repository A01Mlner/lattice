use tree_sitter::Node;

use super::common::{compact_ws, node_text, walk_declarative, DeclarativeSpec, LeafRule, WalkCtx};

define_extractor!(
    SqlExtractor,
    SQL_EXTRACTOR,
    id: "sql",
    patterns: &["*.sql"],
    language: tree_sitter_sequel::LANGUAGE.into(),
    extract: |tree, src, path| walk_declarative(tree, src, path, &SQL_SPEC),
);

const SQL_LEAVES: &[LeafRule] = &[
    LeafRule {
        node_kinds: &["create_table"],
        symbol_kind: "table",
        method_when_scoped: false,
        name_field: None,
        fallback_prefix: "table",
    },
    LeafRule {
        node_kinds: &["create_view"],
        symbol_kind: "view",
        method_when_scoped: false,
        name_field: None,
        fallback_prefix: "view",
    },
    LeafRule {
        node_kinds: &["create_materialized_view"],
        symbol_kind: "materialized_view",
        method_when_scoped: false,
        name_field: None,
        fallback_prefix: "materialized_view",
    },
    LeafRule {
        node_kinds: &["create_function"],
        symbol_kind: "function",
        method_when_scoped: false,
        name_field: None,
        fallback_prefix: "function",
    },
    LeafRule {
        node_kinds: &["create_procedure"],
        symbol_kind: "procedure",
        method_when_scoped: false,
        name_field: None,
        fallback_prefix: "procedure",
    },
    LeafRule {
        node_kinds: &["create_trigger"],
        symbol_kind: "trigger",
        method_when_scoped: false,
        name_field: None,
        fallback_prefix: "trigger",
    },
    LeafRule {
        node_kinds: &["create_index"],
        symbol_kind: "index",
        method_when_scoped: false,
        name_field: None,
        fallback_prefix: "index",
    },
];

static SQL_SPEC: DeclarativeSpec = DeclarativeSpec {
    leaves: SQL_LEAVES,
    resolve_name: Some(find_sql_object_name),
    ..DeclarativeSpec::DEFAULT
};

fn find_sql_object_name(ctx: &WalkCtx<'_>, node: Node<'_>) -> Option<String> {
    let mut cursor = node.walk();
    for child in node.named_children(&mut cursor) {
        if child.kind() == "object_reference" {
            return Some(compact_ws(&node_text(child, ctx.bytes)));
        }
        if child.kind() == "identifier" {
            return Some(node_text(child, ctx.bytes));
        }
    }
    None
}
