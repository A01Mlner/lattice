use tree_sitter::Node;

use super::common::{
    ContainerRule, DeclarativeSpec, LeafRule, VisitAction, WalkCtx, node_text, unquote_string,
    walk_declarative,
};

define_extractor!(
    BashExtractor,
    BASH_EXTRACTOR,
    id: "bash",
    patterns: &["*.sh", "*.bash", "*.zsh"],
    language: tree_sitter_bash::LANGUAGE.into(),
    extract: |tree, src, path| walk_declarative(tree, src, path, &BASH_SPEC),
);

const BASH_LEAVES: &[LeafRule] = &[LeafRule {
    node_kinds: &["function_definition"],
    symbol_kind: "function",
    method_when_scoped: false,
    name_field: Some("name"),
    fallback_prefix: "anon_fn",
}];

static BASH_SPEC: DeclarativeSpec = DeclarativeSpec {
    containers: &[] as &[ContainerRule],
    leaves: BASH_LEAVES,
    custom_node: Some(|ctx: &mut WalkCtx<'_>, node: Node<'_>, _in_test: bool| {
        if node.kind() != "command" {
            return VisitAction::Continue;
        }
        if let Some(cmd_name) = node.child_by_field_name("name") {
            let cname = node_text(cmd_name, ctx.bytes);
            if cname == "source" || cname == "." {
                if let Some(arg) = node.child_by_field_name("argument") {
                    let target = unquote_string(&node_text(arg, ctx.bytes));
                    if !target.is_empty() {
                        ctx.imports.push(target);
                    }
                }
            }
        }
        VisitAction::Done
    }),
    ..DeclarativeSpec::DEFAULT
};
