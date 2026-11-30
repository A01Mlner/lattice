use tree_sitter::Node;

use super::common::{
    build_standard_symbol, node_text, unquote_string, walk_declarative, ContainerRule,
    DeclarativeSpec, LeafRule, VisitAction, WalkCtx,
};

define_extractor!(
    RubyExtractor,
    RUBY_EXTRACTOR,
    id: "ruby",
    patterns: &["*.rb", "*.rake", "Rakefile", "Gemfile"],
    language: tree_sitter_ruby::LANGUAGE.into(),
    extract: |tree, src, path| walk_declarative(tree, src, path, &RUBY_SPEC),
);

const RUBY_CONTAINERS: &[ContainerRule] = &[
    ContainerRule {
        node_kinds: &["class"],
        symbol_kind: "class",
        name_field: Some("name"),
        body_field: Some("body"),
        body_child_kind: None,
        summary_members: &[],
        fallback_prefix: "Anon",
    },
    ContainerRule {
        node_kinds: &["module"],
        symbol_kind: "module",
        name_field: Some("name"),
        body_field: Some("body"),
        body_child_kind: None,
        summary_members: &[],
        fallback_prefix: "Anon",
    },
];

const RUBY_LEAVES: &[LeafRule] = &[LeafRule {
    node_kinds: &["method"],
    symbol_kind: "function",
    method_when_scoped: true,
    name_field: Some("name"),
    fallback_prefix: "anon_method",
}];

static RUBY_SPEC: DeclarativeSpec = DeclarativeSpec {
    use_colons: true,
    containers: RUBY_CONTAINERS,
    leaves: RUBY_LEAVES,
    custom_node: Some(
        |ctx: &mut WalkCtx<'_>, child: Node<'_>, in_test: bool| match child.kind() {
            "call" => {
                if let Some(m) = child.child_by_field_name("method") {
                    let mname = node_text(m, ctx.bytes);
                    if mname == "require" || mname == "require_relative" {
                        if let Some(args) = child.child_by_field_name("arguments") {
                            let mut ac = args.walk();
                            for arg in args.named_children(&mut ac) {
                                if arg.kind() == "string" {
                                    let target = unquote_string(&node_text(arg, ctx.bytes));
                                    if !target.is_empty() {
                                        ctx.imports.push(target);
                                    }
                                }
                            }
                        }
                    }
                }
                VisitAction::Done
            }
            "singleton_method" => {
                let name = child
                    .child_by_field_name("name")
                    .map(|n| node_text(n, ctx.bytes))
                    .unwrap_or_else(|| {
                        format!("anon_singleton_{}", child.start_position().row + 1)
                    });
                let obj = child
                    .child_by_field_name("object")
                    .map(|n| node_text(n, ctx.bytes))
                    .unwrap_or_default();
                let combined = if obj.is_empty() || obj == "self" {
                    format!("self.{name}")
                } else {
                    format!("{obj}.{name}")
                };
                let full_name = ctx.qualify(&combined, true);
                ctx.symbols.push(build_standard_symbol(
                    ctx.path, child, ctx.bytes, full_name, "method", in_test, ctx.opts, None,
                ));
                VisitAction::Done
            }
            _ => VisitAction::Continue,
        },
    ),
    is_test_node: Some(|_ctx: &WalkCtx<'_>, node: Node<'_>, name: &str| {
        node.kind() == "method" && name.starts_with("test_")
    }),
    ..DeclarativeSpec::DEFAULT
};
