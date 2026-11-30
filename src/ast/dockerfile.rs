use tree_sitter::{Language, Node, Tree};

use super::common::{
    NormOptions, build_standard_symbol, file_basename, is_comment_kind, node_text, unquote_string,
};
use super::{ExtractedFile, ExtractedSymbol, LanguageExtractor, is_test_path};

pub struct DockerfileExtractor;

pub static DOCKERFILE_EXTRACTOR: DockerfileExtractor = DockerfileExtractor;

impl LanguageExtractor for DockerfileExtractor {
    fn id(&self) -> &'static str {
        "dockerfile"
    }

    fn matches_path(&self, path: &str) -> bool {
        let base = file_basename(path).to_ascii_lowercase();
        base == "dockerfile" || base.starts_with("dockerfile.") || base.ends_with(".dockerfile")
    }

    fn file_patterns(&self) -> &'static [&'static str] {
        &["Dockerfile", "Dockerfile.*", "*.dockerfile"]
    }

    fn language(&self) -> Language {
        tree_sitter_dockerfile_updated::language()
    }

    fn extract(&self, tree: &Tree, src: &[u8], path: &str) -> ExtractedFile {
        let mut symbols = Vec::new();
        let mut imports = Vec::new();
        let path_is_test = is_test_path(path);
        walk_dockerfile(
            tree.root_node(),
            path,
            src,
            path_is_test,
            &mut symbols,
            &mut imports,
        );
        ExtractedFile {
            symbols,
            imports,
            edges: Vec::new(),
            had_errors: tree.root_node().has_error(),
        }
    }
}

fn find_docker_child<'a>(node: Node<'a>, kind: &str) -> Option<Node<'a>> {
    let mut cursor = node.walk();
    for child in node.named_children(&mut cursor) {
        if child.kind() == kind {
            return Some(child);
        }
    }
    None
}

fn walk_dockerfile(
    node: Node<'_>,
    path: &str,
    bytes: &[u8],
    in_test: bool,
    symbols: &mut Vec<ExtractedSymbol>,
    imports: &mut Vec<String>,
) {
    let opts = NormOptions::default();
    let mut cursor = node.walk();
    for child in node.children(&mut cursor) {
        if child.is_extra() || is_comment_kind(child.kind()) {
            continue;
        }
        match child.kind() {
            "from_instruction" => {
                let image = find_docker_child(child, "image_spec")
                    .map(|n| node_text(n, bytes).trim().to_string())
                    .unwrap_or_default();
                if !image.is_empty() {
                    imports.push(image.clone());
                }
                let stage_alias = child
                    .child_by_field_name("as")
                    .map(|n| node_text(n, bytes).trim().to_string())
                    .filter(|s| !s.is_empty());
                let name = stage_alias
                    .or_else(|| (!image.is_empty()).then_some(image))
                    .unwrap_or_else(|| format!("stage_{}", child.start_position().row + 1));
                symbols.push(build_standard_symbol(
                    path, child, bytes, name, "stage", in_test, opts, None,
                ));
            }
            "entrypoint_instruction" => {
                symbols.push(build_standard_symbol(
                    path,
                    child,
                    bytes,
                    "ENTRYPOINT".to_string(),
                    "entrypoint",
                    in_test,
                    opts,
                    None,
                ));
            }
            "cmd_instruction" => {
                symbols.push(build_standard_symbol(
                    path,
                    child,
                    bytes,
                    "CMD".to_string(),
                    "cmd",
                    in_test,
                    opts,
                    None,
                ));
            }
            "arg_instruction" => {
                let name = child
                    .child_by_field_name("name")
                    .map(|n| node_text(n, bytes).trim().to_string())
                    .unwrap_or_else(|| format!("arg_{}", child.start_position().row + 1));
                symbols.push(build_standard_symbol(
                    path, child, bytes, name, "arg", in_test, opts, None,
                ));
            }
            "env_instruction" => {
                let mut ec = child.walk();
                let mut emitted = false;
                for sub in child.named_children(&mut ec) {
                    if sub.kind() == "env_pair" {
                        if let Some(name_node) = sub.child_by_field_name("name") {
                            let name = node_text(name_node, bytes).trim().to_string();
                            if !name.is_empty() {
                                emitted = true;
                                symbols.push(build_standard_symbol(
                                    path, sub, bytes, name, "env", in_test, opts, None,
                                ));
                            }
                        }
                    }
                }
                if !emitted {
                    symbols.push(build_standard_symbol(
                        path,
                        child,
                        bytes,
                        format!("ENV_{}", child.start_position().row + 1),
                        "env",
                        in_test,
                        opts,
                        None,
                    ));
                }
            }
            "copy_instruction" => {
                let mut pc = child.walk();
                for sub in child.named_children(&mut pc) {
                    if sub.kind() == "param" {
                        let txt = node_text(sub, bytes);
                        if let Some(stage) = txt.strip_prefix("--from=") {
                            let clean = unquote_string(stage);
                            if !clean.is_empty() {
                                imports.push(clean);
                            }
                        }
                    }
                }
            }
            _ => {
                if child.named_child_count() > 0 {
                    walk_dockerfile(child, path, bytes, in_test, symbols, imports);
                }
            }
        }
    }
}
