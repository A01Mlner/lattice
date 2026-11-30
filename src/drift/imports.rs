use std::collections::{HashMap, HashSet};

use crate::git::TreeBlob;

const KNOWN_EXTS: &[&str] = &[
    ".rs",
    ".py",
    ".pyi",
    ".ts",
    ".tsx",
    ".js",
    ".jsx",
    ".mjs",
    ".cjs",
    ".mts",
    ".cts",
    ".go",
    ".c",
    ".h",
    ".cpp",
    ".cc",
    ".cxx",
    ".hpp",
    ".hh",
    ".hxx",
    ".java",
    ".cs",
    ".kt",
    ".kts",
    ".swift",
    ".scala",
    ".sc",
    ".php",
    ".phtml",
    ".dart",
    ".rb",
    ".rake",
    ".sh",
    ".bash",
    ".zsh",
    ".sql",
    ".proto",
    ".graphql",
    ".gql",
    ".tf",
    ".tfvars",
    ".hcl",
    ".yaml",
    ".yml",
    ".tpl",
    ".json",
    ".jsonc",
    ".toml",
    ".dockerfile",
    ".md",
    ".mdx",
    ".markdown",
];

fn strip_known_ext(path: &str) -> &str {
    for ext in KNOWN_EXTS {
        if let Some(stem) = path.strip_suffix(ext) {
            return stem;
        }
    }
    path
}

fn normalize_rel_path(base_dir: &str, rel: &str) -> String {
    let mut parts: Vec<&str> = if rel.starts_with('/') || base_dir.is_empty() {
        Vec::new()
    } else {
        base_dir.split('/').filter(|s| !s.is_empty()).collect()
    };
    for seg in rel.split(['/', '\\']) {
        match seg {
            "" | "." => {}
            ".." => {
                parts.pop();
            }
            s => parts.push(s),
        }
    }
    parts.join("/")
}

pub(crate) fn build_module_path_index(blobs: &[TreeBlob]) -> HashMap<String, Vec<String>> {
    let mut index: HashMap<String, Vec<String>> = HashMap::new();
    for b in blobs {
        let p = &b.path;
        index.entry(p.clone()).or_default().push(p.clone());

        let stem = strip_known_ext(p);
        index.entry(stem.to_string()).or_default().push(p.clone());

        let dotted = stem.replace('/', ".");
        let coloned = stem.replace('/', "::");

        for key in [dotted.as_str(), coloned.as_str()] {
            index.entry(key.to_string()).or_default().push(p.clone());
        }
        if let Some(stripped) = stem.strip_prefix("src/") {
            index
                .entry(stripped.replace('/', "::"))
                .or_default()
                .push(p.clone());
            index
                .entry(format!("crate::{}", stripped.replace('/', "::")))
                .or_default()
                .push(p.clone());
            index
                .entry(stripped.replace('/', "."))
                .or_default()
                .push(p.clone());
        }
        if let Some((dir, file_name)) = p.rsplit_once('/') {
            let file_stem = strip_known_ext(file_name);
            if matches!(file_stem, "mod" | "__init__" | "index" | "main") {
                index.entry(dir.to_string()).or_default().push(p.clone());
            }
        }
        if let Some(file_stem) = stem.rsplit('/').next() {
            if file_stem != "mod"
                && file_stem != "lib"
                && file_stem != "main"
                && file_stem != "__init__"
                && file_stem != "index"
            {
                index
                    .entry(file_stem.to_string())
                    .or_default()
                    .push(p.clone());
            }
        }
    }
    index
}

fn insert_path_matches(
    key: &str,
    source_path: &str,
    path_index: &HashMap<String, Vec<String>>,
    neighbors: &mut HashSet<String>,
) {
    if let Some(paths) = path_index.get(key) {
        for p in paths {
            if p != source_path {
                neighbors.insert(p.clone());
            }
        }
    }
}

pub(crate) fn resolve_neighbor_files(
    source_path: &str,
    imports: &[String],
    path_index: &HashMap<String, Vec<String>>,
) -> Vec<String> {
    let mut neighbors = HashSet::new();
    let source_dir = source_path.rsplit_once('/').map(|(d, _)| d).unwrap_or("");

    for imp in imports {
        insert_path_matches(imp, source_path, path_index, &mut neighbors);
        let slash_norm = imp.replace('\\', "/");
        insert_path_matches(&slash_norm, source_path, path_index, &mut neighbors);

        if imp.starts_with("./") || imp.starts_with("../") || imp.contains('/') {
            let resolved = normalize_rel_path(source_dir, &slash_norm);
            insert_path_matches(&resolved, source_path, path_index, &mut neighbors);
            let stripped = strip_known_ext(&resolved);
            insert_path_matches(stripped, source_path, path_index, &mut neighbors);
            if let Some(alt) = slash_norm.strip_prefix("./") {
                insert_path_matches(alt, source_path, path_index, &mut neighbors);
                insert_path_matches(
                    strip_known_ext(alt),
                    source_path,
                    path_index,
                    &mut neighbors,
                );
            }
        }

        if let Some((prefix, _)) = imp.rsplit_once("::") {
            insert_path_matches(prefix, source_path, path_index, &mut neighbors);
        }
        if let Some((prefix, _)) = imp.rsplit_once('.') {
            if !imp.starts_with('.') {
                insert_path_matches(prefix, source_path, path_index, &mut neighbors);
            }
        }
        let clean = imp.trim_start_matches('.');
        if !clean.contains("::") && !clean.contains('.') && !clean.contains('/') {
            let candidates = if source_dir.is_empty() {
                vec![format!("{clean}.rs"), format!("{clean}.py")]
            } else {
                vec![
                    format!("{source_dir}/{clean}.rs"),
                    format!("{source_dir}/{clean}/mod.rs"),
                    format!("{source_dir}/{clean}.py"),
                    format!("{source_dir}/{clean}/__init__.py"),
                ]
            };
            for cand in candidates {
                if let Some(paths) = path_index.get(&cand) {
                    for p in paths {
                        if p != source_path && *p == cand {
                            neighbors.insert(p.clone());
                        }
                    }
                }
            }
        }
    }

    let mut out: Vec<String> = neighbors.into_iter().collect();
    out.sort();
    out
}
