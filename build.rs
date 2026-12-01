use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::SystemTime;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=LLAMA_CACHE_DIR");

    if env::var("CARGO_CFG_TARGET_ENV").as_deref() != Ok("msvc") {
        return;
    }

    let profile = env::var("PROFILE").unwrap_or_else(|_| "release".to_string());
    let prefer_release = profile == "release";

    let mut search_roots = Vec::new();
    if let Ok(cache_dir) = env::var("LLAMA_CACHE_DIR") {
        search_roots.push(PathBuf::from(cache_dir));
    }
    if let Ok(local_app_data) = env::var("LOCALAPPDATA") {
        search_roots.push(PathBuf::from(local_app_data).join("llcb"));
    }
    if let Ok(out_dir) = env::var("OUT_DIR") {
        // Walk up to target/<triple>/<profile>/build
        if let Some(build_dir) = Path::new(&out_dir).ancestors().nth(3) {
            search_roots.push(build_dir.to_path_buf());
        }
    }

    let mut candidates = Vec::new();
    for root in search_roots {
        collect_httplib_libs(&root, &mut candidates);
    }

    // Prefer matching build config (Release vs Debug), then newest mtime
    candidates.sort_by_key(|path| {
        let is_release = path
            .components()
            .any(|c| c.as_os_str().eq_ignore_ascii_case("Release"));
        let config_score = u8::from(is_release == prefer_release);
        let mtime = fs::metadata(path)
            .and_then(|m| m.modified())
            .unwrap_or(SystemTime::UNIX_EPOCH);
        (config_score, mtime)
    });

    if let Some(lib_path) = candidates.pop() {
        if let Some(lib_dir) = lib_path.parent() {
            println!("cargo:rustc-link-search=native={}", lib_dir.display());
            println!("cargo:rustc-link-lib=static=cpp-httplib");
        }
    }
}

fn collect_httplib_libs(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            collect_httplib_libs(&path, out);
        } else if path
            .file_name()
            .is_some_and(|name| name.eq_ignore_ascii_case("cpp-httplib.lib"))
        {
            out.push(path);
        }
    }
}
