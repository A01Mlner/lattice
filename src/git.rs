use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, anyhow};
use gix::bstr::ByteSlice;
use serde::{Deserialize, Serialize};

/// High-level source file change between two Git revisions.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SourceChange {
    Added {
        path: String,
        new_oid: String,
    },
    Deleted {
        path: String,
        old_oid: String,
    },
    Modified {
        path: String,
        old_oid: String,
        new_oid: String,
    },
    Renamed {
        old_path: String,
        new_path: String,
        old_oid: String,
        new_oid: String,
    },
}

/// Source blob entry inside a Git tree.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TreeBlob {
    pub path: String,
    pub oid: String,
    pub language: &'static str,
}

/// Result of installing or updating a Git hook for background Lattice indexing.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HookInstallResult {
    pub name: String,
    pub path: String,
    pub status: String,
}

/// Pure-Rust Git repository wrapper backed by `gitoxide` (`gix`).
pub struct GitRepo {
    repo: gix::Repository,
    root_dir: PathBuf,
    common_git_dir: PathBuf,
}

impl GitRepo {
    /// Discover and open a Git repository from `path` (supports standard repos and `git worktree` checkouts).
    pub fn open(path: &Path) -> Result<Self> {
        let mut repo = gix::discover(path)
            .with_context(|| format!("failed to discover git repository at {}", path.display()))?;
        repo.object_cache_size_if_unset(8 * 1024 * 1024);

        let root_dir = repo
            .workdir()
            .map(Path::to_path_buf)
            .unwrap_or_else(|| repo.git_dir().to_path_buf());
        let common_git_dir = repo.common_dir().to_path_buf();

        Ok(Self {
            repo,
            root_dir,
            common_git_dir,
        })
    }

    pub fn root_dir(&self) -> &Path {
        &self.root_dir
    }

    pub fn common_git_dir(&self) -> &Path {
        &self.common_git_dir
    }

    /// Return a `Sync` handle that worker threads can convert via `.to_thread_local()`.
    pub fn to_sync(&self) -> gix::ThreadSafeRepository {
        self.repo.clone().into_sync()
    }

    /// Map file path to a compiled language extractor ID.
    pub fn language_for_path(path: &str) -> Option<&'static str> {
        crate::ast::extractor_for_path(path).map(|e| e.id())
    }

    /// Lazily create `.lattice/` under the repo root and add `.lattice/` to `<common_git_dir>/info/exclude`
    /// if not already present. Returns the path to `.lattice/index.db`.
    pub fn ensure_lattice_dir(&self) -> Result<PathBuf> {
        let (db_path, _) = self.ensure_lattice_dir_with_status()?;
        Ok(db_path)
    }

    /// Create `.lattice/` under the repo root and ensure `.lattice/` is listed in `<common_git_dir>/info/exclude`.
    /// Returns `(.lattice/index.db, exclude_updated)`.
    pub fn ensure_lattice_dir_with_status(&self) -> Result<(PathBuf, bool)> {
        let lattice_dir = self.root_dir.join(".lattice");
        if !lattice_dir.exists() {
            fs::create_dir_all(&lattice_dir).with_context(|| {
                format!("failed to create lattice directory {}", lattice_dir.display())
            })?;
        }

        let updated = self.ensure_git_exclude().unwrap_or(false);
        Ok((lattice_dir.join("index.db"), updated))
    }

    /// Ensure `.lattice/` is listed in `<common_git_dir>/info/exclude`.
    /// Returns `Ok(true)` if the line was added, or `Ok(false)` if already present.
    pub fn ensure_git_exclude(&self) -> Result<bool> {
        let info_dir = self.common_git_dir.join("info");
        if !info_dir.exists() {
            fs::create_dir_all(&info_dir)?;
        }
        let exclude_path = info_dir.join("exclude");
        let existing = if exclude_path.exists() {
            fs::read_to_string(&exclude_path)?
        } else {
            String::new()
        };

        let already_present = existing.lines().any(|line| {
            let trimmed = line.trim();
            trimmed == ".lattice" || trimmed == ".lattice/" || trimmed == "/.lattice/"
        });

        if !already_present {
            let mut file = fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(&exclude_path)?;
            if !existing.is_empty() && !existing.ends_with('\n') {
                writeln!(file)?;
            }
            writeln!(file, ".lattice/")?;
            return Ok(true);
        }
        Ok(false)
    }

    /// Install lightweight, idempotent `post-commit` and `post-checkout` hooks in
    /// `<common_git_dir>/hooks` so background `lat index --quiet` keeps `.lattice/index.db` warm.
    pub fn install_auto_index_hooks(&self) -> Result<Vec<HookInstallResult>> {
        const MARKER: &str = "# lattice-auto-index";
        const HOOK_BODY: &str = "# lattice-auto-index\nif command -v lat >/dev/null 2>&1; then\n  nice -n 15 lat index --quiet >/dev/null 2>&1 &\nfi\n";

        let hooks_dir = self.common_git_dir.join("hooks");
        if !hooks_dir.exists() {
            fs::create_dir_all(&hooks_dir).with_context(|| {
                format!("failed to create git hooks directory {}", hooks_dir.display())
            })?;
        }

        let mut results = Vec::new();
        for name in ["post-commit", "post-checkout"] {
            let hook_path = hooks_dir.join(name);
            let status = if !hook_path.exists() {
                let content = format!("#!/bin/sh\n{HOOK_BODY}");
                fs::write(&hook_path, content).with_context(|| {
                    format!("failed to write git hook {}", hook_path.display())
                })?;
                ensure_executable(&hook_path)?;
                "installed".to_string()
            } else {
                let existing = fs::read_to_string(&hook_path).with_context(|| {
                    format!("failed to read existing git hook {}", hook_path.display())
                })?;
                if existing.contains(MARKER) {
                    ensure_executable(&hook_path)?;
                    "already_installed".to_string()
                } else {
                    let mut updated = existing;
                    if !updated.is_empty() && !updated.ends_with('\n') {
                        updated.push('\n');
                    }
                    updated.push_str(HOOK_BODY);
                    fs::write(&hook_path, updated).with_context(|| {
                        format!("failed to append to git hook {}", hook_path.display())
                    })?;
                    ensure_executable(&hook_path)?;
                    "appended".to_string()
                }
            };

            results.push(HookInstallResult {
                name: name.to_string(),
                path: hook_path.display().to_string(),
                status,
            });
        }

        Ok(results)
    }

    /// Parse `<revA>..<revB>` (or `<revA>...<revB>`, or single `<rev>` -> `(<rev>~1, <rev>)`).
    pub fn parse_rev_range(spec: &str) -> (String, String) {
        if let Some((a, b)) = spec.split_once("...") {
            let rev_a = if a.is_empty() { "HEAD" } else { a };
            let rev_b = if b.is_empty() { "HEAD" } else { b };
            (rev_a.to_string(), rev_b.to_string())
        } else if let Some((a, b)) = spec.split_once("..") {
            let rev_a = if a.is_empty() { "HEAD" } else { a };
            let rev_b = if b.is_empty() { "HEAD" } else { b };
            (rev_a.to_string(), rev_b.to_string())
        } else {
            (format!("{spec}~1"), spec.to_string())
        }
    }

    /// Resolve a Git revision string into its peeled Tree object.
    pub fn resolve_tree(&self, rev: &str) -> Result<gix::Tree<'_>> {
        let id = self
            .repo
            .rev_parse_single(rev.as_bytes().as_bstr())
            .with_context(|| format!("failed to resolve revision '{rev}'"))?;
        let obj = id
            .object()
            .with_context(|| format!("failed to read object for revision '{rev}'"))?;
        let tree = obj
            .peel_to_tree()
            .with_context(|| format!("failed to peel revision '{rev}' to tree"))?;
        Ok(tree)
    }

    /// Diff two revisions via `gix` and return changed `.rs` / `.py` file blobs.
    pub fn diff_revs(&self, rev_a: &str, rev_b: &str) -> Result<Vec<SourceChange>> {
        let tree_a = self.resolve_tree(rev_a)?;
        let tree_b = self.resolve_tree(rev_b)?;

        let changes = self
            .repo
            .diff_tree_to_tree(Some(&tree_a), Some(&tree_b), None)
            .with_context(|| format!("failed to diff trees '{rev_a}..{rev_b}'"))?;

        let mut out = Vec::new();
        for change in changes {
            use gix::object::tree::diff::ChangeDetached;
            match change {
                ChangeDetached::Addition {
                    location,
                    entry_mode,
                    id,
                    ..
                } => {
                    if entry_mode.is_blob() {
                        let path = location.to_str_lossy().into_owned();
                        if Self::language_for_path(&path).is_some() {
                            out.push(SourceChange::Added {
                                path,
                                new_oid: id.to_string(),
                            });
                        }
                    }
                }
                ChangeDetached::Deletion {
                    location,
                    entry_mode,
                    id,
                    ..
                } => {
                    if entry_mode.is_blob() {
                        let path = location.to_str_lossy().into_owned();
                        if Self::language_for_path(&path).is_some() {
                            out.push(SourceChange::Deleted {
                                path,
                                old_oid: id.to_string(),
                            });
                        }
                    }
                }
                ChangeDetached::Modification {
                    location,
                    previous_entry_mode,
                    previous_id,
                    entry_mode,
                    id,
                } => {
                    let path = location.to_str_lossy().into_owned();
                    if Self::language_for_path(&path).is_some() {
                        match (previous_entry_mode.is_blob(), entry_mode.is_blob()) {
                            (true, true) => out.push(SourceChange::Modified {
                                path,
                                old_oid: previous_id.to_string(),
                                new_oid: id.to_string(),
                            }),
                            (false, true) => out.push(SourceChange::Added {
                                path,
                                new_oid: id.to_string(),
                            }),
                            (true, false) => out.push(SourceChange::Deleted {
                                path,
                                old_oid: previous_id.to_string(),
                            }),
                            (false, false) => {}
                        }
                    }
                }
                ChangeDetached::Rewrite {
                    source_location,
                    source_entry_mode,
                    source_id,
                    entry_mode,
                    id,
                    location,
                    copy,
                    ..
                } => {
                    let old_path = source_location.to_str_lossy().into_owned();
                    let new_path = location.to_str_lossy().into_owned();
                    let old_supported =
                        source_entry_mode.is_blob() && Self::language_for_path(&old_path).is_some();
                    let new_supported =
                        entry_mode.is_blob() && Self::language_for_path(&new_path).is_some();

                    if copy {
                        if new_supported {
                            out.push(SourceChange::Added {
                                path: new_path,
                                new_oid: id.to_string(),
                            });
                        }
                    } else {
                        match (old_supported, new_supported) {
                            (true, true) => out.push(SourceChange::Renamed {
                                old_path,
                                new_path,
                                old_oid: source_id.to_string(),
                                new_oid: id.to_string(),
                            }),
                            (true, false) => out.push(SourceChange::Deleted {
                                path: old_path,
                                old_oid: source_id.to_string(),
                            }),
                            (false, true) => out.push(SourceChange::Added {
                                path: new_path,
                                new_oid: id.to_string(),
                            }),
                            (false, false) => {}
                        }
                    }
                }
            }
        }
        Ok(out)
    }

    /// Recursively list all `.rs` and `.py` source blobs in `rev`.
    pub fn list_source_blobs(&self, rev: &str) -> Result<Vec<TreeBlob>> {
        let tree = self.resolve_tree(rev)?;
        let entries = tree
            .traverse()
            .breadthfirst
            .files()
            .with_context(|| format!("failed to traverse tree at '{rev}'"))?;

        let mut blobs = Vec::new();
        for entry in entries {
            if !entry.mode.is_blob() {
                continue;
            }
            let path = entry.filepath.to_str_lossy().into_owned();
            if let Some(language) = Self::language_for_path(&path) {
                blobs.push(TreeBlob {
                    path,
                    oid: entry.oid.to_string(),
                    language,
                });
            }
        }
        Ok(blobs)
    }

    /// Read raw object bytes from a specific `gix::Repository` (used by thread-local rayon workers).
    pub fn read_blob_from(repo: &gix::Repository, oid_hex: &str) -> Result<Vec<u8>> {
        let oid = gix::ObjectId::from_hex(oid_hex.as_bytes())
            .map_err(|e| anyhow!("invalid object id '{oid_hex}': {e}"))?;
        let obj = repo
            .find_object(oid)
            .with_context(|| format!("failed to find object {oid_hex}"))?;
        Ok(obj.detach().data)
    }

    /// Read raw object bytes for a Git blob OID hex string directly from the object database.
    pub fn read_blob(&self, oid_hex: &str) -> Result<Vec<u8>> {
        Self::read_blob_from(&self.repo, oid_hex)
    }
}

fn ensure_executable(path: &Path) -> Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let meta = fs::metadata(path)?;
        let mode = meta.permissions().mode();
        if (mode & 0o111) != 0o111 {
            let mut perms = meta.permissions();
            perms.set_mode(mode | 0o755);
            fs::set_permissions(path, perms)?;
        }
    }
    #[cfg(not(unix))]
    {
        let _ = path;
    }
    Ok(())
}
