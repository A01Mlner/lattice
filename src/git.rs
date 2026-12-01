use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::{anyhow, Context, Result};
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

/// Hook installation or status info for `lat init` and `lat status`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HookInfo {
    pub name: String,
    pub path: String,
    pub status: String,
}

/// Git repository health summary reported by `lat status`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GitHealth {
    pub repo_root: String,
    pub branch: String,
    pub head_sha: String,
    pub dirty_files: usize,
    pub exclude_configured: bool,
    pub hooks: Vec<HookInfo>,
}

/// Dirty/untracked vs deleted files in the working tree.
#[derive(Debug, Clone, Default)]
pub struct WorktreeStatus {
    pub modified_or_untracked: Vec<String>,
    pub deleted: Vec<String>,
}

/// Active source snapshot (pure revision or base revision overlaid with dirty worktree files in memory).
#[derive(Debug, Clone)]
pub struct TreeSnapshot {
    pub label: String,
    pub blobs: Vec<TreeBlob>,
    pub dirty_blobs: HashMap<String, Vec<u8>>,
    pub dirty_paths: HashSet<String>,
}

pub type SearchableFileList = (String, Vec<(String, Option<String>)>);

pub type WorktreeDiff = (Vec<SourceChange>, HashMap<String, Vec<u8>>);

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
                format!(
                    "failed to create lattice directory {}",
                    lattice_dir.display()
                )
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
    pub fn install_auto_index_hooks(&self) -> Result<Vec<HookInfo>> {
        const MARKER: &str = "# lattice-auto-index";
        const HOOK_BODY: &str = "# lattice-auto-index\nif command -v lat >/dev/null 2>&1; then\n  nice -n 15 lat index --quiet >/dev/null 2>&1 &\nfi\n";

        let hooks_dir = self.common_git_dir.join("hooks");
        if !hooks_dir.exists() {
            fs::create_dir_all(&hooks_dir).with_context(|| {
                format!(
                    "failed to create git hooks directory {}",
                    hooks_dir.display()
                )
            })?;
        }

        let mut results = Vec::new();
        for name in ["post-commit", "post-checkout"] {
            let hook_path = hooks_dir.join(name);
            let status = if !hook_path.exists() {
                let content = format!("#!/bin/sh\n{HOOK_BODY}");
                fs::write(&hook_path, content)
                    .with_context(|| format!("failed to write git hook {}", hook_path.display()))?;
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

            results.push(HookInfo {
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

    /// Compute the exact Git SHA-1 blob OID (`"blob <len>\0" || bytes`) in memory.
    pub fn compute_git_blob_oid(bytes: &[u8]) -> String {
        gix::objs::compute_hash(gix::hash::Kind::Sha1, gix::objs::Kind::Blob, bytes)
            .expect("sha1 blob hash")
            .to_string()
    }

    /// Inspect modified, renamed, untracked (non-ignored), and deleted working-tree paths.
    pub fn worktree_status(&self) -> Result<WorktreeStatus> {
        let out = Command::new("git")
            .current_dir(&self.root_dir)
            .args(["status", "--porcelain=v1", "-z", "--untracked-files=all"])
            .output()
            .with_context(|| {
                format!(
                    "failed to run `git status --porcelain=v1 -z` in {}",
                    self.root_dir.display()
                )
            })?;
        if !out.status.success() {
            return Err(anyhow!(
                "git status failed in {}: {}",
                self.root_dir.display(),
                String::from_utf8_lossy(&out.stderr)
            ));
        }

        let mut modified_set: BTreeSet<String> = BTreeSet::new();
        let mut deleted_set: BTreeSet<String> = BTreeSet::new();
        let parts: Vec<&[u8]> = out.stdout.split(|&b| b == 0).collect();
        let mut idx = 0usize;
        while idx < parts.len() {
            let rec = parts[idx];
            idx += 1;
            if rec.len() < 4 || rec[2] != b' ' {
                continue;
            }
            let x = rec[0] as char;
            let y = rec[1] as char;
            let raw_path = String::from_utf8_lossy(&rec[3..]).replace('\\', "/");
            if (x == 'R' || y == 'R' || x == 'C' || y == 'C') && idx < parts.len() {
                let orig = String::from_utf8_lossy(parts[idx]).replace('\\', "/");
                idx += 1;
                if (x == 'R' || y == 'R') && !orig.is_empty() {
                    deleted_set.insert(orig);
                }
            }
            if raw_path.is_empty() || raw_path.ends_with('/') {
                continue;
            }
            let abs = self.root_dir.join(&raw_path);
            if abs.is_file() {
                modified_set.insert(raw_path);
            } else {
                deleted_set.insert(raw_path);
            }
        }

        Ok(WorktreeStatus {
            modified_or_untracked: modified_set.into_iter().collect(),
            deleted: deleted_set.into_iter().collect(),
        })
    }

    pub fn has_dirty_worktree(&self) -> Result<bool> {
        let st = self.worktree_status()?;
        Ok(!st.modified_or_untracked.is_empty() || !st.deleted.is_empty())
    }

    /// Collect Git repository health metrics for `lat status` using a pre-fetched `WorktreeStatus`.
    pub fn git_health_with_status(&self, st: &WorktreeStatus) -> GitHealth {
        let branch = self
            .repo
            .head_name()
            .ok()
            .flatten()
            .map(|n| n.shorten().to_string())
            .unwrap_or_else(|| "DETACHED".to_string());
        let head_sha = self
            .repo
            .head_id()
            .ok()
            .map(|id| id.to_string().chars().take(7).collect())
            .unwrap_or_else(|| "NONE".to_string());
        let dirty_files = st.modified_or_untracked.len() + st.deleted.len();

        let exclude_path = self.common_git_dir.join("info").join("exclude");
        let exclude_configured = if exclude_path.exists() {
            fs::read_to_string(&exclude_path)
                .map(|txt| {
                    txt.lines().any(|line| {
                        let trimmed = line.trim();
                        trimmed == ".lattice" || trimmed == ".lattice/" || trimmed == "/.lattice/"
                    })
                })
                .unwrap_or(false)
        } else {
            false
        };

        let mut hooks = Vec::new();
        for name in ["post-commit", "post-checkout"] {
            let p = self.common_git_dir.join("hooks").join(name);
            let status = if p.exists()
                && fs::read_to_string(&p)
                    .map(|s| s.contains("# lattice-auto-index"))
                    .unwrap_or(false)
            {
                "installed"
            } else {
                "missing"
            };
            hooks.push(HookInfo {
                name: name.to_string(),
                path: p.display().to_string(),
                status: status.to_string(),
            });
        }

        GitHealth {
            repo_root: self.root_dir.display().to_string(),
            branch,
            head_sha,
            dirty_files,
            exclude_configured,
            hooks,
        }
    }

    /// Collect Git repository health metrics for `lat status`.
    pub fn git_health(&self) -> Result<GitHealth> {
        let st = self.worktree_status()?;
        Ok(self.git_health_with_status(&st))
    }

    /// Resolve an active snapshot:
    /// - When `no_worktree` is true: pure `rev.unwrap_or("HEAD")`.
    /// - When `worktree` is true: `rev.unwrap_or("HEAD")` overlaid with dirty working-tree files in memory.
    /// - Otherwise: include dirty worktree automatically when `rev.is_none()`.
    pub fn resolve_snapshot(
        &self,
        rev: Option<&str>,
        worktree: bool,
        no_worktree: bool,
    ) -> Result<TreeSnapshot> {
        self.resolve_snapshot_with_status(rev, worktree, no_worktree, None)
    }

    pub fn resolve_snapshot_with_status(
        &self,
        rev: Option<&str>,
        worktree: bool,
        no_worktree: bool,
        cached_st: Option<&WorktreeStatus>,
    ) -> Result<TreeSnapshot> {
        let base_rev = rev.unwrap_or("HEAD");
        let use_worktree = if no_worktree {
            false
        } else if worktree {
            true
        } else {
            rev.is_none()
        };

        let base_blobs = self.list_source_blobs(base_rev)?;
        if !use_worktree {
            return Ok(TreeSnapshot {
                label: base_rev.to_string(),
                blobs: base_blobs,
                dirty_blobs: HashMap::new(),
                dirty_paths: HashSet::new(),
            });
        }

        let mut by_path: BTreeMap<String, TreeBlob> = BTreeMap::new();
        for b in base_blobs {
            by_path.insert(b.path.clone(), b);
        }

        let mut dirty_blobs = HashMap::new();
        let mut dirty_paths = HashSet::new();
        let mut deleted_supported = 0usize;

        let owned_st;
        let st = match cached_st {
            Some(s) => s,
            None => {
                owned_st = self.worktree_status()?;
                &owned_st
            }
        };

        for del_path in &st.deleted {
            if by_path.remove(del_path).is_some() {
                deleted_supported += 1;
            }
        }

        for path in &st.modified_or_untracked {
            let Some(language) = Self::language_for_path(path) else {
                continue;
            };
            let abs = self.root_dir.join(path);
            let Ok(bytes) = fs::read(&abs) else {
                continue;
            };
            let oid = Self::compute_git_blob_oid(&bytes);
            let changed = by_path
                .get(path)
                .map(|existing| existing.oid != oid)
                .unwrap_or(true);
            if changed {
                dirty_paths.insert(path.clone());
                dirty_blobs.insert(oid.clone(), bytes);
                by_path.insert(
                    path.clone(),
                    TreeBlob {
                        path: path.clone(),
                        oid,
                        language,
                    },
                );
            }
        }

        let label = if !dirty_paths.is_empty() || deleted_supported > 0 {
            format!("{base_rev}+worktree")
        } else {
            base_rev.to_string()
        };

        Ok(TreeSnapshot {
            label,
            blobs: by_path.into_values().collect(),
            dirty_blobs,
            dirty_paths,
        })
    }

    /// Compute `SourceChange`s from `base_rev` to the current working tree using a single
    /// `git status` call (and walking `HEAD` only once when `base_rev == "HEAD"`).
    pub fn diff_worktree(
        &self,
        base_rev: &str,
        cached_st: Option<&WorktreeStatus>,
    ) -> Result<WorktreeDiff> {
        let owned_st;
        let st = match cached_st {
            Some(s) => s,
            None => {
                owned_st = self.worktree_status()?;
                &owned_st
            }
        };

        let mut dirty_blobs: HashMap<String, Vec<u8>> = HashMap::new();
        let mut changes = Vec::new();

        if base_rev == "HEAD" {
            let mut head_by_path: HashMap<String, TreeBlob> = self
                .list_source_blobs("HEAD")?
                .into_iter()
                .map(|b| (b.path.clone(), b))
                .collect();

            for del_path in &st.deleted {
                if let Some(old_b) = head_by_path.remove(del_path) {
                    changes.push(SourceChange::Deleted {
                        path: old_b.path,
                        old_oid: old_b.oid,
                    });
                }
            }

            for path in &st.modified_or_untracked {
                if Self::language_for_path(path).is_none() {
                    continue;
                }
                let abs = self.root_dir.join(path);
                let Ok(bytes) = fs::read(&abs) else {
                    continue;
                };
                let new_oid = Self::compute_git_blob_oid(&bytes);
                match head_by_path.get(path) {
                    Some(old_b) if old_b.oid == new_oid => {}
                    Some(old_b) => {
                        dirty_blobs.insert(new_oid.clone(), bytes);
                        changes.push(SourceChange::Modified {
                            path: path.clone(),
                            old_oid: old_b.oid.clone(),
                            new_oid,
                        });
                    }
                    None => {
                        dirty_blobs.insert(new_oid.clone(), bytes);
                        changes.push(SourceChange::Added {
                            path: path.clone(),
                            new_oid,
                        });
                    }
                }
            }
            changes.sort_by(|a, b| change_path(a).cmp(change_path(b)));
            return Ok((changes, dirty_blobs));
        }

        let old_map: HashMap<String, TreeBlob> = self
            .list_source_blobs(base_rev)?
            .into_iter()
            .map(|b| (b.path.clone(), b))
            .collect();
        let snapshot = self.resolve_snapshot_with_status(Some("HEAD"), true, false, Some(st))?;
        dirty_blobs = snapshot.dirty_blobs;
        let new_map: HashMap<String, TreeBlob> = snapshot
            .blobs
            .into_iter()
            .map(|b| (b.path.clone(), b))
            .collect();

        let all_paths: BTreeSet<&str> = old_map
            .keys()
            .chain(new_map.keys())
            .map(String::as_str)
            .collect();
        for p in all_paths {
            match (old_map.get(p), new_map.get(p)) {
                (Some(old_b), Some(new_b)) if old_b.oid != new_b.oid => {
                    changes.push(SourceChange::Modified {
                        path: p.to_string(),
                        old_oid: old_b.oid.clone(),
                        new_oid: new_b.oid.clone(),
                    });
                }
                (None, Some(new_b)) => changes.push(SourceChange::Added {
                    path: p.to_string(),
                    new_oid: new_b.oid.clone(),
                }),
                (Some(old_b), None) => changes.push(SourceChange::Deleted {
                    path: p.to_string(),
                    old_oid: old_b.oid.clone(),
                }),
                _ => {}
            }
        }
        Ok((changes, dirty_blobs))
    }

    /// List all tracked and non-ignored files in the active snapshot (including `.env*`, YAML, TOML, SQL, Markdown, and code)
    /// for `lat query --literal` / `--regex`. Returns `(snapshot_label, Vec<(path, Option<committed_oid>)>)`.
    pub fn list_all_searchable_files(
        &self,
        rev: Option<&str>,
        worktree: bool,
        no_worktree: bool,
    ) -> Result<SearchableFileList> {
        let base_rev = rev.unwrap_or("HEAD");
        let use_worktree = if no_worktree {
            false
        } else if worktree {
            true
        } else {
            rev.is_none()
        };

        if use_worktree {
            let out = Command::new("git")
                .current_dir(&self.root_dir)
                .args([
                    "ls-files",
                    "-z",
                    "--cached",
                    "--others",
                    "--exclude-standard",
                ])
                .output()
                .with_context(|| {
                    format!(
                        "failed to run `git ls-files` in {}",
                        self.root_dir.display()
                    )
                })?;
            if !out.status.success() {
                return Err(anyhow!(
                    "git ls-files failed in {}: {}",
                    self.root_dir.display(),
                    String::from_utf8_lossy(&out.stderr)
                ));
            }
            let mut seen = BTreeSet::new();
            let mut files = Vec::new();
            for rec in out.stdout.split(|&b| b == 0) {
                if rec.is_empty() {
                    continue;
                }
                let rel = String::from_utf8_lossy(rec).replace('\\', "/");
                if seen.insert(rel.clone()) && self.root_dir.join(&rel).is_file() {
                    files.push((rel, None));
                }
            }
            return Ok((format!("{base_rev}+worktree"), files));
        }

        let tree = self.resolve_tree(base_rev)?;
        let entries = tree
            .traverse()
            .breadthfirst
            .files()
            .with_context(|| format!("failed to traverse tree at '{base_rev}'"))?;
        let mut files = Vec::new();
        for entry in entries {
            if !entry.mode.is_blob() {
                continue;
            }
            let path = entry.filepath.to_str_lossy().into_owned();
            files.push((path, Some(entry.oid.to_string())));
        }
        files.sort_by(|a, b| a.0.cmp(&b.0));
        Ok((base_rev.to_string(), files))
    }
}

fn change_path(ch: &SourceChange) -> &str {
    match ch {
        SourceChange::Added { path, .. }
        | SourceChange::Deleted { path, .. }
        | SourceChange::Modified { path, .. } => path.as_str(),
        SourceChange::Renamed { new_path, .. } => new_path.as_str(),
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
