use std::collections::HashMap;

use crate::git::GitRepo;

mod diff;
mod graph;
mod imports;
mod map;
mod pipeline;
mod query;
mod status;

pub use diff::{
    run_check, run_drift, run_drift_with_filters, run_drift_with_options, CheckOptions,
    CheckReport, DriftEntry, DriftOptions, DriftReport, DriftRiskInfo, DriftStatus,
};
pub use graph::{
    run_blast, run_trace_path, run_trace_radial, BlastEdgeHit, BlastOptions, BlastReport,
    BlastTargetSymbol, CompactEdgeRef, TracePathHop, TracePathOptions, TracePathReport,
};
pub use map::{run_map, MapHubSymbol, MapModuleSummary, MapOptions, MapReport, MapSymbolEntry};
pub use pipeline::{
    ensure_bootstrapped_store, run_index, run_index_with_options, run_init,
    run_raw_query_with_options, run_setup, IndexReport, InitReport, SetupOptions, SetupReport,
};
pub use query::{run_query, QueryHit, QueryOptions, QueryReport};
pub use status::{run_status, PingReport, StatusOptions, StatusReport};

pub(crate) struct PathFilter {
    clean: String,
}

impl PathFilter {
    pub(crate) fn new(filter: Option<&str>) -> Option<Self> {
        let raw = filter?;
        let p = raw.trim().replace('\\', "/");
        let clean = p
            .strip_prefix("./")
            .unwrap_or(&p)
            .trim_end_matches('/')
            .to_string();
        (!clean.is_empty()).then_some(Self { clean })
    }

    #[inline]
    pub(crate) fn matches(&self, path: &str) -> bool {
        path == self.clean
            || (path.starts_with(&self.clean)
                && path.as_bytes().get(self.clean.len()) == Some(&b'/'))
    }
}

pub(crate) struct KindFilter {
    wanted: Vec<String>,
}

impl KindFilter {
    pub(crate) fn new(filter: Option<&str>) -> Option<Self> {
        let raw = filter?;
        let wanted: Vec<String> = raw
            .split(',')
            .map(|s| s.trim().to_ascii_lowercase())
            .filter(|s| !s.is_empty())
            .collect();
        (!wanted.is_empty()).then_some(Self { wanted })
    }

    #[inline]
    pub(crate) fn matches(&self, kind: &str) -> bool {
        self.wanted.iter().any(|w| w.eq_ignore_ascii_case(kind))
    }
}

#[inline]
pub(crate) fn estimate_tokens(text: &str) -> usize {
    text.len().div_ceil(4)
}

pub(crate) fn read_cached_blob<'a>(
    repo: &GitRepo,
    dirty_blobs: &'a HashMap<String, Vec<u8>>,
    cache: &'a mut HashMap<String, Vec<u8>>,
    oid: &str,
) -> Option<&'a [u8]> {
    if let Some(bytes) = dirty_blobs.get(oid) {
        return Some(bytes.as_slice());
    }
    if !cache.contains_key(oid) {
        if let Ok(bytes) = repo.read_blob(oid) {
            cache.insert(oid.to_string(), bytes);
        }
    }
    cache.get(oid).map(Vec::as_slice)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn extract_source_with_budget(
    repo: &GitRepo,
    dirty_blobs: &HashMap<String, Vec<u8>>,
    cache: &mut HashMap<String, Vec<u8>>,
    oid: &str,
    start_line: usize,
    end_line: usize,
    tokens_used: &mut usize,
    max_tokens: usize,
    max_source_lines: usize,
    full_body: bool,
) -> Option<String> {
    if max_tokens > 0 && *tokens_used >= max_tokens {
        return None;
    }
    let bytes = read_cached_blob(repo, dirty_blobs, cache, oid)?;
    let text = String::from_utf8_lossy(bytes);
    let lines: Vec<&str> = text.lines().collect();
    if lines.is_empty() || start_line == 0 {
        return None;
    }
    let idx0 = start_line.saturating_sub(1).min(lines.len());
    let idx1 = end_line.max(start_line).min(lines.len());
    if idx0 >= idx1 {
        return None;
    }
    let slice = &lines[idx0..idx1];
    let line_cap = if full_body || max_source_lines == 0 {
        0
    } else {
        max_source_lines
    };
    let snippet = if line_cap > 0 && slice.len() > line_cap {
        let mut doc_start = idx0;
        let scan_back = idx0.saturating_sub(6);
        while doc_start > scan_back {
            let prev = lines[doc_start - 1].trim();
            if prev.starts_with("///")
                || prev.starts_with("/**")
                || prev.starts_with('*')
                || prev.starts_with("*/")
                || prev.starts_with('#')
                || prev.starts_with('@')
            {
                doc_start -= 1;
            } else {
                break;
            }
        }
        let head_len = (line_cap / 3).clamp(12, 24).min(slice.len());
        let tail_len = (line_cap / 6)
            .clamp(6, 12)
            .min(slice.len().saturating_sub(head_len));
        let omitted = slice.len().saturating_sub(head_len + tail_len);

        let mut parts: Vec<String> = Vec::with_capacity(
            (idx0 - doc_start) + head_len + tail_len + 1,
        );
        for (i, line) in lines[doc_start..idx0].iter().enumerate() {
            parts.push(format!("{:>4}: {line}", doc_start + i + 1));
        }
        for (i, line) in slice[..head_len].iter().enumerate() {
            parts.push(format!("{:>4}: {line}", idx0 + i + 1));
        }
        if omitted > 0 {
            let omit_start = idx0 + head_len + 1;
            let omit_end = idx1 - tail_len;
            parts.push(format!(
                "// ... [{omitted} lines omitted (L{omit_start}-L{omit_end}); pass full_body=true / --full-body for complete body] ..."
            ));
        }
        if tail_len > 0 {
            let tail_base = idx1 - tail_len;
            for (i, line) in slice[slice.len() - tail_len..].iter().enumerate() {
                parts.push(format!("{:>4}: {line}", tail_base + i + 1));
            }
        }
        parts.join("\n")
    } else {
        slice.join("\n")
    };
    let toks = estimate_tokens(&snippet);
    if max_tokens == 0 || *tokens_used + toks <= max_tokens {
        *tokens_used += toks;
        return Some(snippet);
    }
    let remaining_toks = max_tokens.saturating_sub(*tokens_used);
    if remaining_toks < 16 {
        return None;
    }
    let max_bytes = remaining_toks * 4;
    let mut truncated = String::new();
    for line in snippet.lines() {
        if truncated.len() + line.len() + 24 > max_bytes {
            break;
        }
        if !truncated.is_empty() {
            truncated.push('\n');
        }
        truncated.push_str(line);
    }
    if truncated.is_empty() {
        return None;
    }
    truncated.push_str("\n// ... [truncated at --max-tokens budget]");
    *tokens_used += estimate_tokens(&truncated);
    Some(truncated)
}

pub(crate) fn bare_symbol_name(name: &str) -> &str {
    let no_gen = match name.find('<') {
        Some(idx) => name[..idx].trim(),
        None => name,
    };
    no_gen
        .rsplit("::")
        .next()
        .unwrap_or(no_gen)
        .rsplit('.')
        .next()
        .unwrap_or(no_gen)
}

pub(crate) fn read_symbol_signature(
    repo: &GitRepo,
    dirty_blobs: &HashMap<String, Vec<u8>>,
    blob_cache: &mut HashMap<String, Vec<u8>>,
    oid: &str,
    start_line: usize,
    end_line: usize,
) -> String {
    let Some(bytes) = read_cached_blob(repo, dirty_blobs, blob_cache, oid) else {
        return String::new();
    };
    let text = String::from_utf8_lossy(bytes);
    let lines: Vec<&str> = text.lines().collect();
    let idx0 = start_line.saturating_sub(1);
    let idx1 = end_line.min(lines.len());
    for line in &lines[idx0.min(lines.len())..idx1] {
        let trimmed = line.trim();
        if !trimmed.is_empty()
            && !trimmed.starts_with('#')
            && !trimmed.starts_with("//")
            && !trimmed.starts_with("///")
            && !trimmed.starts_with('@')
        {
            return trimmed.chars().take(200).collect();
        }
    }
    lines
        .get(idx0)
        .map(|s| s.trim().chars().take(200).collect())
        .unwrap_or_default()
}
