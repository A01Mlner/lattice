use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::time::Instant;

use anyhow::{Context, Result, anyhow};
use rusqlite::types::ValueRef;
use rusqlite::{Connection, OpenFlags, params_from_iter};
use serde::{Deserialize, Serialize};

use crate::ast::{ExtractedEdge, ExtractedSymbol};
use crate::embed::QuantizedVec;

const SQLITE_PARAM_CHUNK: usize = 490;

/// Symbol record persisted in `.lattice/index.db` keyed by `blob_oid`.
#[derive(Debug, Clone)]
pub struct StoredSymbol {
    pub blob_oid: String,
    pub symbol_name: String,
    pub kind: String,
    pub start_line: usize,
    pub end_line: usize,
    pub raw_hash: String,
    pub norm_hash: String,
    pub is_test: bool,
}

/// Typed dependency edge persisted in `.lattice/index.db` keyed by `blob_oid`.
#[derive(Debug, Clone)]
pub struct StoredEdge {
    pub blob_oid: String,
    pub src_symbol: String,
    pub src_start_line: usize,
    pub dst_symbol: String,
    pub edge_kind: String,
    pub confidence: f32,
}

/// Batch entry for writing parsed blob symbols, imports, and typed edges in a single transaction.
#[derive(Debug, Clone)]
pub struct BlobWriteEntry {
    pub blob_oid: String,
    pub language: String,
    pub had_errors: bool,
    pub symbols: Vec<ExtractedSymbol>,
    pub imports: Vec<String>,
    pub edges: Vec<ExtractedEdge>,
}

/// Result of executing a read-only raw SQL query against `.lattice/index.db` + `TEMP.rev_files`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RawQueryResult {
    pub columns: Vec<String>,
    pub rows: Vec<Vec<serde_json::Value>>,
    pub row_count: usize,
    pub elapsed_ms: f64,
}

/// Contiguous `i8`-quantized vector slab avoiding per-symbol `Vec` heap allocations.
#[derive(Debug, Default)]
pub struct FlatQuantizedVectors {
    pub dims: usize,
    pub index: HashMap<String, usize>,
    pub scales: Vec<f32>,
    pub data: Vec<i8>,
}

impl FlatQuantizedVectors {
    pub fn with_capacity(dims: usize, count: usize) -> Self {
        Self {
            dims,
            index: HashMap::with_capacity(count),
            scales: Vec::with_capacity(count),
            data: Vec::with_capacity(count * dims),
        }
    }

    pub fn insert_owned(&mut self, norm_hash: String, qv: QuantizedVec) {
        if self.dims == 0 {
            self.dims = qv.data.len();
        }
        if qv.data.len() != self.dims || self.dims == 0 {
            return;
        }
        if let Some(&idx) = self.index.get(&norm_hash) {
            self.scales[idx] = qv.scale;
            let start = idx * self.dims;
            self.data[start..start + self.dims].copy_from_slice(&qv.data);
            return;
        }
        let idx = self.scales.len();
        self.scales.push(qv.scale);
        self.data.extend_from_slice(&qv.data);
        self.index.insert(norm_hash, idx);
    }

    pub fn insert_bytes(&mut self, norm_hash: String, scale: f32, raw_i8_bytes: &[u8]) {
        if self.dims == 0 {
            self.dims = raw_i8_bytes.len();
        }
        if raw_i8_bytes.len() != self.dims || self.dims == 0 {
            return;
        }
        if self.index.contains_key(&norm_hash) {
            return;
        }
        let idx = self.scales.len();
        self.scales.push(scale);
        self.data
            .extend(raw_i8_bytes.iter().map(|&b| b as i8));
        self.index.insert(norm_hash, idx);
    }

    #[inline]
    pub fn contains_key(&self, norm_hash: &str) -> bool {
        self.index.contains_key(norm_hash)
    }

    #[inline]
    pub fn get(&self, norm_hash: &str) -> Option<(f32, &[i8])> {
        let &idx = self.index.get(norm_hash)?;
        let start = idx * self.dims;
        Some((self.scales[idx], &self.data[start..start + self.dims]))
    }

    pub fn len(&self) -> usize {
        self.scales.len()
    }
}

/// SQLite WAL-backed index store at `.lattice/index.db`.
pub struct Store {
    conn: Connection,
}

impl Store {
    /// Open or initialize `.lattice/index.db` in WAL mode, auto-migrating v0.1/v0.2 schemas to v0.3.
    pub fn open(db_path: &Path) -> Result<Self> {
        let conn = Connection::open(db_path)
            .with_context(|| format!("failed to open SQLite db at {}", db_path.display()))?;

        let user_version: i64 = conn.query_row("PRAGMA user_version;", [], |r| r.get(0))?;
        if user_version == 0 {
            let _ = conn.execute_batch("PRAGMA page_size = 16384;");
        }

        conn.execute_batch(
            "PRAGMA journal_mode = WAL;
             PRAGMA synchronous = NORMAL;
             PRAGMA busy_timeout = 5000;
             PRAGMA temp_store = MEMORY;
             PRAGMA cache_size = -8000;",
        )
        .context("failed to configure SQLite WAL pragmas")?;

        let mut needs_recreate = user_version < 3;

        if !needs_recreate {
            let has_scale = column_exists(&conn, "symbol_vectors", "scale")?;
            let has_is_test = column_exists(&conn, "blob_symbols", "is_test")?;
            if !has_scale || !has_is_test {
                needs_recreate = true;
            }
        }

        if needs_recreate {
            conn.execute_batch(
                "DROP TABLE IF EXISTS blob_symbols;
                 DROP TABLE IF EXISTS symbol_vectors;
                 DROP TABLE IF EXISTS file_imports;
                 DROP TABLE IF EXISTS parsed_blobs;
                 DROP TABLE IF EXISTS query_vectors;
                 DROP TABLE IF EXISTS blob_edges;
                 DROP TABLE IF EXISTS edge_indexed_blobs;
                 PRAGMA wal_checkpoint(TRUNCATE);",
            )
            .context("failed to drop older cache tables during v0.3 migration")?;
        }

        conn.execute_batch(
            "CREATE TABLE IF NOT EXISTS parsed_blobs (
                blob_oid BLOB PRIMARY KEY,
                language TEXT NOT NULL,
                had_errors INTEGER NOT NULL DEFAULT 0
            ) WITHOUT ROWID;
            CREATE TABLE IF NOT EXISTS blob_symbols (
                blob_oid BLOB NOT NULL,
                symbol_name TEXT NOT NULL,
                kind TEXT NOT NULL,
                start_line INTEGER NOT NULL,
                end_line INTEGER NOT NULL,
                raw_hash BLOB NOT NULL,
                norm_hash BLOB NOT NULL,
                is_test INTEGER NOT NULL DEFAULT 0,
                PRIMARY KEY (blob_oid, symbol_name, kind, start_line)
            ) WITHOUT ROWID;
            CREATE TABLE IF NOT EXISTS symbol_vectors (
                norm_hash BLOB NOT NULL,
                model_id TEXT NOT NULL,
                dims INTEGER NOT NULL,
                scale REAL NOT NULL,
                vector_blob BLOB NOT NULL,
                PRIMARY KEY (norm_hash, model_id, dims)
            ) WITHOUT ROWID;
            CREATE TABLE IF NOT EXISTS query_vectors (
                query_hash BLOB NOT NULL,
                model_id TEXT NOT NULL,
                dims INTEGER NOT NULL,
                scale REAL NOT NULL,
                vector_blob BLOB NOT NULL,
                PRIMARY KEY (query_hash, model_id, dims)
            ) WITHOUT ROWID;
            CREATE TABLE IF NOT EXISTS file_imports (
                blob_oid BLOB NOT NULL,
                import_target TEXT NOT NULL,
                PRIMARY KEY (blob_oid, import_target)
            ) WITHOUT ROWID;
            CREATE TABLE IF NOT EXISTS blob_edges (
                blob_oid BLOB NOT NULL,
                src_symbol TEXT NOT NULL,
                src_start_line INTEGER NOT NULL,
                dst_symbol TEXT NOT NULL,
                edge_kind TEXT NOT NULL,
                confidence REAL NOT NULL,
                PRIMARY KEY (blob_oid, src_symbol, src_start_line, dst_symbol, edge_kind)
            ) WITHOUT ROWID;
            CREATE INDEX IF NOT EXISTS idx_blob_edges_dst
                ON blob_edges (dst_symbol, edge_kind);
            CREATE TABLE IF NOT EXISTS edge_indexed_blobs (
                blob_oid BLOB PRIMARY KEY
            ) WITHOUT ROWID;
            PRAGMA user_version = 5;",
        )
        .context("failed to initialize lattice v0.7 SQLite schema")?;

        Ok(Self { conn })
    }

    /// Checkpoint the WAL into the main DB file once after bulk writes finish.
    pub fn checkpoint(&self) {
        let _ = self.conn.execute_batch("PRAGMA wal_checkpoint(TRUNCATE);");
    }

    /// Return the subset of `oids` that have already been parsed and stored.
    pub fn get_parsed_blob_set(&self, oids: &[String]) -> Result<HashSet<String>> {
        let mut found = HashSet::new();
        if oids.is_empty() {
            return Ok(found);
        }

        if oids.len() > 1500 {
            let wanted: HashSet<Vec<u8>> = oids.iter().map(|s| encode_hex_or_raw(s)).collect();
            let mut stmt = self.conn.prepare_cached("SELECT blob_oid FROM parsed_blobs")?;
            let mut rows = stmt.query([])?;
            while let Some(row) = rows.next()? {
                let raw: Vec<u8> = row.get(0)?;
                if wanted.contains(&raw) {
                    found.insert(decode_hex_or_raw(&raw));
                }
            }
            return Ok(found);
        }

        for chunk in oids.chunks(SQLITE_PARAM_CHUNK) {
            let encoded: Vec<Vec<u8>> = chunk.iter().map(|s| encode_hex_or_raw(s)).collect();
            let placeholders = vec!["?"; encoded.len()].join(",");
            let sql = format!("SELECT blob_oid FROM parsed_blobs WHERE blob_oid IN ({placeholders})");
            let mut stmt = self.conn.prepare(&sql)?;
            let mut rows = stmt.query(params_from_iter(encoded.iter()))?;
            while let Some(row) = rows.next()? {
                let raw: Vec<u8> = row.get(0)?;
                found.insert(decode_hex_or_raw(&raw));
            }
        }
        Ok(found)
    }

    /// Fetch cached `blob_symbols` rows grouped by `blob_oid`.
    pub fn get_symbols_for_blobs(
        &self,
        oids: &[String],
    ) -> Result<HashMap<String, Vec<StoredSymbol>>> {
        let mut map: HashMap<String, Vec<StoredSymbol>> = HashMap::new();
        if oids.is_empty() {
            return Ok(map);
        }

        if oids.len() > 1500 {
            let wanted: HashSet<Vec<u8>> = oids.iter().map(|s| encode_hex_or_raw(s)).collect();
            let mut stmt = self.conn.prepare_cached(
                "SELECT blob_oid, symbol_name, kind, start_line, end_line, raw_hash, norm_hash, is_test
                 FROM blob_symbols
                 ORDER BY blob_oid, start_line ASC",
            )?;
            let mut rows = stmt.query([])?;
            while let Some(row) = rows.next()? {
                let raw_oid: Vec<u8> = row.get(0)?;
                if !wanted.contains(&raw_oid) {
                    continue;
                }
                let oid = decode_hex_or_raw(&raw_oid);
                let raw_h: Vec<u8> = row.get(5)?;
                let norm_h: Vec<u8> = row.get(6)?;
                let sym = StoredSymbol {
                    blob_oid: oid.clone(),
                    symbol_name: row.get(1)?,
                    kind: row.get(2)?,
                    start_line: row.get::<_, i64>(3)? as usize,
                    end_line: row.get::<_, i64>(4)? as usize,
                    raw_hash: decode_hex_or_raw(&raw_h),
                    norm_hash: decode_hex_or_raw(&norm_h),
                    is_test: row.get::<_, i64>(7)? != 0,
                };
                map.entry(oid).or_default().push(sym);
            }
            return Ok(map);
        }

        for chunk in oids.chunks(SQLITE_PARAM_CHUNK) {
            let encoded: Vec<Vec<u8>> = chunk.iter().map(|s| encode_hex_or_raw(s)).collect();
            let placeholders = vec!["?"; encoded.len()].join(",");
            let sql = format!(
                "SELECT blob_oid, symbol_name, kind, start_line, end_line, raw_hash, norm_hash, is_test
                 FROM blob_symbols
                 WHERE blob_oid IN ({placeholders})
                 ORDER BY start_line ASC"
            );
            let mut stmt = self.conn.prepare(&sql)?;
            let mut rows = stmt.query(params_from_iter(encoded.iter()))?;
            while let Some(row) = rows.next()? {
                let raw_oid: Vec<u8> = row.get(0)?;
                let oid = decode_hex_or_raw(&raw_oid);
                let raw_h: Vec<u8> = row.get(5)?;
                let norm_h: Vec<u8> = row.get(6)?;
                let sym = StoredSymbol {
                    blob_oid: oid.clone(),
                    symbol_name: row.get(1)?,
                    kind: row.get(2)?,
                    start_line: row.get::<_, i64>(3)? as usize,
                    end_line: row.get::<_, i64>(4)? as usize,
                    raw_hash: decode_hex_or_raw(&raw_h),
                    norm_hash: decode_hex_or_raw(&norm_h),
                    is_test: row.get::<_, i64>(7)? != 0,
                };
                map.entry(oid).or_default().push(sym);
            }
        }
        Ok(map)
    }

    /// Fetch cached `file_imports` rows grouped by `blob_oid`.
    pub fn get_imports_for_blobs(
        &self,
        oids: &[String],
    ) -> Result<HashMap<String, Vec<String>>> {
        let mut map: HashMap<String, Vec<String>> = HashMap::new();
        for chunk in oids.chunks(SQLITE_PARAM_CHUNK) {
            if chunk.is_empty() {
                continue;
            }
            let encoded: Vec<Vec<u8>> = chunk.iter().map(|s| encode_hex_or_raw(s)).collect();
            let placeholders = vec!["?"; encoded.len()].join(",");
            let sql = format!(
                "SELECT blob_oid, import_target
                 FROM file_imports
                 WHERE blob_oid IN ({placeholders})"
            );
            let mut stmt = self.conn.prepare(&sql)?;
            let mut rows = stmt.query(params_from_iter(encoded.iter()))?;
            while let Some(row) = rows.next()? {
                let raw_oid: Vec<u8> = row.get(0)?;
                let oid = decode_hex_or_raw(&raw_oid);
                let target: String = row.get(1)?;
                map.entry(oid).or_default().push(target);
            }
        }
        Ok(map)
    }

    /// Lightweight check returning which `norm_hashes` already have stored vectors for `(model_id, dims)`.
    pub fn get_vector_key_set(
        &self,
        norm_hashes: &[String],
        model_id: &str,
        dims: Option<usize>,
    ) -> Result<HashSet<String>> {
        let mut found = HashSet::new();
        if norm_hashes.is_empty() {
            return Ok(found);
        }

        if norm_hashes.len() > 1500 {
            let wanted: HashSet<Vec<u8>> =
                norm_hashes.iter().map(|s| encode_hex_or_raw(s)).collect();
            if let Some(d) = dims {
                let mut stmt = self.conn.prepare_cached(
                    "SELECT norm_hash FROM symbol_vectors WHERE model_id = ? AND dims = ?",
                )?;
                let mut rows = stmt.query((model_id, d as i64))?;
                while let Some(row) = rows.next()? {
                    let raw_nh: Vec<u8> = row.get(0)?;
                    if wanted.contains(&raw_nh) {
                        found.insert(decode_hex_or_raw(&raw_nh));
                    }
                }
            } else {
                let mut stmt = self
                    .conn
                    .prepare_cached("SELECT norm_hash FROM symbol_vectors WHERE model_id = ?")?;
                let mut rows = stmt.query([model_id])?;
                while let Some(row) = rows.next()? {
                    let raw_nh: Vec<u8> = row.get(0)?;
                    if wanted.contains(&raw_nh) {
                        found.insert(decode_hex_or_raw(&raw_nh));
                    }
                }
            }
            return Ok(found);
        }

        for chunk in norm_hashes.chunks(SQLITE_PARAM_CHUNK - 2) {
            let encoded: Vec<Vec<u8>> = chunk.iter().map(|s| encode_hex_or_raw(s)).collect();
            let placeholders = vec!["?"; encoded.len()].join(",");
            let (sql, has_dims) = match dims {
                Some(_) => (
                    format!(
                        "SELECT norm_hash FROM symbol_vectors
                         WHERE model_id = ? AND dims = ? AND norm_hash IN ({placeholders})"
                    ),
                    true,
                ),
                None => (
                    format!(
                        "SELECT norm_hash FROM symbol_vectors
                         WHERE model_id = ? AND norm_hash IN ({placeholders})"
                    ),
                    false,
                ),
            };
            let mut stmt = self.conn.prepare(&sql)?;
            let mut params: Vec<rusqlite::types::Value> = Vec::with_capacity(encoded.len() + 2);
            params.push(rusqlite::types::Value::Text(model_id.to_string()));
            if has_dims {
                params.push(rusqlite::types::Value::Integer(dims.unwrap_or(0) as i64));
            }
            for bytes in encoded {
                params.push(rusqlite::types::Value::Blob(bytes));
            }
            let mut rows = stmt.query(params_from_iter(params))?;
            while let Some(row) = rows.next()? {
                let raw_nh: Vec<u8> = row.get(0)?;
                found.insert(decode_hex_or_raw(&raw_nh));
            }
        }
        Ok(found)
    }

    /// Fetch cached quantized `i8` vectors into a contiguous `FlatQuantizedVectors` slab.
    pub fn get_quantized_vectors(
        &self,
        norm_hashes: &[String],
        model_id: &str,
        dims: Option<usize>,
    ) -> Result<FlatQuantizedVectors> {
        let mut out = FlatQuantizedVectors::with_capacity(dims.unwrap_or(0), norm_hashes.len());
        if norm_hashes.is_empty() {
            return Ok(out);
        }

        if norm_hashes.len() > 1500 {
            let wanted: HashSet<Vec<u8>> =
                norm_hashes.iter().map(|s| encode_hex_or_raw(s)).collect();
            if let Some(d) = dims {
                let mut stmt = self.conn.prepare_cached(
                    "SELECT norm_hash, scale, vector_blob
                     FROM symbol_vectors
                     WHERE model_id = ? AND dims = ?",
                )?;
                let mut rows = stmt.query((model_id, d as i64))?;
                while let Some(row) = rows.next()? {
                    let raw_nh: Vec<u8> = row.get(0)?;
                    if !wanted.contains(&raw_nh) {
                        continue;
                    }
                    let scale: f64 = row.get(1)?;
                    let vec_bytes: Vec<u8> = row.get(2)?;
                    out.insert_bytes(decode_hex_or_raw(&raw_nh), scale as f32, &vec_bytes);
                }
            } else {
                let mut stmt = self.conn.prepare_cached(
                    "SELECT norm_hash, scale, vector_blob
                     FROM symbol_vectors
                     WHERE model_id = ?",
                )?;
                let mut rows = stmt.query([model_id])?;
                while let Some(row) = rows.next()? {
                    let raw_nh: Vec<u8> = row.get(0)?;
                    if !wanted.contains(&raw_nh) {
                        continue;
                    }
                    let scale: f64 = row.get(1)?;
                    let vec_bytes: Vec<u8> = row.get(2)?;
                    out.insert_bytes(decode_hex_or_raw(&raw_nh), scale as f32, &vec_bytes);
                }
            }
            return Ok(out);
        }

        for chunk in norm_hashes.chunks(SQLITE_PARAM_CHUNK - 2) {
            let encoded: Vec<Vec<u8>> = chunk.iter().map(|s| encode_hex_or_raw(s)).collect();
            let placeholders = vec!["?"; encoded.len()].join(",");
            let (sql, has_dims) = match dims {
                Some(_) => (
                    format!(
                        "SELECT norm_hash, scale, vector_blob
                         FROM symbol_vectors
                         WHERE model_id = ? AND dims = ? AND norm_hash IN ({placeholders})"
                    ),
                    true,
                ),
                None => (
                    format!(
                        "SELECT norm_hash, scale, vector_blob
                         FROM symbol_vectors
                         WHERE model_id = ? AND norm_hash IN ({placeholders})"
                    ),
                    false,
                ),
            };
            let mut stmt = self.conn.prepare(&sql)?;
            let mut params: Vec<rusqlite::types::Value> = Vec::with_capacity(encoded.len() + 2);
            params.push(rusqlite::types::Value::Text(model_id.to_string()));
            if has_dims {
                params.push(rusqlite::types::Value::Integer(dims.unwrap_or(0) as i64));
            }
            for bytes in encoded {
                params.push(rusqlite::types::Value::Blob(bytes));
            }
            let mut rows = stmt.query(params_from_iter(params))?;
            while let Some(row) = rows.next()? {
                let raw_nh: Vec<u8> = row.get(0)?;
                let scale: f64 = row.get(1)?;
                let vec_bytes: Vec<u8> = row.get(2)?;
                out.insert_bytes(decode_hex_or_raw(&raw_nh), scale as f32, &vec_bytes);
            }
        }
        Ok(out)
    }

    /// Return the subset of `oids` that already have `blob_edges` indexed.
    pub fn get_edge_indexed_blob_set(&self, oids: &[String]) -> Result<HashSet<String>> {
        let mut found = HashSet::new();
        if oids.is_empty() {
            return Ok(found);
        }
        if oids.len() > 1500 {
            let wanted: HashSet<Vec<u8>> = oids.iter().map(|s| encode_hex_or_raw(s)).collect();
            let mut stmt = self
                .conn
                .prepare_cached("SELECT blob_oid FROM edge_indexed_blobs")?;
            let mut rows = stmt.query([])?;
            while let Some(row) = rows.next()? {
                let raw: Vec<u8> = row.get(0)?;
                if wanted.contains(&raw) {
                    found.insert(decode_hex_or_raw(&raw));
                }
            }
            return Ok(found);
        }
        for chunk in oids.chunks(SQLITE_PARAM_CHUNK) {
            let encoded: Vec<Vec<u8>> = chunk.iter().map(|s| encode_hex_or_raw(s)).collect();
            let placeholders = vec!["?"; encoded.len()].join(",");
            let sql = format!(
                "SELECT blob_oid FROM edge_indexed_blobs WHERE blob_oid IN ({placeholders})"
            );
            let mut stmt = self.conn.prepare(&sql)?;
            let mut rows = stmt.query(params_from_iter(encoded.iter()))?;
            while let Some(row) = rows.next()? {
                let raw: Vec<u8> = row.get(0)?;
                found.insert(decode_hex_or_raw(&raw));
            }
        }
        Ok(found)
    }

    /// Backfill `blob_edges` for blobs that were parsed prior to v0.7 schema migration.
    pub fn put_blob_edges_batch(&mut self, entries: &[(String, Vec<ExtractedEdge>)]) -> Result<()> {
        if entries.is_empty() {
            return Ok(());
        }
        let tx = self.conn.transaction()?;
        {
            let mut ins_edge = tx.prepare_cached(
                "INSERT OR REPLACE INTO blob_edges
                 (blob_oid, src_symbol, src_start_line, dst_symbol, edge_kind, confidence)
                 VALUES (?, ?, ?, ?, ?, ?)",
            )?;
            let mut ins_done = tx.prepare_cached(
                "INSERT OR REPLACE INTO edge_indexed_blobs (blob_oid) VALUES (?)",
            )?;
            for (oid, edges) in entries {
                let oid_bytes = encode_hex_or_raw(oid);
                ins_done.execute((&oid_bytes,))?;
                for e in edges {
                    ins_edge.execute((
                        &oid_bytes,
                        &e.src_symbol,
                        e.src_start_line as i64,
                        &e.dst_symbol,
                        &e.edge_kind,
                        e.confidence as f64,
                    ))?;
                }
            }
        }
        tx.commit()?;
        Ok(())
    }

    /// Query `blob_edges` by destination symbol name(s), filtering to blobs in `allowed_oids`.
    pub fn get_edges_by_dst(
        &self,
        dst_symbols: &[String],
        allowed_oids: &HashSet<String>,
    ) -> Result<Vec<StoredEdge>> {
        let mut out = Vec::new();
        if dst_symbols.is_empty() || allowed_oids.is_empty() {
            return Ok(out);
        }
        for chunk in dst_symbols.chunks(SQLITE_PARAM_CHUNK) {
            let placeholders = vec!["?"; chunk.len()].join(",");
            let sql = format!(
                "SELECT blob_oid, src_symbol, src_start_line, dst_symbol, edge_kind, confidence
                 FROM blob_edges
                 WHERE dst_symbol IN ({placeholders})"
            );
            let mut stmt = self.conn.prepare(&sql)?;
            let mut rows = stmt.query(params_from_iter(chunk.iter()))?;
            while let Some(row) = rows.next()? {
                let raw_oid: Vec<u8> = row.get(0)?;
                let oid = decode_hex_or_raw(&raw_oid);
                if !allowed_oids.contains(&oid) {
                    continue;
                }
                out.push(StoredEdge {
                    blob_oid: oid,
                    src_symbol: row.get(1)?,
                    src_start_line: row.get::<_, i64>(2)? as usize,
                    dst_symbol: row.get(3)?,
                    edge_kind: row.get(4)?,
                    confidence: row.get::<_, f64>(5)? as f32,
                });
            }
        }
        Ok(out)
    }

    /// Query `blob_edges` by source `(blob_oid, src_symbol)` pairs using the primary key index.
    pub fn get_edges_by_src(&self, src_keys: &[(String, String)]) -> Result<Vec<StoredEdge>> {
        let mut out = Vec::new();
        if src_keys.is_empty() {
            return Ok(out);
        }
        let mut by_oid: HashMap<&str, HashSet<&str>> = HashMap::new();
        for (oid, sym) in src_keys {
            by_oid.entry(oid.as_str()).or_default().insert(sym.as_str());
        }
        let unique_oids: Vec<String> = by_oid.keys().map(|s| (*s).to_string()).collect();
        for chunk in unique_oids.chunks(SQLITE_PARAM_CHUNK) {
            let encoded: Vec<Vec<u8>> = chunk.iter().map(|s| encode_hex_or_raw(s)).collect();
            let placeholders = vec!["?"; encoded.len()].join(",");
            let sql = format!(
                "SELECT blob_oid, src_symbol, src_start_line, dst_symbol, edge_kind, confidence
                 FROM blob_edges
                 WHERE blob_oid IN ({placeholders})"
            );
            let mut stmt = self.conn.prepare(&sql)?;
            let mut rows = stmt.query(params_from_iter(encoded.iter()))?;
            while let Some(row) = rows.next()? {
                let raw_oid: Vec<u8> = row.get(0)?;
                let oid = decode_hex_or_raw(&raw_oid);
                let src_symbol: String = row.get(1)?;
                let keep = by_oid
                    .get(oid.as_str())
                    .is_some_and(|syms| syms.contains(src_symbol.as_str()));
                if !keep {
                    continue;
                }
                out.push(StoredEdge {
                    blob_oid: oid,
                    src_symbol,
                    src_start_line: row.get::<_, i64>(2)? as usize,
                    dst_symbol: row.get(3)?,
                    edge_kind: row.get(4)?,
                    confidence: row.get::<_, f64>(5)? as f32,
                });
            }
        }
        Ok(out)
    }

    /// Fetch all `blob_edges` rows for `oids` (used by `lat map`, `lat trace` path BFS, and `lat status`).
    pub fn get_edges_for_blobs(&self, oids: &[String]) -> Result<Vec<StoredEdge>> {
        let mut out = Vec::new();
        if oids.is_empty() {
            return Ok(out);
        }
        if oids.len() > 1500 {
            let wanted: HashSet<Vec<u8>> = oids.iter().map(|s| encode_hex_or_raw(s)).collect();
            let mut stmt = self.conn.prepare_cached(
                "SELECT blob_oid, src_symbol, src_start_line, dst_symbol, edge_kind, confidence
                 FROM blob_edges",
            )?;
            let mut rows = stmt.query([])?;
            while let Some(row) = rows.next()? {
                let raw_oid: Vec<u8> = row.get(0)?;
                if !wanted.contains(&raw_oid) {
                    continue;
                }
                out.push(StoredEdge {
                    blob_oid: decode_hex_or_raw(&raw_oid),
                    src_symbol: row.get(1)?,
                    src_start_line: row.get::<_, i64>(2)? as usize,
                    dst_symbol: row.get(3)?,
                    edge_kind: row.get(4)?,
                    confidence: row.get::<_, f64>(5)? as f32,
                });
            }
            return Ok(out);
        }
        for chunk in oids.chunks(SQLITE_PARAM_CHUNK) {
            let encoded: Vec<Vec<u8>> = chunk.iter().map(|s| encode_hex_or_raw(s)).collect();
            let placeholders = vec!["?"; encoded.len()].join(",");
            let sql = format!(
                "SELECT blob_oid, src_symbol, src_start_line, dst_symbol, edge_kind, confidence
                 FROM blob_edges
                 WHERE blob_oid IN ({placeholders})"
            );
            let mut stmt = self.conn.prepare(&sql)?;
            let mut rows = stmt.query(params_from_iter(encoded.iter()))?;
            while let Some(row) = rows.next()? {
                let raw_oid: Vec<u8> = row.get(0)?;
                out.push(StoredEdge {
                    blob_oid: decode_hex_or_raw(&raw_oid),
                    src_symbol: row.get(1)?,
                    src_start_line: row.get::<_, i64>(2)? as usize,
                    dst_symbol: row.get(3)?,
                    edge_kind: row.get(4)?,
                    confidence: row.get::<_, f64>(5)? as f32,
                });
            }
        }
        Ok(out)
    }

    /// Count `blob_edges` rows across the supplied `oids`.
    pub fn count_edges_for_blobs(&self, oids: &[String]) -> Result<usize> {
        if oids.is_empty() {
            return Ok(0);
        }
        if oids.len() > 1500 {
            let wanted: HashSet<Vec<u8>> = oids.iter().map(|s| encode_hex_or_raw(s)).collect();
            let mut count = 0usize;
            let mut stmt = self.conn.prepare_cached("SELECT blob_oid FROM blob_edges")?;
            let mut rows = stmt.query([])?;
            while let Some(row) = rows.next()? {
                let raw_oid: Vec<u8> = row.get(0)?;
                if wanted.contains(&raw_oid) {
                    count += 1;
                }
            }
            return Ok(count);
        }
        let mut count = 0usize;
        for chunk in oids.chunks(SQLITE_PARAM_CHUNK) {
            let encoded: Vec<Vec<u8>> = chunk.iter().map(|s| encode_hex_or_raw(s)).collect();
            let placeholders = vec!["?"; encoded.len()].join(",");
            let sql = format!(
                "SELECT COUNT(*) FROM blob_edges WHERE blob_oid IN ({placeholders})"
            );
            let mut stmt = self.conn.prepare(&sql)?;
            let c: i64 = stmt.query_row(params_from_iter(encoded.iter()), |r| r.get(0))?;
            count += c.max(0) as usize;
        }
        Ok(count)
    }

    /// Persist parsed blobs, their symbols, import edges, and typed symbol edges in a single SQLite transaction.
    pub fn put_parsed_blobs_batch(&mut self, entries: &[BlobWriteEntry]) -> Result<()> {
        if entries.is_empty() {
            return Ok(());
        }
        let tx = self.conn.transaction()?;
        {
            let mut ins_blob = tx.prepare_cached(
                "INSERT OR REPLACE INTO parsed_blobs (blob_oid, language, had_errors) VALUES (?, ?, ?)",
            )?;
            let mut ins_sym = tx.prepare_cached(
                "INSERT OR REPLACE INTO blob_symbols
                 (blob_oid, symbol_name, kind, start_line, end_line, raw_hash, norm_hash, is_test)
                 VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            )?;
            let mut ins_imp = tx.prepare_cached(
                "INSERT OR REPLACE INTO file_imports (blob_oid, import_target) VALUES (?, ?)",
            )?;
            let mut ins_edge = tx.prepare_cached(
                "INSERT OR REPLACE INTO blob_edges
                 (blob_oid, src_symbol, src_start_line, dst_symbol, edge_kind, confidence)
                 VALUES (?, ?, ?, ?, ?, ?)",
            )?;
            let mut ins_edge_done = tx.prepare_cached(
                "INSERT OR REPLACE INTO edge_indexed_blobs (blob_oid) VALUES (?)",
            )?;

            for entry in entries {
                let oid_bytes = encode_hex_or_raw(&entry.blob_oid);
                ins_blob.execute((
                    &oid_bytes,
                    &entry.language,
                    if entry.had_errors { 1i64 } else { 0i64 },
                ))?;
                ins_edge_done.execute((&oid_bytes,))?;
                for sym in &entry.symbols {
                    let raw_h = encode_hex_or_raw(&sym.raw_hash);
                    let norm_h = encode_hex_or_raw(&sym.norm_hash);
                    ins_sym.execute((
                        &oid_bytes,
                        &sym.symbol_name,
                        &sym.kind,
                        sym.start_line as i64,
                        sym.end_line as i64,
                        &raw_h,
                        &norm_h,
                        if sym.is_test { 1i64 } else { 0i64 },
                    ))?;
                }
                for imp in &entry.imports {
                    ins_imp.execute((&oid_bytes, imp))?;
                }
                for edge in &entry.edges {
                    ins_edge.execute((
                        &oid_bytes,
                        &edge.src_symbol,
                        edge.src_start_line as i64,
                        &edge.dst_symbol,
                        &edge.edge_kind,
                        edge.confidence as f64,
                    ))?;
                }
            }
        }
        tx.commit()?;
        Ok(())
    }

    /// Persist `i8`-quantized embedding vectors keyed by `(norm_hash, model_id, dims)` in a single transaction.
    pub fn put_quantized_vectors_batch(
        &mut self,
        model_id: &str,
        dims: usize,
        vectors: &[(String, QuantizedVec)],
    ) -> Result<()> {
        if vectors.is_empty() {
            return Ok(());
        }
        let tx = self.conn.transaction()?;
        {
            let mut ins_vec = tx.prepare_cached(
                "INSERT OR REPLACE INTO symbol_vectors (norm_hash, model_id, dims, scale, vector_blob)
                 VALUES (?, ?, ?, ?, ?)",
            )?;
            for (norm_hash, qv) in vectors {
                let nh_bytes = encode_hex_or_raw(norm_hash);
                let vec_bytes: Vec<u8> = qv.data.iter().map(|&v| v as u8).collect();
                ins_vec.execute((
                    &nh_bytes,
                    model_id,
                    dims as i64,
                    qv.scale as f64,
                    &vec_bytes,
                ))?;
            }
        }
        tx.commit()?;
        Ok(())
    }

    /// Look up a cached `i8`-quantized query vector keyed by `(query_hash, model_id, dims)`.
    pub fn get_query_vector(
        &self,
        query_hash: &[u8],
        model_id: &str,
        dims: Option<usize>,
    ) -> Result<Option<(usize, QuantizedVec)>> {
        if let Some(d) = dims {
            let mut stmt = self.conn.prepare_cached(
                "SELECT dims, scale, vector_blob
                 FROM query_vectors
                 WHERE query_hash = ? AND model_id = ? AND dims = ?
                 LIMIT 1",
            )?;
            let mut rows = stmt.query((query_hash, model_id, d as i64))?;
            if let Some(row) = rows.next()? {
                let row_dims = row.get::<_, i64>(0)? as usize;
                let scale = row.get::<_, f64>(1)? as f32;
                let raw: Vec<u8> = row.get(2)?;
                let data: Vec<i8> = raw.into_iter().map(|b| b as i8).collect();
                return Ok(Some((row_dims, QuantizedVec { scale, data })));
            }
            return Ok(None);
        }

        let mut stmt = self.conn.prepare_cached(
            "SELECT dims, scale, vector_blob
             FROM query_vectors
             WHERE query_hash = ? AND model_id = ?
             LIMIT 1",
        )?;
        let mut rows = stmt.query((query_hash, model_id))?;
        if let Some(row) = rows.next()? {
            let row_dims = row.get::<_, i64>(0)? as usize;
            let scale = row.get::<_, f64>(1)? as f32;
            let raw: Vec<u8> = row.get(2)?;
            let data: Vec<i8> = raw.into_iter().map(|b| b as i8).collect();
            return Ok(Some((row_dims, QuantizedVec { scale, data })));
        }
        Ok(None)
    }

    /// Persist an `i8`-quantized query vector keyed by `(query_hash, model_id, dims)`.
    pub fn put_query_vector(
        &mut self,
        query_hash: &[u8],
        model_id: &str,
        dims: usize,
        qv: &QuantizedVec,
    ) -> Result<()> {
        let vec_bytes: Vec<u8> = qv.data.iter().map(|&v| v as u8).collect();
        self.conn.execute(
            "INSERT OR REPLACE INTO query_vectors (query_hash, model_id, dims, scale, vector_blob)
             VALUES (?, ?, ?, ?, ?)",
            (query_hash, model_id, dims as i64, qv.scale as f64, &vec_bytes),
        )?;
        Ok(())
    }

    /// Execute a read-only SQL query against `db_path` with an attached `TEMP.rev_files(path, blob_oid, language)`
    /// populated from `rev_files` `(path, oid_hex, language)`.
    pub fn execute_readonly_raw_sql(
        db_path: &Path,
        rev_files: &[(String, String, &'static str)],
        sql: &str,
    ) -> Result<RawQueryResult> {
        if !db_path.exists() {
            return Err(anyhow!(
                "lattice index not found at {}; run `lat init` or `lat index` first",
                db_path.display()
            ));
        }

        let trimmed = sql.trim();
        if trimmed.is_empty() {
            return Err(anyhow!("raw SQL query cannot be empty"));
        }
        let upper = trimmed.to_ascii_uppercase();
        if upper.starts_with("PRAGMA") && trimmed.contains('=') {
            return Err(anyhow!(
                "raw SQL query rejected: PRAGMA mutations are disallowed in read-only mode"
            ));
        }

        let t0 = Instant::now();
        let mut conn = Connection::open_with_flags(
            db_path,
            OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX,
        )
        .with_context(|| format!("failed to open SQLite db read-only at {}", db_path.display()))?;

        conn.execute_batch(
            "PRAGMA busy_timeout = 5000;
             PRAGMA temp_store = MEMORY;
             CREATE TEMP TABLE rev_files (
                 path TEXT NOT NULL,
                 blob_oid BLOB NOT NULL,
                 language TEXT NOT NULL
             );",
        )
        .context("failed to initialize TEMP.rev_files on read-only SQLite connection")?;

        {
            let tx = conn.transaction()?;
            {
                let mut ins = tx.prepare_cached(
                    "INSERT INTO temp.rev_files (path, blob_oid, language) VALUES (?, ?, ?)",
                )?;
                for (path, oid_hex, lang) in rev_files {
                    let encoded = encode_hex_or_raw(oid_hex);
                    ins.execute((path.as_str(), encoded, *lang))?;
                }
            }
            tx.commit()?;
        }

        conn.execute_batch(
            "CREATE INDEX temp.idx_rev_files_oid ON rev_files (blob_oid);
             CREATE INDEX temp.idx_rev_files_path ON rev_files (path);
             PRAGMA query_only = ON;",
        )
        .context("failed to finalize TEMP.rev_files indexes and query_only mode")?;

        let mut stmt = conn
            .prepare(trimmed)
            .with_context(|| format!("failed to prepare raw SQL query"))?;

        if !stmt.readonly() {
            return Err(anyhow!(
                "raw SQL query rejected: only read-only SELECT/WITH/EXPLAIN queries are allowed"
            ));
        }

        let columns: Vec<String> = stmt.column_names().into_iter().map(str::to_string).collect();
        let col_count = columns.len();
        let mut rows_out: Vec<Vec<serde_json::Value>> = Vec::new();
        let mut rows = stmt.query([])?;
        while let Some(row) = rows.next()? {
            let mut vals = Vec::with_capacity(col_count);
            for idx in 0..col_count {
                let v = match row.get_ref(idx)? {
                    ValueRef::Null => serde_json::Value::Null,
                    ValueRef::Integer(i) => serde_json::Value::from(i),
                    ValueRef::Real(f) => serde_json::Number::from_f64(f)
                        .map(serde_json::Value::Number)
                        .unwrap_or(serde_json::Value::Null),
                    ValueRef::Text(b) => {
                        serde_json::Value::String(String::from_utf8_lossy(b).into_owned())
                    }
                    ValueRef::Blob(b) => serde_json::Value::String(bytes_to_lower_hex(b)),
                };
                vals.push(v);
            }
            rows_out.push(vals);
        }

        let row_count = rows_out.len();
        let elapsed_ms = (t0.elapsed().as_secs_f64() * 1000.0 * 100.0).round() / 100.0;
        Ok(RawQueryResult {
            columns,
            rows: rows_out,
            row_count,
            elapsed_ms,
        })
    }
}

/// Convert tabular `RawQueryResult` rows into a JSON array of key/value objects.
pub fn rows_as_json_objects(res: &RawQueryResult) -> Vec<serde_json::Value> {
    let mut keys = Vec::with_capacity(res.columns.len());
    let mut seen: HashMap<String, usize> = HashMap::new();
    for col in &res.columns {
        let count = seen.entry(col.clone()).or_insert(0);
        *count += 1;
        if *count == 1 {
            keys.push(col.clone());
        } else {
            keys.push(format!("{col}_{count}"));
        }
    }

    res.rows
        .iter()
        .map(|row| {
            let mut obj = serde_json::Map::with_capacity(keys.len());
            for (k, v) in keys.iter().zip(row.iter()) {
                obj.insert(k.clone(), v.clone());
            }
            serde_json::Value::Object(obj)
        })
        .collect()
}

fn bytes_to_lower_hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

fn column_exists(conn: &Connection, table: &str, column: &str) -> Result<bool> {
    let sql = format!("PRAGMA table_info({table});");
    let mut stmt = conn.prepare(&sql)?;
    let mut rows = stmt.query([])?;
    while let Some(row) = rows.next()? {
        let name: String = row.get(1)?;
        if name == column {
            return Ok(true);
        }
    }
    Ok(false)
}

fn encode_hex_or_raw(s: &str) -> Vec<u8> {
    let bytes = s.as_bytes();
    if (bytes.len() == 40 || bytes.len() == 64) && bytes.iter().all(|b| b.is_ascii_hexdigit()) {
        let mut out = Vec::with_capacity(1 + bytes.len() / 2);
        out.push(1u8);
        for pair in bytes.chunks_exact(2) {
            if let (Some(hi), Some(lo)) = (hex_val(pair[0]), hex_val(pair[1])) {
                out.push((hi << 4) | lo);
            } else {
                let mut raw = Vec::with_capacity(1 + bytes.len());
                raw.push(0u8);
                raw.extend_from_slice(bytes);
                return raw;
            }
        }
        return out;
    }
    let mut raw = Vec::with_capacity(1 + bytes.len());
    raw.push(0u8);
    raw.extend_from_slice(bytes);
    raw
}

fn decode_hex_or_raw(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    match bytes.first() {
        Some(&1u8) => {
            let payload = &bytes[1..];
            let mut out = String::with_capacity(payload.len() * 2);
            for &b in payload {
                out.push(HEX[(b >> 4) as usize] as char);
                out.push(HEX[(b & 0x0f) as usize] as char);
            }
            out
        }
        Some(&0u8) => String::from_utf8_lossy(&bytes[1..]).into_owned(),
        _ => String::from_utf8_lossy(bytes).into_owned(),
    }
}

#[inline]
fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::embed::quantize_f32_to_i8;
    use tempfile::TempDir;

    #[test]
    fn store_auto_migrates_v2_schema_to_v3_and_roundtrips_quantized_vectors() {
        let dir = TempDir::new().unwrap();
        let db_path = dir.path().join("index.db");

        // Create a legacy v0.2 database without `is_test` and with `user_version = 2`
        {
            let conn = Connection::open(&db_path).unwrap();
            conn.execute_batch(
                "CREATE TABLE parsed_blobs (blob_oid BLOB PRIMARY KEY, language TEXT NOT NULL, had_errors INTEGER NOT NULL DEFAULT 0) WITHOUT ROWID;
                 CREATE TABLE blob_symbols (blob_oid BLOB NOT NULL, symbol_name TEXT NOT NULL, kind TEXT NOT NULL, start_line INTEGER NOT NULL, end_line INTEGER NOT NULL, raw_hash BLOB NOT NULL, norm_hash BLOB NOT NULL, PRIMARY KEY (blob_oid, symbol_name, kind, start_line)) WITHOUT ROWID;
                 CREATE TABLE symbol_vectors (norm_hash BLOB NOT NULL, model_id TEXT NOT NULL, dims INTEGER NOT NULL, scale REAL NOT NULL, vector_blob BLOB NOT NULL, PRIMARY KEY (norm_hash, model_id, dims)) WITHOUT ROWID;
                 CREATE TABLE file_imports (blob_oid BLOB NOT NULL, import_target TEXT NOT NULL, PRIMARY KEY (blob_oid, import_target)) WITHOUT ROWID;
                 PRAGMA user_version = 2;",
            )
            .unwrap();
        }

        let mut store = Store::open(&db_path).unwrap();
        let qv = quantize_f32_to_i8(&[0.6_f32, -0.8_f32, 0.0_f32, 0.0_f32]);
        let nh = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef".to_string();
        store
            .put_quantized_vectors_batch("test-model", 4, &[(nh.clone(), qv.clone())])
            .unwrap();

        let keys = store
            .get_vector_key_set(std::slice::from_ref(&nh), "test-model", Some(4))
            .unwrap();
        assert!(keys.contains(&nh));

        let loaded = store
            .get_quantized_vectors(std::slice::from_ref(&nh), "test-model", Some(4))
            .unwrap();
        let (scale, slice) = loaded.get(&nh).expect("vector present after migration");
        assert!((scale - qv.scale).abs() < 1e-6);
        assert_eq!(slice, qv.data.as_slice());

        // Different dims must remain isolated in symbol_vectors
        let loaded_other_dim = store
            .get_quantized_vectors(std::slice::from_ref(&nh), "test-model", Some(8))
            .unwrap();
        assert!(loaded_other_dim.get(&nh).is_none());
    }

    #[test]
    fn store_migrates_v3_non_destructively_to_v4_and_caches_query_vectors() {
        let dir = TempDir::new().unwrap();
        let db_path = dir.path().join("index.db");
        let nh = "abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789".to_string();
        let qv = quantize_f32_to_i8(&[0.5_f32, -0.5_f32, 0.5_f32, -0.5_f32]);

        // Seed a v3 DB with existing symbol_vectors
        {
            let conn = Connection::open(&db_path).unwrap();
            conn.execute_batch(
                "CREATE TABLE parsed_blobs (blob_oid BLOB PRIMARY KEY, language TEXT NOT NULL, had_errors INTEGER NOT NULL DEFAULT 0) WITHOUT ROWID;
                 CREATE TABLE blob_symbols (blob_oid BLOB NOT NULL, symbol_name TEXT NOT NULL, kind TEXT NOT NULL, start_line INTEGER NOT NULL, end_line INTEGER NOT NULL, raw_hash BLOB NOT NULL, norm_hash BLOB NOT NULL, is_test INTEGER NOT NULL DEFAULT 0, PRIMARY KEY (blob_oid, symbol_name, kind, start_line)) WITHOUT ROWID;
                 CREATE TABLE symbol_vectors (norm_hash BLOB NOT NULL, model_id TEXT NOT NULL, dims INTEGER NOT NULL, scale REAL NOT NULL, vector_blob BLOB NOT NULL, PRIMARY KEY (norm_hash, model_id, dims)) WITHOUT ROWID;
                 CREATE TABLE file_imports (blob_oid BLOB NOT NULL, import_target TEXT NOT NULL, PRIMARY KEY (blob_oid, import_target)) WITHOUT ROWID;
                 PRAGMA user_version = 3;",
            )
            .unwrap();
            let vec_bytes: Vec<u8> = qv.data.iter().map(|&v| v as u8).collect();
            conn.execute(
                "INSERT INTO symbol_vectors (norm_hash, model_id, dims, scale, vector_blob) VALUES (?, ?, ?, ?, ?)",
                (&encode_hex_or_raw(&nh), "v3-model", 4i64, qv.scale as f64, &vec_bytes),
            )
            .unwrap();
        }

        let mut store = Store::open(&db_path).unwrap();
        let preserved = store
            .get_quantized_vectors(std::slice::from_ref(&nh), "v3-model", Some(4))
            .unwrap();
        assert!(preserved.get(&nh).is_some(), "v3 symbol_vectors must survive v4 upgrade");

        let qh = blake3::hash(b"auth token handler");
        assert!(store.get_query_vector(qh.as_bytes(), "v3-model", Some(4)).unwrap().is_none());
        store.put_query_vector(qh.as_bytes(), "v3-model", 4, &qv).unwrap();
        let (cached_dims, cached_qv) = store
            .get_query_vector(qh.as_bytes(), "v3-model", Some(4))
            .unwrap()
            .expect("query vector should be cached");
        assert_eq!(cached_dims, 4);
        assert_eq!(cached_qv.data, qv.data);
    }

    #[test]
    fn store_migrates_v4_non_destructively_to_v5_and_persists_blob_edges() {
        let dir = TempDir::new().unwrap();
        let db_path = dir.path().join("index.db");
        let nh = "1111111111111111111111111111111111111111111111111111111111111111".to_string();
        let oid = "2222222222222222222222222222222222222222".to_string();
        let qv = quantize_f32_to_i8(&[0.5_f32, 0.5_f32, -0.5_f32, 0.5_f32]);
        let qh = blake3::hash(b"blast query");

        {
            let conn = Connection::open(&db_path).unwrap();
            conn.execute_batch(
                "CREATE TABLE parsed_blobs (blob_oid BLOB PRIMARY KEY, language TEXT NOT NULL, had_errors INTEGER NOT NULL DEFAULT 0) WITHOUT ROWID;
                 CREATE TABLE blob_symbols (blob_oid BLOB NOT NULL, symbol_name TEXT NOT NULL, kind TEXT NOT NULL, start_line INTEGER NOT NULL, end_line INTEGER NOT NULL, raw_hash BLOB NOT NULL, norm_hash BLOB NOT NULL, is_test INTEGER NOT NULL DEFAULT 0, PRIMARY KEY (blob_oid, symbol_name, kind, start_line)) WITHOUT ROWID;
                 CREATE TABLE symbol_vectors (norm_hash BLOB NOT NULL, model_id TEXT NOT NULL, dims INTEGER NOT NULL, scale REAL NOT NULL, vector_blob BLOB NOT NULL, PRIMARY KEY (norm_hash, model_id, dims)) WITHOUT ROWID;
                 CREATE TABLE query_vectors (query_hash BLOB NOT NULL, model_id TEXT NOT NULL, dims INTEGER NOT NULL, scale REAL NOT NULL, vector_blob BLOB NOT NULL, PRIMARY KEY (query_hash, model_id, dims)) WITHOUT ROWID;
                 CREATE TABLE file_imports (blob_oid BLOB NOT NULL, import_target TEXT NOT NULL, PRIMARY KEY (blob_oid, import_target)) WITHOUT ROWID;
                 PRAGMA user_version = 4;",
            )
            .unwrap();
            let vec_bytes: Vec<u8> = qv.data.iter().map(|&v| v as u8).collect();
            conn.execute(
                "INSERT INTO parsed_blobs (blob_oid, language, had_errors) VALUES (?, ?, 0)",
                (&encode_hex_or_raw(&oid), "rust"),
            )
            .unwrap();
            conn.execute(
                "INSERT INTO symbol_vectors (norm_hash, model_id, dims, scale, vector_blob) VALUES (?, ?, ?, ?, ?)",
                (&encode_hex_or_raw(&nh), "v4-model", 4i64, qv.scale as f64, &vec_bytes),
            )
            .unwrap();
            conn.execute(
                "INSERT INTO query_vectors (query_hash, model_id, dims, scale, vector_blob) VALUES (?, ?, ?, ?, ?)",
                (qh.as_bytes().as_slice(), "v4-model", 4i64, qv.scale as f64, &vec_bytes),
            )
            .unwrap();
        }

        let mut store = Store::open(&db_path).unwrap();
        let ver: i64 = store
            .conn
            .query_row("PRAGMA user_version;", [], |r| r.get(0))
            .unwrap();
        assert_eq!(ver, 5);

        assert!(
            store
                .get_parsed_blob_set(std::slice::from_ref(&oid))
                .unwrap()
                .contains(&oid)
        );
        assert!(
            store
                .get_quantized_vectors(std::slice::from_ref(&nh), "v4-model", Some(4))
                .unwrap()
                .get(&nh)
                .is_some(),
            "v4 symbol_vectors must survive v5 upgrade"
        );
        assert!(
            store
                .get_query_vector(qh.as_bytes(), "v4-model", Some(4))
                .unwrap()
                .is_some(),
            "v4 query_vectors must survive v5 upgrade"
        );

        assert!(
            store
                .get_edge_indexed_blob_set(std::slice::from_ref(&oid))
                .unwrap()
                .is_empty()
        );
        store
            .put_blob_edges_batch(&[(
                oid.clone(),
                vec![ExtractedEdge {
                    src_symbol: "caller_fn".to_string(),
                    src_start_line: 10,
                    dst_symbol: "target_fn".to_string(),
                    edge_kind: "calls".to_string(),
                    confidence: 1.0,
                }],
            )])
            .unwrap();
        let mut allowed = HashSet::new();
        allowed.insert(oid.clone());
        let dst_hits = store
            .get_edges_by_dst(&["target_fn".to_string()], &allowed)
            .unwrap();
        assert_eq!(dst_hits.len(), 1);
        assert_eq!(dst_hits[0].src_symbol, "caller_fn");
        let src_hits = store
            .get_edges_by_src(&[(oid.clone(), "caller_fn".to_string())])
            .unwrap();
        assert_eq!(src_hits.len(), 1);
        assert_eq!(src_hits[0].dst_symbol, "target_fn");
    }
}
