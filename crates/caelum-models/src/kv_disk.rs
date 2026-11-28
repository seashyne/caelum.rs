//! Optional on-disk KV prefix cache (`CKV1`).
//!
//! Saves the KV state for a prompt prefix so a later run can skip prefilling it.
//! Files are self-describing (architecture, precision, shapes, token prefix) and
//! carry an FNV-1a checksum, so a stale or foreign file is rejected instead of
//! silently corrupting attention.

use crate::cache::{KvCache, KvPrecision};
use caelum_core::{CaelumError, Result};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::SystemTime;

/// Magic + version of the on-disk format.
const MAGIC: &[u8; 4] = b"CKV1";
const VERSION: u32 = 1;
const HEADER_LEN: usize = 48;

/// Prefixes shorter than this are not worth a file (prefill is cheap).
pub const MIN_PREFIX_TOKENS: usize = 64;
/// Default disk budget for the cache directory.
pub const DEFAULT_MAX_BYTES: u64 = 256 * 1024 * 1024;

/// A directory of `CKV1` prefix files for one model architecture.
pub struct KvDiskCache {
    dir: PathBuf,
    arch: String,
    max_bytes: u64,
}

impl KvDiskCache {
    pub fn new(dir: impl Into<PathBuf>, arch: impl Into<String>) -> Self {
        Self {
            dir: dir.into(),
            arch: arch.into(),
            max_bytes: DEFAULT_MAX_BYTES,
        }
    }

    pub fn with_max_bytes(mut self, max_bytes: u64) -> Self {
        self.max_bytes = max_bytes;
        self
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// Identifies this model shape; a file is only reused when it matches.
    fn fingerprint(&self, cache: &KvCache) -> u64 {
        let mut h = Fnv::new();
        h.write(self.arch.as_bytes());
        h.write(&(cache.num_layers as u64).to_le_bytes());
        h.write(&(cache.max_seq_len as u64).to_le_bytes());
        h.write(&(cache.num_kv_heads as u64).to_le_bytes());
        h.write(&(cache.head_dim as u64).to_le_bytes());
        h.write(&[precision_tag(cache.precision)]);
        h.finish()
    }

    /// Writes `cache`'s prefix of `tokens` to disk, pruning to the byte budget.
    pub fn save(&self, cache: &mut KvCache, tokens: &[u32]) -> Result<PathBuf> {
        if tokens.len() < MIN_PREFIX_TOKENS {
            return Err(CaelumError::Runtime(format!(
                "kv prefix of {} tokens is below the {MIN_PREFIX_TOKENS}-token minimum",
                tokens.len()
            )));
        }
        if tokens.len() > cache.max_seq_len {
            return Err(CaelumError::Runtime(
                "kv prefix does not fit the KV cache".into(),
            ));
        }
        fs::create_dir_all(&self.dir)
            .map_err(|e| CaelumError::Runtime(format!("kv cache dir: {e}")))?;

        let payload = cache.export_prefix(tokens.len());
        let fingerprint = self.fingerprint(cache);

        let mut buf = Vec::with_capacity(HEADER_LEN + tokens.len() * 4 + payload.len() + 8);
        buf.extend_from_slice(MAGIC);
        buf.extend_from_slice(&VERSION.to_le_bytes());
        buf.push(precision_tag(cache.precision));
        buf.extend_from_slice(&[0, 0, 0]);
        buf.extend_from_slice(&(cache.num_layers as u32).to_le_bytes());
        buf.extend_from_slice(&(cache.max_seq_len as u32).to_le_bytes());
        buf.extend_from_slice(&(cache.num_kv_heads as u32).to_le_bytes());
        buf.extend_from_slice(&(cache.head_dim as u32).to_le_bytes());
        buf.extend_from_slice(&(tokens.len() as u32).to_le_bytes());
        buf.extend_from_slice(&fingerprint.to_le_bytes());
        buf.extend_from_slice(&(payload.len() as u64).to_le_bytes());
        for &t in tokens {
            buf.extend_from_slice(&t.to_le_bytes());
        }
        buf.extend_from_slice(&payload);

        let mut checksum = Fnv::new();
        checksum.write(&buf);
        buf.extend_from_slice(&checksum.finish().to_le_bytes());

        let path = self
            .dir
            .join(format!("ckv-{fingerprint:016x}-{:016x}.ckv", token_hash(tokens)));
        let tmp = path.with_extension("ckv.tmp");
        fs::write(&tmp, &buf).map_err(|e| CaelumError::Runtime(format!("kv cache write: {e}")))?;
        fs::rename(&tmp, &path).map_err(|e| CaelumError::Runtime(format!("kv cache rename: {e}")))?;
        self.prune();
        Ok(path)
    }

    /// Finds the longest cached prefix of `tokens` that belongs to this model.
    /// Returns `(prefix_len, payload)`.
    pub fn find(&self, cache: &KvCache, tokens: &[u32]) -> Option<(usize, Vec<u8>)> {
        let fingerprint = self.fingerprint(cache);
        let entries = fs::read_dir(&self.dir).ok()?;
        let mut best: Option<(usize, Vec<u8>)> = None;
        for entry in entries.flatten() {
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()) != Some("ckv") {
                continue;
            }
            let Ok(bytes) = fs::read(&path) else { continue };
            let Some(file) = parse_header(&bytes) else { continue };
            if file.fingerprint != fingerprint
                || file.precision != cache.precision
                || file.prefix_len == 0
                || file.prefix_len > tokens.len()
                || file.tokens != tokens[..file.prefix_len]
            {
                continue;
            }
            if best.as_ref().is_some_and(|(n, _)| *n >= file.prefix_len) {
                continue;
            }
            if let Some(payload) = file.payload(&bytes) {
                best = Some((file.prefix_len, payload.to_vec()));
            }
        }
        best
    }

    /// Deletes the oldest files until the directory fits `max_bytes`.
    fn prune(&self) {
        let Ok(entries) = fs::read_dir(&self.dir) else {
            return;
        };
        let mut files: Vec<(SystemTime, u64, PathBuf)> = Vec::new();
        let mut total = 0u64;
        for entry in entries.flatten() {
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()) != Some("ckv") {
                continue;
            }
            let Ok(meta) = entry.metadata() else { continue };
            total += meta.len();
            files.push((
                meta.modified().unwrap_or(SystemTime::UNIX_EPOCH),
                meta.len(),
                path,
            ));
        }
        if total <= self.max_bytes {
            return;
        }
        files.sort_by_key(|(t, _, _)| *t);
        for (_, len, path) in files {
            if total <= self.max_bytes {
                break;
            }
            if fs::remove_file(&path).is_ok() {
                total = total.saturating_sub(len);
            }
        }
    }
}

fn precision_tag(p: KvPrecision) -> u8 {
    match p {
        KvPrecision::F32 => 0,
        KvPrecision::Q8_0 => 1,
        KvPrecision::Q4_0 => 2,
    }
}

fn precision_from_tag(tag: u8) -> Option<KvPrecision> {
    match tag {
        0 => Some(KvPrecision::F32),
        1 => Some(KvPrecision::Q8_0),
        2 => Some(KvPrecision::Q4_0),
        _ => None,
    }
}

struct Header {
    precision: KvPrecision,
    prefix_len: usize,
    fingerprint: u64,
    payload_len: usize,
    tokens: Vec<u32>,
}

impl Header {
    fn payload<'a>(&self, bytes: &'a [u8]) -> Option<&'a [u8]> {
        let start = HEADER_LEN + self.prefix_len * 4;
        bytes.get(start..start + self.payload_len)
    }
}

fn read_u32(bytes: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_le_bytes(bytes.get(at..at + 4)?.try_into().ok()?))
}

fn read_u64(bytes: &[u8], at: usize) -> Option<u64> {
    Some(u64::from_le_bytes(bytes.get(at..at + 8)?.try_into().ok()?))
}

fn parse_header(bytes: &[u8]) -> Option<Header> {
    if bytes.len() < HEADER_LEN + 8 || bytes.get(..4)? != MAGIC {
        return None;
    }
    if read_u32(bytes, 4)? != VERSION {
        return None;
    }
    let precision = precision_from_tag(*bytes.get(8)?)?;
    let prefix_len = read_u32(bytes, 28)? as usize;
    let fingerprint = read_u64(bytes, 32)?;
    let payload_len = read_u64(bytes, 40)? as usize;
    let token_bytes = bytes.get(HEADER_LEN..HEADER_LEN + prefix_len * 4)?;
    let tokens = token_bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes(*c))
        .collect();
    let header = Header {
        precision,
        prefix_len,
        fingerprint,
        payload_len,
        tokens,
    };
    // Verify the trailing checksum before trusting any payload.
    let body_end = HEADER_LEN + prefix_len * 4 + payload_len;
    let stored = read_u64(bytes, body_end)?;
    let mut h = Fnv::new();
    h.write(bytes.get(..body_end)?);
    if h.finish() != stored {
        return None;
    }
    Some(header)
}

fn token_hash(tokens: &[u32]) -> u64 {
    let mut h = Fnv::new();
    for &t in tokens {
        h.write(&t.to_le_bytes());
    }
    h.finish()
}

/// FNV-1a 64-bit.
struct Fnv(u64);

impl Fnv {
    fn new() -> Self {
        Self(0xcbf2_9ce4_8422_2325)
    }

    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 ^= b as u64;
            self.0 = self.0.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }

    fn finish(&self) -> u64 {
        self.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn toy_cache(precision: KvPrecision) -> KvCache {
        let mut c = KvCache::new(2, 128, 2, 32, precision);
        for layer in 0..2 {
            for pos in 0..MIN_PREFIX_TOKENS {
                let k: Vec<f32> = (0..64).map(|i| (layer * 100 + pos * 7 + i) as f32 * 0.01).collect();
                let v: Vec<f32> = (0..64).map(|i| 1.0 - (pos * 3 + i) as f32 * 0.001).collect();
                c.store(layer, pos, &k, &v);
            }
        }
        c
    }

    fn temp_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "caelum-kvdisk-{tag}-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        let _ = fs::remove_dir_all(&dir);
        dir
    }

    #[test]
    fn test_roundtrip_all_precisions() {
        for precision in [KvPrecision::F32, KvPrecision::Q8_0, KvPrecision::Q4_0] {
            let dir = temp_dir("roundtrip");
            let disk = KvDiskCache::new(&dir, "qwen2");
            let mut src = toy_cache(precision);
            let tokens: Vec<u32> = (0..MIN_PREFIX_TOKENS as u32).collect();
            let path = disk.save(&mut src, &tokens).unwrap();
            assert!(path.exists());

            let (len, payload) = disk.find(&src, &tokens).expect("cache hit");
            assert_eq!(len, tokens.len());
            let mut dst = KvCache::new(2, 128, 2, 32, precision);
            dst.import_prefix(len, &payload).unwrap();
            assert_eq!(dst.export_prefix(len), src.export_prefix(len));
            let _ = fs::remove_dir_all(&dir);
        }
    }

    #[test]
    fn test_find_rejects_wrong_model_and_truncated_file() {
        let dir = temp_dir("reject");
        let mut src = toy_cache(KvPrecision::F32);
        let tokens: Vec<u32> = (0..MIN_PREFIX_TOKENS as u32).collect();
        let disk = KvDiskCache::new(&dir, "qwen2");
        let path = disk.save(&mut src, &tokens).unwrap();

        // Different architecture fingerprint => miss.
        let other = KvDiskCache::new(&dir, "llama");
        assert!(other.find(&src, &tokens).is_none());

        // Corrupted checksum => miss.
        let mut bytes = fs::read(&path).unwrap();
        let last = bytes.len() - 1;
        bytes[last] ^= 0xff;
        fs::write(&path, &bytes).unwrap();
        assert!(disk.find(&src, &tokens).is_none());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_find_returns_longest_matching_prefix() {
        let dir = temp_dir("longest");
        let disk = KvDiskCache::new(&dir, "qwen2");
        let mut cache = toy_cache(KvPrecision::F32);
        let long: Vec<u32> = (0..MIN_PREFIX_TOKENS as u32 + 16).collect();
        let short: Vec<u32> = long[..MIN_PREFIX_TOKENS].to_vec();
        disk.save(&mut cache, &short).unwrap();
        disk.save(&mut cache, &long).unwrap();
        let mut extended = long.clone();
        extended.extend_from_slice(&[9, 9, 9]);
        let (len, _) = disk.find(&cache, &extended).expect("hit");
        assert_eq!(len, long.len());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_short_prefix_is_not_saved() {
        let dir = temp_dir("short");
        let disk = KvDiskCache::new(&dir, "qwen2");
        let mut cache = toy_cache(KvPrecision::F32);
        let tokens: Vec<u32> = (0..MIN_PREFIX_TOKENS as u32 - 1).collect();
        assert!(disk.save(&mut cache, &tokens).is_err());
    }
}
