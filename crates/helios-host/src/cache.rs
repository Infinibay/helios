//! Pure-Rust BLAKE3 hashing and two-layer Cross-VM Content-Addressed Shader & Pipeline
//! Cache (`SpirvCas` + `PipelineCas`, Spec 03 §4).
//!
//! Security invariants:
//! - Guest-supplied `VkPipelineCacheCreateInfo::pInitialData` is **NEVER** passed to the
//!   host Vulkan driver.
//! - Every SPIR-V upload is validated (magic `0x07230203`, multiple-of-4 length, size cap,
//!   header sanity) and re-hashed with BLAKE3 on the host (rejecting forged claimed hashes).
//! - On-disk cache blobs carry an 80-byte `HeliosCacheBlobHeader` (`b"HLPC"`) partitioned by
//!   hardware/driver/robustness fingerprint and verified via BLAKE3 on load.

use helios_proto::events::{HeliosCacheBlobHeader, HELIOS_CACHE_BLOB_ABI, HELIOS_CACHE_BLOB_MAGIC};
use parking_lot::RwLock;
use std::collections::{HashMap, VecDeque};
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

static TMP_FILE_COUNTER: AtomicU64 = AtomicU64::new(0);

pub const SPIRV_MAGIC: u32 = 0x0723_0203;
pub const MAX_SPIRV_BYTES: usize = 16 * 1024 * 1024; // 16 MiB (Spec 03 §4.1)

// ---------------------------------------------------------------------------
// 1. Standard Pure-Rust BLAKE3 (RFC/Official Spec, `#![forbid(unsafe_code)]`-clean)
// ---------------------------------------------------------------------------

const BLAKE3_IV: [u32; 8] = [
    0x6A09_E667,
    0xBB67_AE85,
    0x3C6E_F372,
    0xA54F_F53A,
    0x510E_527F,
    0x9B05_688C,
    0x1F83_D9AB,
    0x5BE0_CD19,
];

const MSG_PERMUTATION: [usize; 16] = [2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8];

const CHUNK_START: u32 = 1 << 0;
const CHUNK_END: u32 = 1 << 1;
const PARENT: u32 = 1 << 2;
const ROOT: u32 = 1 << 3;
const CHUNK_LEN: usize = 1024;
const BLOCK_LEN: usize = 64;

#[inline]
fn g(state: &mut [u32; 16], a: usize, b: usize, c: usize, d: usize, mx: u32, my: u32) {
    state[a] = state[a].wrapping_add(state[b]).wrapping_add(mx);
    state[d] = (state[d] ^ state[a]).rotate_right(16);
    state[c] = state[c].wrapping_add(state[d]);
    state[b] = (state[b] ^ state[c]).rotate_right(12);
    state[a] = state[a].wrapping_add(state[b]).wrapping_add(my);
    state[d] = (state[d] ^ state[a]).rotate_right(8);
    state[c] = state[c].wrapping_add(state[d]);
    state[b] = (state[b] ^ state[c]).rotate_right(7);
}

fn round(state: &mut [u32; 16], m: &[u32; 16]) {
    g(state, 0, 4, 8, 12, m[0], m[1]);
    g(state, 1, 5, 9, 13, m[2], m[3]);
    g(state, 2, 6, 10, 14, m[4], m[5]);
    g(state, 3, 7, 11, 15, m[6], m[7]);
    g(state, 0, 5, 10, 15, m[8], m[9]);
    g(state, 1, 6, 11, 12, m[10], m[11]);
    g(state, 2, 7, 8, 13, m[12], m[13]);
    g(state, 3, 4, 9, 14, m[14], m[15]);
}

fn permute(m: &mut [u32; 16]) {
    let mut permuted = [0u32; 16];
    for i in 0..16 {
        permuted[i] = m[MSG_PERMUTATION[i]];
    }
    *m = permuted;
}

fn compress(
    cv: &[u32; 8],
    block_words: &[u32; 16],
    counter: u64,
    block_len: u32,
    flags: u32,
) -> [u32; 16] {
    let mut state = [
        cv[0],
        cv[1],
        cv[2],
        cv[3],
        cv[4],
        cv[5],
        cv[6],
        cv[7],
        BLAKE3_IV[0],
        BLAKE3_IV[1],
        BLAKE3_IV[2],
        BLAKE3_IV[3],
        counter as u32,
        (counter >> 32) as u32,
        block_len,
        flags,
    ];
    let mut m = *block_words;
    for r in 0..7 {
        round(&mut state, &m);
        if r != 6 {
            permute(&mut m);
        }
    }
    for i in 0..8 {
        state[i] ^= state[i + 8];
        state[i + 8] ^= cv[i];
    }
    state
}

#[inline]
fn first_8_words(out: [u32; 16]) -> [u32; 8] {
    [
        out[0], out[1], out[2], out[3], out[4], out[5], out[6], out[7],
    ]
}

fn words_from_le_bytes(block: &[u8; 64]) -> [u32; 16] {
    let mut words = [0u32; 16];
    let (chunks, _) = block.as_chunks::<4>();
    for (i, chunk) in chunks.iter().enumerate() {
        words[i] = u32::from_le_bytes(*chunk);
    }
    words
}

struct Output {
    input_cv: [u32; 8],
    block_words: [u32; 16],
    counter: u64,
    block_len: u32,
    flags: u32,
}

impl Output {
    fn chaining_value(&self) -> [u32; 8] {
        first_8_words(compress(
            &self.input_cv,
            &self.block_words,
            self.counter,
            self.block_len,
            self.flags,
        ))
    }

    fn root_hash(&self) -> [u8; 32] {
        let words = first_8_words(compress(
            &self.input_cv,
            &self.block_words,
            0,
            self.block_len,
            self.flags | ROOT,
        ));
        let mut out = [0u8; 32];
        for (i, w) in words.iter().enumerate() {
            out[i * 4..(i + 1) * 4].copy_from_slice(&w.to_le_bytes());
        }
        out
    }
}

fn parent_output(left: [u32; 8], right: [u32; 8]) -> Output {
    let mut block_words = [0u32; 16];
    block_words[..8].copy_from_slice(&left);
    block_words[8..].copy_from_slice(&right);
    Output {
        input_cv: BLAKE3_IV,
        block_words,
        counter: 0,
        block_len: BLOCK_LEN as u32,
        flags: PARENT,
    }
}

fn chunk_output(chunk: &[u8], chunk_counter: u64) -> Output {
    let mut cv = BLAKE3_IV;
    if chunk.is_empty() {
        return Output {
            input_cv: cv,
            block_words: [0u32; 16],
            counter: chunk_counter,
            block_len: 0,
            flags: CHUNK_START | CHUNK_END,
        };
    }
    let mut pos = 0usize;
    let mut blocks_compressed = 0u32;
    while chunk.len() - pos > BLOCK_LEN {
        let mut blk = [0u8; BLOCK_LEN];
        blk.copy_from_slice(&chunk[pos..pos + BLOCK_LEN]);
        let flags = if blocks_compressed == 0 {
            CHUNK_START
        } else {
            0
        };
        cv = first_8_words(compress(
            &cv,
            &words_from_le_bytes(&blk),
            chunk_counter,
            BLOCK_LEN as u32,
            flags,
        ));
        pos += BLOCK_LEN;
        blocks_compressed += 1;
    }
    let rem = &chunk[pos..];
    let mut last_blk = [0u8; BLOCK_LEN];
    last_blk[..rem.len()].copy_from_slice(rem);
    let flags = CHUNK_END
        | if blocks_compressed == 0 {
            CHUNK_START
        } else {
            0
        };
    Output {
        input_cv: cv,
        block_words: words_from_le_bytes(&last_blk),
        counter: chunk_counter,
        block_len: rem.len() as u32,
        flags,
    }
}

/// Computes the standard 256-bit BLAKE3 digest of `input`.
pub fn blake3_hash(input: &[u8]) -> [u8; 32] {
    if input.len() <= CHUNK_LEN {
        return chunk_output(input, 0).root_hash();
    }
    let mut cv_stack: Vec<[u32; 8]> = Vec::with_capacity(54);
    let mut chunk_counter = 0u64;
    let mut pos = 0usize;
    while input.len() - pos > CHUNK_LEN {
        let mut cv = chunk_output(&input[pos..pos + CHUNK_LEN], chunk_counter).chaining_value();
        let mut total_chunks = chunk_counter + 1;
        while total_chunks & 1 == 0 {
            let left = cv_stack.pop().expect("balanced blake3 tree");
            cv = parent_output(left, cv).chaining_value();
            total_chunks >>= 1;
        }
        cv_stack.push(cv);
        chunk_counter += 1;
        pos += CHUNK_LEN;
    }
    let mut out = chunk_output(&input[pos..], chunk_counter);
    while let Some(left) = cv_stack.pop() {
        out = parent_output(left, out.chaining_value());
    }
    out.root_hash()
}

// ---------------------------------------------------------------------------
// 2. Layer 1: SPIR-V Content-Addressed Store (`SpirvCas`)
// ---------------------------------------------------------------------------

#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum SpirvValidationError {
    #[error("empty or unaligned SPIR-V payload ({0} bytes)")]
    InvalidLength(usize),
    #[error("SPIR-V exceeds 16 MiB cap ({0} bytes)")]
    TooLarge(usize),
    #[error("invalid SPIR-V magic 0x{0:08x} (expected 0x07230203)")]
    BadMagic(u32),
    #[error("unsupported SPIR-V version 0x{0:08x}")]
    UnsupportedVersion(u32),
    #[error("invalid SPIR-V bound or reserved header word")]
    InvalidHeader,
    #[error("claimed BLAKE3 hash does not match actual SPIR-V bytecode")]
    HashMismatch,
    #[error("SPIR-V hash not found in cache")]
    NotCached,
}

/// Validates structural SPIR-V header invariants before passing bytecode to the host GPU driver.
pub fn validate_spirv_bytes(bytes: &[u8]) -> Result<Vec<u32>, SpirvValidationError> {
    // Minimum valid SPIR-V header is 5 words (20 bytes).
    if bytes.len() < 20 || !bytes.len().is_multiple_of(4) {
        return Err(SpirvValidationError::InvalidLength(bytes.len()));
    }
    if bytes.len() > MAX_SPIRV_BYTES {
        return Err(SpirvValidationError::TooLarge(bytes.len()));
    }
    let mut words = Vec::with_capacity(bytes.len() / 4);
    let (chunks, _) = bytes.as_chunks::<4>();
    for chunk in chunks {
        words.push(u32::from_le_bytes(*chunk));
    }
    if words[0] != SPIRV_MAGIC {
        return Err(SpirvValidationError::BadMagic(words[0]));
    }
    let major = (words[1] >> 16) & 0xFF;
    let minor = (words[1] >> 8) & 0xFF;
    if major != 1 || minor > 6 {
        return Err(SpirvValidationError::UnsupportedVersion(words[1]));
    }
    // words[3] = ID bound (> 0), words[4] = schema (must be 0 in SPIR-V 1.x).
    if words[3] == 0 || words[4] != 0 {
        return Err(SpirvValidationError::InvalidHeader);
    }
    // Walk instruction word-count framing to guarantee no truncated instruction reaches the driver.
    let mut idx = 5usize;
    while idx < words.len() {
        let word_count = (words[idx] >> 16) as usize;
        if word_count == 0 || idx + word_count > words.len() {
            return Err(SpirvValidationError::InvalidHeader);
        }
        idx += word_count;
    }
    Ok(words)
}

pub struct ValidatedSpirv {
    pub blake3_hash: [u8; 32],
    pub words: Vec<u32>,
}

struct SpirvCasInner {
    max_bytes: usize,
    used_bytes: usize,
    entries: HashMap<[u8; 32], Arc<ValidatedSpirv>>,
    order: VecDeque<[u8; 32]>,
}

/// Cross-VM BLAKE3 content-addressed validated SPIR-V cache.
pub struct SpirvCas {
    inner: RwLock<SpirvCasInner>,
    hits: AtomicU64,
    misses: AtomicU64,
}

impl SpirvCas {
    pub fn new(max_bytes: usize) -> Self {
        Self {
            inner: RwLock::new(SpirvCasInner {
                max_bytes: max_bytes.max(1024 * 1024),
                used_bytes: 0,
                entries: HashMap::new(),
                order: VecDeque::new(),
            }),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
        }
    }

    pub fn get(&self, hash: &[u8; 32]) -> Option<Arc<ValidatedSpirv>> {
        let r = self.inner.read();
        r.entries.get(hash).cloned()
    }

    pub fn stats(&self) -> (usize, u64, u64) {
        let r = self.inner.read();
        (
            r.entries.len(),
            self.hits.load(Ordering::Relaxed),
            self.misses.load(Ordering::Relaxed),
        )
    }

    /// Validates, verifies `claimed_hash` (if non-zero), and caches SPIR-V bytecode.
    pub fn insert_and_validate(
        &self,
        claimed_hash: [u8; 32],
        bytes: &[u8],
    ) -> Result<Arc<ValidatedSpirv>, SpirvValidationError> {
        let actual_hash = blake3_hash(bytes);
        if claimed_hash != [0u8; 32] && claimed_hash != actual_hash {
            return Err(SpirvValidationError::HashMismatch);
        }
        let existing = { self.inner.read().entries.get(&actual_hash).cloned() };
        if let Some(existing) = existing {
            self.hits.fetch_add(1, Ordering::Relaxed);
            return Ok(existing);
        }
        let words = validate_spirv_bytes(bytes)?;
        let byte_len = words.len() * 4;
        let entry = Arc::new(ValidatedSpirv {
            blake3_hash: actual_hash,
            words,
        });
        let mut w = self.inner.write();
        if let Some(existing) = w.entries.get(&actual_hash).cloned() {
            self.hits.fetch_add(1, Ordering::Relaxed);
            return Ok(existing);
        }
        self.misses.fetch_add(1, Ordering::Relaxed);
        while w.used_bytes + byte_len > w.max_bytes {
            let Some(old_key) = w.order.pop_front() else {
                break;
            };
            if let Some(old) = w.entries.remove(&old_key) {
                w.used_bytes = w.used_bytes.saturating_sub(old.words.len() * 4);
            }
        }
        w.used_bytes += byte_len;
        w.entries.insert(actual_hash, Arc::clone(&entry));
        w.order.push_back(actual_hash);
        Ok(entry)
    }
}

// ---------------------------------------------------------------------------
// 3. Layer 2: Hardware-Partitioned Cross-VM `PipelineCas` (`80 B` `HLPC`)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct DriverCachePartition {
    pub vendor_id: u32,
    pub device_id: u32,
    pub driver_version: u32,
    pub pipeline_cache_uuid: [u8; 16],
    pub robustness_mask: u64,
    pub abi_version: u32,
}

impl DriverCachePartition {
    pub fn fingerprint_blake3(&self) -> [u8; 32] {
        let mut buf = Vec::with_capacity(4 + 4 + 4 + 16 + 8 + 4);
        buf.extend_from_slice(&self.vendor_id.to_le_bytes());
        buf.extend_from_slice(&self.device_id.to_le_bytes());
        buf.extend_from_slice(&self.driver_version.to_le_bytes());
        buf.extend_from_slice(&self.pipeline_cache_uuid);
        buf.extend_from_slice(&self.robustness_mask.to_le_bytes());
        buf.extend_from_slice(&self.abi_version.to_le_bytes());
        blake3_hash(&buf)
    }
}

/// Bounded host-side registry of host-driver-generated `vkGetPipelineCacheData` blobs keyed by
/// SHA-256 digest, allowing `vkCreatePipelineCache(pInitialData)` to restore an exact verified
/// host cache blob without ever passing untrusted guest bytes to the host Vulkan driver.
#[derive(Default)]
struct VerifiedGuestBlobCache {
    entries: HashMap<[u8; 32], Vec<u8>>,
    lru: VecDeque<[u8; 32]>,
    total_bytes: usize,
}

const MAX_VERIFIED_GUEST_BLOBS: usize = 32;
const MAX_VERIFIED_GUEST_BLOB_BYTES: usize = 32 * 1024 * 1024;

/// Host-only validated pipeline cache store. Never ingests guest `pInitialData`.
pub struct PipelineCas {
    partition_fingerprint: [u8; 32],
    cache_dir: Option<PathBuf>,
    max_blob_bytes: usize,
    in_memory_blob: RwLock<Vec<u8>>,
    verified_guest_blobs: RwLock<VerifiedGuestBlobCache>,
}

impl PipelineCas {
    pub fn new(
        partition: &DriverCachePartition,
        cache_root: Option<&Path>,
        max_blob_bytes: usize,
    ) -> Self {
        let fp = partition.fingerprint_blake3();
        let cache_dir = cache_root.map(|root| root.join(hex::encode(fp)));
        let initial = cache_dir
            .as_deref()
            .and_then(|d| Self::load_verified_disk_blob(&d.join("merged.hlpc"), fp, max_blob_bytes))
            .unwrap_or_default();
        Self {
            partition_fingerprint: fp,
            cache_dir,
            max_blob_bytes,
            in_memory_blob: RwLock::new(initial),
            verified_guest_blobs: RwLock::new(VerifiedGuestBlobCache::default()),
        }
    }

    pub fn fingerprint(&self) -> [u8; 32] {
        self.partition_fingerprint
    }

    pub fn max_blob_bytes(&self) -> usize {
        self.max_blob_bytes
    }

    /// Returns a verified host-generated initial data blob for creating a read-only host `VkPipelineCache`.
    pub fn read_initial_data(&self) -> Vec<u8> {
        self.in_memory_blob.read().clone()
    }

    /// Registers a host-driver-generated `vkGetPipelineCacheData` blob under its SHA-256 digest
    /// so a subsequent `vkCreatePipelineCache(pInitialData)` with matching digest restores the
    /// exact trusted host-generated cache bytes.
    pub fn register_verified_blob(&self, payload: &[u8]) {
        if payload.is_empty() || payload.len() > MAX_VERIFIED_GUEST_BLOB_BYTES {
            return;
        }
        let digest = helios_proto::sha256_bytes(payload);
        let mut cache = self.verified_guest_blobs.write();
        if cache.entries.contains_key(&digest) {
            return;
        }
        while cache.entries.len() >= MAX_VERIFIED_GUEST_BLOBS
            || cache.total_bytes.saturating_add(payload.len()) > MAX_VERIFIED_GUEST_BLOB_BYTES
        {
            let Some(oldest) = cache.lru.pop_front() else {
                break;
            };
            if let Some(removed) = cache.entries.remove(&oldest) {
                cache.total_bytes = cache.total_bytes.saturating_sub(removed.len());
            }
        }
        cache.total_bytes = cache.total_bytes.saturating_add(payload.len());
        cache.entries.insert(digest, payload.to_vec());
        cache.lru.push_back(digest);
    }

    /// Looks up a previously host-generated pipeline cache blob by its SHA-256 digest.
    pub fn lookup_verified_blob(&self, sha256: &[u8; 32]) -> Option<Vec<u8>> {
        self.verified_guest_blobs.read().entries.get(sha256).cloned()
    }

    /// Atomically persists a host-driver-generated `vkGetPipelineCacheData` blob (`tmp -> fsync -> rename`).
    pub fn store_host_generated_blob(&self, payload: &[u8]) -> std::io::Result<()> {
        if payload.is_empty() || payload.len() > self.max_blob_bytes {
            return Ok(());
        }
        // Skip redundant BLAKE3 hashing, disk write, and synchronous `fsync` when unchanged.
        if self.in_memory_blob.read().as_slice() == payload {
            return Ok(());
        }
        *self.in_memory_blob.write() = payload.to_vec();
        let Some(dir) = &self.cache_dir else {
            return Ok(());
        };
        fs::create_dir_all(dir)?;
        let header = HeliosCacheBlobHeader {
            magic: HELIOS_CACHE_BLOB_MAGIC,
            abi_version: HELIOS_CACHE_BLOB_ABI,
            gpu_fingerprint_blake3: self.partition_fingerprint,
            blob_digest_blake3: blake3_hash(payload),
            payload_len: payload.len() as u64,
        };
        let seq = TMP_FILE_COUNTER.fetch_add(1, Ordering::Relaxed);
        let tmp_path = dir.join(format!("merged.{}.{seq}.tmp", std::process::id()));
        let final_path = dir.join("merged.hlpc");
        {
            let mut f = fs::File::create(&tmp_path)?;
            f.write_all(bytemuck::bytes_of(&header))?;
            f.write_all(payload)?;
            f.sync_all()?;
        }
        fs::rename(&tmp_path, &final_path)?;
        Ok(())
    }

    fn load_verified_disk_blob(
        path: &Path,
        expected_fp: [u8; 32],
        max_blob_bytes: usize,
    ) -> Option<Vec<u8>> {
        let bytes = fs::read(path).ok()?;
        if bytes.len() < core::mem::size_of::<HeliosCacheBlobHeader>() {
            return None;
        }
        let hdr_size = core::mem::size_of::<HeliosCacheBlobHeader>();
        let hdr: HeliosCacheBlobHeader = bytemuck::pod_read_unaligned(&bytes[..hdr_size]);
        if hdr.magic != HELIOS_CACHE_BLOB_MAGIC
            || hdr.abi_version != HELIOS_CACHE_BLOB_ABI
            || hdr.gpu_fingerprint_blake3 != expected_fp
        {
            return None;
        }
        let payload = &bytes[hdr_size..];
        if payload.len() as u64 != hdr.payload_len || payload.len() > max_blob_bytes {
            return None;
        }
        if blake3_hash(payload) != hdr.blob_digest_blake3 {
            return None;
        }
        Some(payload.to_vec())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blake3_matches_official_test_vectors() {
        // Official BLAKE3 test vectors from the BLAKE3 specification.
        assert_eq!(
            hex::encode(blake3_hash(b"")),
            "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262"
        );
        // Official vector for input length 3: [0, 1, 2]
        assert_eq!(
            hex::encode(blake3_hash(&[0u8, 1, 2])),
            "e1be4d7a8ab5560aa4199eea339849ba8e293d55ca0a81006726d184519e647f"
        );
        // Official vectors for 1024 B (1 chunk), 1025 B (2 chunks), 2049 B (3 chunks): [i % 251]
        let input_1024: Vec<u8> = (0..1024).map(|i| (i % 251) as u8).collect();
        assert_eq!(
            hex::encode(blake3_hash(&input_1024)),
            "42214739f095a406f3fc83deb889744ac00df831c10daa55189b5d121c855af7"
        );
        let input_1025: Vec<u8> = (0..1025).map(|i| (i % 251) as u8).collect();
        assert_eq!(
            hex::encode(blake3_hash(&input_1025)),
            "d00278ae47eb27b34faecf67b4fe263f82d5412916c1ffd97c8cb7fb814b8444"
        );
        let input_2049: Vec<u8> = (0..2049).map(|i| (i % 251) as u8).collect();
        assert_eq!(
            hex::encode(blake3_hash(&input_2049)),
            "5f4d72f40d7a5f82b15ca2b2e44b1de3c2ef86c426c95c1af0b6879522563030"
        );
    }

    #[test]
    fn spirv_cas_validates_dedups_and_rejects_forged_hash() {
        let cas = SpirvCas::new(1024 * 1024);
        // Minimal valid SPIR-V header + OpNop (word_count=1, opcode=0).
        let words: [u32; 6] = [SPIRV_MAGIC, 0x0001_0300, 0, 1, 0, 1 << 16];
        let mut bytes = Vec::new();
        for w in words {
            bytes.extend_from_slice(&w.to_le_bytes());
        }
        let digest = blake3_hash(&bytes);

        // Forged hash rejected.
        let mut forged = digest;
        forged[0] ^= 0xFF;
        assert_eq!(
            cas.insert_and_validate(forged, &bytes).err(),
            Some(SpirvValidationError::HashMismatch)
        );

        // First insert is a miss; second is a cache hit.
        let e1 = cas.insert_and_validate(digest, &bytes).unwrap();
        let e2 = cas.insert_and_validate(digest, &bytes).unwrap();
        assert!(Arc::ptr_eq(&e1, &e2));
        assert_eq!(cas.stats(), (1, 1, 1));
    }

    #[test]
    fn pipeline_cas_persists_and_verifies_80_byte_hlpc_header() {
        let part = DriverCachePartition {
            vendor_id: 0x10DE,
            device_id: 0x2231,
            driver_version: 620,
            pipeline_cache_uuid: [7u8; 16],
            robustness_mask: 0x3,
            abi_version: 1,
        };
        let dir = std::env::temp_dir().join(format!("helios-pcas-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);

        let cas1 = PipelineCas::new(&part, Some(&dir), 1024 * 1024);
        cas1.store_host_generated_blob(b"HOST-DRIVER-PIPELINE-BLOB-v1")
            .unwrap();

        // Identical blob must short-circuit without rewriting the on-disk file.
        let blob_path = dir
            .join(hex::encode(part.fingerprint_blake3()))
            .join("merged.hlpc");
        let meta_before = fs::metadata(&blob_path).unwrap();
        cas1.store_host_generated_blob(b"HOST-DRIVER-PIPELINE-BLOB-v1")
            .unwrap();
        let meta_after = fs::metadata(&blob_path).unwrap();
        assert_eq!(meta_before.modified().ok(), meta_after.modified().ok());
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            assert_eq!(meta_before.ino(), meta_after.ino());
        }

        let cas2 = PipelineCas::new(&part, Some(&dir), 1024 * 1024);
        assert_eq!(cas2.read_initial_data(), b"HOST-DRIVER-PIPELINE-BLOB-v1");

        // Corrupt a byte on disk -> rejected cleanly (returns empty blob, never crashes).
        let mut raw = fs::read(&blob_path).unwrap();
        let last = raw.len() - 1;
        raw[last] ^= 0x55;
        fs::write(&blob_path, raw).unwrap();
        let cas3 = PipelineCas::new(&part, Some(&dir), 1024 * 1024);
        assert!(cas3.read_initial_data().is_empty());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn pipeline_cas_verified_guest_blob_lookup_matches_exact_sha256() {
        let part = DriverCachePartition {
            vendor_id: 0x10DE,
            device_id: 0x2231,
            driver_version: 620,
            pipeline_cache_uuid: [9u8; 16],
            robustness_mask: 0x3,
            abi_version: 1,
        };
        let cas = PipelineCas::new(&part, None, 1024 * 1024);
        let blob = b"TRUSTED-HOST-PIPELINE-CACHE-BLOB-V1";
        let digest = helios_proto::sha256_bytes(blob);
        assert!(cas.lookup_verified_blob(&digest).is_none());

        cas.register_verified_blob(blob);
        assert_eq!(
            cas.lookup_verified_blob(&digest).as_deref(),
            Some(blob.as_slice())
        );

        let mut forged = digest;
        forged[0] ^= 0xFF;
        assert!(cas.lookup_verified_blob(&forged).is_none());
    }

    #[test]
    fn spirv_cas_rejects_malformed_bytecode_and_evicts_over_budget() {
        // Tiny budget (64 bytes) forces eviction when inserting 3 distinct 24-byte modules.
        let cas = SpirvCas::new(50);

        // Non-4-byte aligned, too short, bad magic, zero bound, zero-word-count instruction
        for bad in [
            vec![1u8, 2, 3],
            vec![0u8; 16],
            [0xDEADBEEFu32, 0x0001_0300, 0, 1, 0]
                .iter()
                .flat_map(|w| w.to_le_bytes())
                .collect::<Vec<_>>(),
            [SPIRV_MAGIC, 0x0001_0300, 0, 0, 0] // bound == 0
                .iter()
                .flat_map(|w| w.to_le_bytes())
                .collect::<Vec<_>>(),
            [SPIRV_MAGIC, 0x0001_0300, 0, 2, 0, 0] // word_count == 0
                .iter()
                .flat_map(|w| w.to_le_bytes())
                .collect::<Vec<_>>(),
            [SPIRV_MAGIC, 0x0001_0300, 0, 2, 0, 5 << 16] // truncated instruction
                .iter()
                .flat_map(|w| w.to_le_bytes())
                .collect::<Vec<_>>(),
        ] {
            let h = blake3_hash(&bad);
            assert!(cas.insert_and_validate(h, &bad).is_err());
        }

        // Insert 3 distinct valid ~400 KiB shaders into the 1 MiB minimum budget -> oldest evicted.
        let mut hashes = Vec::new();
        for bound in 1u32..=3 {
            let mut words = vec![SPIRV_MAGIC, 0x0001_0300, 0, bound, 0];
            words.resize(100_000, 1 << 16); // 400,000 bytes of OpNop
            let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
            let h = blake3_hash(&bytes);
            cas.insert_and_validate(h, &bytes).unwrap();
            hashes.push(h);
        }
        assert!(cas.get(&hashes[0]).is_none(), "oldest entry should be evicted");
        assert!(cas.get(&hashes[2]).is_some(), "newest entry should remain cached");
    }
}
