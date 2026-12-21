//! Safe 8-byte-aligned reusable byte buffer (`AlignedBuf`, `#![forbid(unsafe_code)]`).

use super::CmdStreamHeader;
use helios_shm::align_up_8;

// ---------------------------------------------------------------------------
// 8-Byte-Aligned Reusable Host/Guest Buffer (`AlignedBuf`, `#![forbid(unsafe_code)]`)
// ---------------------------------------------------------------------------

/// 8-byte-aligned byte buffer backed by `Vec<u64>`, enabling zero-unsafe `bytemuck::try_from_bytes`
/// and `bytemuck::try_cast_slice` without alignment faults.
#[derive(Clone, Debug, Default)]
pub struct AlignedBuf {
    pub(super) words: Vec<u64>,
    byte_len: usize,
}

impl AlignedBuf {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_byte_capacity(bytes: usize) -> Self {
        Self {
            words: Vec::with_capacity(bytes.div_ceil(8)),
            byte_len: 0,
        }
    }

    #[inline]
    pub fn clear(&mut self) {
        self.words.clear();
        self.byte_len = 0;
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.byte_len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.byte_len == 0
    }

    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        let all: &[u8] = bytemuck::cast_slice(&self.words);
        &all[..self.byte_len]
    }

    pub fn copy_from_slice(&mut self, src: &[u8]) {
        self.clear();
        self.extend_from_slice(src);
    }

    pub fn extend_from_slice(&mut self, src: &[u8]) {
        if src.is_empty() {
            return;
        }
        let new_len = self.byte_len + src.len();
        let needed_words = new_len.div_ceil(8);
        if self.words.len() < needed_words {
            self.words.resize(needed_words, 0);
        }
        let dst: &mut [u8] = bytemuck::cast_slice_mut(&mut self.words);
        dst[self.byte_len..new_len].copy_from_slice(src);
        self.byte_len = new_len;
    }

    pub fn pad_to_8(&mut self) {
        let target = align_up_8(self.byte_len);
        if target > self.byte_len {
            let zeros = [0u8; 8];
            self.extend_from_slice(&zeros[..target - self.byte_len]);
        }
    }

    #[inline]
    pub fn write_header_at_zero(&mut self, hdr: &CmdStreamHeader) {
        let bytes = bytemuck::bytes_of(hdr);
        if self.words.len() < 2 {
            self.words.resize(2, 0);
        }
        let dst: &mut [u8] = bytemuck::cast_slice_mut(&mut self.words);
        dst[0..16].copy_from_slice(bytes);
        if self.byte_len < 16 {
            self.byte_len = 16;
        }
    }
}
