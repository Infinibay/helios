//! Zero-unsafe, bounds-checked little-endian binary reader & writer (`BinWriter` / `BinReader`).

use crate::handle::HeliosHandle;
use thiserror::Error;

/// Default hard cap on any single decoded array/vector length to prevent zip-bomb allocations.
pub const MAX_CODEC_ARRAY_LEN: usize = 65_536;
/// Default hard cap on any single decoded byte blob (16 MiB).
pub const MAX_CODEC_BYTES_LEN: usize = helios_shm::MAX_STREAM_PACKET_LEN as usize;
/// Default hard cap on decoded UTF-8 strings (64 KiB).
pub const MAX_CODEC_STRING_LEN: usize = 65_536;

#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum ProtoError {
    #[error("unexpected EOF reading binary payload (need {need} bytes, have {have})")]
    UnexpectedEof { need: usize, have: usize },
    #[error("trailing unread bytes: {0}")]
    TrailingBytes(usize),
    #[error("collection/blob length {len} exceeds cap {cap}")]
    CapExceeded { len: usize, cap: usize },
    #[error("invalid UTF-8 string in payload")]
    InvalidUtf8,
    #[error("invalid enum value {value} for {field}")]
    InvalidEnumValue { field: &'static str, value: u64 },
    #[error("invalid HeliosHandle: {0:#018x}")]
    InvalidHandle(u64),
    #[error("invalid magic bytes")]
    InvalidMagic,
    #[error("unaligned POD slice in command stream")]
    Unaligned,
    #[error("unsupported version: {0}")]
    UnsupportedVersion(u32),
    #[error("stream packet violation: {0}")]
    StreamFraming(String),
}

#[derive(Debug, Default, Clone)]
pub struct BinWriter {
    buf: Vec<u8>,
}

impl BinWriter {
    #[inline]
    pub fn new() -> Self {
        Self { buf: Vec::new() }
    }

    #[inline]
    pub fn with_capacity(cap: usize) -> Self {
        Self {
            buf: Vec::with_capacity(cap),
        }
    }

    #[inline]
    pub fn clear(&mut self) {
        self.buf.clear();
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.buf.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.buf.is_empty()
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        &self.buf
    }

    #[inline]
    pub fn into_vec(self) -> Vec<u8> {
        self.buf
    }

    #[inline]
    pub fn write_u8(&mut self, v: u8) {
        self.buf.push(v);
    }

    #[inline]
    pub fn write_bool(&mut self, v: bool) {
        self.buf.push(u8::from(v));
    }

    #[inline]
    pub fn write_u16(&mut self, v: u16) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    pub fn write_u32(&mut self, v: u32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    pub fn write_i32(&mut self, v: i32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    pub fn write_u64(&mut self, v: u64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    pub fn write_i64(&mut self, v: i64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    pub fn write_f32(&mut self, v: f32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    pub fn write_handle(&mut self, h: HeliosHandle) {
        self.write_u64(h.raw());
    }

    #[inline]
    pub fn write_raw_bytes(&mut self, bytes: &[u8]) {
        self.buf.extend_from_slice(bytes);
    }

    #[inline]
    pub fn write_bytes(&mut self, bytes: &[u8]) -> Result<(), ProtoError> {
        let len = u32::try_from(bytes.len()).map_err(|_| ProtoError::CapExceeded {
            len: bytes.len(),
            cap: u32::MAX as usize,
        })?;
        self.write_u32(len);
        self.buf.extend_from_slice(bytes);
        Ok(())
    }

    #[inline]
    pub fn write_str(&mut self, s: &str) -> Result<(), ProtoError> {
        self.write_bytes(s.as_bytes())
    }

    #[inline]
    pub fn write_pod<T: bytemuck::Pod>(&mut self, val: &T) {
        self.buf.extend_from_slice(bytemuck::bytes_of(val));
    }

    #[inline]
    pub fn write_slice_with<T>(
        &mut self,
        items: &[T],
        mut f: impl FnMut(&mut Self, &T) -> Result<(), ProtoError>,
    ) -> Result<(), ProtoError> {
        let len = u32::try_from(items.len()).map_err(|_| ProtoError::CapExceeded {
            len: items.len(),
            cap: u32::MAX as usize,
        })?;
        self.write_u32(len);
        for item in items {
            f(self, item)?;
        }
        Ok(())
    }
}

#[derive(Debug, Clone)]
pub struct BinReader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> BinReader<'a> {
    #[inline]
    pub const fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    #[inline]
    pub const fn position(&self) -> usize {
        self.pos
    }

    #[inline]
    pub const fn remaining(&self) -> usize {
        self.buf.len().saturating_sub(self.pos)
    }

    #[inline]
    pub fn ensure_eof(&self) -> Result<(), ProtoError> {
        let rem = self.remaining();
        if rem == 0 {
            Ok(())
        } else {
            Err(ProtoError::TrailingBytes(rem))
        }
    }

    #[inline]
    pub fn read_exact(&mut self, n: usize) -> Result<&'a [u8], ProtoError> {
        let rem = self.remaining();
        if n > rem {
            return Err(ProtoError::UnexpectedEof { need: n, have: rem });
        }
        let slice = &self.buf[self.pos..self.pos + n];
        self.pos += n;
        Ok(slice)
    }

    #[inline]
    pub fn read_array<const N: usize>(&mut self) -> Result<[u8; N], ProtoError> {
        let s = self.read_exact(N)?;
        let mut out = [0u8; N];
        out.copy_from_slice(s);
        Ok(out)
    }

    #[inline]
    pub fn read_u8(&mut self) -> Result<u8, ProtoError> {
        Ok(self.read_array::<1>()?[0])
    }

    #[inline]
    pub fn read_bool(&mut self) -> Result<bool, ProtoError> {
        match self.read_u8()? {
            0 => Ok(false),
            1 => Ok(true),
            other => Err(ProtoError::InvalidEnumValue {
                field: "bool",
                value: other as u64,
            }),
        }
    }

    #[inline]
    pub fn read_u16(&mut self) -> Result<u16, ProtoError> {
        Ok(u16::from_le_bytes(self.read_array::<2>()?))
    }

    #[inline]
    pub fn read_u32(&mut self) -> Result<u32, ProtoError> {
        Ok(u32::from_le_bytes(self.read_array::<4>()?))
    }

    #[inline]
    pub fn read_i32(&mut self) -> Result<i32, ProtoError> {
        Ok(i32::from_le_bytes(self.read_array::<4>()?))
    }

    #[inline]
    pub fn read_u64(&mut self) -> Result<u64, ProtoError> {
        Ok(u64::from_le_bytes(self.read_array::<8>()?))
    }

    #[inline]
    pub fn read_i64(&mut self) -> Result<i64, ProtoError> {
        Ok(i64::from_le_bytes(self.read_array::<8>()?))
    }

    #[inline]
    pub fn read_f32(&mut self) -> Result<f32, ProtoError> {
        Ok(f32::from_le_bytes(self.read_array::<4>()?))
    }

    #[inline]
    pub fn read_handle(&mut self) -> Result<HeliosHandle, ProtoError> {
        Ok(HeliosHandle(self.read_u64()?))
    }

    #[inline]
    pub fn read_pod<T: bytemuck::Pod>(&mut self) -> Result<T, ProtoError> {
        let raw = self.read_exact(core::mem::size_of::<T>())?;
        Ok(bytemuck::pod_read_unaligned::<T>(raw))
    }

    #[inline]
    pub fn read_bytes_capped(&mut self, max_len: usize) -> Result<&'a [u8], ProtoError> {
        let len = self.read_u32()? as usize;
        if len > max_len {
            return Err(ProtoError::CapExceeded { len, cap: max_len });
        }
        self.read_exact(len)
    }

    #[inline]
    pub fn read_bytes(&mut self) -> Result<&'a [u8], ProtoError> {
        self.read_bytes_capped(MAX_CODEC_BYTES_LEN)
    }

    #[inline]
    pub fn read_str_capped(&mut self, max_len: usize) -> Result<&'a str, ProtoError> {
        let bytes = self.read_bytes_capped(max_len)?;
        core::str::from_utf8(bytes).map_err(|_| ProtoError::InvalidUtf8)
    }

    #[inline]
    pub fn read_str(&mut self) -> Result<&'a str, ProtoError> {
        self.read_str_capped(MAX_CODEC_STRING_LEN)
    }

    pub fn read_vec_capped<T>(
        &mut self,
        max_count: usize,
        mut f: impl FnMut(&mut Self) -> Result<T, ProtoError>,
    ) -> Result<Vec<T>, ProtoError> {
        let count = self.read_u32()? as usize;
        if count > max_count {
            return Err(ProtoError::CapExceeded {
                len: count,
                cap: max_count,
            });
        }
        // Pre-allocate conservatively bounded by remaining input bytes so a forged count
        // on a 4-byte truncated buffer can never trigger a huge Vec allocation!
        let cap_hint = count.min(self.remaining());
        let mut out = Vec::with_capacity(cap_hint);
        for _ in 0..count {
            out.push(f(self)?);
        }
        Ok(out)
    }
}
