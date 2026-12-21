//! Host-side zero-allocation `HCMD` command stream parser (`CmdStreamReader`, `CmdRecordReader`).

use super::{CmdRecordHeader, CmdStreamHeader, HCMD_MAGIC, HCMD_VERSION};
use crate::codec::ProtoError;
use bytemuck::Pod;
use core::mem::size_of;
use helios_shm::align_up_8;

// ---------------------------------------------------------------------------
// Host-Side Zero-Allocation Stream Parser (`CmdStreamReader<'a>`)
// ---------------------------------------------------------------------------

/// Zero-allocation parser operating over an 8-byte-aligned host-private `HCMD` byte slice.
pub struct CmdStreamReader<'a> {
    buf: &'a [u8],
    pos: usize,
    remaining_cmds: u32,
    header: CmdStreamHeader,
}

impl<'a> CmdStreamReader<'a> {
    /// Validates `CmdStreamHeader` and prepares zero-copy iteration over all records.
    /// `buf` MUST be 8-byte aligned (e.g., from `AlignedBuf::as_bytes()`).
    pub fn new(buf: &'a [u8]) -> Result<Self, ProtoError> {
        if buf.len() < 16 {
            return Err(ProtoError::UnexpectedEof {
                need: 16,
                have: buf.len(),
            });
        }
        if !(buf.as_ptr() as usize).is_multiple_of(8) || !buf.len().is_multiple_of(8) {
            return Err(ProtoError::Unaligned);
        }
        let header = *bytemuck::try_from_bytes::<CmdStreamHeader>(&buf[..16])
            .map_err(|_| ProtoError::Unaligned)?;
        if header.magic != HCMD_MAGIC {
            return Err(ProtoError::InvalidMagic);
        }
        if header.version != HCMD_VERSION {
            return Err(ProtoError::UnsupportedVersion(header.version as u32));
        }
        if header.total_bytes as usize != buf.len() {
            return Err(ProtoError::UnexpectedEof {
                need: header.total_bytes as usize,
                have: buf.len(),
            });
        }
        Ok(Self {
            buf,
            pos: 16,
            remaining_cmds: header.cmd_count,
            header,
        })
    }

    #[inline]
    pub fn header(&self) -> CmdStreamHeader {
        self.header
    }

    #[inline]
    pub fn remaining_cmds(&self) -> u32 {
        self.remaining_cmds
    }

    /// Reads the next `(CmdRecordHeader, CmdRecordReader<'a>)` with zero heap allocations.
    #[inline]
    pub fn next_record(
        &mut self,
    ) -> Result<Option<(CmdRecordHeader, CmdRecordReader<'a>)>, ProtoError> {
        if self.remaining_cmds == 0 {
            if self.pos != self.buf.len() {
                return Err(ProtoError::TrailingBytes(self.buf.len() - self.pos));
            }
            return Ok(None);
        }
        let hdr_end = self
            .pos
            .checked_add(8)
            .ok_or(ProtoError::UnexpectedEof { need: 8, have: 0 })?;
        let hdr_slice = self
            .buf
            .get(self.pos..hdr_end)
            .ok_or(ProtoError::UnexpectedEof {
                need: 8,
                have: self.buf.len().saturating_sub(self.pos),
            })?;
        let rec_hdr = *bytemuck::try_from_bytes::<CmdRecordHeader>(hdr_slice)
            .map_err(|_| ProtoError::Unaligned)?;

        let payload_len = rec_hdr.payload_len as usize;
        let payload_end = hdr_end
            .checked_add(payload_len)
            .ok_or(ProtoError::UnexpectedEof {
                need: payload_len,
                have: 0,
            })?;
        let next_pos = align_up_8(payload_end);
        if next_pos > self.buf.len() {
            return Err(ProtoError::UnexpectedEof {
                need: next_pos - hdr_end,
                have: self.buf.len().saturating_sub(hdr_end),
            });
        }
        let payload_slice = &self.buf[hdr_end..payload_end];
        self.pos = next_pos;
        self.remaining_cmds -= 1;
        Ok(Some((
            rec_hdr,
            CmdRecordReader {
                buf: payload_slice,
                pos: 0,
            },
        )))
    }
}

/// Zero-allocation reader scoped to a single 8-byte-aligned `CmdRecordHeader` payload.
pub struct CmdRecordReader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> CmdRecordReader<'a> {
    #[inline]
    pub fn remaining(&self) -> usize {
        self.buf.len().saturating_sub(self.pos)
    }

    #[inline]
    pub fn read_u32(&mut self) -> Result<u32, ProtoError> {
        let end = self
            .pos
            .checked_add(4)
            .ok_or(ProtoError::UnexpectedEof { need: 4, have: 0 })?;
        let s = self
            .buf
            .get(self.pos..end)
            .ok_or(ProtoError::UnexpectedEof {
                need: 4,
                have: self.remaining(),
            })?;
        self.pos = end;
        Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    }

    /// Borrows a fixed-size POD struct directly from the aligned host-private buffer (0 copies, 0 allocs).
    #[inline]
    pub fn read_pod<T: Pod>(&mut self) -> Result<&'a T, ProtoError> {
        let size = size_of::<T>();
        let end = self
            .pos
            .checked_add(size)
            .ok_or(ProtoError::UnexpectedEof {
                need: size,
                have: 0,
            })?;
        let slice = self
            .buf
            .get(self.pos..end)
            .ok_or(ProtoError::UnexpectedEof {
                need: size,
                have: self.remaining(),
            })?;
        let val = bytemuck::try_from_bytes::<T>(slice).map_err(|_| ProtoError::Unaligned)?;
        self.pos = end;
        Ok(val)
    }

    /// Borrows a length-prefixed POD slice (`u32 count` + `u32 pad` + `T[count]`) with 0 heap allocs.
    #[inline]
    pub fn read_pod_slice<T: Pod>(&mut self, max_count: usize) -> Result<&'a [T], ProtoError> {
        let count = self.read_u32()? as usize;
        let _pad = self.read_u32()?;
        if count > max_count {
            return Err(ProtoError::CapExceeded {
                len: count,
                cap: max_count,
            });
        }
        let byte_len = count
            .checked_mul(size_of::<T>())
            .ok_or(ProtoError::CapExceeded {
                len: count,
                cap: max_count,
            })?;
        let end = self
            .pos
            .checked_add(byte_len)
            .ok_or(ProtoError::UnexpectedEof {
                need: byte_len,
                have: 0,
            })?;
        let slice = self
            .buf
            .get(self.pos..end)
            .ok_or(ProtoError::UnexpectedEof {
                need: byte_len,
                have: self.remaining(),
            })?;
        let typed = bytemuck::try_cast_slice::<u8, T>(slice).map_err(|_| ProtoError::Unaligned)?;
        self.pos = align_up_8(end).min(self.buf.len());
        Ok(typed)
    }

    /// Borrows a length-prefixed byte slice (`u32 len` + `u32 pad` + `u8[len]`).
    #[inline]
    pub fn read_bytes(&mut self, max_len: usize) -> Result<&'a [u8], ProtoError> {
        let len = self.read_u32()? as usize;
        let _pad = self.read_u32()?;
        if len > max_len {
            return Err(ProtoError::CapExceeded { len, cap: max_len });
        }
        let end = self
            .pos
            .checked_add(len)
            .ok_or(ProtoError::UnexpectedEof { need: len, have: 0 })?;
        let slice = self
            .buf
            .get(self.pos..end)
            .ok_or(ProtoError::UnexpectedEof {
                need: len,
                have: self.remaining(),
            })?;
        self.pos = align_up_8(end).min(self.buf.len());
        Ok(slice)
    }
}
