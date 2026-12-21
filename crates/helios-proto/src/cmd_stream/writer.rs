//! Guest-side local `HCMD` command stream writer (`CmdStreamWriter`, `RecordBuilder`).

use super::{
    AlignedBuf, CmdRecordHeader, CmdStreamHeader, HCMD_FLAG_DYNAMIC_RENDERING, HCMD_MAGIC,
    HCMD_VERSION,
};
use crate::codec::ProtoError;
use bytemuck::Pod;

// ---------------------------------------------------------------------------
// Guest-Side Local Command Stream Recorder (`CmdStreamWriter`)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct CmdStreamWriter {
    buf: AlignedBuf,
    flags: u16,
    cmd_count: u32,
}

impl CmdStreamWriter {
    pub fn new(flags: u16) -> Self {
        let mut w = Self {
            buf: AlignedBuf::with_byte_capacity(4096),
            flags,
            cmd_count: 0,
        };
        w.reset(flags);
        w
    }

    pub fn reset(&mut self, flags: u16) {
        self.buf.clear();
        self.flags = flags;
        self.cmd_count = 0;
        let placeholder = CmdStreamHeader {
            magic: HCMD_MAGIC,
            version: HCMD_VERSION,
            flags,
            cmd_count: 0,
            total_bytes: 16,
        };
        self.buf.extend_from_slice(bytemuck::bytes_of(&placeholder));
    }

    #[inline]
    pub fn cmd_count(&self) -> u32 {
        self.cmd_count
    }

    #[inline]
    pub fn mark_flag(&mut self, flag: u16) {
        self.flags |= flag;
    }

    /// Appends a command record whose payload is a single fixed-size POD struct.
    #[inline]
    pub fn push_pod<T: Pod>(&mut self, opcode: u16, flags: u16, args: &T) {
        let raw = bytemuck::bytes_of(args);
        self.push_raw_record(opcode, flags, raw);
    }

    /// Appends a command record with raw payload bytes (automatically zero-padded to 8-byte boundary).
    pub fn push_raw_record(&mut self, opcode: u16, flags: u16, payload: &[u8]) {
        debug_assert!(self.buf.len().is_multiple_of(8));
        let hdr = CmdRecordHeader {
            opcode,
            flags,
            payload_len: payload.len() as u32,
        };
        self.buf.extend_from_slice(bytemuck::bytes_of(&hdr));
        self.buf.extend_from_slice(payload);
        self.buf.pad_to_8();
        self.cmd_count = self.cmd_count.saturating_add(1);
    }

    /// Begins a variable-length record, writing a POD header followed by one or more
    /// length-prefixed POD slices (`u32 count`, `u32 pad=0`, `T[count]`, padded to 8 bytes).
    pub fn push_record_with(
        &mut self,
        opcode: u16,
        flags: u16,
        f: impl FnOnce(&mut RecordBuilder<'_>),
    ) {
        debug_assert!(self.buf.len().is_multiple_of(8));
        let hdr_pos = self.buf.len();
        let placeholder = CmdRecordHeader {
            opcode,
            flags,
            payload_len: 0,
        };
        self.buf.extend_from_slice(bytemuck::bytes_of(&placeholder));
        let payload_start = self.buf.len();
        {
            let mut rb = RecordBuilder { buf: &mut self.buf };
            f(&mut rb);
        }
        let payload_len = (self.buf.len() - payload_start) as u32;
        self.buf.pad_to_8();

        let finalized = CmdRecordHeader {
            opcode,
            flags,
            payload_len,
        };
        let dst: &mut [u8] = bytemuck::cast_slice_mut(&mut self.buf.words);
        dst[hdr_pos..hdr_pos + 8].copy_from_slice(bytemuck::bytes_of(&finalized));
        self.cmd_count = self.cmd_count.saturating_add(1);
    }

    /// Splices a finalized secondary `HCMD` stream inline (`vkCmdExecuteCommands`, Spec 03 §1.2/§5.3).
    pub fn splice_secondary(&mut self, secondary_bytes: &[u8]) -> Result<(), ProtoError> {
        if secondary_bytes.len() < 16 || !secondary_bytes.len().is_multiple_of(8) {
            return Err(ProtoError::UnexpectedEof {
                need: 16,
                have: secondary_bytes.len(),
            });
        }
        let hdr = bytemuck::pod_read_unaligned::<CmdStreamHeader>(&secondary_bytes[..16]);
        if hdr.magic != HCMD_MAGIC {
            return Err(ProtoError::InvalidMagic);
        }
        if hdr.version != HCMD_VERSION {
            return Err(ProtoError::UnsupportedVersion(hdr.version as u32));
        }
        if hdr.total_bytes as usize != secondary_bytes.len() {
            return Err(ProtoError::UnexpectedEof {
                need: hdr.total_bytes as usize,
                have: secondary_bytes.len(),
            });
        }
        self.buf.extend_from_slice(&secondary_bytes[16..]);
        self.cmd_count = self.cmd_count.saturating_add(hdr.cmd_count);
        self.flags |= hdr.flags & HCMD_FLAG_DYNAMIC_RENDERING;
        Ok(())
    }

    /// Finalizes the 16-byte `CmdStreamHeader` and returns the 8-byte-aligned stream bytes.
    pub fn finish(&mut self) -> &[u8] {
        self.buf.pad_to_8();
        let hdr = CmdStreamHeader {
            magic: HCMD_MAGIC,
            version: HCMD_VERSION,
            flags: self.flags,
            cmd_count: self.cmd_count,
            total_bytes: self.buf.len() as u32,
        };
        self.buf.write_header_at_zero(&hdr);
        self.buf.as_bytes()
    }
}

pub struct RecordBuilder<'a> {
    buf: &'a mut AlignedBuf,
}

impl<'a> RecordBuilder<'a> {
    #[inline]
    pub fn write_pod<T: Pod>(&mut self, v: &T) {
        self.buf.extend_from_slice(bytemuck::bytes_of(v));
    }

    #[inline]
    pub fn write_u32(&mut self, v: u32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    pub fn write_u64(&mut self, v: u64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    /// Writes `u32 count` + `u32 pad=0` + `T[count]` + trailing pad to 8-byte boundary.
    pub fn write_pod_slice<T: Pod>(&mut self, items: &[T]) {
        self.write_u32(items.len() as u32);
        self.write_u32(0);
        self.buf.extend_from_slice(bytemuck::cast_slice(items));
        self.buf.pad_to_8();
    }

    /// Writes `u32 len` + `u32 pad=0` + `bytes` + trailing pad to 8-byte boundary.
    pub fn write_bytes(&mut self, bytes: &[u8]) {
        self.write_u32(bytes.len() as u32);
        self.write_u32(0);
        self.buf.extend_from_slice(bytes);
        self.buf.pad_to_8();
    }
}
