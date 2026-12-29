//! Binary wire codecs for broker lease and dynamic SHM chunk requests/replies.

use super::{BROKER_LEASE_MAGIC, BROKER_STATUS_OVERFLOW_VSOCK};

/// Fixed 16-byte little-endian on-demand SHM chunk request sent by `helios-vk-icd` over its
/// persistent broker socket.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(not(any(unix, windows)), allow(dead_code))]
pub struct BrokerChunkReq {
    pub magic: [u8; 4],
    pub op: u32,
    pub arg0: u32,
    pub arg1: u32,
}

#[cfg_attr(not(any(unix, windows)), allow(dead_code))]
impl BrokerChunkReq {
    pub const SIZE: usize = 16;

    /// Low 8-bit chunk operation code (`BROKER_CHUNK_OP_ACQUIRE` / `BROKER_CHUNK_OP_RELEASE`).
    #[inline]
    pub const fn opcode(self) -> u32 {
        self.op & 0xFF
    }

    /// Upper 16-bit caller correlation ID echoed back in `BrokerChunkResp`.
    #[inline]
    pub const fn req_id(self) -> u16 {
        ((self.op >> 16) & 0xFFFF) as u16
    }

    pub fn from_le_bytes(raw: &[u8; Self::SIZE]) -> Self {
        let mut magic = [0u8; 4];
        magic.copy_from_slice(&raw[0..4]);
        Self {
            magic,
            op: u32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]),
            arg0: u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]),
            arg1: u32::from_le_bytes([raw[12], raw[13], raw[14], raw[15]]),
        }
    }

    #[cfg(test)]
    pub fn to_le_bytes(self) -> [u8; Self::SIZE] {
        let mut out = [0u8; Self::SIZE];
        out[0..4].copy_from_slice(&self.magic);
        out[4..8].copy_from_slice(&self.op.to_le_bytes());
        out[8..12].copy_from_slice(&self.arg0.to_le_bytes());
        out[12..16].copy_from_slice(&self.arg1.to_le_bytes());
        out
    }
}

/// Fixed 16-byte little-endian reply to `BrokerChunkReq`.
///
/// Wire encoding of `bytes 4..8`:
/// - bits `0..8`: `status` (`BROKER_CHUNK_STATUS_GRANTED` / `EXHAUSTED`)
/// - bits `8..16`: echoed request `op` (`BROKER_CHUNK_OP_ACQUIRE` / `RELEASE`)
/// - bits `16..32`: echoed request `req_id`
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(not(any(unix, windows)), allow(dead_code))]
pub struct BrokerChunkResp {
    pub magic: [u8; 4],
    pub status: u32,
    pub op: u8,
    pub req_id: u16,
    pub slab_id: u16,
    pub chunk_count: u16,
    pub base_offset: u32,
}

#[cfg_attr(not(any(unix, windows)), allow(dead_code))]
impl BrokerChunkResp {
    pub const SIZE: usize = 16;

    pub fn to_le_bytes(self) -> [u8; Self::SIZE] {
        let status_word =
            (self.status & 0xFF) | ((self.op as u32) << 8) | ((self.req_id as u32) << 16);
        let mut out = [0u8; Self::SIZE];
        out[0..4].copy_from_slice(&self.magic);
        out[4..8].copy_from_slice(&status_word.to_le_bytes());
        out[8..10].copy_from_slice(&self.slab_id.to_le_bytes());
        out[10..12].copy_from_slice(&self.chunk_count.to_le_bytes());
        out[12..16].copy_from_slice(&self.base_offset.to_le_bytes());
        out
    }

    #[cfg(test)]
    pub fn from_le_bytes(raw: &[u8; Self::SIZE]) -> Self {
        let mut magic = [0u8; 4];
        magic.copy_from_slice(&raw[0..4]);
        let status_word = u32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]);
        Self {
            magic,
            status: status_word & 0xFF,
            op: ((status_word >> 8) & 0xFF) as u8,
            req_id: ((status_word >> 16) & 0xFFFF) as u16,
            slab_id: u16::from_le_bytes([raw[8], raw[9]]),
            chunk_count: u16::from_le_bytes([raw[10], raw[11]]),
            base_offset: u32::from_le_bytes([raw[12], raw[13], raw[14], raw[15]]),
        }
    }
}

/// Fixed 32-byte little-endian lease grant exchanged between `helios-guest-agent` and `helios-vk-icd`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BrokerLeaseReply {
    pub magic: [u8; 4],
    pub status: u32,
    pub queue_start: u32,
    pub queue_count: u32,
    pub slab_start: u32,
    pub slab_count: u32,
    pub shm_len: u64,
}

impl BrokerLeaseReply {
    pub const SIZE: usize = 32;

    pub fn overflow(shm_len: u64) -> Self {
        Self {
            magic: BROKER_LEASE_MAGIC,
            status: BROKER_STATUS_OVERFLOW_VSOCK,
            queue_start: 0,
            queue_count: 0,
            slab_start: 0,
            slab_count: 0,
            shm_len,
        }
    }

    pub fn to_le_bytes(self) -> [u8; Self::SIZE] {
        let mut out = [0u8; Self::SIZE];
        out[0..4].copy_from_slice(&self.magic);
        out[4..8].copy_from_slice(&self.status.to_le_bytes());
        out[8..12].copy_from_slice(&self.queue_start.to_le_bytes());
        out[12..16].copy_from_slice(&self.queue_count.to_le_bytes());
        out[16..20].copy_from_slice(&self.slab_start.to_le_bytes());
        out[20..24].copy_from_slice(&self.slab_count.to_le_bytes());
        out[24..32].copy_from_slice(&self.shm_len.to_le_bytes());
        out
    }

    #[cfg(test)]
    pub fn from_le_bytes(raw: &[u8; Self::SIZE]) -> Self {
        let mut magic = [0u8; 4];
        magic.copy_from_slice(&raw[0..4]);
        Self {
            magic,
            status: u32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]),
            queue_start: u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]),
            queue_count: u32::from_le_bytes([raw[12], raw[13], raw[14], raw[15]]),
            slab_start: u32::from_le_bytes([raw[16], raw[17], raw[18], raw[19]]),
            slab_count: u32::from_le_bytes([raw[20], raw[21], raw[22], raw[23]]),
            shm_len: u64::from_le_bytes([
                raw[24], raw[25], raw[26], raw[27], raw[28], raw[29], raw[30], raw[31],
            ]),
        }
    }
}
