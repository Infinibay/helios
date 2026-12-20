//! Host -> Guest async events, VRAM pressure messages, error reply payloads, and
//! content-addressed pipeline cache header (`HeliosCacheBlobHeader`, 80 B).

use crate::codec::{BinReader, BinWriter, ProtoError};
use bytemuck::{Pod, Zeroable};
use core::mem::{align_of, offset_of, size_of};
use helios_shm::{VRAM_PRESSURE_CRITICAL, VRAM_PRESSURE_ELEVATED, VRAM_PRESSURE_NORMAL};

/// Canonical 3-level VRAM pressure enum (Specs 02, 03, 05).
#[repr(u32)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub enum VramPressureLevel {
    #[default]
    Normal = VRAM_PRESSURE_NORMAL,
    Elevated = VRAM_PRESSURE_ELEVATED,
    Critical = VRAM_PRESSURE_CRITICAL,
}

impl TryFrom<u32> for VramPressureLevel {
    type Error = ProtoError;

    fn try_from(raw: u32) -> Result<Self, Self::Error> {
        match raw {
            VRAM_PRESSURE_NORMAL => Ok(Self::Normal),
            VRAM_PRESSURE_ELEVATED => Ok(Self::Elevated),
            VRAM_PRESSURE_CRITICAL => Ok(Self::Critical),
            _ => Err(ProtoError::InvalidEnumValue {
                field: "VramPressureLevel",
                value: raw as u64,
            }),
        }
    }
}

/// Payload for `OP_EVT_VRAM_PRESSURE` (`0x0901`, `FLAG_ASYNC_EVENT`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct VramPressureEvent {
    pub pressure_seq: u64,
    pub vram_used_bytes: u64,
    pub vram_soft_limit_bytes: u64,
    pub vram_hard_limit_bytes: u64,
    pub target_reclaim_bytes: u64,
    pub level: u32,
    pub deadline_ms: u32,
}

const _: () = {
    assert!(size_of::<VramPressureEvent>() == 48);
    assert!(align_of::<VramPressureEvent>() == 8);
};

/// Payload for `OP_EVT_VRAM_PRESSURE_ACK` (`0x0902`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct VramPressureAck {
    pub pressure_seq: u64,
    pub reclaimed_bytes: u64,
}

const _: () = {
    assert!(size_of::<VramPressureAck>() == 16);
};

/// Payload for `OP_EVT_PRESENT_COMPLETE` (`0x0903`, `FLAG_ASYNC_EVENT` — fallback mirror of CL2).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct PresentCompleteEvent {
    pub surface_id: u64,
    pub present_id: u64,
    pub encode_complete_ns: u64,
    pub pacing_phase_offset_ns: i64,
    pub image_index: u32,
    pub encoder_queue_depth: u32,
    pub target_refresh_mhz: u32,
    pub last_encode_us: u32,
    pub pacing_flags: u32,
    pub _pad: u32,
}

const _: () = {
    assert!(size_of::<PresentCompleteEvent>() == 56);
    assert!(align_of::<PresentCompleteEvent>() == 8);
};

/// Severity levels for `AsyncErrorEventPayload`.
pub const ASYNC_ERR_SEVERITY_HANDLE_POISONED: u8 = 1;
pub const ASYNC_ERR_SEVERITY_DEVICE_LOST: u8 = 2;

/// Payload for `OP_EVT_ASYNC_ERROR` (`0x0904`) & `OP_EVT_DEVICE_LOST` (`0x0905`) (Spec 03 §1.3).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct AsyncErrorEventPayload {
    pub cmd_seq: u64,
    pub failed_handle: u64,
    pub vk_result: i32,
    pub queue_id: u16,
    pub opcode: u16,
    pub severity: u8,
    pub _pad: [u8; 7],
}

const _: () = {
    assert!(size_of::<AsyncErrorEventPayload>() == 32);
    assert!(align_of::<AsyncErrorEventPayload>() == 8);
    assert!(offset_of!(AsyncErrorEventPayload, cmd_seq) == 0);
    assert!(offset_of!(AsyncErrorEventPayload, failed_handle) == 8);
    assert!(offset_of!(AsyncErrorEventPayload, vk_result) == 16);
    assert!(offset_of!(AsyncErrorEventPayload, queue_id) == 20);
    assert!(offset_of!(AsyncErrorEventPayload, opcode) == 22);
    assert!(offset_of!(AsyncErrorEventPayload, severity) == 24);
};

/// Wire payload for completion packets with `FLAG_ERROR` set.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ErrorReplyPayload {
    pub vk_result: i32,
    pub helios_err: u32,
    pub message: String,
}

impl ErrorReplyPayload {
    pub fn encode(&self, w: &mut BinWriter) -> Result<(), ProtoError> {
        w.write_i32(self.vk_result);
        w.write_u32(self.helios_err);
        w.write_str(&self.message)
    }

    pub fn decode(r: &mut BinReader<'_>) -> Result<Self, ProtoError> {
        let vk_result = r.read_i32()?;
        let helios_err = r.read_u32()?;
        let message = r.read_str_capped(4096)?.to_owned();
        Ok(Self {
            vk_result,
            helios_err,
            message,
        })
    }
}

/// Host-generated content-addressed pipeline cache blob header (`*b"HLPC"`, 80 bytes, Spec 03 §4).
/// Guest `pInitialData` is NEVER ingested into the shared cache.
pub const HELIOS_CACHE_BLOB_MAGIC: [u8; 4] = *b"HLPC";
pub const HELIOS_CACHE_BLOB_ABI: u32 = 1;

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Pod, Zeroable)]
pub struct HeliosCacheBlobHeader {
    pub magic: [u8; 4],
    pub abi_version: u32,
    pub gpu_fingerprint_blake3: [u8; 32],
    pub blob_digest_blake3: [u8; 32],
    pub payload_len: u64,
}

const _: () = {
    assert!(size_of::<HeliosCacheBlobHeader>() == 80);
    assert!(align_of::<HeliosCacheBlobHeader>() == 8);
    assert!(offset_of!(HeliosCacheBlobHeader, magic) == 0);
    assert!(offset_of!(HeliosCacheBlobHeader, abi_version) == 4);
    assert!(offset_of!(HeliosCacheBlobHeader, gpu_fingerprint_blake3) == 8);
    assert!(offset_of!(HeliosCacheBlobHeader, blob_digest_blake3) == 40);
    assert!(offset_of!(HeliosCacheBlobHeader, payload_len) == 72);
};
