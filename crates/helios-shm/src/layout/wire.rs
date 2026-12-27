//! Unified 32-byte wire packet header, Bulk Data Arena structs, and HPRS present IPC structs.

use super::constants::*;
use bytemuck::{Pod, Zeroable};
use core::mem::{align_of, offset_of, size_of};
use core::sync::atomic::AtomicU64;

// ---------------------------------------------------------------------------
// 4. Unified Wire Packet Header (32 B, Pod)
// ---------------------------------------------------------------------------

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct HeliosPacketHeader {
    pub total_len: u32,
    pub opcode: u16,
    pub flags: u16,
    pub seq_id: u64,
    pub context_id: u64,
    pub payload_len: u32,
    pub crc32c: u32,
}

const _: () = {
    assert!(size_of::<HeliosPacketHeader>() == 32);
    assert!(align_of::<HeliosPacketHeader>() == 8);
    assert!(offset_of!(HeliosPacketHeader, total_len) == 0);
    assert!(offset_of!(HeliosPacketHeader, opcode) == 4);
    assert!(offset_of!(HeliosPacketHeader, flags) == 6);
    assert!(offset_of!(HeliosPacketHeader, seq_id) == 8);
    assert!(offset_of!(HeliosPacketHeader, context_id) == 16);
    assert!(offset_of!(HeliosPacketHeader, payload_len) == 24);
    assert!(offset_of!(HeliosPacketHeader, crc32c) == 28);
};

impl HeliosPacketHeader {
    pub const SIZE: usize = 32;

    #[inline]
    pub const fn new_shm(
        opcode: u16,
        flags: u16,
        seq_id: u64,
        context_id: u64,
        payload_len: u32,
        crc32c: u32,
    ) -> Self {
        let total = crate::align_up_8_u64(32u64 + payload_len as u64) as u32;
        Self {
            total_len: total,
            opcode,
            flags,
            seq_id,
            context_id,
            payload_len,
            crc32c,
        }
    }

    #[inline]
    pub const fn new_stream(
        opcode: u16,
        flags: u16,
        seq_id: u64,
        context_id: u64,
        payload_len: u32,
        crc32c: u32,
    ) -> Self {
        Self {
            total_len: 32u32.saturating_add(payload_len),
            opcode,
            flags,
            seq_id,
            context_id,
            payload_len,
            crc32c,
        }
    }

    #[inline]
    pub fn to_le_bytes(&self) -> [u8; 32] {
        let mut out = [0u8; 32];
        out[0..4].copy_from_slice(&self.total_len.to_le_bytes());
        out[4..6].copy_from_slice(&self.opcode.to_le_bytes());
        out[6..8].copy_from_slice(&self.flags.to_le_bytes());
        out[8..16].copy_from_slice(&self.seq_id.to_le_bytes());
        out[16..24].copy_from_slice(&self.context_id.to_le_bytes());
        out[24..28].copy_from_slice(&self.payload_len.to_le_bytes());
        out[28..32].copy_from_slice(&self.crc32c.to_le_bytes());
        out
    }

    #[inline]
    pub fn from_le_bytes(b: &[u8; 32]) -> Self {
        Self {
            total_len: u32::from_le_bytes([b[0], b[1], b[2], b[3]]),
            opcode: u16::from_le_bytes([b[4], b[5]]),
            flags: u16::from_le_bytes([b[6], b[7]]),
            seq_id: u64::from_le_bytes([b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15]]),
            context_id: u64::from_le_bytes([
                b[16], b[17], b[18], b[19], b[20], b[21], b[22], b[23],
            ]),
            payload_len: u32::from_le_bytes([b[24], b[25], b[26], b[27]]),
            crc32c: u32::from_le_bytes([b[28], b[29], b[30], b[31]]),
        }
    }
}

// ---------------------------------------------------------------------------
// 5. Bulk Data Arena Header & Descriptor (HLBA, 20 KiB + 16 B Ref)
// ---------------------------------------------------------------------------

#[repr(C, align(64))]
pub struct BulkSubArenaControl {
    // CL 0 (0x00..0x40): Immutable Geometry + Producer cursor
    pub offset: u64,
    pub capacity: u64,
    pub head: AtomicU64,
    pub _pad_prod: [u8; 40],

    // CL 1 (0x40..0x80): Consumer cursor (separate cache line)
    pub tail: AtomicU64,
    pub _pad_cons: [u8; 56],
}

const _: () = {
    assert!(size_of::<BulkSubArenaControl>() == 128);
    assert!(align_of::<BulkSubArenaControl>() == 64);
    assert!(offset_of!(BulkSubArenaControl, offset) == 0x00);
    assert!(offset_of!(BulkSubArenaControl, capacity) == 0x08);
    assert!(offset_of!(BulkSubArenaControl, head) == 0x10);
    assert!(offset_of!(BulkSubArenaControl, tail) == 0x40);
};

#[repr(C, align(64))]
pub struct BulkQueueControl {
    pub g2h: BulkSubArenaControl,
    pub h2g: BulkSubArenaControl,
}

const _: () = {
    assert!(size_of::<BulkQueueControl>() == 256);
    assert!(align_of::<BulkQueueControl>() == 64);
    assert!(offset_of!(BulkQueueControl, g2h) == 0x00);
    assert!(offset_of!(BulkQueueControl, h2g) == 0x80);
};

#[repr(C, align(4096))]
pub struct BulkArenaHeader {
    // CL 0 (0x0000..0x0040): Immutable Arena Metadata
    pub magic: [u8; 4],
    pub version: u32,
    pub queue_count: u32,
    pub max_slice_divisor: u32,
    pub total_arena_size: u64,
    pub data_offset_rel: u64,
    pub _pad_meta: [u8; 32],

    // 0x0040..0x4040 (16384 B): Per-queue dual-SPSC control blocks
    pub queues: [BulkQueueControl; 64],

    // 0x4040..0x5000 (4032 B): Tail pad to 20 KiB
    pub _pad_tail: [u8; 4032],
}

const _: () = {
    assert!(size_of::<BulkArenaHeader>() == BULK_ARENA_HEADER_SIZE);
    assert!(align_of::<BulkArenaHeader>() == 4096);
    assert!(offset_of!(BulkArenaHeader, magic) == 0x0000);
    assert!(offset_of!(BulkArenaHeader, version) == 0x0004);
    assert!(offset_of!(BulkArenaHeader, queue_count) == 0x0008);
    assert!(offset_of!(BulkArenaHeader, max_slice_divisor) == 0x000C);
    assert!(offset_of!(BulkArenaHeader, total_arena_size) == 0x0010);
    assert!(offset_of!(BulkArenaHeader, data_offset_rel) == 0x0018);
    assert!(offset_of!(BulkArenaHeader, queues) == 0x0040);
    assert!(offset_of!(BulkArenaHeader, _pad_tail) == 0x4040);
};

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct BulkArenaRef {
    pub offset: u64,
    pub len: u32,
    pub arena_epoch: u16,
    pub flags: u16,
}

const _: () = {
    assert!(size_of::<BulkArenaRef>() == 16);
    assert!(align_of::<BulkArenaRef>() == 8);
    assert!(offset_of!(BulkArenaRef, offset) == 0);
    assert!(offset_of!(BulkArenaRef, len) == 8);
    assert!(offset_of!(BulkArenaRef, arena_epoch) == 12);
    assert!(offset_of!(BulkArenaRef, flags) == 14);
};

impl BulkArenaRef {
    pub const SIZE: usize = 16;

    #[inline]
    pub fn to_le_bytes(&self) -> [u8; 16] {
        let mut out = [0u8; 16];
        out[0..8].copy_from_slice(&self.offset.to_le_bytes());
        out[8..12].copy_from_slice(&self.len.to_le_bytes());
        out[12..14].copy_from_slice(&self.arena_epoch.to_le_bytes());
        out[14..16].copy_from_slice(&self.flags.to_le_bytes());
        out
    }

    #[inline]
    pub fn from_le_bytes(b: &[u8; 16]) -> Self {
        Self {
            offset: u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]),
            len: u32::from_le_bytes([b[8], b[9], b[10], b[11]]),
            arena_epoch: u16::from_le_bytes([b[12], b[13]]),
            flags: u16::from_le_bytes([b[14], b[15]]),
        }
    }
}

// ---------------------------------------------------------------------------
// 6. HPRS Zero-Copy Present IPC Structs (Specs 04 §2.5 & 05 §4.3)
// ---------------------------------------------------------------------------

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Pod, Zeroable)]
pub struct RegisterSwapchainImage {
    pub magic: [u8; 4],
    pub msg_type: u16,
    pub flags: u16,
    pub vm_id_hash: u64,
    pub vm_id: [u8; 64],
    pub surface_id: u64,
    pub image_index: u32,
    pub width: u32,
    pub height: u32,
    pub vk_format: i32,
    pub drm_fourcc: u32,
    pub _pad_fourcc: u32,
    pub drm_modifier: u64,
    pub stride: u32,
    pub plane_count: u8,
    pub _pad_stride: [u8; 3],
    pub offset: u64,
    pub allocation_size: u64,
    pub memory_type_index: u32,
    pub gpu_index: u32,
    /// Exact Vulkan `VkPhysicalDeviceIDProperties::deviceUUID` of the physical GPU owning this
    /// swapchain (all zeroes when omitted by legacy 152-byte clients).
    pub device_uuid: [u8; 16],
}

const _: () = {
    assert!(size_of::<RegisterSwapchainImage>() == 168);
    assert!(align_of::<RegisterSwapchainImage>() == 8);
    assert!(offset_of!(RegisterSwapchainImage, magic) == 0);
    assert!(offset_of!(RegisterSwapchainImage, msg_type) == 4);
    assert!(offset_of!(RegisterSwapchainImage, flags) == 6);
    assert!(offset_of!(RegisterSwapchainImage, vm_id_hash) == 8);
    assert!(offset_of!(RegisterSwapchainImage, vm_id) == 16);
    assert!(offset_of!(RegisterSwapchainImage, surface_id) == 80);
    assert!(offset_of!(RegisterSwapchainImage, image_index) == 88);
    assert!(offset_of!(RegisterSwapchainImage, width) == 92);
    assert!(offset_of!(RegisterSwapchainImage, height) == 96);
    assert!(offset_of!(RegisterSwapchainImage, vk_format) == 100);
    assert!(offset_of!(RegisterSwapchainImage, drm_fourcc) == 104);
    assert!(offset_of!(RegisterSwapchainImage, _pad_fourcc) == 108);
    assert!(offset_of!(RegisterSwapchainImage, drm_modifier) == 112);
    assert!(offset_of!(RegisterSwapchainImage, stride) == 120);
    assert!(offset_of!(RegisterSwapchainImage, plane_count) == 124);
    assert!(offset_of!(RegisterSwapchainImage, _pad_stride) == 125);
    assert!(offset_of!(RegisterSwapchainImage, offset) == 128);
    assert!(offset_of!(RegisterSwapchainImage, allocation_size) == 136);
    assert!(offset_of!(RegisterSwapchainImage, memory_type_index) == 144);
    assert!(offset_of!(RegisterSwapchainImage, gpu_index) == 148);
    assert!(offset_of!(RegisterSwapchainImage, device_uuid) == 152);
};

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct ExtraPlaneLayout {
    pub offset: u64,
    pub stride: u32,
    pub _pad: u32,
}

const _: () = {
    assert!(size_of::<ExtraPlaneLayout>() == 16);
    assert!(align_of::<ExtraPlaneLayout>() == 8);
    assert!(offset_of!(ExtraPlaneLayout, offset) == 0);
    assert!(offset_of!(ExtraPlaneLayout, stride) == 8);
    assert!(offset_of!(ExtraPlaneLayout, _pad) == 12);
};

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct PresentSlot {
    pub magic: [u8; 4],
    pub msg_type: u16,
    pub flags: u16,
    pub vm_id_hash: u64,
    pub surface_id: u64,
    pub image_index: u32,
    pub reserved: u32,
    pub wait_timeline_value: u64,
    pub signal_timeline_value: u64,
    pub present_id: u64,
    pub guest_submit_ns: u64,
}

const _: () = {
    assert!(size_of::<PresentSlot>() == 64);
    assert!(align_of::<PresentSlot>() == 8);
    assert!(offset_of!(PresentSlot, magic) == 0);
    assert!(offset_of!(PresentSlot, msg_type) == 4);
    assert!(offset_of!(PresentSlot, flags) == 6);
    assert!(offset_of!(PresentSlot, vm_id_hash) == 8);
    assert!(offset_of!(PresentSlot, surface_id) == 16);
    assert!(offset_of!(PresentSlot, image_index) == 24);
    assert!(offset_of!(PresentSlot, reserved) == 28);
    assert!(offset_of!(PresentSlot, wait_timeline_value) == 32);
    assert!(offset_of!(PresentSlot, signal_timeline_value) == 40);
    assert!(offset_of!(PresentSlot, present_id) == 48);
    assert!(offset_of!(PresentSlot, guest_submit_ns) == 56);
};

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct PresentAck {
    pub magic: [u8; 4],
    pub msg_type: u16,
    pub status: u16,
    pub surface_id: u64,
    pub image_index: u32,
    pub encoder_queue_depth: u32,
    pub present_id: u64,
    pub encode_complete_ns: u64,
    pub target_refresh_mhz: u32,
    pub reserved: u32,
}

const _: () = {
    assert!(size_of::<PresentAck>() == 48);
    assert!(align_of::<PresentAck>() == 8);
    assert!(offset_of!(PresentAck, magic) == 0);
    assert!(offset_of!(PresentAck, msg_type) == 4);
    assert!(offset_of!(PresentAck, status) == 6);
    assert!(offset_of!(PresentAck, surface_id) == 8);
    assert!(offset_of!(PresentAck, image_index) == 16);
    assert!(offset_of!(PresentAck, encoder_queue_depth) == 20);
    assert!(offset_of!(PresentAck, present_id) == 24);
    assert!(offset_of!(PresentAck, encode_complete_ns) == 32);
    assert!(offset_of!(PresentAck, target_refresh_mhz) == 40);
    assert!(offset_of!(PresentAck, reserved) == 44);
};

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct UnregisterSurface {
    pub magic: [u8; 4],
    pub msg_type: u16,
    pub flags: u16,
    pub vm_id_hash: u64,
    pub surface_id: u64,
}

const _: () = {
    assert!(size_of::<UnregisterSurface>() == 24);
    assert!(align_of::<UnregisterSurface>() == 8);
    assert!(offset_of!(UnregisterSurface, magic) == 0);
    assert!(offset_of!(UnregisterSurface, msg_type) == 4);
    assert!(offset_of!(UnregisterSurface, flags) == 6);
    assert!(offset_of!(UnregisterSurface, vm_id_hash) == 8);
    assert!(offset_of!(UnregisterSurface, surface_id) == 16);
};

/// Header for `HPRS_MSG_SET_CURSOR` (msg_type = 5), immediately followed in the same
/// `SOCK_SEQPACKET` datagram by `width * height * 4` bytes of `RGBA8` pixels when
/// `(flags & CURSOR_FLAG_VISIBLE) != 0`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct SetCursorHeader {
    pub magic: [u8; 4],
    pub msg_type: u16,
    pub flags: u16,
    pub vm_id_hash: u64,
    pub surface_id: u64,
    pub width: u16,
    pub height: u16,
    pub hotspot_x: u16,
    pub hotspot_y: u16,
}

const _: () = {
    assert!(size_of::<SetCursorHeader>() == 32);
    assert!(align_of::<SetCursorHeader>() == 8);
    assert!(offset_of!(SetCursorHeader, magic) == 0);
    assert!(offset_of!(SetCursorHeader, msg_type) == 4);
    assert!(offset_of!(SetCursorHeader, flags) == 6);
    assert!(offset_of!(SetCursorHeader, vm_id_hash) == 8);
    assert!(offset_of!(SetCursorHeader, surface_id) == 16);
    assert!(offset_of!(SetCursorHeader, width) == 24);
    assert!(offset_of!(SetCursorHeader, height) == 26);
    assert!(offset_of!(SetCursorHeader, hotspot_x) == 28);
    assert!(offset_of!(SetCursorHeader, hotspot_y) == 30);
};
