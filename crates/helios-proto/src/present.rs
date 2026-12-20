//! Zero-Copy Present IPC (`HPRS` structs re-exported from `helios-shm`) and WSI wire payloads
//! (`0x0801..=0x0805`, Spec 04 §2.5 & §5.3).

use crate::codec::{BinReader, BinWriter, ProtoError};
use crate::handle::HeliosHandle;

pub use helios_shm::layout::{
    ExtraPlaneLayout, PresentAck, PresentSlot, RegisterSwapchainImage, UnregisterSurface,
    HELIOS_PRESENT_MAGIC, HPRS_MSG_PRESENT_ACK, HPRS_MSG_PRESENT_SLOT,
    HPRS_MSG_REGISTER_SWAPCHAIN_IMAGE, HPRS_MSG_UNREGISTER_SURFACE,
    PRESENT_ACK_RESERVED_CLIENT_VRR, PRESENT_ACK_STATUS_FALLBACK_STAGING,
    PRESENT_ACK_STATUS_OK, PRESENT_ACK_STATUS_SURFACE_NOT_FOUND, PRESENT_FLAG_FORCE_IDR,
    PRESENT_FLAG_HAS_SYNC_FD, PRESENT_FLAG_HDR10, PRESENT_FLAG_RESIZE_PENDING,
    REG_FLAG_HAS_TIMELINE_SEM, REG_FLAG_MULTI_PLANE, REG_FLAG_OPAQUE_FD,
};

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PresentMode {
    DirectZeroCopy = 0,
    ReadbackShm = 1,
    ReadbackStream = 2,
}

impl TryFrom<u8> for PresentMode {
    type Error = ProtoError;
    fn try_from(raw: u8) -> Result<Self, Self::Error> {
        match raw {
            0 => Ok(Self::DirectZeroCopy),
            1 => Ok(Self::ReadbackShm),
            2 => Ok(Self::ReadbackStream),
            _ => Err(ProtoError::InvalidEnumValue {
                field: "PresentMode",
                value: raw as u64,
            }),
        }
    }
}

/// `OP_WSI_CREATE_SWAPCHAIN` (`0x0801`, Explicit Sync).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WsiCreateSwapchainReq {
    pub swapchain_handle: HeliosHandle,
    pub old_swapchain: HeliosHandle,
    pub image_handles: Vec<HeliosHandle>,
    pub width: u32,
    pub height: u32,
    pub vk_format: i32,
    pub image_usage: u32,
    pub present_mode_vk: i32,
    pub helios_present_mode: PresentMode,
}

impl WsiCreateSwapchainReq {
    pub fn encode(&self, w: &mut BinWriter) -> Result<(), ProtoError> {
        w.write_handle(self.swapchain_handle);
        w.write_handle(self.old_swapchain);
        w.write_slice_with(&self.image_handles, |w, h| {
            w.write_handle(*h);
            Ok(())
        })?;
        w.write_u32(self.width);
        w.write_u32(self.height);
        w.write_i32(self.vk_format);
        w.write_u32(self.image_usage);
        w.write_i32(self.present_mode_vk);
        w.write_u8(self.helios_present_mode as u8);
        Ok(())
    }

    pub fn decode(r: &mut BinReader<'_>) -> Result<Self, ProtoError> {
        let swapchain_handle = r.read_handle()?;
        let old_swapchain = r.read_handle()?;
        let image_handles = r.read_vec_capped(16, |r| r.read_handle())?;
        let width = r.read_u32()?;
        let height = r.read_u32()?;
        let vk_format = r.read_i32()?;
        let image_usage = r.read_u32()?;
        let present_mode_vk = r.read_i32()?;
        let helios_present_mode = PresentMode::try_from(r.read_u8()?)?;
        Ok(Self {
            swapchain_handle,
            old_swapchain,
            image_handles,
            width,
            height,
            vk_format,
            image_usage,
            present_mode_vk,
            helios_present_mode,
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WsiCreateSwapchainResp {
    pub vk_result: i32,
    pub timeline_sync_slot: u16,
    pub present_id_sync_slot: u16,
    pub image_count: u32,
}

impl WsiCreateSwapchainResp {
    pub fn encode(&self, w: &mut BinWriter) {
        w.write_i32(self.vk_result);
        w.write_u16(self.timeline_sync_slot);
        w.write_u16(self.present_id_sync_slot);
        w.write_u32(self.image_count);
    }

    pub fn decode(r: &mut BinReader<'_>) -> Result<Self, ProtoError> {
        Ok(Self {
            vk_result: r.read_i32()?,
            timeline_sync_slot: r.read_u16()?,
            present_id_sync_slot: r.read_u16()?,
            image_count: r.read_u32()?,
        })
    }
}

/// `OP_WSI_DESTROY_SWAPCHAIN` (`0x0802`, Async Fire-and-Forget).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WsiDestroySwapchainReq {
    pub swapchain_handle: HeliosHandle,
}

impl WsiDestroySwapchainReq {
    pub fn encode(&self, w: &mut BinWriter) {
        w.write_handle(self.swapchain_handle);
    }
    pub fn decode(r: &mut BinReader<'_>) -> Result<Self, ProtoError> {
        Ok(Self {
            swapchain_handle: r.read_handle()?,
        })
    }
}

/// `OP_WSI_ACQUIRE_SYNC` (`0x0803`, Async Fire-and-Forget on SHM / Sync on stream fallback).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WsiAcquireSyncReq {
    pub swapchain_handle: HeliosHandle,
    pub image_index: u32,
    pub semaphore_handle: HeliosHandle,
    pub fence_handle: HeliosHandle,
    pub fence_epoch: u64,
}

impl WsiAcquireSyncReq {
    pub fn encode(&self, w: &mut BinWriter) {
        w.write_handle(self.swapchain_handle);
        w.write_u32(self.image_index);
        w.write_handle(self.semaphore_handle);
        w.write_handle(self.fence_handle);
        w.write_u64(self.fence_epoch);
    }

    pub fn decode(r: &mut BinReader<'_>) -> Result<Self, ProtoError> {
        Ok(Self {
            swapchain_handle: r.read_handle()?,
            image_index: r.read_u32()?,
            semaphore_handle: r.read_handle()?,
            fence_handle: r.read_handle()?,
            fence_epoch: r.read_u64()?,
        })
    }
}

/// `OP_WSI_PRESENT` (`0x0804`, Async on `DirectZeroCopy` / Sync on `ReadbackShm`/`ReadbackStream`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WsiPresentReq {
    pub swapchain_handle: HeliosHandle,
    pub queue_family_index: u32,
    pub queue_index: u32,
    pub image_index: u32,
    pub mode: PresentMode,
    pub flags: u16,
    pub present_id: u64,
    pub guest_submit_ns: u64,
    /// Guest-allocated `COHERENT_SHM` `VkBuffer` handle when `mode == ReadbackShm` (or `NULL`).
    pub readback_buffer_handle: HeliosHandle,
    pub wait_semaphores: Vec<HeliosHandle>,
}

impl WsiPresentReq {
    pub fn encode(&self, w: &mut BinWriter) -> Result<(), ProtoError> {
        w.write_handle(self.swapchain_handle);
        w.write_u32(self.queue_family_index);
        w.write_u32(self.queue_index);
        w.write_u32(self.image_index);
        w.write_u8(self.mode as u8);
        w.write_u16(self.flags);
        w.write_u64(self.present_id);
        w.write_u64(self.guest_submit_ns);
        w.write_handle(self.readback_buffer_handle);
        w.write_slice_with(&self.wait_semaphores, |w, h| {
            w.write_handle(*h);
            Ok(())
        })
    }

    pub fn decode(r: &mut BinReader<'_>) -> Result<Self, ProtoError> {
        Ok(Self {
            swapchain_handle: r.read_handle()?,
            queue_family_index: r.read_u32()?,
            queue_index: r.read_u32()?,
            image_index: r.read_u32()?,
            mode: PresentMode::try_from(r.read_u8()?)?,
            flags: r.read_u16()?,
            present_id: r.read_u64()?,
            guest_submit_ns: r.read_u64()?,
            readback_buffer_handle: r.read_handle()?,
            wait_semaphores: r.read_vec_capped(64, |r| r.read_handle())?,
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WsiPresentResp {
    pub vk_result: i32,
    pub width: u32,
    pub height: u32,
    pub stride: u32,
    /// Tight-stride BGRA/RGBA pixels ONLY when `mode == ReadbackStream`; empty for `DirectZeroCopy` and `ReadbackShm`.
    pub stream_pixels: Vec<u8>,
}

impl WsiPresentResp {
    pub fn encode(&self, w: &mut BinWriter) -> Result<(), ProtoError> {
        w.write_i32(self.vk_result);
        w.write_u32(self.width);
        w.write_u32(self.height);
        w.write_u32(self.stride);
        w.write_bytes(&self.stream_pixels)
    }

    pub fn decode(r: &mut BinReader<'_>) -> Result<Self, ProtoError> {
        Ok(Self {
            vk_result: r.read_i32()?,
            width: r.read_u32()?,
            height: r.read_u32()?,
            stride: r.read_u32()?,
            stream_pixels: r.read_bytes()?.to_vec(),
        })
    }
}

/// `OP_WSI_WAIT_FOR_PRESENT` (`0x0805`, stream fallback when SHM unavailable).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WsiWaitForPresentReq {
    pub swapchain_handle: HeliosHandle,
    pub present_id: u64,
    pub timeout_ns: u64,
}

impl WsiWaitForPresentReq {
    pub fn encode(&self, w: &mut BinWriter) {
        w.write_handle(self.swapchain_handle);
        w.write_u64(self.present_id);
        w.write_u64(self.timeout_ns);
    }

    pub fn decode(r: &mut BinReader<'_>) -> Result<Self, ProtoError> {
        Ok(Self {
            swapchain_handle: r.read_handle()?,
            present_id: r.read_u64()?,
            timeout_ns: r.read_u64()?,
        })
    }
}
