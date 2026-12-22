//! Core Vulkan device, memory, buffer, image, shader, fence, semaphore, and `QueueSubmit2` payloads.

use super::capabilities::BufferMemoryReqTable;
use crate::codec::{BinReader, BinWriter, ProtoError, MAX_CODEC_ARRAY_LEN};
use crate::handle::HeliosHandle;

// ---------------------------------------------------------------------------
// 3. Device, Memory, Buffer, Image, Pipeline, Sync & QueueSubmit2 Payloads
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CreateDeviceReq {
    pub device_handle: HeliosHandle,
    pub physical_device_index: u32,
    pub enabled_extensions: Vec<String>,
    pub queue_families: Vec<(u32, u32)>, // (family_index, count)
    pub request_bda: bool,
}

impl CreateDeviceReq {
    pub fn encode(&self, w: &mut BinWriter) -> Result<(), ProtoError> {
        w.write_handle(self.device_handle);
        w.write_u32(self.physical_device_index);
        w.write_slice_with(&self.enabled_extensions, |w, s| w.write_str(s))?;
        w.write_slice_with(&self.queue_families, |w, &(fam, cnt)| {
            w.write_u32(fam);
            w.write_u32(cnt);
            Ok(())
        })?;
        w.write_bool(self.request_bda);
        Ok(())
    }

    pub fn decode(r: &mut BinReader<'_>) -> Result<Self, ProtoError> {
        Ok(Self {
            device_handle: r.read_handle()?,
            physical_device_index: r.read_u32()?,
            enabled_extensions: r
                .read_vec_capped(256, |r| Ok(r.read_str_capped(256)?.to_owned()))?,
            queue_families: r.read_vec_capped(64, |r| Ok((r.read_u32()?, r.read_u32()?)))?,
            request_bda: r.read_bool()?,
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CreateDeviceResp {
    pub vk_result: i32,
    pub coherent_shm_active: bool,
    pub super_slab_size: u64,
    pub super_slab_count: u32,
    pub bda_active: bool,
    pub buffer_req_table: BufferMemoryReqTable,
}

impl CreateDeviceResp {
    pub fn encode(&self, w: &mut BinWriter) -> Result<(), ProtoError> {
        w.write_i32(self.vk_result);
        w.write_bool(self.coherent_shm_active);
        w.write_u64(self.super_slab_size);
        w.write_u32(self.super_slab_count);
        w.write_bool(self.bda_active);
        self.buffer_req_table.encode(w)
    }

    pub fn decode(r: &mut BinReader<'_>) -> Result<Self, ProtoError> {
        Ok(Self {
            vk_result: r.read_i32()?,
            coherent_shm_active: r.read_bool()?,
            super_slab_size: r.read_u64()?,
            super_slab_count: r.read_u32()?,
            bda_active: r.read_bool()?,
            buffer_req_table: BufferMemoryReqTable::decode(r)?,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DestroyHandleReq {
    pub handle: HeliosHandle,
}

impl DestroyHandleReq {
    pub fn encode(&self, w: &mut BinWriter) {
        w.write_handle(self.handle);
    }
    pub fn decode(r: &mut BinReader<'_>) -> Result<Self, ProtoError> {
        Ok(Self {
            handle: r.read_handle()?,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VkResultResp {
    pub vk_result: i32,
}

impl VkResultResp {
    pub fn encode(&self, w: &mut BinWriter) {
        w.write_i32(self.vk_result);
    }
    pub fn decode(r: &mut BinReader<'_>) -> Result<Self, ProtoError> {
        Ok(Self {
            vk_result: r.read_i32()?,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AllocateMemoryReq {
    pub memory_handle: HeliosHandle,
    pub allocation_size: u64,
    pub memory_type_index: u32,
    pub allocate_flags: u32,
    pub dedicated_image: HeliosHandle,
    pub dedicated_buffer: HeliosHandle,
}

impl AllocateMemoryReq {
    pub fn encode(&self, w: &mut BinWriter) {
        w.write_handle(self.memory_handle);
        w.write_u64(self.allocation_size);
        w.write_u32(self.memory_type_index);
        w.write_u32(self.allocate_flags);
        w.write_handle(self.dedicated_image);
        w.write_handle(self.dedicated_buffer);
    }
    pub fn decode(r: &mut BinReader<'_>) -> Result<Self, ProtoError> {
        Ok(Self {
            memory_handle: r.read_handle()?,
            allocation_size: r.read_u64()?,
            memory_type_index: r.read_u32()?,
            allocate_flags: r.read_u32()?,
            dedicated_image: r.read_handle()?,
            dedicated_buffer: r.read_handle()?,
        })
    }
}

/// Registers a guest-suballocated `COHERENT_SHM` slice as a `VkDeviceMemory` handle (0 host allocs).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RegisterShmMemoryReq {
    pub memory_handle: HeliosHandle,
    pub super_slab_id: u16,
    pub slab_offset: u64,
    pub size: u64,
}

impl RegisterShmMemoryReq {
    pub fn encode(&self, w: &mut BinWriter) {
        w.write_handle(self.memory_handle);
        w.write_u16(self.super_slab_id);
        w.write_u64(self.slab_offset);
        w.write_u64(self.size);
    }
    pub fn decode(r: &mut BinReader<'_>) -> Result<Self, ProtoError> {
        Ok(Self {
            memory_handle: r.read_handle()?,
            super_slab_id: r.read_u16()?,
            slab_offset: r.read_u64()?,
            size: r.read_u64()?,
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WriteMemoryRangeReq {
    pub memory_handle: HeliosHandle,
    pub offset: u64,
    pub data: Vec<u8>,
}

impl WriteMemoryRangeReq {
    pub fn encode(&self, w: &mut BinWriter) -> Result<(), ProtoError> {
        w.write_handle(self.memory_handle);
        w.write_u64(self.offset);
        w.write_bytes(&self.data)
    }
    pub fn decode(r: &mut BinReader<'_>) -> Result<Self, ProtoError> {
        Ok(Self {
            memory_handle: r.read_handle()?,
            offset: r.read_u64()?,
            data: r.read_bytes()?.to_vec(),
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReadMemoryRangeReq {
    pub memory_handle: HeliosHandle,
    pub offset: u64,
    pub size: u64,
}

impl ReadMemoryRangeReq {
    pub fn encode(&self, w: &mut BinWriter) {
        w.write_handle(self.memory_handle);
        w.write_u64(self.offset);
        w.write_u64(self.size);
    }
    pub fn decode(r: &mut BinReader<'_>) -> Result<Self, ProtoError> {
        Ok(Self {
            memory_handle: r.read_handle()?,
            offset: r.read_u64()?,
            size: r.read_u64()?,
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReadMemoryRangeResp {
    pub vk_result: i32,
    pub data: Vec<u8>,
}

impl ReadMemoryRangeResp {
    /// Writes the fixed 8-byte header (`vk_result: i32 LE`, `len: u32 LE`) preceding `len` raw bytes.
    #[inline]
    pub fn write_raw_header(out: &mut Vec<u8>, vk_result: i32, byte_len: u32) {
        out.extend_from_slice(&vk_result.to_le_bytes());
        out.extend_from_slice(&byte_len.to_le_bytes());
    }
    pub fn encode(&self, w: &mut BinWriter) -> Result<(), ProtoError> {
        w.write_i32(self.vk_result);
        w.write_bytes(&self.data)
    }
    pub fn decode(r: &mut BinReader<'_>) -> Result<Self, ProtoError> {
        Ok(Self {
            vk_result: r.read_i32()?,
            data: r.read_bytes()?.to_vec(),
        })
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CreateBufferReq {
    pub buffer_handle: HeliosHandle,
    pub flags: u32,
    pub size: u64,
    pub usage: u32,
    pub sharing_mode: u32,
    pub queue_family_indices: Vec<u32>,
    /// Optional 64-bit `VkBufferUsageFlags2KHR` from `VkBufferUsageFlags2CreateInfoKHR` (0 = unset).
    pub usage2: u64,
}

impl CreateBufferReq {
    pub fn encode(&self, w: &mut BinWriter) {
        w.write_handle(self.buffer_handle);
        w.write_u32(self.flags);
        w.write_u64(self.size);
        w.write_u32(self.usage);
        w.write_u32(self.sharing_mode);
        let qf_len = self.queue_family_indices.len().min(16);
        w.write_u32(qf_len as u32);
        for &q in &self.queue_family_indices[..qf_len] {
            w.write_u32(q);
        }
        w.write_u64(self.usage2);
    }
    pub fn decode(r: &mut BinReader<'_>) -> Result<Self, ProtoError> {
        let buffer_handle = r.read_handle()?;
        let flags = r.read_u32()?;
        let size = r.read_u64()?;
        let usage = r.read_u32()?;
        let sharing_mode = r.read_u32()?;
        let queue_family_indices = if r.remaining() >= 4 {
            r.read_vec_capped(16, |r| r.read_u32())?
        } else {
            Vec::new()
        };
        let usage2 = if r.remaining() >= 8 { r.read_u64()? } else { 0 };
        Ok(Self {
            buffer_handle,
            flags,
            size,
            usage,
            sharing_mode,
            queue_family_indices,
            usage2,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MemoryRequirementsResp {
    pub vk_result: i32,
    pub size: u64,
    pub alignment: u64,
    pub memory_type_bits: u32,
}

impl MemoryRequirementsResp {
    pub fn encode(&self, w: &mut BinWriter) {
        w.write_i32(self.vk_result);
        w.write_u64(self.size);
        w.write_u64(self.alignment);
        w.write_u32(self.memory_type_bits);
    }
    pub fn decode(r: &mut BinReader<'_>) -> Result<Self, ProtoError> {
        Ok(Self {
            vk_result: r.read_i32()?,
            size: r.read_u64()?,
            alignment: r.read_u64()?,
            memory_type_bits: r.read_u32()?,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BindMemoryEntry {
    pub resource_handle: HeliosHandle,
    pub memory_handle: HeliosHandle,
    pub memory_offset: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BindMemoryBatchReq {
    pub binds: Vec<BindMemoryEntry>,
}

impl BindMemoryBatchReq {
    pub fn encode(&self, w: &mut BinWriter) -> Result<(), ProtoError> {
        w.write_slice_with(&self.binds, |w, b| {
            w.write_handle(b.resource_handle);
            w.write_handle(b.memory_handle);
            w.write_u64(b.memory_offset);
            Ok(())
        })
    }
    pub fn decode(r: &mut BinReader<'_>) -> Result<Self, ProtoError> {
        Ok(Self {
            binds: r.read_vec_capped(4096, |r| {
                Ok(BindMemoryEntry {
                    resource_handle: r.read_handle()?,
                    memory_handle: r.read_handle()?,
                    memory_offset: r.read_u64()?,
                })
            })?,
        })
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CreateImageReq {
    pub image_handle: HeliosHandle,
    pub flags: u32,
    pub image_type: i32,
    pub format: i32,
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    pub mip_levels: u32,
    pub array_layers: u32,
    pub samples: u32,
    pub tiling: i32,
    pub usage: u32,
    pub initial_layout: i32,
    pub sharing_mode: u32,
    pub queue_family_indices: Vec<u32>,
    pub view_formats: Vec<i32>,
    pub stencil_usage: u32,
}

impl CreateImageReq {
    pub fn encode(&self, w: &mut BinWriter) {
        w.write_handle(self.image_handle);
        w.write_u32(self.flags);
        w.write_i32(self.image_type);
        w.write_i32(self.format);
        w.write_u32(self.width);
        w.write_u32(self.height);
        w.write_u32(self.depth);
        w.write_u32(self.mip_levels);
        w.write_u32(self.array_layers);
        w.write_u32(self.samples);
        w.write_i32(self.tiling);
        w.write_u32(self.usage);
        w.write_i32(self.initial_layout);
        w.write_u32(self.sharing_mode);
        let qf_len = self.queue_family_indices.len().min(16);
        w.write_u32(qf_len as u32);
        for &q in &self.queue_family_indices[..qf_len] {
            w.write_u32(q);
        }
        let vf_len = self.view_formats.len().min(64);
        w.write_u32(vf_len as u32);
        for &f in &self.view_formats[..vf_len] {
            w.write_i32(f);
        }
        w.write_u32(self.stencil_usage);
    }

    pub fn decode(r: &mut BinReader<'_>) -> Result<Self, ProtoError> {
        let image_handle = r.read_handle()?;
        let flags = r.read_u32()?;
        let image_type = r.read_i32()?;
        let format = r.read_i32()?;
        let width = r.read_u32()?;
        let height = r.read_u32()?;
        let depth = r.read_u32()?;
        let mip_levels = r.read_u32()?;
        let array_layers = r.read_u32()?;
        let samples = r.read_u32()?;
        let tiling = r.read_i32()?;
        let usage = r.read_u32()?;
        let initial_layout = r.read_i32()?;
        let (sharing_mode, queue_family_indices, view_formats, stencil_usage) =
            if r.remaining() >= 4 {
                let sm = r.read_u32()?;
                let qfi = r.read_vec_capped(16, |r| r.read_u32())?;
                let vf = r.read_vec_capped(64, |r| r.read_i32())?;
                let su = if r.remaining() >= 4 { r.read_u32()? } else { 0 };
                (sm, qfi, vf, su)
            } else {
                (0, Vec::new(), Vec::new(), 0)
            };
        Ok(Self {
            image_handle,
            flags,
            image_type,
            format,
            width,
            height,
            depth,
            mip_levels,
            array_layers,
            samples,
            tiling,
            usage,
            initial_layout,
            sharing_mode,
            queue_family_indices,
            view_formats,
            stencil_usage,
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CreateShaderModuleReq {
    pub shader_handle: HeliosHandle,
    pub blake3_hash: [u8; 32],
    /// Inline SPIR-V bytes (empty when `FLAG_BULK_REF` is set and bytecode lives in Bulk Arena).
    pub spirv_bytes: Vec<u8>,
}

impl CreateShaderModuleReq {
    pub fn encode(&self, w: &mut BinWriter) -> Result<(), ProtoError> {
        w.write_handle(self.shader_handle);
        w.write_raw_bytes(&self.blake3_hash);
        w.write_bytes(&self.spirv_bytes)
    }

    pub fn decode(r: &mut BinReader<'_>) -> Result<Self, ProtoError> {
        Ok(Self {
            shader_handle: r.read_handle()?,
            blake3_hash: r.read_array::<32>()?,
            spirv_bytes: r.read_bytes()?.to_vec(),
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CreateFenceReq {
    pub fence_handle: HeliosHandle,
    pub signaled: bool,
    pub sync_slot_idx: u16,
}

impl CreateFenceReq {
    pub fn encode(&self, w: &mut BinWriter) {
        w.write_handle(self.fence_handle);
        w.write_bool(self.signaled);
        w.write_u16(self.sync_slot_idx);
    }
    pub fn decode(r: &mut BinReader<'_>) -> Result<Self, ProtoError> {
        Ok(Self {
            fence_handle: r.read_handle()?,
            signaled: r.read_bool()?,
            sync_slot_idx: r.read_u16()?,
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResetFencesReq {
    pub fences: Vec<HeliosHandle>,
}

impl ResetFencesReq {
    pub fn encode(&self, w: &mut BinWriter) -> Result<(), ProtoError> {
        w.write_slice_with(&self.fences, |w, h| {
            w.write_handle(*h);
            Ok(())
        })
    }
    pub fn decode(r: &mut BinReader<'_>) -> Result<Self, ProtoError> {
        Ok(Self {
            fences: r.read_vec_capped(1024, |r| r.read_handle())?,
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WaitForFencesReq {
    pub fences: Vec<HeliosHandle>,
    pub wait_all: bool,
    pub timeout_ns: u64,
}

impl WaitForFencesReq {
    pub fn encode(&self, w: &mut BinWriter) -> Result<(), ProtoError> {
        w.write_slice_with(&self.fences, |w, h| {
            w.write_handle(*h);
            Ok(())
        })?;
        w.write_bool(self.wait_all);
        w.write_u64(self.timeout_ns);
        Ok(())
    }
    pub fn decode(r: &mut BinReader<'_>) -> Result<Self, ProtoError> {
        Ok(Self {
            fences: r.read_vec_capped(1024, |r| r.read_handle())?,
            wait_all: r.read_bool()?,
            timeout_ns: r.read_u64()?,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CreateSemaphoreReq {
    pub semaphore_handle: HeliosHandle,
    pub is_timeline: bool,
    pub initial_value: u64,
    pub sync_slot_idx: u16,
}

impl CreateSemaphoreReq {
    pub fn encode(&self, w: &mut BinWriter) {
        w.write_handle(self.semaphore_handle);
        w.write_bool(self.is_timeline);
        w.write_u64(self.initial_value);
        w.write_u16(self.sync_slot_idx);
    }
    pub fn decode(r: &mut BinReader<'_>) -> Result<Self, ProtoError> {
        Ok(Self {
            semaphore_handle: r.read_handle()?,
            is_timeline: r.read_bool()?,
            initial_value: r.read_u64()?,
            sync_slot_idx: r.read_u16()?,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SemaphoreSubmitDesc {
    pub semaphore_handle: HeliosHandle,
    pub value: u64,
    pub stage_mask: u64,
}

/// `OP_VK_QUEUE_SUBMIT2` (`0x0200`, Async Fire-and-Forget).
/// Carries monotonic `fence_signal_epoch` so `HostStatusBlock.sync_slots` never hits ABA on `vkResetFences`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QueueSubmit2Req {
    pub queue_family_index: u32,
    pub queue_index: u32,
    pub fence_handle: HeliosHandle,
    pub fence_signal_epoch: u64,
    pub wait_semaphores: Vec<SemaphoreSubmitDesc>,
    pub signal_semaphores: Vec<SemaphoreSubmitDesc>,
    /// Finalized 8-byte-aligned `HCMD` command streams.
    pub cmd_streams: Vec<Vec<u8>>,
}

impl QueueSubmit2Req {
    pub fn encode(&self, w: &mut BinWriter) -> Result<(), ProtoError> {
        w.write_u32(self.queue_family_index);
        w.write_u32(self.queue_index);
        w.write_handle(self.fence_handle);
        w.write_u64(self.fence_signal_epoch);
        w.write_slice_with(&self.wait_semaphores, |w, s| {
            w.write_handle(s.semaphore_handle);
            w.write_u64(s.value);
            w.write_u64(s.stage_mask);
            Ok(())
        })?;
        w.write_slice_with(&self.signal_semaphores, |w, s| {
            w.write_handle(s.semaphore_handle);
            w.write_u64(s.value);
            w.write_u64(s.stage_mask);
            Ok(())
        })?;
        w.write_slice_with(&self.cmd_streams, |w, s| w.write_bytes(s))
    }

    pub fn decode(r: &mut BinReader<'_>) -> Result<Self, ProtoError> {
        Ok(Self {
            queue_family_index: r.read_u32()?,
            queue_index: r.read_u32()?,
            fence_handle: r.read_handle()?,
            fence_signal_epoch: r.read_u64()?,
            wait_semaphores: r.read_vec_capped(MAX_CODEC_ARRAY_LEN, |r| {
                Ok(SemaphoreSubmitDesc {
                    semaphore_handle: r.read_handle()?,
                    value: r.read_u64()?,
                    stage_mask: r.read_u64()?,
                })
            })?,
            signal_semaphores: r.read_vec_capped(MAX_CODEC_ARRAY_LEN, |r| {
                Ok(SemaphoreSubmitDesc {
                    semaphore_handle: r.read_handle()?,
                    value: r.read_u64()?,
                    stage_mask: r.read_u64()?,
                })
            })?,
            cmd_streams: r.read_vec_capped(4096, |r| Ok(r.read_bytes()?.to_vec()))?,
        })
    }
}

#[path = "stream_compress.rs"]
mod stream_compress;
pub use stream_compress::{
    compress_stream_payload, decompress_stream_payload, STREAM_COMPRESS_MIN_BYTES,
};
