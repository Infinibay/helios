//! Canonical packet opcodes (`HeliosPacketHeader.opcode: u16`), cross-queue barrier
//! payload, and Helios protocol error codes (Specs 02 §3.4, 03 §5.4, 04 §5.3).

use bytemuck::{Pod, Zeroable};
use core::mem::{align_of, offset_of, size_of};

// ---------------------------------------------------------------------------
// 0x0000: Ring Wrap-Around Pad Sentinel
// ---------------------------------------------------------------------------
pub const OP_NOP_PAD: u16 = helios_shm::OP_NOP_PAD;

// ---------------------------------------------------------------------------
// 0x0001..=0x0007: Transport, Auth & Session Control
// ---------------------------------------------------------------------------
pub const OP_CTRL_AUTH_HELLO: u16 = 0x0001;
pub const OP_CTRL_AUTH_ACK: u16 = 0x0002;
pub const OP_CTRL_PING: u16 = 0x0003;
pub const OP_CTRL_CREATE_CONTEXT: u16 = 0x0004;
pub const OP_CTRL_DESTROY_CONTEXT: u16 = 0x0005;
pub const OP_CTRL_WAIT_QUEUE_SEQ: u16 = 0x0006;
pub const OP_CTRL_SHUTDOWN: u16 = 0x0007;

// ---------------------------------------------------------------------------
// 0x0100..=0x021F: Vulkan 1.3+ Core & Extensions (Spec 03 §5.4)
// ---------------------------------------------------------------------------
// Instance, Physical Device & Logical Device (0x0100..=0x011F)
pub const OP_VK_CREATE_INSTANCE: u16 = 0x0100;
pub const OP_VK_DESTROY_INSTANCE: u16 = 0x0101;
pub const OP_VK_GET_FORMAT_PROPS: u16 = 0x0102;
pub const OP_VK_GET_IMAGE_FORMAT_PROPS: u16 = 0x0103;
pub const OP_VK_GET_DESC_SET_LAYOUT_SUPPORT: u16 = 0x0104;
pub const OP_VK_CREATE_DEVICE: u16 = 0x0105;
pub const OP_VK_DESTROY_DEVICE: u16 = 0x0106;

// Memory, COHERENT_SHM & Buffers (0x0120..=0x014F)
pub const OP_VK_ALLOCATE_MEMORY: u16 = 0x0120;
pub const OP_VK_REGISTER_SHM_MEMORY: u16 = 0x0121;
pub const OP_VK_FREE_MEMORY: u16 = 0x0122;
pub const OP_VK_WRITE_MEMORY_RANGE: u16 = 0x0123;
pub const OP_VK_READ_MEMORY_RANGE: u16 = 0x0124;
pub const OP_VK_GET_DEVICE_MEMORY_OPAQUE_CAPTURE_ADDRESS: u16 = 0x0125;
pub const OP_VK_CREATE_BUFFER: u16 = 0x0128;
pub const OP_VK_DESTROY_BUFFER: u16 = 0x0129;
pub const OP_VK_GET_BUFFER_MEM_REQS: u16 = 0x012A;
pub const OP_VK_BIND_BUFFER_MEMORY2: u16 = 0x012B;
pub const OP_VK_GET_BUFFER_DEVICE_ADDRESS: u16 = 0x012C;
pub const OP_VK_CREATE_BUFFER_VIEW: u16 = 0x012D;
pub const OP_VK_DESTROY_BUFFER_VIEW: u16 = 0x012E;
pub const OP_VK_GET_BUFFER_OPAQUE_CAPTURE_ADDRESS: u16 = 0x012F;

// Images, Views & Samplers (0x0150..=0x017F)
pub const OP_VK_CREATE_IMAGE: u16 = 0x0150;
pub const OP_VK_DESTROY_IMAGE: u16 = 0x0151;
pub const OP_VK_GET_IMAGE_MEM_REQS: u16 = 0x0152;
pub const OP_VK_GET_IMAGE_SUBRESOURCE_LAYOUT: u16 = 0x0153;
pub const OP_VK_BIND_IMAGE_MEMORY2: u16 = 0x0154;
pub const OP_VK_CREATE_IMAGE_VIEW: u16 = 0x0155;
pub const OP_VK_DESTROY_IMAGE_VIEW: u16 = 0x0156;
pub const OP_VK_CREATE_SAMPLER: u16 = 0x0157;
pub const OP_VK_DESTROY_SAMPLER: u16 = 0x0158;
pub const OP_VK_CREATE_SAMPLER_YCBCR: u16 = 0x0159;
pub const OP_VK_DESTROY_SAMPLER_YCBCR: u16 = 0x015A;
pub const OP_VK_GET_DEVICE_IMAGE_MEM_REQS: u16 = 0x015B;
pub const OP_VK_GET_DEVICE_IMAGE_SUBRESOURCE_LAYOUT: u16 = 0x015C;

// Shaders, Descriptors & Pipelines (0x0180..=0x01BF)
pub const OP_VK_CREATE_SHADER_MODULE: u16 = 0x0180;
pub const OP_VK_CREATE_SHADER_MODULE_BY_HASH: u16 = 0x0181;
pub const OP_VK_DESTROY_SHADER_MODULE: u16 = 0x0182;
pub const OP_VK_CREATE_DESC_SET_LAYOUT: u16 = 0x0184;
pub const OP_VK_DESTROY_DESC_SET_LAYOUT: u16 = 0x0185;
pub const OP_VK_CREATE_DESC_POOL: u16 = 0x0186;
pub const OP_VK_DESTROY_DESC_POOL: u16 = 0x0187;
pub const OP_VK_RESET_DESC_POOL: u16 = 0x0188;
pub const OP_VK_ALLOCATE_DESC_SETS: u16 = 0x0189;
pub const OP_VK_FREE_DESC_SETS: u16 = 0x018A;
pub const OP_VK_UPDATE_DESC_SETS: u16 = 0x018B;
pub const OP_VK_CREATE_PIPELINE_LAYOUT: u16 = 0x0190;
pub const OP_VK_DESTROY_PIPELINE_LAYOUT: u16 = 0x0191;
pub const OP_VK_CREATE_PIPELINE_CACHE: u16 = 0x0192;
pub const OP_VK_DESTROY_PIPELINE_CACHE: u16 = 0x0193;
pub const OP_VK_MERGE_PIPELINE_CACHES: u16 = 0x0194;
pub const OP_VK_GET_PIPELINE_CACHE_DATA: u16 = 0x0195;
pub const OP_VK_CREATE_GRAPHICS_PIPELINES: u16 = 0x0196;
pub const OP_VK_CREATE_COMPUTE_PIPELINES: u16 = 0x0197;
pub const OP_VK_DESTROY_PIPELINE: u16 = 0x0198;

// Render Passes & Framebuffers (0x01C0..=0x01DF)
pub const OP_VK_CREATE_RENDER_PASS2: u16 = 0x01C0;
pub const OP_VK_DESTROY_RENDER_PASS: u16 = 0x01C1;
pub const OP_VK_CREATE_FRAMEBUFFER: u16 = 0x01C2;
pub const OP_VK_DESTROY_FRAMEBUFFER: u16 = 0x01C3;

// Sync, Queries & Queue Execution (0x01E0..=0x021F)
pub const OP_VK_CREATE_FENCE: u16 = 0x01E0;
pub const OP_VK_DESTROY_FENCE: u16 = 0x01E1;
pub const OP_VK_RESET_FENCES: u16 = 0x01E2;
pub const OP_VK_WAIT_FOR_FENCES: u16 = 0x01E3;
pub const OP_VK_GET_FENCE_STATUS: u16 = 0x01E4;
pub const OP_VK_CREATE_SEMAPHORE: u16 = 0x01E8;
pub const OP_VK_DESTROY_SEMAPHORE: u16 = 0x01E9;
pub const OP_VK_SIGNAL_SEMAPHORE: u16 = 0x01EA;
pub const OP_VK_WAIT_SEMAPHORES: u16 = 0x01EB;
pub const OP_VK_GET_SEMAPHORE_COUNTER: u16 = 0x01EC;
pub const OP_VK_CREATE_EVENT: u16 = 0x01F0;
pub const OP_VK_DESTROY_EVENT: u16 = 0x01F1;
pub const OP_VK_SET_EVENT: u16 = 0x01F2;
pub const OP_VK_RESET_EVENT: u16 = 0x01F3;
pub const OP_VK_GET_EVENT_STATUS: u16 = 0x01F4;
pub const OP_VK_CREATE_QUERY_POOL: u16 = 0x01F8;
pub const OP_VK_DESTROY_QUERY_POOL: u16 = 0x01F9;
pub const OP_VK_RESET_QUERY_POOL: u16 = 0x01FA;
pub const OP_VK_GET_QUERY_POOL_RESULTS: u16 = 0x01FB;
pub const OP_VK_QUEUE_SUBMIT2: u16 = 0x0200;
pub const OP_VK_QUEUE_WAIT_IDLE: u16 = 0x0201;
pub const OP_VK_DEVICE_WAIT_IDLE: u16 = 0x0202;

// Ray Tracing (0x0220..=0x023F)
pub use crate::vulkan::ray_tracing::rt_op::{
    OP_VK_CREATE_AS, OP_VK_CREATE_RT_PIPELINES, OP_VK_DESTROY_AS, OP_VK_GET_AS_BUILD_SIZES,
    OP_VK_GET_AS_DEVICE_ADDRESS, OP_VK_GET_DEVICE_AS_COMPATIBILITY,
    OP_VK_GET_RT_CAPTURE_REPLAY_HANDLES, OP_VK_GET_RT_SHADER_GROUP_HANDLES,
    OP_VK_GET_RT_SHADER_GROUP_STACK_SIZE,
};
pub const OP_VK_GET_SPARSE_IMAGE_FORMAT_PROPS: u16 = 0x0203;
pub const OP_VK_GET_IMAGE_SPARSE_MEM_REQS: u16 = 0x0204;
pub const OP_VK_GET_DEVICE_IMAGE_SPARSE_MEM_REQS: u16 = 0x0205;
pub const OP_VK_QUEUE_BIND_SPARSE: u16 = 0x0206;
pub const OP_VK_GET_CALIBRATEABLE_TIME_DOMAINS: u16 = 0x0207;
pub const OP_VK_GET_CALIBRATED_TIMESTAMPS: u16 = 0x0208;

// ---------------------------------------------------------------------------
// 0x0801..=0x0806: WSI & Zero-Copy Present (Spec 04 §5.3)
// ---------------------------------------------------------------------------
pub const OP_WSI_CREATE_SWAPCHAIN: u16 = 0x0801;
pub const OP_WSI_DESTROY_SWAPCHAIN: u16 = 0x0802;
pub const OP_WSI_ACQUIRE_SYNC: u16 = 0x0803;
pub const OP_WSI_PRESENT: u16 = 0x0804;
pub const OP_WSI_WAIT_FOR_PRESENT: u16 = 0x0805;
pub const OP_WSI_SET_CURSOR: u16 = 0x0806;

// ---------------------------------------------------------------------------
// 0x0901..=0x0905: Host -> Guest Async Events (Spec 02, 03, 04, 05)
// ---------------------------------------------------------------------------
pub const OP_EVT_VRAM_PRESSURE: u16 = 0x0901;
pub const OP_EVT_VRAM_PRESSURE_ACK: u16 = 0x0902;
pub const OP_EVT_PRESENT_COMPLETE: u16 = 0x0903;
pub const OP_EVT_ASYNC_ERROR: u16 = 0x0904;
pub const OP_EVT_DEVICE_LOST: u16 = 0x0905;

// ---------------------------------------------------------------------------
// 0x0A00..=0x0AFF: Unified CUDA Driver API Proxy (Spec 02/05)
// ---------------------------------------------------------------------------
pub const OP_CUDA_RANGE_START: u16 = 0x0A00;
pub const OP_CUDA_RANGE_END: u16 = 0x0AFF;

pub const OP_CUDA_INIT: u16 = 0x0A01;
pub const OP_CUDA_DEVICE_GET_COUNT: u16 = 0x0A02;
pub const OP_CUDA_DEVICE_GET_NAME: u16 = 0x0A03;
pub const OP_CUDA_DEVICE_TOTAL_MEM: u16 = 0x0A04;
pub const OP_CUDA_DEVICE_GET_ATTRIBUTE: u16 = 0x0A05;
pub const OP_CUDA_CTX_CREATE: u16 = 0x0A06;
pub const OP_CUDA_CTX_DESTROY: u16 = 0x0A07;
pub const OP_CUDA_CTX_SYNCHRONIZE: u16 = 0x0A08;
pub const OP_CUDA_MEM_ALLOC: u16 = 0x0A09;
pub const OP_CUDA_MEM_FREE: u16 = 0x0A0A;
pub const OP_CUDA_MEMCPY_HTOD: u16 = 0x0A0B;
pub const OP_CUDA_MEMCPY_DTOH: u16 = 0x0A0C;
pub const OP_CUDA_MEMCPY_DTOD: u16 = 0x0A0D;
pub const OP_CUDA_MEMSET_D8: u16 = 0x0A0E;
pub const OP_CUDA_MEMSET_D32: u16 = 0x0A0F;
pub const OP_CUDA_MODULE_LOAD_DATA: u16 = 0x0A10;
pub const OP_CUDA_MODULE_UNLOAD: u16 = 0x0A11;
pub const OP_CUDA_MODULE_GET_FUNCTION: u16 = 0x0A12;
pub const OP_CUDA_LAUNCH_KERNEL: u16 = 0x0A13;
pub const OP_CUDA_STREAM_CREATE: u16 = 0x0A14;
pub const OP_CUDA_STREAM_DESTROY: u16 = 0x0A15;
pub const OP_CUDA_STREAM_SYNCHRONIZE: u16 = 0x0A16;
pub const OP_CUDA_EVENT_CREATE: u16 = 0x0A17;
pub const OP_CUDA_EVENT_DESTROY: u16 = 0x0A18;
pub const OP_CUDA_EVENT_RECORD: u16 = 0x0A19;
pub const OP_CUDA_EVENT_SYNCHRONIZE: u16 = 0x0A1A;
pub const OP_CUDA_MEM_GET_INFO: u16 = 0x0A1B;
pub const OP_CUDA_DEVICE_GET_UUID: u16 = 0x0A1C;
pub const OP_CUDA_DEVICE_GET_PCI_BUS_ID: u16 = 0x0A1D;
pub const OP_CUDA_STREAM_WAIT_EVENT: u16 = 0x0A1E;
pub const OP_CUDA_STREAM_QUERY: u16 = 0x0A1F;
pub const OP_CUDA_EVENT_QUERY: u16 = 0x0A20;
pub const OP_CUDA_EVENT_ELAPSED_TIME: u16 = 0x0A21;
pub const OP_CUDA_CTX_GET_LIMIT: u16 = 0x0A22;
pub const OP_CUDA_CTX_SET_LIMIT: u16 = 0x0A23;
pub const OP_CUDA_CTX_GET_STREAM_PRIORITY_RANGE: u16 = 0x0A24;
pub const OP_CUDA_MEMCPY_HTOD_ASYNC: u16 = 0x0A25;
pub const OP_CUDA_MEMCPY_DTOH_ASYNC: u16 = 0x0A26;
pub const OP_CUDA_MEMCPY_DTOD_ASYNC: u16 = 0x0A27;
pub const OP_CUDA_FUNC_GET_PARAM_INFO: u16 = 0x0A28;

/// Canonical C2 Bulk Arena packet payload contract:
/// When `FLAG_BULK_REF` is set on EITHER a G2H command packet or an H2G completion packet,
/// the ring packet payload is **strictly** the 16-byte `BulkArenaRef`, and the **entire**
/// serialized RPC request/response payload resides in the Bulk Data Arena.
#[inline]
pub fn encode_bulk_ref(r: &helios_shm::BulkArenaRef) -> [u8; 16] {
    r.to_le_bytes()
}

/// Decodes the canonical 16-byte `BulkArenaRef` ring payload when `FLAG_BULK_REF` is set (C2).
#[inline]
pub fn decode_bulk_ref(
    pkt_payload: &[u8],
) -> Result<helios_shm::BulkArenaRef, crate::codec::ProtoError> {
    if pkt_payload.len() != helios_shm::BulkArenaRef::SIZE {
        return Err(crate::codec::ProtoError::StreamFraming(format!(
            "FLAG_BULK_REF ring payload must be exactly 16 bytes, got {}",
            pkt_payload.len()
        )));
    }
    let arr: &[u8; 16] =
        pkt_payload
            .try_into()
            .map_err(|_| crate::codec::ProtoError::UnexpectedEof {
                need: 16,
                have: pkt_payload.len(),
            })?;
    Ok(helios_shm::BulkArenaRef::from_le_bytes(arr))
}

// ---------------------------------------------------------------------------
// Canonical 16-Byte Cross-Queue Causal Dependency Barrier (`OP_CTRL_WAIT_QUEUE_SEQ`)
// ---------------------------------------------------------------------------

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct WaitQueueSeqPayload {
    pub target_queue: u16,
    pub _pad: [u8; 6],
    pub target_seq: u64,
}

const _: () = {
    assert!(size_of::<WaitQueueSeqPayload>() == 16);
    assert!(align_of::<WaitQueueSeqPayload>() == 8);
    assert!(offset_of!(WaitQueueSeqPayload, target_queue) == 0);
    assert!(offset_of!(WaitQueueSeqPayload, _pad) == 2);
    assert!(offset_of!(WaitQueueSeqPayload, target_seq) == 8);
};

// ---------------------------------------------------------------------------
// Canonical Helios Protocol Error Codes (`FLAG_ERROR` completions)
// ---------------------------------------------------------------------------

#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HeliosErrorCode {
    Ok = 0,
    UnknownOpcode = 1,
    MalformedPayload = 2,
    InvalidHandle = 3,
    HandleCapExceeded = 4,
    VramQuotaExceeded = 5,
    AuthRejected = 6,
    ViewerClientRejected = 7,
    InvalidArenaRef = 8,
    DeviceLost = 9,
    SpirvValidationFailed = 10,
    UnsupportedFeature = 11,
    InternalError = 12,
}

impl HeliosErrorCode {
    pub fn from_raw(raw: u32) -> Self {
        match raw {
            0 => Self::Ok,
            1 => Self::UnknownOpcode,
            2 => Self::MalformedPayload,
            3 => Self::InvalidHandle,
            4 => Self::HandleCapExceeded,
            5 => Self::VramQuotaExceeded,
            6 => Self::AuthRejected,
            7 => Self::ViewerClientRejected,
            8 => Self::InvalidArenaRef,
            9 => Self::DeviceLost,
            10 => Self::SpirvValidationFailed,
            11 => Self::UnsupportedFeature,
            _ => Self::InternalError,
        }
    }
}
