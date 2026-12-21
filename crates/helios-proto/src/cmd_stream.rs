//! Zero-allocation 8-byte-aligned binary Vulkan command stream (`HCMD`, Spec 03 §5.3).
//!
//! Guest `helios-vk-icd` records all `vkCmd*` commands locally with zero wire traffic into
//! `CmdStreamWriter`, splicing secondary command buffers inline on `vkCmdExecuteCommands`.
//! Host `helios-host` copies the stream once into an 8-byte-aligned `AlignedBuf` and replays
//! records via `CmdStreamReader<'a>` with zero per-command heap allocations.

use crate::codec::ProtoError;
use crate::handle::HeliosHandle;
use bytemuck::{Pod, Zeroable};
use core::mem::{align_of, size_of};
use helios_shm::align_up_8;

pub const HCMD_MAGIC: [u8; 4] = *b"HCMD";
pub const HCMD_VERSION: u16 = 1;

pub const HCMD_FLAG_SECONDARY: u16 = 1 << 0;
pub const HCMD_FLAG_DYNAMIC_RENDERING: u16 = 1 << 1;

/// 16-byte header at offset 0 of every recorded `VkCommandBuffer` stream.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct CmdStreamHeader {
    pub magic: [u8; 4],
    pub version: u16,
    pub flags: u16,
    pub cmd_count: u32,
    pub total_bytes: u32,
}

const _: () = {
    assert!(size_of::<CmdStreamHeader>() == 16);
    assert!(align_of::<CmdStreamHeader>() == 4);
};

/// 8-byte header preceding every encoded `vkCmd*` record (always 8-byte aligned).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct CmdRecordHeader {
    pub opcode: u16,
    pub flags: u16,
    pub payload_len: u32,
}

const _: () = {
    assert!(size_of::<CmdRecordHeader>() == 8);
    assert!(align_of::<CmdRecordHeader>() == 4);
};

/// Canonical `HCMD` record opcodes `0x0001..=0x006F` (Spec 03 §5.3.3).
pub mod cmd_op {
    // 0x0001..=0x000F: Draw & Dispatch
    pub const DRAW: u16 = 0x0001;
    pub const DRAW_INDEXED: u16 = 0x0002;
    pub const DRAW_INDIRECT: u16 = 0x0003;
    pub const DRAW_INDEXED_INDIRECT: u16 = 0x0004;
    pub const DRAW_INDIRECT_COUNT: u16 = 0x0005;
    pub const DRAW_INDEXED_INDIRECT_COUNT: u16 = 0x0006;
    pub const DISPATCH: u16 = 0x0007;
    pub const DISPATCH_INDIRECT: u16 = 0x0008;
    pub const DISPATCH_BASE: u16 = 0x0009;

    // 0x0010..=0x001F: Pipeline, Bindings & Descriptors
    pub const BIND_PIPELINE: u16 = 0x0010;
    pub const BIND_DESCRIPTOR_SETS: u16 = 0x0011;
    pub const PUSH_CONSTANTS: u16 = 0x0012;
    pub const PUSH_DESCRIPTOR_SET: u16 = 0x0013;
    pub const BIND_VERTEX_BUFFERS: u16 = 0x0014;
    pub const BIND_VERTEX_BUFFERS2: u16 = 0x0015;
    pub const BIND_INDEX_BUFFER: u16 = 0x0016;
    pub const BIND_INDEX_BUFFER2: u16 = 0x0017;

    // 0x0020..=0x002F: Synchronization & Render Passes
    pub const PIPELINE_BARRIER2: u16 = 0x0020;
    pub const SET_EVENT2: u16 = 0x0021;
    pub const RESET_EVENT2: u16 = 0x0022;
    pub const WAIT_EVENTS2: u16 = 0x0023;
    pub const BEGIN_RENDERING: u16 = 0x0024;
    pub const END_RENDERING: u16 = 0x0025;
    pub const BEGIN_RENDER_PASS2: u16 = 0x0026;
    pub const NEXT_SUBPASS2: u16 = 0x0027;
    pub const END_RENDER_PASS2: u16 = 0x0028;
    pub const CLEAR_ATTACHMENTS: u16 = 0x0029;

    // 0x0030..=0x003F: Transfer, Clears & Core Dynamic State + EDS1
    pub const COPY_BUFFER2: u16 = 0x0030;
    pub const COPY_IMAGE2: u16 = 0x0031;
    pub const COPY_BUFFER_TO_IMAGE2: u16 = 0x0032;
    pub const COPY_IMAGE_TO_BUFFER2: u16 = 0x0033;
    pub const BLIT_IMAGE2: u16 = 0x0034;
    pub const RESOLVE_IMAGE2: u16 = 0x0035;
    pub const FILL_BUFFER: u16 = 0x0036;
    pub const UPDATE_BUFFER: u16 = 0x0037;
    pub const CLEAR_COLOR_IMAGE: u16 = 0x0038;
    pub const CLEAR_DEPTH_STENCIL_IMAGE: u16 = 0x0039;
    pub const SET_VIEWPORT_WITH_COUNT: u16 = 0x003A;
    pub const SET_SCISSOR_WITH_COUNT: u16 = 0x003B;
    pub const SET_BLEND_CONSTANTS: u16 = 0x003C;
    pub const SET_LINE_WIDTH: u16 = 0x003D;
    pub const SET_DEPTH_BIAS: u16 = 0x003E;
    pub const SET_DEPTH_BOUNDS: u16 = 0x003F;

    // 0x0040..=0x004F: EDS1/2, Stencil, Queries & Transform Feedback
    pub const SET_STENCIL_MASK_REF: u16 = 0x0040;
    pub const SET_CULL_FRONT_TOPOLOGY: u16 = 0x0041;
    pub const SET_DEPTH_STENCIL_ENABLE_OPS: u16 = 0x0042;
    pub const SET_EDS2_STATE: u16 = 0x0043;
    pub const RESET_QUERY_POOL: u16 = 0x0044;
    pub const BEGIN_END_QUERY: u16 = 0x0045;
    pub const WRITE_TIMESTAMP2: u16 = 0x0046;
    pub const COPY_QUERY_POOL_RESULTS: u16 = 0x0047;
    pub const BIND_TRANSFORM_FEEDBACK_BUFFERS: u16 = 0x004A;
    pub const BEGIN_TRANSFORM_FEEDBACK: u16 = 0x004B;
    pub const END_TRANSFORM_FEEDBACK: u16 = 0x004C;
    pub const BEGIN_QUERY_INDEXED: u16 = 0x004D;
    pub const END_QUERY_INDEXED: u16 = 0x004E;
    pub const DRAW_INDIRECT_BYTE_COUNT: u16 = 0x004F;

    // 0x0050..=0x005F: EDS3 & Conditional Rendering
    pub const SET_POLYGON_MODE: u16 = 0x0050;
    pub const SET_RASTERIZATION_SAMPLES: u16 = 0x0051;
    pub const SET_SAMPLE_MASK: u16 = 0x0052;
    pub const SET_ALPHA_TO_COVERAGE_ENABLE: u16 = 0x0053;
    pub const SET_ALPHA_TO_ONE_ENABLE: u16 = 0x0054;
    pub const SET_LOGIC_OP_ENABLE: u16 = 0x0055;
    pub const SET_COLOR_BLEND_ENABLE: u16 = 0x0056;
    pub const SET_COLOR_BLEND_EQUATION: u16 = 0x0057;
    pub const SET_COLOR_WRITE_MASK: u16 = 0x0058;
    pub const SET_COLOR_WRITE_ENABLE: u16 = 0x0059;
    pub const SET_DEPTH_CLAMP_ENABLE: u16 = 0x005A;
    pub const SET_DEPTH_CLIP_ENABLE: u16 = 0x005B;
    pub const SET_PROVOKING_VERTEX_MODE: u16 = 0x005C;
    pub const SET_LINE_RASTERIZATION_MODE: u16 = 0x005D;
    pub const BEGIN_CONDITIONAL_RENDERING: u16 = 0x005E;
    pub const END_CONDITIONAL_RENDERING: u16 = 0x005F;

    // 0x0060..=0x006F: Debug Utils Labels & Additional Dynamic States (EDS3 / Line Stipple)
    pub const BEGIN_DEBUG_UTILS_LABEL: u16 = 0x0060;
    pub const END_DEBUG_UTILS_LABEL: u16 = 0x0061;
    pub const INSERT_DEBUG_UTILS_LABEL: u16 = 0x0062;
    pub const SET_DEPTH_CLIP_NEGATIVE_ONE_TO_ONE: u16 = 0x0063;
    pub const SET_LINE_STIPPLE: u16 = 0x0064;
    pub const SET_LINE_STIPPLE_ENABLE: u16 = 0x0065;
    pub const SET_TESSELLATION_DOMAIN_ORIGIN: u16 = 0x0066;
    pub const SET_RASTERIZATION_STREAM: u16 = 0x0067;
}

// ---------------------------------------------------------------------------
// Hot-Path Zero-Copy POD Command Argument Structs
// ---------------------------------------------------------------------------

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct CmdDrawArgs {
    pub vertex_count: u32,
    pub instance_count: u32,
    pub first_vertex: u32,
    pub first_instance: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct CmdDrawIndexedArgs {
    pub index_count: u32,
    pub instance_count: u32,
    pub first_index: u32,
    pub vertex_offset: i32,
    pub first_instance: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct CmdDispatchArgs {
    pub group_count_x: u32,
    pub group_count_y: u32,
    pub group_count_z: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct CmdBindPipelineArgs {
    pub pipeline: HeliosHandle,
    pub bind_point: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct CmdBindDescriptorSetsHeader {
    pub layout: HeliosHandle,
    pub bind_point: u32,
    pub first_set: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct CmdPushConstantsHeader {
    pub layout: HeliosHandle,
    pub stage_flags: u32,
    pub offset: u32,
    pub size: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct CmdBindIndexBufferArgs {
    pub buffer: HeliosHandle,
    pub offset: u64,
    pub size: u64,
    pub index_type: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct CmdCopyBufferHeader {
    pub src_buffer: HeliosHandle,
    pub dst_buffer: HeliosHandle,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct CmdBufferCopyRegion {
    pub src_offset: u64,
    pub dst_offset: u64,
    pub size: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct CmdFillBufferArgs {
    pub dst_buffer: HeliosHandle,
    pub dst_offset: u64,
    pub size: u64,
    pub data: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct CmdMemoryBarrier2Pod {
    pub src_stage_mask: u64,
    pub src_access_mask: u64,
    pub dst_stage_mask: u64,
    pub dst_access_mask: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct CmdBufferBarrier2Pod {
    pub src_stage_mask: u64,
    pub src_access_mask: u64,
    pub dst_stage_mask: u64,
    pub dst_access_mask: u64,
    pub src_queue_family: u32,
    pub dst_queue_family: u32,
    pub buffer: HeliosHandle,
    pub offset: u64,
    pub size: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct CmdImageBarrier2Pod {
    pub src_stage_mask: u64,
    pub src_access_mask: u64,
    pub dst_stage_mask: u64,
    pub dst_access_mask: u64,
    pub old_layout: i32,
    pub new_layout: i32,
    pub src_queue_family: u32,
    pub dst_queue_family: u32,
    pub image: HeliosHandle,
    pub aspect_mask: u32,
    pub base_mip_level: u32,
    pub level_count: u32,
    pub base_array_layer: u32,
    pub layer_count: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct CmdViewportPod {
    pub x: f32,
    pub y: f32,
    pub width: f32,
    pub height: f32,
    pub min_depth: f32,
    pub max_depth: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct CmdRect2DPod {
    pub x: i32,
    pub y: i32,
    pub width: u32,
    pub height: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct CmdWriteTimestamp2Args {
    pub stage_mask: u64,
    pub query_pool: HeliosHandle,
    pub query: u32,
    pub _pad: u32,
}

/// Header for `cmd_op::SET_EVENT2` (`0x0021`), followed by `mems`, `bufs`, `imgs` barrier slices.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct CmdSetEvent2Header {
    pub event: HeliosHandle,
}

/// Payload for `cmd_op::RESET_EVENT2` (`0x0022`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct CmdResetEvent2Args {
    pub event: HeliosHandle,
    pub stage_mask: u64,
}

/// Header for `cmd_op::WAIT_EVENTS2` (`0x0023`), followed by `events: [HeliosHandle]`
/// and `dep_count` triples of `(mems, bufs, imgs)` barrier slices.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct CmdWaitEvents2Header {
    pub dep_count: u32,
    pub _pad: u32,
}

// ---------------------------------------------------------------------------
// Extended Vulkan 1.3 + Dynamic Rendering + Transfer + EDS1/2/3 POD Records
// ---------------------------------------------------------------------------

/// 16-byte raw union-compatible `VkClearValue` (color `[f32/i32/u32; 4]` or `[depth_f32_bits, stencil_u32, 0, 0]`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct CmdClearValuePod {
    pub words: [u32; 4],
}

impl CmdClearValuePod {
    #[inline]
    pub fn color_f32(r: f32, g: f32, b: f32, a: f32) -> Self {
        Self {
            words: [r.to_bits(), g.to_bits(), b.to_bits(), a.to_bits()],
        }
    }

    #[inline]
    pub fn depth_stencil(depth: f32, stencil: u32) -> Self {
        Self {
            words: [depth.to_bits(), stencil, 0, 0],
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct CmdRenderingAttachmentPod {
    pub image_view: HeliosHandle,
    pub resolve_image_view: HeliosHandle,
    pub image_layout: i32,
    pub resolve_mode: u32,
    pub resolve_image_layout: i32,
    pub load_op: i32,
    pub store_op: i32,
    pub _pad: u32,
    pub clear_value: CmdClearValuePod,
}

/// Header for `cmd_op::BEGIN_RENDERING` (`0x0024`), followed by `color_attachments: [CmdRenderingAttachmentPod]`,
/// optional `depth_attachment` (when `has_depth != 0`), and optional `stencil_attachment` (when `has_stencil != 0`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct CmdBeginRenderingHeader {
    pub flags: u32,
    pub layer_count: u32,
    pub view_mask: u32,
    pub has_depth: u8,
    pub has_stencil: u8,
    pub _pad: [u8; 2],
    pub render_area: CmdRect2DPod,
}

/// Header for `cmd_op::BEGIN_RENDER_PASS2` (`0x0026`), followed by `clear_values: [CmdClearValuePod]`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct CmdBeginRenderPassHeader {
    pub render_pass: HeliosHandle,
    pub framebuffer: HeliosHandle,
    pub render_area: CmdRect2DPod,
    pub contents: i32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct CmdNextSubpassArgs {
    pub contents: i32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct CmdImageSubresourceLayersPod {
    pub aspect_mask: u32,
    pub mip_level: u32,
    pub base_array_layer: u32,
    pub layer_count: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct CmdImageSubresourceRangePod {
    pub aspect_mask: u32,
    pub base_mip_level: u32,
    pub level_count: u32,
    pub base_array_layer: u32,
    pub layer_count: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct CmdCopyImageHeader {
    pub src_image: HeliosHandle,
    pub dst_image: HeliosHandle,
    pub src_image_layout: i32,
    pub dst_image_layout: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct CmdImageCopyRegion {
    pub src_subresource: CmdImageSubresourceLayersPod,
    pub src_offset: [i32; 3],
    pub _pad0: u32,
    pub dst_subresource: CmdImageSubresourceLayersPod,
    pub dst_offset: [i32; 3],
    pub _pad1: u32,
    pub extent: [u32; 3],
    pub _pad2: u32,
}

/// Shared header for both `cmd_op::COPY_BUFFER_TO_IMAGE2` (`0x0032`) and `cmd_op::COPY_IMAGE_TO_BUFFER2` (`0x0033`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct CmdCopyBufferImageHeader {
    pub buffer: HeliosHandle,
    pub image: HeliosHandle,
    pub image_layout: i32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct CmdBufferImageCopyRegion {
    pub buffer_offset: u64,
    pub buffer_row_length: u32,
    pub buffer_image_height: u32,
    pub image_subresource: CmdImageSubresourceLayersPod,
    pub image_offset: [i32; 3],
    pub _pad0: u32,
    pub image_extent: [u32; 3],
    pub _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct CmdBlitImageHeader {
    pub src_image: HeliosHandle,
    pub dst_image: HeliosHandle,
    pub src_image_layout: i32,
    pub dst_image_layout: i32,
    pub filter: i32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct CmdImageBlitRegion {
    pub src_subresource: CmdImageSubresourceLayersPod,
    pub src_offsets: [[i32; 3]; 2],
    pub dst_subresource: CmdImageSubresourceLayersPod,
    pub dst_offsets: [[i32; 3]; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct CmdResolveImageHeader {
    pub src_image: HeliosHandle,
    pub dst_image: HeliosHandle,
    pub src_image_layout: i32,
    pub dst_image_layout: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct CmdImageResolveRegion {
    pub src_subresource: CmdImageSubresourceLayersPod,
    pub src_offset: [i32; 3],
    pub _pad0: u32,
    pub dst_subresource: CmdImageSubresourceLayersPod,
    pub dst_offset: [i32; 3],
    pub _pad1: u32,
    pub extent: [u32; 3],
    pub _pad2: u32,
}

/// Header for `cmd_op::CLEAR_COLOR_IMAGE` (`0x0038`), followed by `ranges: [CmdImageSubresourceRangePod]`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct CmdClearColorImageHeader {
    pub image: HeliosHandle,
    pub image_layout: i32,
    pub _pad: u32,
    pub color: CmdClearValuePod,
}

/// Header for `cmd_op::CLEAR_DEPTH_STENCIL_IMAGE` (`0x0039`), followed by `ranges: [CmdImageSubresourceRangePod]`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct CmdClearDepthStencilImageHeader {
    pub image: HeliosHandle,
    pub image_layout: i32,
    pub depth: f32,
    pub stencil: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct CmdClearAttachmentPod {
    pub aspect_mask: u32,
    pub color_attachment: u32,
    pub clear_value: CmdClearValuePod,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct CmdClearRectPod {
    pub rect: CmdRect2DPod,
    pub base_array_layer: u32,
    pub layer_count: u32,
}

/// Header for `cmd_op::CLEAR_ATTACHMENTS` (`0x0029`), followed by `attachments: [CmdClearAttachmentPod]`
/// and `rects: [CmdClearRectPod]`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct CmdClearAttachmentsHeader {
    pub attachment_count: u32,
    pub rect_count: u32,
}

/// Header for `cmd_op::UPDATE_BUFFER` (`0x0037`), followed by `write_bytes(data)`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct CmdUpdateBufferHeader {
    pub dst_buffer: HeliosHandle,
    pub dst_offset: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct CmdDrawIndirectArgs {
    pub buffer: HeliosHandle,
    pub offset: u64,
    pub draw_count: u32,
    pub stride: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct CmdDrawIndexedIndirectArgs {
    pub buffer: HeliosHandle,
    pub offset: u64,
    pub draw_count: u32,
    pub stride: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct CmdDrawIndirectCountArgs {
    pub buffer: HeliosHandle,
    pub offset: u64,
    pub count_buffer: HeliosHandle,
    pub count_buffer_offset: u64,
    pub max_draw_count: u32,
    pub stride: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct CmdDispatchIndirectArgs {
    pub buffer: HeliosHandle,
    pub offset: u64,
}

/// Header for `cmd_op::PUSH_DESCRIPTOR_SET` (`0x0013`), followed by `write_bytes(encoded_writes)`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct CmdPushDescriptorSetHeader {
    pub layout: HeliosHandle,
    pub bind_point: u32,
    pub set: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct CmdBeginQueryArgs {
    pub query_pool: HeliosHandle,
    pub query: u32,
    pub flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct CmdEndQueryArgs {
    pub query_pool: HeliosHandle,
    pub query: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct CmdResetQueryPoolArgs {
    pub query_pool: HeliosHandle,
    pub first_query: u32,
    pub query_count: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct CmdCopyQueryPoolResultsArgs {
    pub query_pool: HeliosHandle,
    pub dst_buffer: HeliosHandle,
    pub dst_offset: u64,
    pub stride: u64,
    pub first_query: u32,
    pub query_count: u32,
    pub flags: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct CmdSetBlendConstantsArgs {
    pub constants: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct CmdSetLineWidthArgs {
    pub line_width: f32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct CmdSetDepthBiasArgs {
    pub constant_factor: f32,
    pub clamp: f32,
    pub slope_factor: f32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct CmdSetDepthBoundsArgs {
    pub min_depth_bounds: f32,
    pub max_depth_bounds: f32,
}

/// `cmd_op::SET_STENCIL_MASK_REF` (`0x0040`): `kind`: 0=CompareMask, 1=WriteMask, 2=Reference.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct CmdSetStencilRefMaskArgs {
    pub face_mask: u32,
    pub value: u32,
    pub kind: u32,
    pub _pad: u32,
}

/// `cmd_op::SET_CULL_FRONT_TOPOLOGY` (`0x0041`, EDS1): `field`: 0=CullMode, 1=FrontFace, 2=PrimitiveTopology.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct CmdSetCullFrontTopologyArgs {
    pub field: u32,
    pub value: u32,
}

/// `cmd_op::SET_DEPTH_STENCIL_ENABLE_OPS` (`0x0042`, EDS1):
/// `field`: 0=DepthTestEnable, 1=DepthWriteEnable, 2=DepthCompareOp, 3=DepthBoundsTestEnable,
/// 4=StencilTestEnable, 5=StencilOp (`face_mask`, `fail_op`, `pass_op`, `depth_fail_op`, `compare_op`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct CmdSetDepthStencilEnableOpsArgs {
    pub field: u32,
    pub value_or_face: u32,
    pub fail_op: i32,
    pub pass_op: i32,
    pub depth_fail_op: i32,
    pub compare_op: i32,
}

/// `cmd_op::SET_EDS2_STATE` (`0x0043`, EDS2):
/// `field`: 0=RasterizerDiscardEnable, 1=DepthBiasEnable, 2=PrimitiveRestartEnable,
/// 3=PatchControlPoints, 4=LogicOp.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct CmdSetEds2StateArgs {
    pub field: u32,
    pub value: u32,
}

/// Generic single-u32 EDS3 dynamic state argument (`PolygonMode`, `RasterizationSamples`,
/// `AlphaToCoverageEnable`, `AlphaToOneEnable`, `LogicOpEnable`, `DepthClampEnable`, `DepthClipEnable`,
/// `ProvokingVertexMode`, `LineRasterizationMode`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct CmdSetU32Arg {
    pub value: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct CmdSetColorBlendEquationPod {
    pub src_color_blend_factor: i32,
    pub dst_color_blend_factor: i32,
    pub color_blend_op: i32,
    pub src_alpha_blend_factor: i32,
    pub dst_alpha_blend_factor: i32,
    pub alpha_blend_op: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct CmdBindTransformFeedbackHeader {
    pub first_binding: u32,
    pub has_sizes: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct CmdBeginEndTransformFeedbackHeader {
    pub first_counter_buffer: u32,
    pub has_offsets: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct CmdQueryIndexedArgs {
    pub query_pool: HeliosHandle,
    pub query: u32,
    pub flags: u32,
    pub index: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct CmdDrawIndirectByteCountArgs {
    pub counter_buffer: HeliosHandle,
    pub counter_buffer_offset: u64,
    pub instance_count: u32,
    pub first_instance: u32,
    pub counter_offset: u32,
    pub vertex_stride: u32,
}

// ---------------------------------------------------------------------------
// 8-Byte-Aligned Reusable Host/Guest Buffer (`AlignedBuf`, `#![forbid(unsafe_code)]`)
// ---------------------------------------------------------------------------

/// 8-byte-aligned byte buffer backed by `Vec<u64>`, enabling zero-unsafe `bytemuck::try_from_bytes`
/// and `bytemuck::try_cast_slice` without alignment faults.
#[derive(Clone, Debug, Default)]
pub struct AlignedBuf {
    words: Vec<u64>,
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
    pub fn push_record_with(&mut self, opcode: u16, flags: u16, f: impl FnOnce(&mut RecordBuilder<'_>)) {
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
    pub fn next_record(&mut self) -> Result<Option<(CmdRecordHeader, CmdRecordReader<'a>)>, ProtoError> {
        if self.remaining_cmds == 0 {
            if self.pos != self.buf.len() {
                return Err(ProtoError::TrailingBytes(self.buf.len() - self.pos));
            }
            return Ok(None);
        }
        let hdr_end = self.pos.checked_add(8).ok_or(ProtoError::UnexpectedEof {
            need: 8,
            have: 0,
        })?;
        let hdr_slice = self.buf.get(self.pos..hdr_end).ok_or(ProtoError::UnexpectedEof {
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
        let end = self.pos.checked_add(4).ok_or(ProtoError::UnexpectedEof {
            need: 4,
            have: 0,
        })?;
        let s = self.buf.get(self.pos..end).ok_or(ProtoError::UnexpectedEof {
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
        let end = self.pos.checked_add(size).ok_or(ProtoError::UnexpectedEof {
            need: size,
            have: 0,
        })?;
        let slice = self.buf.get(self.pos..end).ok_or(ProtoError::UnexpectedEof {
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
        let slice = self.buf.get(self.pos..end).ok_or(ProtoError::UnexpectedEof {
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
        let end = self.pos.checked_add(len).ok_or(ProtoError::UnexpectedEof {
            need: len,
            have: 0,
        })?;
        let slice = self.buf.get(self.pos..end).ok_or(ProtoError::UnexpectedEof {
            need: len,
            have: self.remaining(),
        })?;
        self.pos = align_up_8(end).min(self.buf.len());
        Ok(slice)
    }
}
