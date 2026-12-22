//! Zero-allocation 8-byte-aligned binary Vulkan command stream (`HCMD`, Spec 03 §5.3).
//!
//! Guest `helios-vk-icd` records all `vkCmd*` commands locally with zero wire traffic into
//! `CmdStreamWriter`, splicing secondary command buffers inline on `vkCmdExecuteCommands`.
//! Host `helios-host` copies the stream once into an 8-byte-aligned `AlignedBuf` and replays
//! records via `CmdStreamReader<'a>` with zero per-command heap allocations.

mod aligned_buf;
mod reader;
mod records;
pub mod rt_records;
mod writer;

pub use aligned_buf::AlignedBuf;
pub use reader::{CmdRecordReader, CmdStreamReader};
pub use records::*;
pub use rt_records::*;
pub use writer::{CmdStreamWriter, RecordBuilder};

use bytemuck::{Pod, Zeroable};
use core::mem::size_of;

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
    pub const SET_CONSERVATIVE_RASTERIZATION_MODE: u16 = 0x0068;
    pub const SET_EXTRA_PRIMITIVE_OVERESTIMATION_SIZE: u16 = 0x0069;
    pub const SET_FRAGMENT_SHADING_RATE: u16 = 0x006A;
    pub const DRAW_MESH_TASKS: u16 = 0x006B;
    pub const DRAW_MESH_TASKS_INDIRECT: u16 = 0x006C;
    pub const DRAW_MESH_TASKS_INDIRECT_COUNT: u16 = 0x006D;
    pub const SET_RENDERING_ATTACHMENT_LOCATIONS: u16 = 0x006E;
    pub const SET_RENDERING_INPUT_ATTACHMENT_INDICES: u16 = 0x006F;

    // 0x0070..=0x007F: Vulkan Ray Tracing (AS build/copy/properties & TraceRays)
    pub use super::rt_records::rt_cmd_op::{
        BUILD_AS, BUILD_AS_INDIRECT, COPY_AS, COPY_AS_TO_MEMORY, COPY_MEMORY_TO_AS,
        SET_RT_PIPELINE_STACK_SIZE, TRACE_RAYS, TRACE_RAYS_INDIRECT, TRACE_RAYS_INDIRECT2,
        WRITE_AS_PROPERTIES,
    };
}
