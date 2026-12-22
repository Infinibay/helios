//! Zero-copy POD command argument records for the `HCMD` binary command stream.

use crate::handle::HeliosHandle;
use bytemuck::{Pod, Zeroable};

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
/// optional `depth_attachment` (when `has_depth != 0`), optional `stencil_attachment` (when `has_stencil != 0`),
/// and optional `CmdRenderingFsrPod` (when `has_fsr != 0`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct CmdBeginRenderingHeader {
    pub flags: u32,
    pub layer_count: u32,
    pub view_mask: u32,
    pub has_depth: u8,
    pub has_stencil: u8,
    pub has_fsr: u8,
    pub _pad: u8,
    pub render_area: CmdRect2DPod,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct CmdRenderingFsrPod {
    pub image_view: HeliosHandle,
    pub image_layout: i32,
    pub texel_width: u32,
    pub texel_height: u32,
    pub _pad: u32,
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

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct CmdBeginConditionalRenderingArgs {
    pub buffer: HeliosHandle,
    pub offset: u64,
    pub flags: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct CmdSetF32Arg {
    pub value: f32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct CmdSetFragmentShadingRateArgs {
    pub width: u32,
    pub height: u32,
    pub combiner_op_0: i32,
    pub combiner_op_1: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct CmdDrawMeshTasksArgs {
    pub group_count_x: u32,
    pub group_count_y: u32,
    pub group_count_z: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct CmdDrawMeshTasksIndirectArgs {
    pub buffer: HeliosHandle,
    pub offset: u64,
    pub draw_count: u32,
    pub stride: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct CmdDrawMeshTasksIndirectCountArgs {
    pub buffer: HeliosHandle,
    pub offset: u64,
    pub count_buffer: HeliosHandle,
    pub count_buffer_offset: u64,
    pub max_draw_count: u32,
    pub stride: u32,
}

/// Header for `cmd_op::SET_RENDERING_INPUT_ATTACHMENT_INDICES` (`0x006F`), followed by `color_indices: [u32]`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct CmdSetRenderingInputAttachmentIndicesHeader {
    pub has_depth: u8,
    pub has_stencil: u8,
    pub has_color_slice: u8,
    pub _pad: u8,
    pub depth_index: u32,
    pub stencil_index: u32,
    pub _pad2: u32,
}
