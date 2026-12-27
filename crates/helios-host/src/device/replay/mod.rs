//! Full Vulkan 1.3 + Dynamic Rendering + Transfer + EDS1/2/3 `HCMD` Stream Replay Engine
//! for `VmVkDevice` (C7, Spec 03 §5.3).

use super::VmVkDevice;
use ash::vk;
use helios_proto::cmd_stream::{
    cmd_op, CmdBeginConditionalRenderingArgs, CmdBeginEndTransformFeedbackHeader,
    CmdBeginQueryArgs, CmdBeginRenderPassHeader, CmdBeginRenderingHeader,
    CmdBindDescriptorSetsHeader, CmdBindIndexBufferArgs, CmdBindPipelineArgs,
    CmdBindTransformFeedbackHeader, CmdBlitImageHeader, CmdBufferBarrier2Pod, CmdBufferCopyRegion,
    CmdBufferImageCopyRegion, CmdClearAttachmentPod, CmdClearAttachmentsHeader,
    CmdClearColorImageHeader, CmdClearDepthStencilImageHeader, CmdClearRectPod, CmdClearValuePod,
    CmdCopyBufferHeader, CmdCopyBufferImageHeader, CmdCopyImageHeader, CmdCopyQueryPoolResultsArgs,
    CmdDispatchArgs, CmdDispatchIndirectArgs, CmdDrawArgs, CmdDrawIndexedArgs,
    CmdDrawIndexedIndirectArgs, CmdDrawIndirectArgs, CmdDrawIndirectByteCountArgs,
    CmdDrawIndirectCountArgs, CmdDrawMeshTasksArgs, CmdDrawMeshTasksIndirectArgs,
    CmdDrawMeshTasksIndirectCountArgs, CmdEndQueryArgs, CmdFillBufferArgs, CmdImageBarrier2Pod,
    CmdImageBlitRegion, CmdImageCopyRegion, CmdImageResolveRegion, CmdImageSubresourceLayersPod,
    CmdImageSubresourceRangePod, CmdMemoryBarrier2Pod, CmdNextSubpassArgs, CmdPushConstantsHeader,
    CmdPushDescriptorSetHeader, CmdQueryIndexedArgs, CmdRect2DPod, CmdRenderingAttachmentPod,
    CmdRenderingFsrPod, CmdResetEvent2Args, CmdResetQueryPoolArgs, CmdResolveImageHeader,
    CmdSetBlendConstantsArgs, CmdSetColorBlendEquationPod, CmdSetCullFrontTopologyArgs,
    CmdSetDepthBiasArgs, CmdSetDepthBoundsArgs, CmdSetDepthStencilEnableOpsArgs,
    CmdSetEds2StateArgs, CmdSetEvent2Header, CmdSetF32Arg, CmdSetFragmentShadingRateArgs,
    CmdSetLineWidthArgs, CmdSetRenderingInputAttachmentIndicesHeader, CmdSetStencilRefMaskArgs,
    CmdSetU32Arg, CmdStreamReader, CmdUpdateBufferHeader, CmdViewportPod, CmdWaitEvents2Header,
    CmdWriteTimestamp2Args,
};
use helios_proto::codec::BinReader;
use helios_proto::handle::HeliosHandle;
use helios_proto::vulkan::{eds3_bit, UpdateDescriptorSetsReq};

#[inline]
pub(super) fn to_vk_clear_value(pod: CmdClearValuePod) -> vk::ClearValue {
    vk::ClearValue {
        color: vk::ClearColorValue { uint32: pod.words },
    }
}

#[inline]
pub(super) fn to_vk_subresource_layers(
    p: CmdImageSubresourceLayersPod,
) -> vk::ImageSubresourceLayers {
    vk::ImageSubresourceLayers {
        aspect_mask: vk::ImageAspectFlags::from_raw(p.aspect_mask),
        mip_level: p.mip_level,
        base_array_layer: p.base_array_layer,
        layer_count: p.layer_count,
    }
}

#[inline]
pub(super) fn to_vk_subresource_range(p: CmdImageSubresourceRangePod) -> vk::ImageSubresourceRange {
    vk::ImageSubresourceRange {
        aspect_mask: vk::ImageAspectFlags::from_raw(p.aspect_mask),
        base_mip_level: p.base_mip_level,
        level_count: p.level_count,
        base_array_layer: p.base_array_layer,
        layer_count: p.layer_count,
    }
}

/// Narrow Vulkan 1.3 `PipelineStageFlags2` down to Vulkan 1.0 `PipelineStageFlags` for `!supports_sync2` fallback.
#[inline]
pub(super) fn stage2_to_stage1(raw: u64) -> vk::PipelineStageFlags {
    let mut out = vk::PipelineStageFlags::from_raw((raw & 0x0001_FFFF) as u32);
    if (raw & vk::PipelineStageFlags2::COPY.as_raw()) != 0
        || (raw & vk::PipelineStageFlags2::RESOLVE.as_raw()) != 0
        || (raw & vk::PipelineStageFlags2::BLIT.as_raw()) != 0
        || (raw & vk::PipelineStageFlags2::CLEAR.as_raw()) != 0
    {
        out |= vk::PipelineStageFlags::TRANSFER;
    }
    if (raw & vk::PipelineStageFlags2::INDEX_INPUT.as_raw()) != 0
        || (raw & vk::PipelineStageFlags2::VERTEX_ATTRIBUTE_INPUT.as_raw()) != 0
    {
        out |= vk::PipelineStageFlags::VERTEX_INPUT;
    }
    if (raw & vk::PipelineStageFlags2::PRE_RASTERIZATION_SHADERS.as_raw()) != 0 {
        out |= vk::PipelineStageFlags::VERTEX_SHADER;
    }
    if (raw & vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR.as_raw()) != 0
        || (raw & vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_COPY_KHR.as_raw()) != 0
    {
        out |= vk::PipelineStageFlags::ACCELERATION_STRUCTURE_BUILD_KHR;
    }
    if (raw & vk::PipelineStageFlags2::RAY_TRACING_SHADER_KHR.as_raw()) != 0 {
        out |= vk::PipelineStageFlags::RAY_TRACING_SHADER_KHR;
    }
    if (raw & vk::PipelineStageFlags2::CONDITIONAL_RENDERING_EXT.as_raw()) != 0 {
        out |= vk::PipelineStageFlags::CONDITIONAL_RENDERING_EXT;
    }
    if out.is_empty() {
        out = vk::PipelineStageFlags::ALL_COMMANDS;
    }
    out
}

/// Narrow Vulkan 1.3 `AccessFlags2` down to Vulkan 1.0 `AccessFlags` for `!supports_sync2` fallback.
#[inline]
pub(super) fn access2_to_access1(raw: u64) -> vk::AccessFlags {
    let mut out = vk::AccessFlags::from_raw((raw & 0x0001_FFFF) as u32);
    if (raw & vk::AccessFlags2::SHADER_SAMPLED_READ.as_raw()) != 0
        || (raw & vk::AccessFlags2::SHADER_STORAGE_READ.as_raw()) != 0
    {
        out |= vk::AccessFlags::SHADER_READ;
    }
    if (raw & vk::AccessFlags2::SHADER_STORAGE_WRITE.as_raw()) != 0 {
        out |= vk::AccessFlags::SHADER_WRITE;
    }
    if (raw & vk::AccessFlags2::ACCELERATION_STRUCTURE_READ_KHR.as_raw()) != 0 {
        out |= vk::AccessFlags::ACCELERATION_STRUCTURE_READ_KHR;
    }
    if (raw & vk::AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR.as_raw()) != 0 {
        out |= vk::AccessFlags::ACCELERATION_STRUCTURE_WRITE_KHR;
    }
    if (raw & vk::AccessFlags2::CONDITIONAL_RENDERING_READ_EXT.as_raw()) != 0 {
        out |= vk::AccessFlags::CONDITIONAL_RENDERING_READ_EXT;
    }
    out
}

mod draw;
mod ray_tracing;
mod state_queries;
mod sync_render;
mod transfer;

impl VmVkDevice {
    /// Replays an `HCMD` binary command stream into `cmd_buf` with reusable scratch buffers
    /// and full Vulkan 1.3 + dynamic rendering + transfer + EDS1/2/3 coverage.
    pub fn replay_hcmd_stream(
        &mut self,
        cmd_buf: vk::CommandBuffer,
        stream_bytes: &[u8],
    ) -> Result<u32, String> {
        if stream_bytes.is_empty() {
            return Ok(0);
        }
        // Single copy into reusable 8-byte-aligned host-private `AlignedBuf` (TOCTOU safe!).
        // Temporarily swap out `aligned_stream` (zero-alloc) so sub-handlers can borrow `&mut self`.
        let mut aligned = std::mem::replace(
            &mut self.scratch.aligned_stream,
            helios_proto::cmd_stream::AlignedBuf::with_byte_capacity(0),
        );
        aligned.copy_from_slice(stream_bytes);
        let result = (|| -> Result<u32, String> {
            let mut reader = CmdStreamReader::new(aligned.as_bytes())
                .map_err(|e| format!("HCMD header invalid: {e}"))?;
            let mut count = 0u32;

            while let Some((rec_hdr, rec)) = reader
                .next_record()
                .map_err(|e| format!("HCMD record invalid: {e}"))?
            {
                count += 1;
                match rec_hdr.opcode {
                    0x0001..=0x0017 => self.replay_draw_and_bind(cmd_buf, rec_hdr, rec)?,
                    0x0020..=0x0029 => self.replay_sync_and_render(cmd_buf, rec_hdr, rec)?,
                    0x0030..=0x0039 => self.replay_transfer(cmd_buf, rec_hdr, rec)?,
                    0x0070..=0x007F => self.replay_ray_tracing(cmd_buf, rec_hdr, rec)?,
                    _ => self.replay_state_and_queries(cmd_buf, rec_hdr, rec)?,
                }
            }
            Ok(count)
        })();
        self.scratch.aligned_stream = aligned;
        result
    }
}
