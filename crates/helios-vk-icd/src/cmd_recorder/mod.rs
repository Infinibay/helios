//! Local guest-side `HCMD` Vulkan command buffer recorder (Class A Pure Local, 0 wire traffic
//! until `vkQueueSubmit` / `vkQueueSubmit2`, Spec 03 §1.2 & §5.3).

use ash::vk::{self, Handle};
use helios_proto::cmd_stream::{
    cmd_op, CmdBeginConditionalRenderingArgs, CmdBeginQueryArgs, CmdBeginRenderPassHeader,
    CmdBeginRenderingHeader, CmdBindDescriptorSetsHeader, CmdBindIndexBufferArgs,
    CmdBindPipelineArgs, CmdBlitImageHeader, CmdBufferBarrier2Pod, CmdBufferCopyRegion,
    CmdBufferImageCopyRegion, CmdClearAttachmentPod, CmdClearAttachmentsHeader,
    CmdClearColorImageHeader, CmdClearDepthStencilImageHeader, CmdClearRectPod, CmdClearValuePod,
    CmdCopyBufferHeader, CmdCopyBufferImageHeader, CmdCopyImageHeader, CmdCopyQueryPoolResultsArgs,
    CmdDispatchArgs, CmdDispatchIndirectArgs, CmdDrawArgs, CmdDrawIndexedArgs,
    CmdDrawIndexedIndirectArgs, CmdDrawIndirectArgs, CmdDrawIndirectCountArgs,
    CmdDrawMeshTasksArgs, CmdDrawMeshTasksIndirectArgs, CmdDrawMeshTasksIndirectCountArgs,
    CmdEndQueryArgs, CmdFillBufferArgs, CmdImageBarrier2Pod, CmdImageBlitRegion,
    CmdImageCopyRegion, CmdImageResolveRegion, CmdImageSubresourceLayersPod,
    CmdImageSubresourceRangePod, CmdMemoryBarrier2Pod, CmdNextSubpassArgs, CmdPushConstantsHeader,
    CmdPushDescriptorSetHeader, CmdRect2DPod, CmdRenderingAttachmentPod, CmdRenderingFsrPod,
    CmdResetEvent2Args, CmdResetQueryPoolArgs, CmdResolveImageHeader, CmdSetBlendConstantsArgs,
    CmdSetColorBlendEquationPod, CmdSetCullFrontTopologyArgs, CmdSetDepthBiasArgs,
    CmdSetDepthBoundsArgs, CmdSetDepthStencilEnableOpsArgs, CmdSetEds2StateArgs,
    CmdSetEvent2Header, CmdSetF32Arg, CmdSetFragmentShadingRateArgs, CmdSetLineWidthArgs,
    CmdSetRenderingInputAttachmentIndicesHeader, CmdSetStencilRefMaskArgs, CmdSetU32Arg,
    CmdStreamWriter, CmdUpdateBufferHeader, CmdViewportPod, CmdWaitEvents2Header,
    CmdWriteTimestamp2Args, HCMD_FLAG_DYNAMIC_RENDERING, HCMD_FLAG_SECONDARY,
};
use helios_proto::handle::HeliosHandle;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CmdBufLifecycle {
    Initial,
    Recording,
    Executable,
}

/// Converts a Vulkan `vk::ClearValue` union into a 16-byte POD [`CmdClearValuePod`].
#[inline]
pub fn clear_value_to_pod(v: &vk::ClearValue) -> CmdClearValuePod {
    // SAFETY: `vk::ClearValue` is a 16-byte C union of `[u32; 4]`-sized color/depth-stencil variants.
    let words = unsafe { v.color.uint32 };
    CmdClearValuePod { words }
}

/// Converts a Vulkan `vk::ClearColorValue` union into a 16-byte POD [`CmdClearValuePod`].
#[inline]
pub fn clear_color_to_pod(v: &vk::ClearColorValue) -> CmdClearValuePod {
    // SAFETY: `vk::ClearColorValue` is a 16-byte C union (`[u32; 4]` / `[f32; 4]` / `[i32; 4]`).
    let words = unsafe { v.uint32 };
    CmdClearValuePod { words }
}

#[inline]
pub fn subresource_layers_to_pod(s: &vk::ImageSubresourceLayers) -> CmdImageSubresourceLayersPod {
    CmdImageSubresourceLayersPod {
        aspect_mask: s.aspect_mask.as_raw(),
        mip_level: s.mip_level,
        base_array_layer: s.base_array_layer,
        layer_count: s.layer_count,
    }
}

#[inline]
pub fn subresource_range_to_pod(r: &vk::ImageSubresourceRange) -> CmdImageSubresourceRangePod {
    CmdImageSubresourceRangePod {
        aspect_mask: r.aspect_mask.as_raw(),
        base_mip_level: r.base_mip_level,
        level_count: r.level_count,
        base_array_layer: r.base_array_layer,
        layer_count: r.layer_count,
        _pad: 0,
    }
}

/// Guest-side command buffer state embedded inside `IcdCommandBuffer`.
pub struct CmdRecorder {
    pub level: vk::CommandBufferLevel,
    pub state: CmdBufLifecycle,
    pub writer: CmdStreamWriter,
    pub finalized_bytes: Vec<u8>,
    /// Exact `(buffer_handle, dst_offset, size)` byte ranges targeted by GPU-write transfer ops
    /// (`COPY_IMAGE_TO_BUFFER`, `COPY_BUFFER`, `FILL_BUFFER`, `UPDATE_BUFFER`,
    /// `COPY_QUERY_POOL_RESULTS`, transform feedback) so `HostShadow` readback only pulls exact
    /// GPU-written sub-ranges (`u64::MAX` = remainder of buffer) and never clobbers sibling
    /// slices inside 16 MiB DXVK ring buffers.
    pub gpu_write_ranges: Vec<(HeliosHandle, u64, u64)>,
    /// Set when any compute dispatch is recorded into this command buffer.
    pub has_compute_dispatch: bool,
}

impl CmdRecorder {
    pub fn new(level: vk::CommandBufferLevel) -> Self {
        let flags = if level == vk::CommandBufferLevel::SECONDARY {
            HCMD_FLAG_SECONDARY
        } else {
            0
        };
        Self {
            level,
            state: CmdBufLifecycle::Initial,
            writer: CmdStreamWriter::new(flags),
            finalized_bytes: Vec::new(),
            gpu_write_ranges: Vec::new(),
            has_compute_dispatch: false,
        }
    }

    pub fn begin(&mut self) {
        let flags = if self.level == vk::CommandBufferLevel::SECONDARY {
            HCMD_FLAG_SECONDARY
        } else {
            0
        };
        self.writer.reset(flags);
        self.finalized_bytes.clear();
        self.gpu_write_ranges.clear();
        self.has_compute_dispatch = false;
        self.state = CmdBufLifecycle::Recording;
    }

    pub fn end(&mut self) -> vk::Result {
        if self.state != CmdBufLifecycle::Recording {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        let finished = self.writer.finish();
        self.finalized_bytes.clear();
        self.finalized_bytes.extend_from_slice(finished);
        self.state = CmdBufLifecycle::Executable;
        vk::Result::SUCCESS
    }

    pub fn reset(&mut self) {
        let flags = if self.level == vk::CommandBufferLevel::SECONDARY {
            HCMD_FLAG_SECONDARY
        } else {
            0
        };
        self.writer.reset(flags);
        self.finalized_bytes.clear();
        self.gpu_write_ranges.clear();
        self.has_compute_dispatch = false;
        self.state = CmdBufLifecycle::Initial;
    }
}

mod bindings;
mod ray_tracing;
mod render_sync;
mod state_queries;
#[cfg(test)]
mod tests;
mod transfer;
