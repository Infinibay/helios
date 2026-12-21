//! Full Vulkan 1.3 + Dynamic Rendering + Transfer + EDS1/2/3 `HCMD` Stream Replay Engine
//! for `VmVkDevice` (C7, Spec 03 §5.3).

use crate::device::VmVkDevice;
use ash::vk;
use helios_proto::cmd_stream::{
    cmd_op, CmdBeginEndTransformFeedbackHeader, CmdBeginQueryArgs, CmdBeginRenderPassHeader,
    CmdBeginRenderingHeader, CmdBindDescriptorSetsHeader, CmdBindIndexBufferArgs,
    CmdBindPipelineArgs, CmdBindTransformFeedbackHeader, CmdBlitImageHeader, CmdBufferBarrier2Pod,
    CmdBufferCopyRegion, CmdBufferImageCopyRegion, CmdClearAttachmentPod,
    CmdClearAttachmentsHeader, CmdClearColorImageHeader, CmdClearDepthStencilImageHeader,
    CmdClearRectPod, CmdClearValuePod, CmdCopyBufferHeader, CmdCopyBufferImageHeader,
    CmdCopyImageHeader, CmdCopyQueryPoolResultsArgs, CmdDispatchArgs, CmdDispatchIndirectArgs,
    CmdDrawArgs, CmdDrawIndexedArgs, CmdDrawIndexedIndirectArgs, CmdDrawIndirectArgs,
    CmdDrawIndirectByteCountArgs, CmdDrawIndirectCountArgs, CmdEndQueryArgs, CmdFillBufferArgs,
    CmdImageBarrier2Pod, CmdImageBlitRegion, CmdImageCopyRegion, CmdImageResolveRegion,
    CmdImageSubresourceLayersPod, CmdImageSubresourceRangePod, CmdMemoryBarrier2Pod,
    CmdNextSubpassArgs, CmdPushConstantsHeader, CmdPushDescriptorSetHeader, CmdQueryIndexedArgs,
    CmdRect2DPod, CmdRenderingAttachmentPod, CmdResetEvent2Args, CmdResetQueryPoolArgs,
    CmdResolveImageHeader, CmdSetBlendConstantsArgs, CmdSetColorBlendEquationPod,
    CmdSetCullFrontTopologyArgs, CmdSetDepthBiasArgs, CmdSetDepthBoundsArgs,
    CmdSetDepthStencilEnableOpsArgs, CmdSetEds2StateArgs, CmdSetEvent2Header, CmdSetLineWidthArgs,
    CmdSetStencilRefMaskArgs, CmdSetU32Arg, CmdStreamReader, CmdUpdateBufferHeader, CmdViewportPod,
    CmdWaitEvents2Header, CmdWriteTimestamp2Args,
};
use helios_proto::codec::BinReader;
use helios_proto::handle::HeliosHandle;
use helios_proto::vulkan::{eds3_bit, UpdateDescriptorSetsReq};

#[inline]
fn to_vk_clear_value(pod: CmdClearValuePod) -> vk::ClearValue {
    vk::ClearValue {
        color: vk::ClearColorValue { uint32: pod.words },
    }
}

#[inline]
fn to_vk_subresource_layers(p: CmdImageSubresourceLayersPod) -> vk::ImageSubresourceLayers {
    vk::ImageSubresourceLayers {
        aspect_mask: vk::ImageAspectFlags::from_raw(p.aspect_mask),
        mip_level: p.mip_level,
        base_array_layer: p.base_array_layer,
        layer_count: p.layer_count,
    }
}

#[inline]
fn to_vk_subresource_range(p: CmdImageSubresourceRangePod) -> vk::ImageSubresourceRange {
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
fn stage2_to_stage1(raw: u64) -> vk::PipelineStageFlags {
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
    if out.is_empty() {
        out = vk::PipelineStageFlags::ALL_COMMANDS;
    }
    out
}

/// Narrow Vulkan 1.3 `AccessFlags2` down to Vulkan 1.0 `AccessFlags` for `!supports_sync2` fallback.
#[inline]
fn access2_to_access1(raw: u64) -> vk::AccessFlags {
    let mut out = vk::AccessFlags::from_raw((raw & 0x0001_FFFF) as u32);
    if (raw & vk::AccessFlags2::SHADER_SAMPLED_READ.as_raw()) != 0
        || (raw & vk::AccessFlags2::SHADER_STORAGE_READ.as_raw()) != 0
    {
        out |= vk::AccessFlags::SHADER_READ;
    }
    if (raw & vk::AccessFlags2::SHADER_STORAGE_WRITE.as_raw()) != 0 {
        out |= vk::AccessFlags::SHADER_WRITE;
    }
    out
}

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
        self.scratch.aligned_stream.copy_from_slice(stream_bytes);
        let mut reader = CmdStreamReader::new(self.scratch.aligned_stream.as_bytes())
            .map_err(|e| format!("HCMD header invalid: {e}"))?;
        let mut count = 0u32;

        while let Some((rec_hdr, mut rec)) = reader
            .next_record()
            .map_err(|e| format!("HCMD record invalid: {e}"))?
        {
            count += 1;
            match rec_hdr.opcode {
                // -----------------------------------------------------------
                // 0x0001..=0x0009: Draw & Dispatch
                // -----------------------------------------------------------
                cmd_op::DRAW => {
                    let a: &CmdDrawArgs = rec.read_pod().map_err(|e| e.to_string())?;
                    // SAFETY: `cmd_buf` is recording.
                    unsafe {
                        self.device.cmd_draw(
                            cmd_buf,
                            a.vertex_count,
                            a.instance_count,
                            a.first_vertex,
                            a.first_instance,
                        );
                    }
                }
                cmd_op::DRAW_INDEXED => {
                    let a: &CmdDrawIndexedArgs = rec.read_pod().map_err(|e| e.to_string())?;
                    // SAFETY: `cmd_buf` is recording.
                    unsafe {
                        self.device.cmd_draw_indexed(
                            cmd_buf,
                            a.index_count,
                            a.instance_count,
                            a.first_index,
                            a.vertex_offset,
                            a.first_instance,
                        );
                    }
                }
                cmd_op::DRAW_INDIRECT => {
                    let a: &CmdDrawIndirectArgs = rec.read_pod().map_err(|e| e.to_string())?;
                    if let Some(vb) = self.buffers.get(a.buffer).ok().and_then(|b| b.vk_buffer) {
                        // SAFETY: `vb` belongs to `self.device`.
                        unsafe {
                            self.device
                                .cmd_draw_indirect(cmd_buf, vb, a.offset, a.draw_count, a.stride);
                        }
                    }
                }
                cmd_op::DRAW_INDEXED_INDIRECT => {
                    let a: &CmdDrawIndexedIndirectArgs =
                        rec.read_pod().map_err(|e| e.to_string())?;
                    if let Some(vb) = self.buffers.get(a.buffer).ok().and_then(|b| b.vk_buffer) {
                        // SAFETY: `vb` belongs to `self.device`.
                        unsafe {
                            self.device.cmd_draw_indexed_indirect(
                                cmd_buf,
                                vb,
                                a.offset,
                                a.draw_count,
                                a.stride,
                            );
                        }
                    }
                }
                cmd_op::DRAW_INDIRECT_COUNT => {
                    let a: &CmdDrawIndirectCountArgs =
                        rec.read_pod().map_err(|e| e.to_string())?;
                    if self.caps.supported_features12.draw_indirect_count {
                        if let (Some(vb), Some(cb)) = (
                            self.buffers.get(a.buffer).ok().and_then(|b| b.vk_buffer),
                            self.buffers
                                .get(a.count_buffer)
                                .ok()
                                .and_then(|b| b.vk_buffer),
                        ) {
                            // SAFETY: `vb` and `cb` belong to `self.device` and `draw_indirect_count` is enabled.
                            unsafe {
                                self.device.cmd_draw_indirect_count(
                                    cmd_buf,
                                    vb,
                                    a.offset,
                                    cb,
                                    a.count_buffer_offset,
                                    a.max_draw_count,
                                    a.stride,
                                );
                            }
                        }
                    }
                }
                cmd_op::DRAW_INDEXED_INDIRECT_COUNT => {
                    let a: &CmdDrawIndirectCountArgs =
                        rec.read_pod().map_err(|e| e.to_string())?;
                    if self.caps.supported_features12.draw_indirect_count {
                        if let (Some(vb), Some(cb)) = (
                            self.buffers.get(a.buffer).ok().and_then(|b| b.vk_buffer),
                            self.buffers
                                .get(a.count_buffer)
                                .ok()
                                .and_then(|b| b.vk_buffer),
                        ) {
                            // SAFETY: `vb` and `cb` belong to `self.device` and `draw_indirect_count` is enabled.
                            unsafe {
                                self.device.cmd_draw_indexed_indirect_count(
                                    cmd_buf,
                                    vb,
                                    a.offset,
                                    cb,
                                    a.count_buffer_offset,
                                    a.max_draw_count,
                                    a.stride,
                                );
                            }
                        }
                    }
                }
                cmd_op::DISPATCH => {
                    let a: &CmdDispatchArgs = rec.read_pod().map_err(|e| e.to_string())?;
                    // SAFETY: `cmd_buf` is recording.
                    unsafe {
                        self.device.cmd_dispatch(
                            cmd_buf,
                            a.group_count_x,
                            a.group_count_y,
                            a.group_count_z,
                        );
                    }
                }
                cmd_op::DISPATCH_INDIRECT => {
                    let a: &CmdDispatchIndirectArgs = rec.read_pod().map_err(|e| e.to_string())?;
                    if let Some(vb) = self.buffers.get(a.buffer).ok().and_then(|b| b.vk_buffer) {
                        // SAFETY: `vb` belongs to `self.device`.
                        unsafe {
                            self.device.cmd_dispatch_indirect(cmd_buf, vb, a.offset);
                        }
                    }
                }
                cmd_op::DISPATCH_BASE => {
                    let base: &[u32] = rec.read_pod_slice(6).map_err(|e| e.to_string())?;
                    if base.len() == 6 {
                        // SAFETY: `cmd_buf` is recording.
                        unsafe {
                            self.device.cmd_dispatch_base(
                                cmd_buf, base[0], base[1], base[2], base[3], base[4], base[5],
                            );
                        }
                    }
                }

                // -----------------------------------------------------------
                // 0x0010..=0x0017: Pipeline, Descriptors & Vertex/Index Bindings
                // -----------------------------------------------------------
                cmd_op::BIND_PIPELINE => {
                    let a: &CmdBindPipelineArgs = rec.read_pod().map_err(|e| e.to_string())?;
                    if let Ok(&pipe) = self.pipelines.get(a.pipeline) {
                        // SAFETY: `pipe` belongs to `self.device`.
                        unsafe {
                            self.device.cmd_bind_pipeline(
                                cmd_buf,
                                vk::PipelineBindPoint::from_raw(a.bind_point as i32),
                                pipe,
                            );
                        }
                    }
                }
                cmd_op::BIND_DESCRIPTOR_SETS => {
                    let h: &CmdBindDescriptorSetsHeader =
                        rec.read_pod().map_err(|e| e.to_string())?;
                    let set_handles: &[HeliosHandle] =
                        rec.read_pod_slice(64).map_err(|e| e.to_string())?;
                    let dyn_offsets: &[u32] =
                        rec.read_pod_slice(4096).map_err(|e| e.to_string())?;
                    if let Ok(&layout) = self.pipeline_layouts.get(h.layout) {
                        self.scratch.vk_desc_sets.clear();
                        let mut all_valid = true;
                        for &sh in set_handles {
                            if let Ok(entry) = self.descriptor_sets.get(sh) {
                                self.scratch.vk_desc_sets.push(entry.vk_set);
                            } else {
                                all_valid = false;
                                break;
                            }
                        }
                        if all_valid && !self.scratch.vk_desc_sets.is_empty() {
                            // SAFETY: `layout` and `vk_desc_sets` belong to `self.device`.
                            unsafe {
                                self.device.cmd_bind_descriptor_sets(
                                    cmd_buf,
                                    vk::PipelineBindPoint::from_raw(h.bind_point as i32),
                                    layout,
                                    h.first_set,
                                    &self.scratch.vk_desc_sets,
                                    dyn_offsets,
                                );
                            }
                        }
                    }
                }
                cmd_op::PUSH_CONSTANTS => {
                    let h: &CmdPushConstantsHeader = rec.read_pod().map_err(|e| e.to_string())?;
                    let data = rec.read_bytes(1024).map_err(|e| e.to_string())?;
                    if let Ok(&layout) = self.pipeline_layouts.get(h.layout) {
                        // SAFETY: `layout` belongs to `self.device`.
                        unsafe {
                            self.device.cmd_push_constants(
                                cmd_buf,
                                layout,
                                vk::ShaderStageFlags::from_raw(h.stage_flags),
                                h.offset,
                                data,
                            );
                        }
                    }
                }
                cmd_op::PUSH_DESCRIPTOR_SET => {
                    let h: &CmdPushDescriptorSetHeader =
                        rec.read_pod().map_err(|e| e.to_string())?;
                    let raw = rec.read_bytes(65_536).map_err(|e| e.to_string())?;
                    if self.push_descriptor_ext.is_some() {
                        if let Ok(&layout) = self.pipeline_layouts.get(h.layout) {
                            let mut br = BinReader::new(raw);
                            if let Ok(req) = UpdateDescriptorSetsReq::decode(&mut br) {
                                let mut image_vecs = Vec::with_capacity(req.writes.len());
                                let mut buffer_vecs = Vec::with_capacity(req.writes.len());
                                let mut view_vecs = Vec::with_capacity(req.writes.len());
                                let mut inline_structs: Vec<
                                    Option<vk::WriteDescriptorSetInlineUniformBlock<'_>>,
                                > = Vec::with_capacity(req.writes.len());
                                for wr in &req.writes {
                                    image_vecs.push(
                                        wr.image_infos
                                            .iter()
                                            .map(|ii| vk::DescriptorImageInfo {
                                                sampler: self
                                                    .samplers
                                                    .get(ii.sampler)
                                                    .copied()
                                                    .unwrap_or(vk::Sampler::null()),
                                                image_view: self
                                                    .image_views
                                                    .get(ii.image_view)
                                                    .copied()
                                                    .unwrap_or(vk::ImageView::null()),
                                                image_layout: vk::ImageLayout::from_raw(
                                                    ii.image_layout,
                                                ),
                                            })
                                            .collect::<Vec<_>>(),
                                    );
                                    buffer_vecs.push(
                                        wr.buffer_infos
                                            .iter()
                                            .map(|bi| vk::DescriptorBufferInfo {
                                                buffer: self
                                                    .buffers
                                                    .get(bi.buffer)
                                                    .ok()
                                                    .and_then(|b| b.vk_buffer)
                                                    .unwrap_or(vk::Buffer::null()),
                                                offset: bi.offset,
                                                range: bi.range,
                                            })
                                            .collect::<Vec<_>>(),
                                    );
                                    view_vecs.push(
                                        wr.texel_buffer_views
                                            .iter()
                                            .map(|&vh| {
                                                self.buffer_views
                                                    .get(vh)
                                                    .copied()
                                                    .unwrap_or(vk::BufferView::null())
                                            })
                                            .collect::<Vec<_>>(),
                                    );
                                    if !wr.inline_uniform_block.is_empty() {
                                        inline_structs.push(Some(
                                            vk::WriteDescriptorSetInlineUniformBlock::default()
                                                .data(&wr.inline_uniform_block),
                                        ));
                                    } else {
                                        inline_structs.push(None);
                                    }
                                }
                                let mut vk_writes = Vec::with_capacity(req.writes.len());
                                for ((i, wr), inline_opt) in req
                                    .writes
                                    .iter()
                                    .enumerate()
                                    .zip(inline_structs.iter_mut())
                                {
                                    let mut wds = vk::WriteDescriptorSet::default()
                                        .dst_binding(wr.dst_binding)
                                        .dst_array_element(wr.dst_array_element)
                                        .descriptor_type(vk::DescriptorType::from_raw(
                                            wr.descriptor_type,
                                        ));
                                    if !image_vecs[i].is_empty() {
                                        wds = wds.image_info(&image_vecs[i]);
                                    }
                                    if !buffer_vecs[i].is_empty() {
                                        wds = wds.buffer_info(&buffer_vecs[i]);
                                    }
                                    if !view_vecs[i].is_empty() {
                                        wds = wds.texel_buffer_view(&view_vecs[i]);
                                    }
                                    if let Some(iub) = inline_opt.as_mut() {
                                        wds = wds
                                            .descriptor_count(wr.inline_uniform_block.len() as u32)
                                            .push_next(iub);
                                    }
                                    if wds.descriptor_count == 0 {
                                        continue;
                                    }
                                    vk_writes.push(wds);
                                }
                                if !vk_writes.is_empty() {
                                    if let Some(ref ext) = self.push_descriptor_ext {
                                        // SAFETY: `ext` is enabled on `self.device` and all descriptor info arrays are live.
                                        unsafe {
                                            ext.cmd_push_descriptor_set(
                                                cmd_buf,
                                                vk::PipelineBindPoint::from_raw(h.bind_point as i32),
                                                layout,
                                                h.set,
                                                &vk_writes,
                                            );
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                cmd_op::BIND_VERTEX_BUFFERS => {
                    let first_binding = rec.read_pod::<u32>().map_err(|e| e.to_string())?;
                    let _pad = rec.read_pod::<u32>().map_err(|e| e.to_string())?;
                    let handles: &[HeliosHandle] =
                        rec.read_pod_slice(32).map_err(|e| e.to_string())?;
                    let offsets: &[u64] = rec.read_pod_slice(32).map_err(|e| e.to_string())?;
                    self.scratch.vk_buffers.clear();
                    self.scratch.vk_offsets.clear();
                    let mut all_valid = handles.len() == offsets.len();
                    if all_valid {
                        for (&bh, &off) in handles.iter().zip(offsets.iter()) {
                            if bh.is_null() && self.caps.null_descriptor {
                                self.scratch.vk_buffers.push(vk::Buffer::null());
                                self.scratch.vk_offsets.push(off);
                            } else if let Some(vb) =
                                self.buffers.get(bh).ok().and_then(|b| b.vk_buffer)
                            {
                                self.scratch.vk_buffers.push(vb);
                                self.scratch.vk_offsets.push(off);
                            } else {
                                all_valid = false;
                                break;
                            }
                        }
                    }
                    if all_valid && !self.scratch.vk_buffers.is_empty() {
                        // SAFETY: All bound buffers belong to `self.device`.
                        unsafe {
                            self.device.cmd_bind_vertex_buffers(
                                cmd_buf,
                                *first_binding,
                                &self.scratch.vk_buffers,
                                &self.scratch.vk_offsets,
                            );
                        }
                    }
                }
                cmd_op::BIND_VERTEX_BUFFERS2 => {
                    let first_binding = rec.read_pod::<u32>().map_err(|e| e.to_string())?;
                    let _pad = rec.read_pod::<u32>().map_err(|e| e.to_string())?;
                    let handles: &[HeliosHandle] =
                        rec.read_pod_slice(32).map_err(|e| e.to_string())?;
                    let offsets: &[u64] = rec.read_pod_slice(32).map_err(|e| e.to_string())?;
                    let sizes: &[u64] = rec.read_pod_slice(32).map_err(|e| e.to_string())?;
                    let strides: &[u64] = rec.read_pod_slice(32).map_err(|e| e.to_string())?;
                    self.scratch.vk_buffers.clear();
                    self.scratch.vk_offsets.clear();
                    let mut all_valid = handles.len() == offsets.len();
                    if all_valid {
                        for (&bh, &off) in handles.iter().zip(offsets.iter()) {
                            if bh.is_null() && self.caps.null_descriptor {
                                self.scratch.vk_buffers.push(vk::Buffer::null());
                                self.scratch.vk_offsets.push(off);
                            } else if let Some(vb) =
                                self.buffers.get(bh).ok().and_then(|b| b.vk_buffer)
                            {
                                self.scratch.vk_buffers.push(vb);
                                self.scratch.vk_offsets.push(off);
                            } else {
                                all_valid = false;
                                break;
                            }
                        }
                    }
                    if all_valid && !self.scratch.vk_buffers.is_empty() {
                        let sz_opt =
                            (sizes.len() == self.scratch.vk_buffers.len()).then_some(sizes);
                        let st_opt =
                            (strides.len() == self.scratch.vk_buffers.len()).then_some(strides);
                        if self.supports_1_3 {
                            // SAFETY: Vulkan 1.3 core `cmd_bind_vertex_buffers2` with live slices.
                            unsafe {
                                self.device.cmd_bind_vertex_buffers2(
                                    cmd_buf,
                                    *first_binding,
                                    &self.scratch.vk_buffers,
                                    &self.scratch.vk_offsets,
                                    sz_opt,
                                    st_opt,
                                );
                            }
                        } else {
                            // SAFETY: Fallback to core 1.0 `cmd_bind_vertex_buffers` on Vk < 1.3.
                            unsafe {
                                self.device.cmd_bind_vertex_buffers(
                                    cmd_buf,
                                    *first_binding,
                                    &self.scratch.vk_buffers,
                                    &self.scratch.vk_offsets,
                                );
                            }
                        }
                    }
                }
                cmd_op::BIND_INDEX_BUFFER => {
                    let a: &CmdBindIndexBufferArgs = rec.read_pod().map_err(|e| e.to_string())?;
                    let vk_buf = if a.buffer.is_null() {
                        (self.active_maintenance6 && self.caps.ext_features.maintenance6)
                            .then_some(vk::Buffer::null())
                    } else {
                        self.buffers.get(a.buffer).ok().and_then(|b| b.vk_buffer)
                    };
                    if let Some(vb) = vk_buf {
                        // SAFETY: `vb` belongs to `self.device` (or is null under active maintenance6).
                        unsafe {
                            self.device.cmd_bind_index_buffer(
                                cmd_buf,
                                vb,
                                a.offset,
                                vk::IndexType::from_raw(a.index_type as i32),
                            );
                        }
                    }
                }
                cmd_op::BIND_INDEX_BUFFER2 => {
                    let a: &CmdBindIndexBufferArgs = rec.read_pod().map_err(|e| e.to_string())?;
                    let vk_buf = if a.buffer.is_null() {
                        (self.active_maintenance6 && self.caps.ext_features.maintenance6)
                            .then_some(vk::Buffer::null())
                    } else {
                        self.buffers.get(a.buffer).ok().and_then(|b| b.vk_buffer)
                    };
                    if let Some(vb) = vk_buf {
                        if let Some(ref ext) = self.maintenance5_ext {
                            // SAFETY: `vb` belongs to `self.device` (or is null under active maintenance6) and `VK_KHR_maintenance5` is enabled.
                            unsafe {
                                ext.cmd_bind_index_buffer2(
                                    cmd_buf,
                                    vb,
                                    a.offset,
                                    a.size,
                                    vk::IndexType::from_raw(a.index_type as i32),
                                );
                            }
                        } else {
                            // SAFETY: `vb` belongs to `self.device` (or is null under active maintenance6).
                            unsafe {
                                self.device.cmd_bind_index_buffer(
                                    cmd_buf,
                                    vb,
                                    a.offset,
                                    vk::IndexType::from_raw(a.index_type as i32),
                                );
                            }
                        }
                    }
                }

                // -----------------------------------------------------------
                // 0x0020..=0x0029: Sync, Dynamic Rendering & Render Passes
                // -----------------------------------------------------------
                cmd_op::PIPELINE_BARRIER2 => {
                    let mems: &[CmdMemoryBarrier2Pod] =
                        rec.read_pod_slice(4096).map_err(|e| e.to_string())?;
                    let bufs: &[CmdBufferBarrier2Pod] =
                        rec.read_pod_slice(16_384).map_err(|e| e.to_string())?;
                    let imgs: &[CmdImageBarrier2Pod] =
                        rec.read_pod_slice(16_384).map_err(|e| e.to_string())?;
                    self.scratch.mem_barriers.clear();
                    for m in mems {
                        self.scratch.mem_barriers.push(
                            vk::MemoryBarrier2::default()
                                .src_stage_mask(vk::PipelineStageFlags2::from_raw(m.src_stage_mask))
                                .src_access_mask(vk::AccessFlags2::from_raw(m.src_access_mask))
                                .dst_stage_mask(vk::PipelineStageFlags2::from_raw(m.dst_stage_mask))
                                .dst_access_mask(vk::AccessFlags2::from_raw(m.dst_access_mask)),
                        );
                    }
                    self.scratch.buf_barriers.clear();
                    for b in bufs {
                        if let Some(vb) = self.buffers.get(b.buffer).ok().and_then(|x| x.vk_buffer)
                        {
                            self.scratch.buf_barriers.push(
                                vk::BufferMemoryBarrier2::default()
                                    .src_stage_mask(vk::PipelineStageFlags2::from_raw(
                                        b.src_stage_mask,
                                    ))
                                    .src_access_mask(vk::AccessFlags2::from_raw(b.src_access_mask))
                                    .dst_stage_mask(vk::PipelineStageFlags2::from_raw(
                                        b.dst_stage_mask,
                                    ))
                                    .dst_access_mask(vk::AccessFlags2::from_raw(b.dst_access_mask))
                                    .src_queue_family_index(b.src_queue_family)
                                    .dst_queue_family_index(b.dst_queue_family)
                                    .buffer(vb)
                                    .offset(b.offset)
                                    .size(b.size),
                            );
                        }
                    }
                    self.scratch.img_barriers.clear();
                    for im in imgs {
                        if let Ok(ie) = self.images.get(im.image) {
                            self.scratch.img_barriers.push(
                                vk::ImageMemoryBarrier2::default()
                                    .src_stage_mask(vk::PipelineStageFlags2::from_raw(
                                        im.src_stage_mask,
                                    ))
                                    .src_access_mask(vk::AccessFlags2::from_raw(im.src_access_mask))
                                    .dst_stage_mask(vk::PipelineStageFlags2::from_raw(
                                        im.dst_stage_mask,
                                    ))
                                    .dst_access_mask(vk::AccessFlags2::from_raw(im.dst_access_mask))
                                    .old_layout(vk::ImageLayout::from_raw(im.old_layout))
                                    .new_layout(vk::ImageLayout::from_raw(im.new_layout))
                                    .src_queue_family_index(im.src_queue_family)
                                    .dst_queue_family_index(im.dst_queue_family)
                                    .image(ie.vk_image)
                                    .subresource_range(vk::ImageSubresourceRange {
                                        aspect_mask: vk::ImageAspectFlags::from_raw(im.aspect_mask),
                                        base_mip_level: im.base_mip_level,
                                        level_count: im.level_count,
                                        base_array_layer: im.base_array_layer,
                                        layer_count: im.layer_count,
                                    }),
                            );
                        }
                    }
                    let dependency_flags = vk::DependencyFlags::from_raw(rec_hdr.flags as u32);
                    if self.supports_sync2 {
                        let dep = vk::DependencyInfo::default()
                            .dependency_flags(dependency_flags)
                            .memory_barriers(&self.scratch.mem_barriers)
                            .buffer_memory_barriers(&self.scratch.buf_barriers)
                            .image_memory_barriers(&self.scratch.img_barriers);
                        // SAFETY: All handles belong to `self.device`.
                        unsafe {
                            self.device.cmd_pipeline_barrier2(cmd_buf, &dep);
                        }
                    } else {
                        let mut src_stage = vk::PipelineStageFlags::empty();
                        let mut dst_stage = vk::PipelineStageFlags::empty();
                        let mut mb1 = Vec::with_capacity(mems.len());
                        for m in mems {
                            src_stage |= stage2_to_stage1(m.src_stage_mask);
                            dst_stage |= stage2_to_stage1(m.dst_stage_mask);
                            mb1.push(
                                vk::MemoryBarrier::default()
                                    .src_access_mask(access2_to_access1(m.src_access_mask))
                                    .dst_access_mask(access2_to_access1(m.dst_access_mask)),
                            );
                        }
                        let mut bb1 = Vec::with_capacity(self.scratch.buf_barriers.len());
                        for b in &self.scratch.buf_barriers {
                            src_stage |= stage2_to_stage1(b.src_stage_mask.as_raw());
                            dst_stage |= stage2_to_stage1(b.dst_stage_mask.as_raw());
                            bb1.push(
                                vk::BufferMemoryBarrier::default()
                                    .src_access_mask(access2_to_access1(b.src_access_mask.as_raw()))
                                    .dst_access_mask(access2_to_access1(b.dst_access_mask.as_raw()))
                                    .src_queue_family_index(b.src_queue_family_index)
                                    .dst_queue_family_index(b.dst_queue_family_index)
                                    .buffer(b.buffer)
                                    .offset(b.offset)
                                    .size(b.size),
                            );
                        }
                        let mut ib1 = Vec::with_capacity(self.scratch.img_barriers.len());
                        for im in &self.scratch.img_barriers {
                            src_stage |= stage2_to_stage1(im.src_stage_mask.as_raw());
                            dst_stage |= stage2_to_stage1(im.dst_stage_mask.as_raw());
                            ib1.push(
                                vk::ImageMemoryBarrier::default()
                                    .src_access_mask(access2_to_access1(im.src_access_mask.as_raw()))
                                    .dst_access_mask(access2_to_access1(im.dst_access_mask.as_raw()))
                                    .old_layout(im.old_layout)
                                    .new_layout(im.new_layout)
                                    .src_queue_family_index(im.src_queue_family_index)
                                    .dst_queue_family_index(im.dst_queue_family_index)
                                    .image(im.image)
                                    .subresource_range(im.subresource_range),
                            );
                        }
                        if src_stage.is_empty() {
                            src_stage = vk::PipelineStageFlags::ALL_COMMANDS;
                        }
                        if dst_stage.is_empty() {
                            dst_stage = vk::PipelineStageFlags::ALL_COMMANDS;
                        }
                        // SAFETY: All handles belong to `self.device`.
                        unsafe {
                            self.device.cmd_pipeline_barrier(
                                cmd_buf,
                                src_stage,
                                dst_stage,
                                dependency_flags,
                                &mb1,
                                &bb1,
                                &ib1,
                            );
                        }
                    }
                }
                cmd_op::SET_EVENT2 => {
                    let h: &CmdSetEvent2Header = rec.read_pod().map_err(|e| e.to_string())?;
                    let mems: &[CmdMemoryBarrier2Pod] =
                        rec.read_pod_slice(4096).map_err(|e| e.to_string())?;
                    let bufs: &[CmdBufferBarrier2Pod] =
                        rec.read_pod_slice(16_384).map_err(|e| e.to_string())?;
                    let imgs: &[CmdImageBarrier2Pod] =
                        rec.read_pod_slice(16_384).map_err(|e| e.to_string())?;
                    if let Ok(&ev) = self.events.get(h.event) {
                        self.scratch.mem_barriers.clear();
                        for m in mems {
                            self.scratch.mem_barriers.push(
                                vk::MemoryBarrier2::default()
                                    .src_stage_mask(vk::PipelineStageFlags2::from_raw(
                                        m.src_stage_mask,
                                    ))
                                    .src_access_mask(vk::AccessFlags2::from_raw(m.src_access_mask))
                                    .dst_stage_mask(vk::PipelineStageFlags2::from_raw(
                                        m.dst_stage_mask,
                                    ))
                                    .dst_access_mask(vk::AccessFlags2::from_raw(m.dst_access_mask)),
                            );
                        }
                        self.scratch.buf_barriers.clear();
                        for b in bufs {
                            if let Some(vb) =
                                self.buffers.get(b.buffer).ok().and_then(|x| x.vk_buffer)
                            {
                                self.scratch.buf_barriers.push(
                                    vk::BufferMemoryBarrier2::default()
                                        .src_stage_mask(vk::PipelineStageFlags2::from_raw(
                                            b.src_stage_mask,
                                        ))
                                        .src_access_mask(vk::AccessFlags2::from_raw(
                                            b.src_access_mask,
                                        ))
                                        .dst_stage_mask(vk::PipelineStageFlags2::from_raw(
                                            b.dst_stage_mask,
                                        ))
                                        .dst_access_mask(vk::AccessFlags2::from_raw(
                                            b.dst_access_mask,
                                        ))
                                        .src_queue_family_index(b.src_queue_family)
                                        .dst_queue_family_index(b.dst_queue_family)
                                        .buffer(vb)
                                        .offset(b.offset)
                                        .size(b.size),
                                );
                            }
                        }
                        self.scratch.img_barriers.clear();
                        for im in imgs {
                            if let Ok(ie) = self.images.get(im.image) {
                                self.scratch.img_barriers.push(
                                    vk::ImageMemoryBarrier2::default()
                                        .src_stage_mask(vk::PipelineStageFlags2::from_raw(
                                            im.src_stage_mask,
                                        ))
                                        .src_access_mask(vk::AccessFlags2::from_raw(
                                            im.src_access_mask,
                                        ))
                                        .dst_stage_mask(vk::PipelineStageFlags2::from_raw(
                                            im.dst_stage_mask,
                                        ))
                                        .dst_access_mask(vk::AccessFlags2::from_raw(
                                            im.dst_access_mask,
                                        ))
                                        .old_layout(vk::ImageLayout::from_raw(im.old_layout))
                                        .new_layout(vk::ImageLayout::from_raw(im.new_layout))
                                        .src_queue_family_index(im.src_queue_family)
                                        .dst_queue_family_index(im.dst_queue_family)
                                        .image(ie.vk_image)
                                        .subresource_range(vk::ImageSubresourceRange {
                                            aspect_mask: vk::ImageAspectFlags::from_raw(
                                                im.aspect_mask,
                                            ),
                                            base_mip_level: im.base_mip_level,
                                            level_count: im.level_count,
                                            base_array_layer: im.base_array_layer,
                                            layer_count: im.layer_count,
                                        }),
                                );
                            }
                        }
                        if self.supports_sync2 {
                            let dep = vk::DependencyInfo::default()
                                .memory_barriers(&self.scratch.mem_barriers)
                                .buffer_memory_barriers(&self.scratch.buf_barriers)
                                .image_memory_barriers(&self.scratch.img_barriers);
                            // SAFETY: `ev` and all barrier handles belong to `self.device`.
                            unsafe {
                                self.device.cmd_set_event2(cmd_buf, ev, &dep);
                            }
                        } else {
                            let mut stage = vk::PipelineStageFlags::empty();
                            for m in mems {
                                stage |= stage2_to_stage1(m.src_stage_mask);
                            }
                            for b in &self.scratch.buf_barriers {
                                stage |= stage2_to_stage1(b.src_stage_mask.as_raw());
                            }
                            for im in &self.scratch.img_barriers {
                                stage |= stage2_to_stage1(im.src_stage_mask.as_raw());
                            }
                            if stage.is_empty() {
                                stage = vk::PipelineStageFlags::ALL_COMMANDS;
                            }
                            // SAFETY: `ev` belongs to `self.device`.
                            unsafe {
                                self.device.cmd_set_event(cmd_buf, ev, stage);
                            }
                        }
                    }
                }
                cmd_op::RESET_EVENT2 => {
                    let a: &CmdResetEvent2Args = rec.read_pod().map_err(|e| e.to_string())?;
                    if let Ok(&ev) = self.events.get(a.event) {
                        if self.supports_sync2 {
                            // SAFETY: `ev` belongs to `self.device`.
                            unsafe {
                                self.device.cmd_reset_event2(
                                    cmd_buf,
                                    ev,
                                    vk::PipelineStageFlags2::from_raw(a.stage_mask),
                                );
                            }
                        } else {
                            // SAFETY: `ev` belongs to `self.device`.
                            unsafe {
                                self.device.cmd_reset_event(
                                    cmd_buf,
                                    ev,
                                    stage2_to_stage1(a.stage_mask),
                                );
                            }
                        }
                    }
                }
                cmd_op::WAIT_EVENTS2 => {
                    let h: &CmdWaitEvents2Header = rec.read_pod().map_err(|e| e.to_string())?;
                    let ev_handles: &[HeliosHandle] =
                        rec.read_pod_slice(64).map_err(|e| e.to_string())?;
                    let dep_count = (h.dep_count as usize).min(64);
                    let mut dep_mems: Vec<Vec<vk::MemoryBarrier2<'static>>> =
                        Vec::with_capacity(dep_count);
                    let mut dep_bufs: Vec<Vec<vk::BufferMemoryBarrier2<'static>>> =
                        Vec::with_capacity(dep_count);
                    let mut dep_imgs: Vec<Vec<vk::ImageMemoryBarrier2<'static>>> =
                        Vec::with_capacity(dep_count);
                    for _ in 0..dep_count {
                        let mems: &[CmdMemoryBarrier2Pod] =
                            rec.read_pod_slice(4096).map_err(|e| e.to_string())?;
                        let bufs: &[CmdBufferBarrier2Pod] =
                            rec.read_pod_slice(16_384).map_err(|e| e.to_string())?;
                        let imgs: &[CmdImageBarrier2Pod] =
                            rec.read_pod_slice(16_384).map_err(|e| e.to_string())?;
                        dep_mems.push(
                            mems.iter()
                                .map(|m| {
                                    vk::MemoryBarrier2::default()
                                        .src_stage_mask(vk::PipelineStageFlags2::from_raw(
                                            m.src_stage_mask,
                                        ))
                                        .src_access_mask(vk::AccessFlags2::from_raw(
                                            m.src_access_mask,
                                        ))
                                        .dst_stage_mask(vk::PipelineStageFlags2::from_raw(
                                            m.dst_stage_mask,
                                        ))
                                        .dst_access_mask(vk::AccessFlags2::from_raw(
                                            m.dst_access_mask,
                                        ))
                                })
                                .collect(),
                        );
                        let mut vb_list = Vec::with_capacity(bufs.len());
                        for b in bufs {
                            if let Some(vb) =
                                self.buffers.get(b.buffer).ok().and_then(|x| x.vk_buffer)
                            {
                                vb_list.push(
                                    vk::BufferMemoryBarrier2::default()
                                        .src_stage_mask(vk::PipelineStageFlags2::from_raw(
                                            b.src_stage_mask,
                                        ))
                                        .src_access_mask(vk::AccessFlags2::from_raw(
                                            b.src_access_mask,
                                        ))
                                        .dst_stage_mask(vk::PipelineStageFlags2::from_raw(
                                            b.dst_stage_mask,
                                        ))
                                        .dst_access_mask(vk::AccessFlags2::from_raw(
                                            b.dst_access_mask,
                                        ))
                                        .src_queue_family_index(b.src_queue_family)
                                        .dst_queue_family_index(b.dst_queue_family)
                                        .buffer(vb)
                                        .offset(b.offset)
                                        .size(b.size),
                                );
                            }
                        }
                        dep_bufs.push(vb_list);
                        let mut vi_list = Vec::with_capacity(imgs.len());
                        for im in imgs {
                            if let Ok(ie) = self.images.get(im.image) {
                                vi_list.push(
                                    vk::ImageMemoryBarrier2::default()
                                        .src_stage_mask(vk::PipelineStageFlags2::from_raw(
                                            im.src_stage_mask,
                                        ))
                                        .src_access_mask(vk::AccessFlags2::from_raw(
                                            im.src_access_mask,
                                        ))
                                        .dst_stage_mask(vk::PipelineStageFlags2::from_raw(
                                            im.dst_stage_mask,
                                        ))
                                        .dst_access_mask(vk::AccessFlags2::from_raw(
                                            im.dst_access_mask,
                                        ))
                                        .old_layout(vk::ImageLayout::from_raw(im.old_layout))
                                        .new_layout(vk::ImageLayout::from_raw(im.new_layout))
                                        .src_queue_family_index(im.src_queue_family)
                                        .dst_queue_family_index(im.dst_queue_family)
                                        .image(ie.vk_image)
                                        .subresource_range(vk::ImageSubresourceRange {
                                            aspect_mask: vk::ImageAspectFlags::from_raw(
                                                im.aspect_mask,
                                            ),
                                            base_mip_level: im.base_mip_level,
                                            level_count: im.level_count,
                                            base_array_layer: im.base_array_layer,
                                            layer_count: im.layer_count,
                                        }),
                                );
                            }
                        }
                        dep_imgs.push(vi_list);
                    }
                    let mut vk_events = Vec::with_capacity(ev_handles.len());
                    let mut all_valid = !ev_handles.is_empty();
                    for &eh in ev_handles {
                        if let Ok(&ev) = self.events.get(eh) {
                            vk_events.push(ev);
                        } else {
                            all_valid = false;
                            break;
                        }
                    }
                    if all_valid {
                        if self.supports_sync2 && dep_count == vk_events.len() {
                            let deps: Vec<vk::DependencyInfo<'_>> = (0..dep_count)
                                .map(|i| {
                                    vk::DependencyInfo::default()
                                        .memory_barriers(&dep_mems[i])
                                        .buffer_memory_barriers(&dep_bufs[i])
                                        .image_memory_barriers(&dep_imgs[i])
                                })
                                .collect();
                            // SAFETY: All event and barrier handles belong to `self.device`.
                            unsafe {
                                self.device.cmd_wait_events2(cmd_buf, &vk_events, &deps);
                            }
                        } else {
                            let mut src_stage = vk::PipelineStageFlags::empty();
                            let mut dst_stage = vk::PipelineStageFlags::empty();
                            let mut mb1 = Vec::new();
                            let mut bb1 = Vec::new();
                            let mut ib1 = Vec::new();
                            for i in 0..dep_count {
                                for m in &dep_mems[i] {
                                    src_stage |= stage2_to_stage1(m.src_stage_mask.as_raw());
                                    dst_stage |= stage2_to_stage1(m.dst_stage_mask.as_raw());
                                    mb1.push(
                                        vk::MemoryBarrier::default()
                                            .src_access_mask(access2_to_access1(
                                                m.src_access_mask.as_raw(),
                                            ))
                                            .dst_access_mask(access2_to_access1(
                                                m.dst_access_mask.as_raw(),
                                            )),
                                    );
                                }
                                for b in &dep_bufs[i] {
                                    src_stage |= stage2_to_stage1(b.src_stage_mask.as_raw());
                                    dst_stage |= stage2_to_stage1(b.dst_stage_mask.as_raw());
                                    bb1.push(
                                        vk::BufferMemoryBarrier::default()
                                            .src_access_mask(access2_to_access1(
                                                b.src_access_mask.as_raw(),
                                            ))
                                            .dst_access_mask(access2_to_access1(
                                                b.dst_access_mask.as_raw(),
                                            ))
                                            .src_queue_family_index(b.src_queue_family_index)
                                            .dst_queue_family_index(b.dst_queue_family_index)
                                            .buffer(b.buffer)
                                            .offset(b.offset)
                                            .size(b.size),
                                    );
                                }
                                for im in &dep_imgs[i] {
                                    src_stage |= stage2_to_stage1(im.src_stage_mask.as_raw());
                                    dst_stage |= stage2_to_stage1(im.dst_stage_mask.as_raw());
                                    ib1.push(
                                        vk::ImageMemoryBarrier::default()
                                            .src_access_mask(access2_to_access1(
                                                im.src_access_mask.as_raw(),
                                            ))
                                            .dst_access_mask(access2_to_access1(
                                                im.dst_access_mask.as_raw(),
                                            ))
                                            .old_layout(im.old_layout)
                                            .new_layout(im.new_layout)
                                            .src_queue_family_index(im.src_queue_family_index)
                                            .dst_queue_family_index(im.dst_queue_family_index)
                                            .image(im.image)
                                            .subresource_range(im.subresource_range),
                                    );
                                }
                            }
                            if src_stage.is_empty() {
                                src_stage = vk::PipelineStageFlags::ALL_COMMANDS;
                            }
                            if dst_stage.is_empty() {
                                dst_stage = vk::PipelineStageFlags::ALL_COMMANDS;
                            }
                            // SAFETY: All event and barrier handles belong to `self.device`.
                            unsafe {
                                self.device.cmd_wait_events(
                                    cmd_buf, &vk_events, src_stage, dst_stage, &mb1, &bb1, &ib1,
                                );
                            }
                        }
                    }
                }
                cmd_op::BEGIN_RENDERING => {
                    let h: &CmdBeginRenderingHeader = rec.read_pod().map_err(|e| e.to_string())?;
                    let color_pods: &[CmdRenderingAttachmentPod] =
                        rec.read_pod_slice(32).map_err(|e| e.to_string())?;
                    let depth_pod = if h.has_depth != 0 {
                        Some(*rec.read_pod::<CmdRenderingAttachmentPod>().map_err(|e| e.to_string())?)
                    } else {
                        None
                    };
                    let stencil_pod = if h.has_stencil != 0 {
                        Some(*rec.read_pod::<CmdRenderingAttachmentPod>().map_err(|e| e.to_string())?)
                    } else {
                        None
                    };
                    if self.supports_dynamic_rendering {
                        let to_att = |p: &CmdRenderingAttachmentPod| {
                            let view = if p.image_view.is_null() {
                                vk::ImageView::null()
                            } else {
                                self.image_views
                                    .get(p.image_view)
                                    .copied()
                                    .unwrap_or(vk::ImageView::null())
                            };
                            let resolve_view = if p.resolve_image_view.is_null() {
                                vk::ImageView::null()
                            } else {
                                self.image_views
                                    .get(p.resolve_image_view)
                                    .copied()
                                    .unwrap_or(vk::ImageView::null())
                            };
                            vk::RenderingAttachmentInfo::default()
                                .image_view(view)
                                .image_layout(vk::ImageLayout::from_raw(p.image_layout))
                                .resolve_mode(vk::ResolveModeFlags::from_raw(p.resolve_mode))
                                .resolve_image_view(resolve_view)
                                .resolve_image_layout(vk::ImageLayout::from_raw(
                                    p.resolve_image_layout,
                                ))
                                .load_op(vk::AttachmentLoadOp::from_raw(p.load_op))
                                .store_op(vk::AttachmentStoreOp::from_raw(p.store_op))
                                .clear_value(to_vk_clear_value(p.clear_value))
                        };
                        let colors: Vec<vk::RenderingAttachmentInfo<'_>> =
                            color_pods.iter().map(to_att).collect();
                        let depth_att = depth_pod.as_ref().map(to_att);
                        let stencil_att = stencil_pod.as_ref().map(to_att);
                        // Strip `CONTENTS_SECONDARY_COMMAND_BUFFERS` since secondary CBs are spliced inline on guest.
                        let rendering_flags = vk::RenderingFlags::from_raw(h.flags)
                            & !vk::RenderingFlags::CONTENTS_SECONDARY_COMMAND_BUFFERS;
                        let mut ri = vk::RenderingInfo::default()
                            .flags(rendering_flags)
                            .render_area(vk::Rect2D {
                                offset: vk::Offset2D {
                                    x: h.render_area.x,
                                    y: h.render_area.y,
                                },
                                extent: vk::Extent2D {
                                    width: h.render_area.width,
                                    height: h.render_area.height,
                                },
                            })
                            .layer_count(h.layer_count.max(1))
                            .view_mask(h.view_mask)
                            .color_attachments(&colors);
                        if let Some(ref da) = depth_att {
                            ri = ri.depth_attachment(da);
                        }
                        if let Some(ref sa) = stencil_att {
                            ri = ri.stencil_attachment(sa);
                        }
                        // SAFETY: All attachment views belong to `self.device` and `dynamic_rendering` is active.
                        unsafe {
                            self.device.cmd_begin_rendering(cmd_buf, &ri);
                        }
                    }
                }
                cmd_op::END_RENDERING => {
                    if self.supports_dynamic_rendering {
                        // SAFETY: `cmd_buf` is inside dynamic rendering.
                        unsafe {
                            self.device.cmd_end_rendering(cmd_buf);
                        }
                    }
                }
                cmd_op::BEGIN_RENDER_PASS2 => {
                    let h: &CmdBeginRenderPassHeader =
                        rec.read_pod().map_err(|e| e.to_string())?;
                    let clears_pod: &[CmdClearValuePod] =
                        rec.read_pod_slice(64).map_err(|e| e.to_string())?;
                    if let (Ok(&rp), Ok(&fb)) = (
                        self.render_passes.get(h.render_pass),
                        self.framebuffers.get(h.framebuffer),
                    ) {
                        let clears: Vec<vk::ClearValue> =
                            clears_pod.iter().copied().map(to_vk_clear_value).collect();
                        let rp_bi = vk::RenderPassBeginInfo::default()
                            .render_pass(rp)
                            .framebuffer(fb)
                            .render_area(vk::Rect2D {
                                offset: vk::Offset2D {
                                    x: h.render_area.x,
                                    y: h.render_area.y,
                                },
                                extent: vk::Extent2D {
                                    width: h.render_area.width,
                                    height: h.render_area.height,
                                },
                            })
                            .clear_values(&clears);
                        // Always use `INLINE` because secondary command buffers are spliced inline on guest.
                        if self.caps.api_version >= vk::API_VERSION_1_2 {
                            let sub_bi = vk::SubpassBeginInfo::default()
                                .contents(vk::SubpassContents::INLINE);
                            // SAFETY: `rp` and `fb` belong to `self.device`.
                            unsafe {
                                self.device
                                    .cmd_begin_render_pass2(cmd_buf, &rp_bi, &sub_bi);
                            }
                        } else {
                            // SAFETY: `rp` and `fb` belong to `self.device`.
                            unsafe {
                                self.device.cmd_begin_render_pass(
                                    cmd_buf,
                                    &rp_bi,
                                    vk::SubpassContents::INLINE,
                                );
                            }
                        }
                    }
                }
                cmd_op::NEXT_SUBPASS2 => {
                    let _a: &CmdNextSubpassArgs = rec.read_pod().map_err(|e| e.to_string())?;
                    // Always use `INLINE` because secondary command buffers are spliced inline on guest.
                    if self.caps.api_version >= vk::API_VERSION_1_2 {
                        let sub_bi =
                            vk::SubpassBeginInfo::default().contents(vk::SubpassContents::INLINE);
                        let sub_ei = vk::SubpassEndInfo::default();
                        // SAFETY: `cmd_buf` is inside a render pass.
                        unsafe {
                            self.device.cmd_next_subpass2(cmd_buf, &sub_bi, &sub_ei);
                        }
                    } else {
                        // SAFETY: `cmd_buf` is inside a render pass.
                        unsafe {
                            self.device
                                .cmd_next_subpass(cmd_buf, vk::SubpassContents::INLINE);
                        }
                    }
                }
                cmd_op::END_RENDER_PASS2 => {
                    let sub_ei = vk::SubpassEndInfo::default();
                    // SAFETY: `cmd_buf` is inside a render pass.
                    unsafe {
                        self.device.cmd_end_render_pass2(cmd_buf, &sub_ei);
                    }
                }
                cmd_op::CLEAR_ATTACHMENTS => {
                    let _h: &CmdClearAttachmentsHeader =
                        rec.read_pod().map_err(|e| e.to_string())?;
                    let atts_pod: &[CmdClearAttachmentPod] =
                        rec.read_pod_slice(32).map_err(|e| e.to_string())?;
                    let rects_pod: &[CmdClearRectPod] =
                        rec.read_pod_slice(64).map_err(|e| e.to_string())?;
                    let atts: Vec<vk::ClearAttachment> = atts_pod
                        .iter()
                        .map(|a| vk::ClearAttachment {
                            aspect_mask: vk::ImageAspectFlags::from_raw(a.aspect_mask),
                            color_attachment: a.color_attachment,
                            clear_value: to_vk_clear_value(a.clear_value),
                        })
                        .collect();
                    let rects: Vec<vk::ClearRect> = rects_pod
                        .iter()
                        .map(|r| vk::ClearRect {
                            rect: vk::Rect2D {
                                offset: vk::Offset2D {
                                    x: r.rect.x,
                                    y: r.rect.y,
                                },
                                extent: vk::Extent2D {
                                    width: r.rect.width,
                                    height: r.rect.height,
                                },
                            },
                            base_array_layer: r.base_array_layer,
                            layer_count: r.layer_count,
                        })
                        .collect();
                    if !atts.is_empty() && !rects.is_empty() {
                        // SAFETY: `cmd_buf` is inside a render pass.
                        unsafe {
                            self.device.cmd_clear_attachments(cmd_buf, &atts, &rects);
                        }
                    }
                }

                // -----------------------------------------------------------
                // 0x0030..=0x0039: Transfer & Image/Buffer Clears
                // -----------------------------------------------------------
                cmd_op::COPY_BUFFER2 => {
                    let h: &CmdCopyBufferHeader = rec.read_pod().map_err(|e| e.to_string())?;
                    let regions: &[CmdBufferCopyRegion] =
                        rec.read_pod_slice(16_384).map_err(|e| e.to_string())?;
                    if let (Some(src), Some(dst)) = (
                        self.buffers.get(h.src_buffer).ok().and_then(|b| b.vk_buffer),
                        self.buffers.get(h.dst_buffer).ok().and_then(|b| b.vk_buffer),
                    ) {
                        for reg in regions {
                            let c = vk::BufferCopy {
                                src_offset: reg.src_offset,
                                dst_offset: reg.dst_offset,
                                size: reg.size,
                            };
                            // SAFETY: `src` and `dst` belong to `self.device`.
                            unsafe {
                                self.device.cmd_copy_buffer(cmd_buf, src, dst, &[c]);
                            }
                        }
                    }
                }
                cmd_op::COPY_IMAGE2 => {
                    let h: &CmdCopyImageHeader = rec.read_pod().map_err(|e| e.to_string())?;
                    let regs_pod: &[CmdImageCopyRegion] =
                        rec.read_pod_slice(16_384).map_err(|e| e.to_string())?;
                    if let (Ok(src), Ok(dst)) = (
                        self.images.get(h.src_image),
                        self.images.get(h.dst_image),
                    ) {
                        let regs: Vec<vk::ImageCopy> = regs_pod
                            .iter()
                            .map(|r| vk::ImageCopy {
                                src_subresource: to_vk_subresource_layers(r.src_subresource),
                                src_offset: vk::Offset3D {
                                    x: r.src_offset[0],
                                    y: r.src_offset[1],
                                    z: r.src_offset[2],
                                },
                                dst_subresource: to_vk_subresource_layers(r.dst_subresource),
                                dst_offset: vk::Offset3D {
                                    x: r.dst_offset[0],
                                    y: r.dst_offset[1],
                                    z: r.dst_offset[2],
                                },
                                extent: vk::Extent3D {
                                    width: r.extent[0],
                                    height: r.extent[1],
                                    depth: r.extent[2],
                                },
                            })
                            .collect();
                        if !regs.is_empty() {
                            // SAFETY: `src` and `dst` belong to `self.device`.
                            unsafe {
                                self.device.cmd_copy_image(
                                    cmd_buf,
                                    src.vk_image,
                                    vk::ImageLayout::from_raw(h.src_image_layout),
                                    dst.vk_image,
                                    vk::ImageLayout::from_raw(h.dst_image_layout),
                                    &regs,
                                );
                            }
                        }
                    }
                }
                cmd_op::COPY_BUFFER_TO_IMAGE2 => {
                    let h: &CmdCopyBufferImageHeader =
                        rec.read_pod().map_err(|e| e.to_string())?;
                    let regs_pod: &[CmdBufferImageCopyRegion] =
                        rec.read_pod_slice(16_384).map_err(|e| e.to_string())?;
                    if let (Some(buf), Ok(img)) = (
                        self.buffers.get(h.buffer).ok().and_then(|b| b.vk_buffer),
                        self.images.get(h.image),
                    ) {
                        let regs: Vec<vk::BufferImageCopy> = regs_pod
                            .iter()
                            .map(|r| vk::BufferImageCopy {
                                buffer_offset: r.buffer_offset,
                                buffer_row_length: r.buffer_row_length,
                                buffer_image_height: r.buffer_image_height,
                                image_subresource: to_vk_subresource_layers(r.image_subresource),
                                image_offset: vk::Offset3D {
                                    x: r.image_offset[0],
                                    y: r.image_offset[1],
                                    z: r.image_offset[2],
                                },
                                image_extent: vk::Extent3D {
                                    width: r.image_extent[0],
                                    height: r.image_extent[1],
                                    depth: r.image_extent[2],
                                },
                            })
                            .collect();
                        if !regs.is_empty() {
                            // SAFETY: `buf` and `img` belong to `self.device`.
                            unsafe {
                                self.device.cmd_copy_buffer_to_image(
                                    cmd_buf,
                                    buf,
                                    img.vk_image,
                                    vk::ImageLayout::from_raw(h.image_layout),
                                    &regs,
                                );
                            }
                        }
                    }
                }
                cmd_op::COPY_IMAGE_TO_BUFFER2 => {
                    let h: &CmdCopyBufferImageHeader =
                        rec.read_pod().map_err(|e| e.to_string())?;
                    let regs_pod: &[CmdBufferImageCopyRegion] =
                        rec.read_pod_slice(16_384).map_err(|e| e.to_string())?;
                    if let (Some(buf), Ok(img)) = (
                        self.buffers.get(h.buffer).ok().and_then(|b| b.vk_buffer),
                        self.images.get(h.image),
                    ) {
                        let regs: Vec<vk::BufferImageCopy> = regs_pod
                            .iter()
                            .map(|r| vk::BufferImageCopy {
                                buffer_offset: r.buffer_offset,
                                buffer_row_length: r.buffer_row_length,
                                buffer_image_height: r.buffer_image_height,
                                image_subresource: to_vk_subresource_layers(r.image_subresource),
                                image_offset: vk::Offset3D {
                                    x: r.image_offset[0],
                                    y: r.image_offset[1],
                                    z: r.image_offset[2],
                                },
                                image_extent: vk::Extent3D {
                                    width: r.image_extent[0],
                                    height: r.image_extent[1],
                                    depth: r.image_extent[2],
                                },
                            })
                            .collect();
                        if !regs.is_empty() {
                            // SAFETY: `buf` and `img` belong to `self.device`.
                            unsafe {
                                self.device.cmd_copy_image_to_buffer(
                                    cmd_buf,
                                    img.vk_image,
                                    vk::ImageLayout::from_raw(h.image_layout),
                                    buf,
                                    &regs,
                                );
                            }
                        }
                    }
                }
                cmd_op::BLIT_IMAGE2 => {
                    let h: &CmdBlitImageHeader = rec.read_pod().map_err(|e| e.to_string())?;
                    let regs_pod: &[CmdImageBlitRegion] =
                        rec.read_pod_slice(16_384).map_err(|e| e.to_string())?;
                    if let (Ok(src), Ok(dst)) = (
                        self.images.get(h.src_image),
                        self.images.get(h.dst_image),
                    ) {
                        let regs: Vec<vk::ImageBlit> = regs_pod
                            .iter()
                            .map(|r| vk::ImageBlit {
                                src_subresource: to_vk_subresource_layers(r.src_subresource),
                                src_offsets: [
                                    vk::Offset3D {
                                        x: r.src_offsets[0][0],
                                        y: r.src_offsets[0][1],
                                        z: r.src_offsets[0][2],
                                    },
                                    vk::Offset3D {
                                        x: r.src_offsets[1][0],
                                        y: r.src_offsets[1][1],
                                        z: r.src_offsets[1][2],
                                    },
                                ],
                                dst_subresource: to_vk_subresource_layers(r.dst_subresource),
                                dst_offsets: [
                                    vk::Offset3D {
                                        x: r.dst_offsets[0][0],
                                        y: r.dst_offsets[0][1],
                                        z: r.dst_offsets[0][2],
                                    },
                                    vk::Offset3D {
                                        x: r.dst_offsets[1][0],
                                        y: r.dst_offsets[1][1],
                                        z: r.dst_offsets[1][2],
                                    },
                                ],
                            })
                            .collect();
                        if !regs.is_empty() {
                            // SAFETY: `src` and `dst` belong to `self.device`.
                            unsafe {
                                self.device.cmd_blit_image(
                                    cmd_buf,
                                    src.vk_image,
                                    vk::ImageLayout::from_raw(h.src_image_layout),
                                    dst.vk_image,
                                    vk::ImageLayout::from_raw(h.dst_image_layout),
                                    &regs,
                                    vk::Filter::from_raw(h.filter),
                                );
                            }
                        }
                    }
                }
                cmd_op::RESOLVE_IMAGE2 => {
                    let h: &CmdResolveImageHeader = rec.read_pod().map_err(|e| e.to_string())?;
                    let regs_pod: &[CmdImageResolveRegion] =
                        rec.read_pod_slice(16_384).map_err(|e| e.to_string())?;
                    if let (Ok(src), Ok(dst)) = (
                        self.images.get(h.src_image),
                        self.images.get(h.dst_image),
                    ) {
                        let regs: Vec<vk::ImageResolve> = regs_pod
                            .iter()
                            .map(|r| vk::ImageResolve {
                                src_subresource: to_vk_subresource_layers(r.src_subresource),
                                src_offset: vk::Offset3D {
                                    x: r.src_offset[0],
                                    y: r.src_offset[1],
                                    z: r.src_offset[2],
                                },
                                dst_subresource: to_vk_subresource_layers(r.dst_subresource),
                                dst_offset: vk::Offset3D {
                                    x: r.dst_offset[0],
                                    y: r.dst_offset[1],
                                    z: r.dst_offset[2],
                                },
                                extent: vk::Extent3D {
                                    width: r.extent[0],
                                    height: r.extent[1],
                                    depth: r.extent[2],
                                },
                            })
                            .collect();
                        if !regs.is_empty() {
                            // SAFETY: `src` and `dst` belong to `self.device`.
                            unsafe {
                                self.device.cmd_resolve_image(
                                    cmd_buf,
                                    src.vk_image,
                                    vk::ImageLayout::from_raw(h.src_image_layout),
                                    dst.vk_image,
                                    vk::ImageLayout::from_raw(h.dst_image_layout),
                                    &regs,
                                );
                            }
                        }
                    }
                }
                cmd_op::FILL_BUFFER => {
                    let a: &CmdFillBufferArgs = rec.read_pod().map_err(|e| e.to_string())?;
                    if let Some(dst) = self
                        .buffers
                        .get(a.dst_buffer)
                        .ok()
                        .and_then(|b| b.vk_buffer)
                    {
                        // SAFETY: `dst` belongs to `self.device`.
                        unsafe {
                            self.device
                                .cmd_fill_buffer(cmd_buf, dst, a.dst_offset, a.size, a.data);
                        }
                    }
                }
                cmd_op::UPDATE_BUFFER => {
                    let h: &CmdUpdateBufferHeader = rec.read_pod().map_err(|e| e.to_string())?;
                    let data = rec.read_bytes(65_536).map_err(|e| e.to_string())?;
                    if let Some(dst) = self
                        .buffers
                        .get(h.dst_buffer)
                        .ok()
                        .and_then(|b| b.vk_buffer)
                    {
                        if !data.is_empty()
                            && data.len().is_multiple_of(4)
                            && h.dst_offset.is_multiple_of(4)
                        {
                            // SAFETY: `dst` belongs to `self.device` and `dst_offset` & `data.len()` are 4-byte aligned.
                            unsafe {
                                self.device
                                    .cmd_update_buffer(cmd_buf, dst, h.dst_offset, data);
                            }
                        }
                    }
                }
                cmd_op::CLEAR_COLOR_IMAGE => {
                    let h: &CmdClearColorImageHeader =
                        rec.read_pod().map_err(|e| e.to_string())?;
                    let ranges_pod: &[CmdImageSubresourceRangePod] =
                        rec.read_pod_slice(4096).map_err(|e| e.to_string())?;
                    if let Ok(img) = self.images.get(h.image) {
                        let ranges: Vec<vk::ImageSubresourceRange> = ranges_pod
                            .iter()
                            .copied()
                            .map(to_vk_subresource_range)
                            .collect();
                        if !ranges.is_empty() {
                            let color = vk::ClearColorValue {
                                uint32: h.color.words,
                            };
                            // SAFETY: `img` belongs to `self.device`.
                            unsafe {
                                self.device.cmd_clear_color_image(
                                    cmd_buf,
                                    img.vk_image,
                                    vk::ImageLayout::from_raw(h.image_layout),
                                    &color,
                                    &ranges,
                                );
                            }
                        }
                    }
                }
                cmd_op::CLEAR_DEPTH_STENCIL_IMAGE => {
                    let h: &CmdClearDepthStencilImageHeader =
                        rec.read_pod().map_err(|e| e.to_string())?;
                    let ranges_pod: &[CmdImageSubresourceRangePod] =
                        rec.read_pod_slice(4096).map_err(|e| e.to_string())?;
                    if let Ok(img) = self.images.get(h.image) {
                        let ranges: Vec<vk::ImageSubresourceRange> = ranges_pod
                            .iter()
                            .copied()
                            .map(to_vk_subresource_range)
                            .collect();
                        if !ranges.is_empty() {
                            let ds = vk::ClearDepthStencilValue {
                                depth: h.depth,
                                stencil: h.stencil,
                            };
                            // SAFETY: `img` belongs to `self.device`.
                            unsafe {
                                self.device.cmd_clear_depth_stencil_image(
                                    cmd_buf,
                                    img.vk_image,
                                    vk::ImageLayout::from_raw(h.image_layout),
                                    &ds,
                                    &ranges,
                                );
                            }
                        }
                    }
                }

                // -----------------------------------------------------------
                // 0x003A..=0x0043: Core Dynamic State + EDS1 + EDS2
                // -----------------------------------------------------------
                cmd_op::SET_VIEWPORT_WITH_COUNT => {
                    let vps: &[CmdViewportPod] =
                        rec.read_pod_slice(16).map_err(|e| e.to_string())?;
                    self.scratch.viewports.clear();
                    for vp in vps {
                        self.scratch.viewports.push(vk::Viewport {
                            x: vp.x,
                            y: vp.y,
                            width: vp.width,
                            height: vp.height,
                            min_depth: vp.min_depth,
                            max_depth: vp.max_depth,
                        });
                    }
                    if !self.scratch.viewports.is_empty() {
                        // `rec_hdr.flags == 0xFFFF` signals `vkCmdSetViewportWithCount`; otherwise `first_viewport`.
                        if rec_hdr.flags == 0xFFFF && self.supports_1_3 {
                            // SAFETY: `cmd_buf` is recording and Vulkan 1.3 core supports `cmd_set_viewport_with_count`.
                            unsafe {
                                self.device
                                    .cmd_set_viewport_with_count(cmd_buf, &self.scratch.viewports);
                            }
                        } else {
                            let first = if rec_hdr.flags == 0xFFFF {
                                0
                            } else {
                                u32::from(rec_hdr.flags)
                            };
                            // SAFETY: `cmd_buf` is recording.
                            unsafe {
                                self.device
                                    .cmd_set_viewport(cmd_buf, first, &self.scratch.viewports);
                            }
                        }
                    }
                }
                cmd_op::SET_SCISSOR_WITH_COUNT => {
                    let scs: &[CmdRect2DPod] =
                        rec.read_pod_slice(16).map_err(|e| e.to_string())?;
                    self.scratch.scissors.clear();
                    for sc in scs {
                        self.scratch.scissors.push(vk::Rect2D {
                            offset: vk::Offset2D { x: sc.x, y: sc.y },
                            extent: vk::Extent2D {
                                width: sc.width,
                                height: sc.height,
                            },
                        });
                    }
                    if !self.scratch.scissors.is_empty() {
                        if rec_hdr.flags == 0xFFFF && self.supports_1_3 {
                            // SAFETY: `cmd_buf` is recording and Vulkan 1.3 core supports `cmd_set_scissor_with_count`.
                            unsafe {
                                self.device
                                    .cmd_set_scissor_with_count(cmd_buf, &self.scratch.scissors);
                            }
                        } else {
                            let first = if rec_hdr.flags == 0xFFFF {
                                0
                            } else {
                                u32::from(rec_hdr.flags)
                            };
                            // SAFETY: `cmd_buf` is recording.
                            unsafe {
                                self.device
                                    .cmd_set_scissor(cmd_buf, first, &self.scratch.scissors);
                            }
                        }
                    }
                }
                cmd_op::SET_BLEND_CONSTANTS => {
                    let a: &CmdSetBlendConstantsArgs =
                        rec.read_pod().map_err(|e| e.to_string())?;
                    // SAFETY: `cmd_buf` is recording.
                    unsafe {
                        self.device.cmd_set_blend_constants(cmd_buf, &a.constants);
                    }
                }
                cmd_op::SET_LINE_WIDTH => {
                    let a: &CmdSetLineWidthArgs = rec.read_pod().map_err(|e| e.to_string())?;
                    // SAFETY: `cmd_buf` is recording.
                    unsafe {
                        self.device.cmd_set_line_width(cmd_buf, a.line_width);
                    }
                }
                cmd_op::SET_DEPTH_BIAS => {
                    let a: &CmdSetDepthBiasArgs = rec.read_pod().map_err(|e| e.to_string())?;
                    // SAFETY: `cmd_buf` is recording.
                    unsafe {
                        self.device.cmd_set_depth_bias(
                            cmd_buf,
                            a.constant_factor,
                            a.clamp,
                            a.slope_factor,
                        );
                    }
                }
                cmd_op::SET_DEPTH_BOUNDS => {
                    let a: &CmdSetDepthBoundsArgs = rec.read_pod().map_err(|e| e.to_string())?;
                    // SAFETY: `cmd_buf` is recording.
                    unsafe {
                        self.device.cmd_set_depth_bounds(
                            cmd_buf,
                            a.min_depth_bounds,
                            a.max_depth_bounds,
                        );
                    }
                }
                cmd_op::SET_STENCIL_MASK_REF => {
                    let a: &CmdSetStencilRefMaskArgs =
                        rec.read_pod().map_err(|e| e.to_string())?;
                    let face = vk::StencilFaceFlags::from_raw(a.face_mask);
                    // SAFETY: `cmd_buf` is recording.
                    unsafe {
                        match a.kind {
                            0 => self.device.cmd_set_stencil_compare_mask(cmd_buf, face, a.value),
                            1 => self.device.cmd_set_stencil_write_mask(cmd_buf, face, a.value),
                            _ => self.device.cmd_set_stencil_reference(cmd_buf, face, a.value),
                        }
                    }
                }
                cmd_op::SET_CULL_FRONT_TOPOLOGY => {
                    let a: &CmdSetCullFrontTopologyArgs =
                        rec.read_pod().map_err(|e| e.to_string())?;
                    if self.supports_1_3 {
                        // SAFETY: Vulkan 1.3 core dynamic state commands on recording `cmd_buf`.
                        unsafe {
                            match a.field {
                                0 => self.device.cmd_set_cull_mode(
                                    cmd_buf,
                                    vk::CullModeFlags::from_raw(a.value),
                                ),
                                1 => self.device.cmd_set_front_face(
                                    cmd_buf,
                                    vk::FrontFace::from_raw(a.value as i32),
                                ),
                                _ => self.device.cmd_set_primitive_topology(
                                    cmd_buf,
                                    vk::PrimitiveTopology::from_raw(a.value as i32),
                                ),
                            }
                        }
                    }
                }
                cmd_op::SET_DEPTH_STENCIL_ENABLE_OPS => {
                    let a: &CmdSetDepthStencilEnableOpsArgs =
                        rec.read_pod().map_err(|e| e.to_string())?;
                    if self.supports_1_3 {
                        // SAFETY: Vulkan 1.3 core dynamic state commands on recording `cmd_buf`.
                        unsafe {
                            match a.field {
                                0 => self
                                    .device
                                    .cmd_set_depth_test_enable(cmd_buf, a.value_or_face != 0),
                                1 => self
                                    .device
                                    .cmd_set_depth_write_enable(cmd_buf, a.value_or_face != 0),
                                2 => self.device.cmd_set_depth_compare_op(
                                    cmd_buf,
                                    vk::CompareOp::from_raw(a.value_or_face as i32),
                                ),
                                3 => self.device.cmd_set_depth_bounds_test_enable(
                                    cmd_buf,
                                    a.value_or_face != 0,
                                ),
                                4 => self
                                    .device
                                    .cmd_set_stencil_test_enable(cmd_buf, a.value_or_face != 0),
                                _ => self.device.cmd_set_stencil_op(
                                    cmd_buf,
                                    vk::StencilFaceFlags::from_raw(a.value_or_face),
                                    vk::StencilOp::from_raw(a.fail_op),
                                    vk::StencilOp::from_raw(a.pass_op),
                                    vk::StencilOp::from_raw(a.depth_fail_op),
                                    vk::CompareOp::from_raw(a.compare_op),
                                ),
                            }
                        }
                    }
                }
                cmd_op::SET_EDS2_STATE => {
                    let a: &CmdSetEds2StateArgs = rec.read_pod().map_err(|e| e.to_string())?;
                    // SAFETY: Vulkan 1.3 core / EDS2 dynamic state commands on recording `cmd_buf`.
                    unsafe {
                        match a.field {
                            0 if self.supports_1_3 => self
                                .device
                                .cmd_set_rasterizer_discard_enable(cmd_buf, a.value != 0),
                            1 if self.supports_1_3 => {
                                self.device.cmd_set_depth_bias_enable(cmd_buf, a.value != 0)
                            }
                            2 if self.supports_1_3 => self
                                .device
                                .cmd_set_primitive_restart_enable(cmd_buf, a.value != 0),
                            3 if self.active_eds2_patch_control_points => {
                                if let Some(ref ext) = self.eds2_ext {
                                    ext.cmd_set_patch_control_points(cmd_buf, a.value.max(1));
                                }
                            }
                            4 if self.active_eds2_logic_op => {
                                if let Some(ref ext) = self.eds2_ext {
                                    ext.cmd_set_logic_op(
                                        cmd_buf,
                                        vk::LogicOp::from_raw(a.value as i32),
                                    );
                                }
                            }
                            _ => {}
                        }
                    }
                }

                // -----------------------------------------------------------
                // 0x0044..=0x0047: Queries & Timestamps
                // -----------------------------------------------------------
                cmd_op::RESET_QUERY_POOL => {
                    let a: &CmdResetQueryPoolArgs = rec.read_pod().map_err(|e| e.to_string())?;
                    if let Ok(qp) = self.query_pools.get(a.query_pool) {
                        if a.query_count > 0
                            && a.first_query
                                .checked_add(a.query_count)
                                .is_some_and(|end| end <= qp.query_count)
                        {
                            // SAFETY: `qp.vk_pool` belongs to `self.device` and range is validated.
                            unsafe {
                                self.device.cmd_reset_query_pool(
                                    cmd_buf,
                                    qp.vk_pool,
                                    a.first_query,
                                    a.query_count,
                                );
                            }
                        }
                    }
                }
                cmd_op::BEGIN_END_QUERY => {
                    // `rec_hdr.flags == 0` => BeginQuery; `rec_hdr.flags != 0` => EndQuery.
                    if rec_hdr.flags == 0 {
                        let a: &CmdBeginQueryArgs = rec.read_pod().map_err(|e| e.to_string())?;
                        if let Ok(qp) = self.query_pools.get(a.query_pool) {
                            if a.query < qp.query_count {
                                // SAFETY: `qp.vk_pool` belongs to `self.device` and `query` is in bounds.
                                unsafe {
                                    self.device.cmd_begin_query(
                                        cmd_buf,
                                        qp.vk_pool,
                                        a.query,
                                        vk::QueryControlFlags::from_raw(a.flags),
                                    );
                                }
                            }
                        }
                    } else {
                        let a: &CmdEndQueryArgs = rec.read_pod().map_err(|e| e.to_string())?;
                        if let Ok(qp) = self.query_pools.get(a.query_pool) {
                            if a.query < qp.query_count {
                                // SAFETY: `qp.vk_pool` belongs to `self.device` and `query` is in bounds.
                                unsafe {
                                    self.device.cmd_end_query(cmd_buf, qp.vk_pool, a.query);
                                }
                            }
                        }
                    }
                }
                cmd_op::WRITE_TIMESTAMP2 => {
                    let a: &CmdWriteTimestamp2Args = rec.read_pod().map_err(|e| e.to_string())?;
                    if let Ok(qp) = self.query_pools.get(a.query_pool) {
                        if a.query < qp.query_count {
                            if self.supports_sync2 {
                                // SAFETY: `qp.vk_pool` belongs to `self.device` and `query` is in bounds.
                                unsafe {
                                    self.device.cmd_write_timestamp2(
                                        cmd_buf,
                                        vk::PipelineStageFlags2::from_raw(a.stage_mask),
                                        qp.vk_pool,
                                        a.query,
                                    );
                                }
                            } else {
                                // SAFETY: `qp.vk_pool` belongs to `self.device` and `query` is in bounds.
                                unsafe {
                                    self.device.cmd_write_timestamp(
                                        cmd_buf,
                                        stage2_to_stage1(a.stage_mask),
                                        qp.vk_pool,
                                        a.query,
                                    );
                                }
                            }
                        }
                    }
                }
                cmd_op::COPY_QUERY_POOL_RESULTS => {
                    let a: &CmdCopyQueryPoolResultsArgs =
                        rec.read_pod().map_err(|e| e.to_string())?;
                    if let (Ok(qp), Some(dst)) = (
                        self.query_pools.get(a.query_pool),
                        self.buffers.get(a.dst_buffer).ok().and_then(|b| b.vk_buffer),
                    ) {
                        if a.query_count > 0
                            && a.first_query
                                .checked_add(a.query_count)
                                .is_some_and(|end| end <= qp.query_count)
                        {
                            // SAFETY: `qp.vk_pool` and `dst` belong to `self.device` and range is validated.
                            unsafe {
                                self.device.cmd_copy_query_pool_results(
                                    cmd_buf,
                                    qp.vk_pool,
                                    a.first_query,
                                    a.query_count,
                                    dst,
                                    a.dst_offset,
                                    a.stride,
                                    vk::QueryResultFlags::from_raw(a.flags),
                                );
                            }
                        }
                    }
                }
                cmd_op::BIND_TRANSFORM_FEEDBACK_BUFFERS => {
                    let h: &CmdBindTransformFeedbackHeader =
                        rec.read_pod().map_err(|e| e.to_string())?;
                    let buf_handles: &[HeliosHandle] =
                        rec.read_pod_slice(32).map_err(|e| e.to_string())?;
                    let offsets: &[u64] = rec.read_pod_slice(32).map_err(|e| e.to_string())?;
                    let sizes: &[u64] = rec.read_pod_slice(32).map_err(|e| e.to_string())?;
                    if let Some(ref ext) = self.transform_feedback_ext {
                        let mut vk_bufs = Vec::with_capacity(buf_handles.len());
                        let mut all_ok = true;
                        for &bh in buf_handles {
                            if let Some(vb) =
                                self.buffers.get(bh).ok().and_then(|b| b.vk_buffer)
                            {
                                vk_bufs.push(vb);
                            } else {
                                all_ok = false;
                                break;
                            }
                        }
                        if all_ok && !vk_bufs.is_empty() && offsets.len() == vk_bufs.len() {
                            let sz_ptr = if h.has_sizes != 0 && sizes.len() == vk_bufs.len() {
                                sizes.as_ptr()
                            } else {
                                std::ptr::null()
                            };
                            // SAFETY: Extension is enabled and all handles belong to `self.device`.
                            unsafe {
                                (ext.fp().cmd_bind_transform_feedback_buffers_ext)(
                                    cmd_buf,
                                    h.first_binding,
                                    vk_bufs.len() as u32,
                                    vk_bufs.as_ptr(),
                                    offsets.as_ptr(),
                                    sz_ptr,
                                );
                            }
                        }
                    }
                }
                cmd_op::BEGIN_TRANSFORM_FEEDBACK => {
                    let h: &CmdBeginEndTransformFeedbackHeader =
                        rec.read_pod().map_err(|e| e.to_string())?;
                    let buf_handles: &[HeliosHandle] =
                        rec.read_pod_slice(32).map_err(|e| e.to_string())?;
                    let offsets: &[u64] = rec.read_pod_slice(32).map_err(|e| e.to_string())?;
                    if let Some(ref ext) = self.transform_feedback_ext {
                        let mut vk_bufs = Vec::with_capacity(buf_handles.len());
                        for &bh in buf_handles {
                            let vb = if bh.is_null() {
                                vk::Buffer::null()
                            } else {
                                self.buffers
                                    .get(bh)
                                    .ok()
                                    .and_then(|b| b.vk_buffer)
                                    .unwrap_or(vk::Buffer::null())
                            };
                            vk_bufs.push(vb);
                        }
                        let bufs_ptr = if vk_bufs.is_empty() {
                            std::ptr::null()
                        } else {
                            vk_bufs.as_ptr()
                        };
                        let off_ptr = if h.has_offsets != 0 && offsets.len() == vk_bufs.len() {
                            offsets.as_ptr()
                        } else {
                            std::ptr::null()
                        };
                        // SAFETY: Extension is enabled and all non-null handles belong to `self.device`.
                        unsafe {
                            (ext.fp().cmd_begin_transform_feedback_ext)(
                                cmd_buf,
                                h.first_counter_buffer,
                                vk_bufs.len() as u32,
                                bufs_ptr,
                                off_ptr,
                            );
                        }
                    }
                }
                cmd_op::END_TRANSFORM_FEEDBACK => {
                    let h: &CmdBeginEndTransformFeedbackHeader =
                        rec.read_pod().map_err(|e| e.to_string())?;
                    let buf_handles: &[HeliosHandle] =
                        rec.read_pod_slice(32).map_err(|e| e.to_string())?;
                    let offsets: &[u64] = rec.read_pod_slice(32).map_err(|e| e.to_string())?;
                    if let Some(ref ext) = self.transform_feedback_ext {
                        let mut vk_bufs = Vec::with_capacity(buf_handles.len());
                        for &bh in buf_handles {
                            let vb = if bh.is_null() {
                                vk::Buffer::null()
                            } else {
                                self.buffers
                                    .get(bh)
                                    .ok()
                                    .and_then(|b| b.vk_buffer)
                                    .unwrap_or(vk::Buffer::null())
                            };
                            vk_bufs.push(vb);
                        }
                        let bufs_ptr = if vk_bufs.is_empty() {
                            std::ptr::null()
                        } else {
                            vk_bufs.as_ptr()
                        };
                        let off_ptr = if h.has_offsets != 0 && offsets.len() == vk_bufs.len() {
                            offsets.as_ptr()
                        } else {
                            std::ptr::null()
                        };
                        // SAFETY: Extension is enabled and all non-null handles belong to `self.device`.
                        unsafe {
                            (ext.fp().cmd_end_transform_feedback_ext)(
                                cmd_buf,
                                h.first_counter_buffer,
                                vk_bufs.len() as u32,
                                bufs_ptr,
                                off_ptr,
                            );
                        }
                    }
                }
                cmd_op::BEGIN_QUERY_INDEXED => {
                    let a: &CmdQueryIndexedArgs = rec.read_pod().map_err(|e| e.to_string())?;
                    if let Some(ref ext) = self.transform_feedback_ext {
                        if let Ok(qp) = self.query_pools.get(a.query_pool) {
                            if a.query < qp.query_count {
                                // SAFETY: Extension is enabled and `qp.vk_pool` belongs to `self.device`.
                                unsafe {
                                    (ext.fp().cmd_begin_query_indexed_ext)(
                                        cmd_buf,
                                        qp.vk_pool,
                                        a.query,
                                        vk::QueryControlFlags::from_raw(a.flags),
                                        a.index,
                                    );
                                }
                            }
                        }
                    }
                }
                cmd_op::END_QUERY_INDEXED => {
                    let a: &CmdQueryIndexedArgs = rec.read_pod().map_err(|e| e.to_string())?;
                    if let Some(ref ext) = self.transform_feedback_ext {
                        if let Ok(qp) = self.query_pools.get(a.query_pool) {
                            if a.query < qp.query_count {
                                // SAFETY: Extension is enabled and `qp.vk_pool` belongs to `self.device`.
                                unsafe {
                                    (ext.fp().cmd_end_query_indexed_ext)(
                                        cmd_buf,
                                        qp.vk_pool,
                                        a.query,
                                        a.index,
                                    );
                                }
                            }
                        }
                    }
                }
                cmd_op::DRAW_INDIRECT_BYTE_COUNT => {
                    let a: &CmdDrawIndirectByteCountArgs =
                        rec.read_pod().map_err(|e| e.to_string())?;
                    if let Some(ref ext) = self.transform_feedback_ext {
                        if let Some(buf) = self
                            .buffers
                            .get(a.counter_buffer)
                            .ok()
                            .and_then(|b| b.vk_buffer)
                        {
                            // SAFETY: Extension is enabled and `buf` belongs to `self.device`.
                            unsafe {
                                (ext.fp().cmd_draw_indirect_byte_count_ext)(
                                    cmd_buf,
                                    a.instance_count,
                                    a.first_instance,
                                    buf,
                                    a.counter_buffer_offset,
                                    a.counter_offset,
                                    a.vertex_stride,
                                );
                            }
                        }
                    }
                }

                // -----------------------------------------------------------
                // 0x0050..=0x005D: VK_EXT_extended_dynamic_state3
                // -----------------------------------------------------------
                cmd_op::SET_POLYGON_MODE => {
                    let a: &CmdSetU32Arg = rec.read_pod().map_err(|e| e.to_string())?;
                    if (self.active_eds3_mask & eds3_bit::POLYGON_MODE) != 0 {
                        if let Some(ref ext) = self.eds3_ext {
                            // SAFETY: EDS3 `polygonMode` feature is enabled on `self.device`.
                            unsafe {
                                ext.cmd_set_polygon_mode(
                                    cmd_buf,
                                    vk::PolygonMode::from_raw(a.value as i32),
                                );
                            }
                        }
                    }
                }
                cmd_op::SET_RASTERIZATION_SAMPLES => {
                    let a: &CmdSetU32Arg = rec.read_pod().map_err(|e| e.to_string())?;
                    if (self.active_eds3_mask & eds3_bit::RASTERIZATION_SAMPLES) != 0 {
                        if let Some(ref ext) = self.eds3_ext {
                            // SAFETY: EDS3 `rasterizationSamples` feature is enabled on `self.device`.
                            unsafe {
                                ext.cmd_set_rasterization_samples(
                                    cmd_buf,
                                    vk::SampleCountFlags::from_raw(a.value.max(1)),
                                );
                            }
                        }
                    }
                }
                cmd_op::SET_SAMPLE_MASK => {
                    let samples = *rec.read_pod::<u32>().map_err(|e| e.to_string())?;
                    let _pad = rec.read_pod::<u32>().map_err(|e| e.to_string())?;
                    let masks: &[u32] = rec.read_pod_slice(8).map_err(|e| e.to_string())?;
                    if (self.active_eds3_mask & eds3_bit::SAMPLE_MASK) != 0 {
                        if let Some(ref ext) = self.eds3_ext {
                            let clamped_samples = samples.max(1);
                            let min_words = clamped_samples.div_ceil(32) as usize;
                            if masks.len() >= min_words {
                                // SAFETY: EDS3 `sampleMask` feature is enabled and `masks.len() >= ceil(samples/32)`.
                                unsafe {
                                    ext.cmd_set_sample_mask(
                                        cmd_buf,
                                        vk::SampleCountFlags::from_raw(clamped_samples),
                                        masks,
                                    );
                                }
                            }
                        }
                    }
                }
                cmd_op::SET_ALPHA_TO_COVERAGE_ENABLE => {
                    let a: &CmdSetU32Arg = rec.read_pod().map_err(|e| e.to_string())?;
                    if (self.active_eds3_mask & eds3_bit::ALPHA_TO_COVERAGE_ENABLE) != 0 {
                        if let Some(ref ext) = self.eds3_ext {
                            // SAFETY: EDS3 `alphaToCoverageEnable` feature is enabled on `self.device`.
                            unsafe {
                                ext.cmd_set_alpha_to_coverage_enable(cmd_buf, a.value != 0);
                            }
                        }
                    }
                }
                cmd_op::SET_ALPHA_TO_ONE_ENABLE => {
                    let a: &CmdSetU32Arg = rec.read_pod().map_err(|e| e.to_string())?;
                    if (self.active_eds3_mask & eds3_bit::ALPHA_TO_ONE_ENABLE) != 0 {
                        if let Some(ref ext) = self.eds3_ext {
                            // SAFETY: EDS3 `alphaToOneEnable` feature is enabled on `self.device`.
                            unsafe {
                                ext.cmd_set_alpha_to_one_enable(cmd_buf, a.value != 0);
                            }
                        }
                    }
                }
                cmd_op::SET_LOGIC_OP_ENABLE => {
                    let a: &CmdSetU32Arg = rec.read_pod().map_err(|e| e.to_string())?;
                    if (self.active_eds3_mask & eds3_bit::LOGIC_OP_ENABLE) != 0 {
                        if let Some(ref ext) = self.eds3_ext {
                            // SAFETY: EDS3 `logicOpEnable` feature is enabled on `self.device`.
                            unsafe {
                                ext.cmd_set_logic_op_enable(cmd_buf, a.value != 0);
                            }
                        }
                    }
                }
                cmd_op::SET_COLOR_BLEND_ENABLE => {
                    let first = *rec.read_pod::<u32>().map_err(|e| e.to_string())?;
                    let _pad = rec.read_pod::<u32>().map_err(|e| e.to_string())?;
                    let vals: &[u32] = rec.read_pod_slice(32).map_err(|e| e.to_string())?;
                    if (self.active_eds3_mask & eds3_bit::COLOR_BLEND_ENABLE) != 0 {
                        if let Some(ref ext) = self.eds3_ext {
                            if !vals.is_empty() {
                                let bools: Vec<vk::Bool32> =
                                    vals.iter().map(|&v| vk::Bool32::from(v != 0)).collect();
                                // SAFETY: EDS3 `colorBlendEnable` feature is enabled on `self.device`.
                                unsafe {
                                    ext.cmd_set_color_blend_enable(cmd_buf, first, &bools);
                                }
                            }
                        }
                    }
                }
                cmd_op::SET_COLOR_BLEND_EQUATION => {
                    let first = *rec.read_pod::<u32>().map_err(|e| e.to_string())?;
                    let _pad = rec.read_pod::<u32>().map_err(|e| e.to_string())?;
                    let eqs_pod: &[CmdSetColorBlendEquationPod] =
                        rec.read_pod_slice(32).map_err(|e| e.to_string())?;
                    if (self.active_eds3_mask & eds3_bit::COLOR_BLEND_EQUATION) != 0 {
                        if let Some(ref ext) = self.eds3_ext {
                            if !eqs_pod.is_empty() {
                                let eqs: Vec<vk::ColorBlendEquationEXT> = eqs_pod
                                    .iter()
                                    .map(|e| vk::ColorBlendEquationEXT {
                                        src_color_blend_factor: vk::BlendFactor::from_raw(
                                            e.src_color_blend_factor,
                                        ),
                                        dst_color_blend_factor: vk::BlendFactor::from_raw(
                                            e.dst_color_blend_factor,
                                        ),
                                        color_blend_op: vk::BlendOp::from_raw(e.color_blend_op),
                                        src_alpha_blend_factor: vk::BlendFactor::from_raw(
                                            e.src_alpha_blend_factor,
                                        ),
                                        dst_alpha_blend_factor: vk::BlendFactor::from_raw(
                                            e.dst_alpha_blend_factor,
                                        ),
                                        alpha_blend_op: vk::BlendOp::from_raw(e.alpha_blend_op),
                                    })
                                    .collect();
                                // SAFETY: EDS3 `colorBlendEquation` feature is enabled on `self.device`.
                                unsafe {
                                    ext.cmd_set_color_blend_equation(cmd_buf, first, &eqs);
                                }
                            }
                        }
                    }
                }
                cmd_op::SET_COLOR_WRITE_MASK => {
                    let first = *rec.read_pod::<u32>().map_err(|e| e.to_string())?;
                    let _pad = rec.read_pod::<u32>().map_err(|e| e.to_string())?;
                    let masks: &[u32] = rec.read_pod_slice(32).map_err(|e| e.to_string())?;
                    if (self.active_eds3_mask & eds3_bit::COLOR_WRITE_MASK) != 0 {
                        if let Some(ref ext) = self.eds3_ext {
                            if !masks.is_empty() {
                                let vk_masks: Vec<vk::ColorComponentFlags> = masks
                                    .iter()
                                    .map(|&m| vk::ColorComponentFlags::from_raw(m))
                                    .collect();
                                // SAFETY: EDS3 `colorWriteMask` feature is enabled on `self.device`.
                                unsafe {
                                    ext.cmd_set_color_write_mask(cmd_buf, first, &vk_masks);
                                }
                            }
                        }
                    }
                }
                cmd_op::SET_COLOR_WRITE_ENABLE => {
                    let enables: &[u32] = rec.read_pod_slice(32).map_err(|e| e.to_string())?;
                    if let Some(ref ext) = self.color_write_enable_ext {
                        if !enables.is_empty() {
                            let vk_bools: Vec<vk::Bool32> =
                                enables.iter().map(|&v| vk::Bool32::from(v != 0)).collect();
                            // SAFETY: `VK_EXT_color_write_enable` is enabled on `self.device`.
                            unsafe {
                                (ext.fp().cmd_set_color_write_enable_ext)(
                                    cmd_buf,
                                    vk_bools.len() as u32,
                                    vk_bools.as_ptr(),
                                );
                            }
                        }
                    }
                }
                cmd_op::SET_DEPTH_CLAMP_ENABLE => {
                    let a: &CmdSetU32Arg = rec.read_pod().map_err(|e| e.to_string())?;
                    if (self.active_eds3_mask & eds3_bit::DEPTH_CLAMP_ENABLE) != 0 {
                        if let Some(ref ext) = self.eds3_ext {
                            // SAFETY: EDS3 `depthClampEnable` feature is enabled on `self.device`.
                            unsafe {
                                ext.cmd_set_depth_clamp_enable(cmd_buf, a.value != 0);
                            }
                        }
                    }
                }
                cmd_op::SET_DEPTH_CLIP_ENABLE => {
                    let a: &CmdSetU32Arg = rec.read_pod().map_err(|e| e.to_string())?;
                    if (self.active_eds3_mask & eds3_bit::DEPTH_CLIP_ENABLE) != 0 {
                        if let Some(ref ext) = self.eds3_ext {
                            // SAFETY: EDS3 `depthClipEnable` feature is enabled on `self.device`.
                            unsafe {
                                ext.cmd_set_depth_clip_enable(cmd_buf, a.value != 0);
                            }
                        }
                    }
                }
                cmd_op::SET_PROVOKING_VERTEX_MODE => {
                    let a: &CmdSetU32Arg = rec.read_pod().map_err(|e| e.to_string())?;
                    if (self.active_eds3_mask & eds3_bit::PROVOKING_VERTEX_MODE) != 0 {
                        if let Some(ref ext) = self.eds3_ext {
                            // SAFETY: EDS3 `provokingVertexMode` feature is enabled on `self.device`.
                            unsafe {
                                ext.cmd_set_provoking_vertex_mode(
                                    cmd_buf,
                                    vk::ProvokingVertexModeEXT::from_raw(a.value as i32),
                                );
                            }
                        }
                    }
                }
                cmd_op::SET_LINE_RASTERIZATION_MODE => {
                    let a: &CmdSetU32Arg = rec.read_pod().map_err(|e| e.to_string())?;
                    if (self.active_eds3_mask & eds3_bit::LINE_RASTERIZATION_MODE) != 0 {
                        if let Some(ref ext) = self.eds3_ext {
                            // SAFETY: EDS3 `lineRasterizationMode` feature is enabled on `self.device`.
                            unsafe {
                                ext.cmd_set_line_rasterization_mode(
                                    cmd_buf,
                                    vk::LineRasterizationModeEXT::from_raw(a.value as i32),
                                );
                            }
                        }
                    }
                }
                cmd_op::SET_DEPTH_CLIP_NEGATIVE_ONE_TO_ONE => {
                    let a: &CmdSetU32Arg = rec.read_pod().map_err(|e| e.to_string())?;
                    if (self.active_eds3_mask & eds3_bit::DEPTH_CLIP_NEGATIVE_ONE_TO_ONE) != 0 {
                        if let Some(ref ext) = self.eds3_ext {
                            // SAFETY: EDS3 `depthClipNegativeOneToOne` feature is enabled on `self.device`.
                            unsafe {
                                ext.cmd_set_depth_clip_negative_one_to_one(cmd_buf, a.value != 0);
                            }
                        }
                    }
                }
                cmd_op::SET_LINE_STIPPLE => {
                    let &[factor, pattern] =
                        rec.read_pod::<[u32; 2]>().map_err(|e| e.to_string())?;
                    if let Some(ref ext) = self.line_rasterization_ext {
                        // SAFETY: `VK_KHR_line_rasterization` or `VK_EXT_line_rasterization` is enabled on `self.device`.
                        unsafe {
                            ext.cmd_set_line_stipple(cmd_buf, factor.clamp(1, 256), pattern as u16);
                        }
                    }
                }
                cmd_op::SET_LINE_STIPPLE_ENABLE => {
                    let a: &CmdSetU32Arg = rec.read_pod().map_err(|e| e.to_string())?;
                    if (self.active_eds3_mask & eds3_bit::LINE_STIPPLE_ENABLE) != 0 {
                        if let Some(ref ext) = self.eds3_ext {
                            // SAFETY: EDS3 `lineStippleEnable` feature is enabled on `self.device`.
                            unsafe {
                                ext.cmd_set_line_stipple_enable(cmd_buf, a.value != 0);
                            }
                        }
                    }
                }
                cmd_op::SET_TESSELLATION_DOMAIN_ORIGIN => {
                    let a: &CmdSetU32Arg = rec.read_pod().map_err(|e| e.to_string())?;
                    if (self.active_eds3_mask & eds3_bit::TESSELLATION_DOMAIN_ORIGIN) != 0 {
                        if let Some(ref ext) = self.eds3_ext {
                            // SAFETY: EDS3 `tessellationDomainOrigin` feature is enabled on `self.device`.
                            unsafe {
                                ext.cmd_set_tessellation_domain_origin(
                                    cmd_buf,
                                    vk::TessellationDomainOrigin::from_raw(a.value as i32),
                                );
                            }
                        }
                    }
                }
                cmd_op::SET_RASTERIZATION_STREAM => {
                    let a: &CmdSetU32Arg = rec.read_pod().map_err(|e| e.to_string())?;
                    if (self.active_eds3_mask & eds3_bit::RASTERIZATION_STREAM) != 0 {
                        if let Some(ref ext) = self.eds3_ext {
                            // SAFETY: EDS3 `rasterizationStream` feature is enabled on `self.device`.
                            unsafe {
                                ext.cmd_set_rasterization_stream(cmd_buf, a.value);
                            }
                        }
                    }
                }
                cmd_op::BEGIN_DEBUG_UTILS_LABEL
                | cmd_op::END_DEBUG_UTILS_LABEL
                | cmd_op::INSERT_DEBUG_UTILS_LABEL => {
                    // No-op when debug utils disabled on host.
                }
                _ => {
                    // Forward-compatible ignore of unimplemented optional records.
                }
            }
        }
        Ok(count)
    }
}
