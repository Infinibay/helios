//! HCMD draw, dispatch, pipeline, descriptor, and vertex/index buffer binding replay (`0x0001..=0x0017`).

use super::*;
use helios_proto::cmd_stream::{CmdRecordHeader, CmdRecordReader};

impl VmVkDevice {
    pub(super) fn replay_draw_and_bind(
        &mut self,
        cmd_buf: vk::CommandBuffer,
        rec_hdr: CmdRecordHeader,
        mut rec: CmdRecordReader<'_>,
    ) -> Result<(), String> {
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
                        self.device.cmd_draw_indirect(
                            cmd_buf,
                            vb,
                            a.offset,
                            a.draw_count,
                            a.stride,
                        );
                    }
                }
            }
            cmd_op::DRAW_INDEXED_INDIRECT => {
                let a: &CmdDrawIndexedIndirectArgs = rec.read_pod().map_err(|e| e.to_string())?;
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
                let a: &CmdDrawIndirectCountArgs = rec.read_pod().map_err(|e| e.to_string())?;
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
                let a: &CmdDrawIndirectCountArgs = rec.read_pod().map_err(|e| e.to_string())?;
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
                let h: &CmdBindDescriptorSetsHeader = rec.read_pod().map_err(|e| e.to_string())?;
                let set_handles: &[HeliosHandle] =
                    rec.read_pod_slice(64).map_err(|e| e.to_string())?;
                let dyn_offsets: &[u32] = rec.read_pod_slice(4096).map_err(|e| e.to_string())?;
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
                let h: &CmdPushDescriptorSetHeader = rec.read_pod().map_err(|e| e.to_string())?;
                let raw = rec.read_bytes(65_536).map_err(|e| e.to_string())?;
                if self.push_descriptor_ext.is_some() {
                    if let Ok(&layout) = self.pipeline_layouts.get(h.layout) {
                        let mut br = BinReader::new(raw);
                        if let Ok(req) = UpdateDescriptorSetsReq::decode(&mut br) {
                            struct PushDescRanges {
                                img: (usize, usize),
                                buf: (usize, usize),
                                view: (usize, usize),
                                as_range: (usize, usize),
                            }
                            self.scratch.push_desc_images.clear();
                            self.scratch.push_desc_buffers.clear();
                            self.scratch.push_desc_views.clear();
                            self.scratch.push_desc_as.clear();
                            let mut ranges: Vec<PushDescRanges> =
                                Vec::with_capacity(req.writes.len());
                            let mut inline_structs: Vec<
                                Option<vk::WriteDescriptorSetInlineUniformBlock<'_>>,
                            > = Vec::with_capacity(req.writes.len());
                            for wr in &req.writes {
                                let img_s = self.scratch.push_desc_images.len();
                                for ii in &wr.image_infos {
                                    self.scratch.push_desc_images.push(vk::DescriptorImageInfo {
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
                                        image_layout: vk::ImageLayout::from_raw(ii.image_layout),
                                    });
                                }
                                let img_e = self.scratch.push_desc_images.len();

                                let buf_s = self.scratch.push_desc_buffers.len();
                                for bi in &wr.buffer_infos {
                                    self.scratch
                                        .push_desc_buffers
                                        .push(vk::DescriptorBufferInfo {
                                            buffer: self
                                                .buffers
                                                .get(bi.buffer)
                                                .ok()
                                                .and_then(|b| b.vk_buffer)
                                                .unwrap_or(vk::Buffer::null()),
                                            offset: bi.offset,
                                            range: bi.range,
                                        });
                                }
                                let buf_e = self.scratch.push_desc_buffers.len();

                                let view_s = self.scratch.push_desc_views.len();
                                for &vh in &wr.texel_buffer_views {
                                    self.scratch.push_desc_views.push(
                                        self.buffer_views
                                            .get(vh)
                                            .copied()
                                            .unwrap_or(vk::BufferView::null()),
                                    );
                                }
                                let view_e = self.scratch.push_desc_views.len();

                                let as_s = self.scratch.push_desc_as.len();
                                for &ah in &wr.acceleration_structures {
                                    self.scratch.push_desc_as.push(if ah.is_null() {
                                        vk::AccelerationStructureKHR::null()
                                    } else {
                                        self.acceleration_structures
                                            .get(ah)
                                            .copied()
                                            .unwrap_or(vk::AccelerationStructureKHR::null())
                                    });
                                }
                                let as_e = self.scratch.push_desc_as.len();

                                ranges.push(PushDescRanges {
                                    img: (img_s, img_e),
                                    buf: (buf_s, buf_e),
                                    view: (view_s, view_e),
                                    as_range: (as_s, as_e),
                                });
                                if !wr.inline_uniform_block.is_empty() {
                                    inline_structs.push(Some(
                                        vk::WriteDescriptorSetInlineUniformBlock::default()
                                            .data(&wr.inline_uniform_block),
                                    ));
                                } else {
                                    inline_structs.push(None);
                                }
                            }
                            let mut as_structs: Vec<
                                Option<vk::WriteDescriptorSetAccelerationStructureKHR<'_>>,
                            > = ranges
                                .iter()
                                .map(|r| {
                                    let (as_s, as_e) = r.as_range;
                                    if as_s == as_e {
                                        None
                                    } else {
                                        Some(
                                            vk::WriteDescriptorSetAccelerationStructureKHR::default()
                                                .acceleration_structures(
                                                    &self.scratch.push_desc_as[as_s..as_e],
                                                ),
                                        )
                                    }
                                })
                                .collect();
                            let mut vk_writes = Vec::with_capacity(req.writes.len());
                            for (((i, wr), inline_opt), as_opt) in req
                                .writes
                                .iter()
                                .enumerate()
                                .zip(inline_structs.iter_mut())
                                .zip(as_structs.iter_mut())
                            {
                                let PushDescRanges {
                                    img: (img_s, img_e),
                                    buf: (buf_s, buf_e),
                                    view: (view_s, view_e),
                                    ..
                                } = ranges[i];
                                let mut wds = vk::WriteDescriptorSet::default()
                                    .dst_binding(wr.dst_binding)
                                    .dst_array_element(wr.dst_array_element)
                                    .descriptor_type(vk::DescriptorType::from_raw(
                                        wr.descriptor_type,
                                    ));
                                if img_s < img_e {
                                    wds = wds
                                        .image_info(&self.scratch.push_desc_images[img_s..img_e]);
                                }
                                if buf_s < buf_e {
                                    wds = wds
                                        .buffer_info(&self.scratch.push_desc_buffers[buf_s..buf_e]);
                                }
                                if view_s < view_e {
                                    wds = wds.texel_buffer_view(
                                        &self.scratch.push_desc_views[view_s..view_e],
                                    );
                                }
                                if let Some(iub) = inline_opt.as_mut() {
                                    wds = wds
                                        .descriptor_count(wr.inline_uniform_block.len() as u32)
                                        .push_next(iub);
                                }
                                if let Some(as_w) = as_opt.as_mut() {
                                    wds = wds
                                        .descriptor_count(wr.acceleration_structures.len() as u32)
                                        .push_next(as_w);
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
                let handles: &[HeliosHandle] = rec.read_pod_slice(32).map_err(|e| e.to_string())?;
                let offsets: &[u64] = rec.read_pod_slice(32).map_err(|e| e.to_string())?;
                self.scratch.vk_buffers.clear();
                self.scratch.vk_offsets.clear();
                let mut all_valid = handles.len() == offsets.len();
                if all_valid {
                    for (&bh, &off) in handles.iter().zip(offsets.iter()) {
                        if bh.is_null() && self.caps.null_descriptor {
                            self.scratch.vk_buffers.push(vk::Buffer::null());
                            self.scratch.vk_offsets.push(off);
                        } else if let Some(vb) = self.buffers.get(bh).ok().and_then(|b| b.vk_buffer)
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
                let handles: &[HeliosHandle] = rec.read_pod_slice(32).map_err(|e| e.to_string())?;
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
                        } else if let Some(vb) = self.buffers.get(bh).ok().and_then(|b| b.vk_buffer)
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
                    let sz_opt = (sizes.len() == self.scratch.vk_buffers.len()).then_some(sizes);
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

            _ => {
                // Forward-compatible ignore of unimplemented optional records.
            }
        }
        Ok(())
    }
}
