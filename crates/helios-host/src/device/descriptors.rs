//! Descriptor set layouts, overflow-chaining descriptor pools, descriptor sets, and updates.

use super::*;

impl VmVkDevice {
    /// Allocates one descriptor set from `pool_handle`, transparently chaining an internal
    /// overflow `VkDescriptorPool` if the host driver reports fragmentation (`Spec 03 §1.2`).
    pub fn allocate_descriptor_set_with_chaining(
        &mut self,
        pool_handle: HeliosHandle,
        layout: vk::DescriptorSetLayout,
    ) -> Result<vk::DescriptorSet, vk::Result> {
        self.allocate_descriptor_set_with_chaining_opt_var(pool_handle, layout, None)
            .map(|(ds, _)| ds)
    }

    pub(crate) fn allocate_descriptor_set_with_chaining_opt_var(
        &mut self,
        pool_handle: HeliosHandle,
        layout: vk::DescriptorSetLayout,
        variable_descriptor_count: Option<u32>,
    ) -> Result<(vk::DescriptorSet, vk::DescriptorPool), vk::Result> {
        let entry = self
            .descriptor_pools
            .get_mut(pool_handle)
            .map_err(|_| vk::Result::ERROR_INITIALIZATION_FAILED)?;

        let active_idx = entry
            .pools
            .len()
            .checked_sub(1)
            .ok_or(vk::Result::ERROR_INITIALIZATION_FAILED)?;
        let active_pool = entry.pools[active_idx];
        let var_counts = [variable_descriptor_count.unwrap_or(0)];
        let use_var = variable_descriptor_count.is_some()
            && self
                .caps
                .supported_features12
                .descriptor_binding_variable_descriptor_count;

        let try_alloc_from = |pool: vk::DescriptorPool| -> Result<vk::DescriptorSet, vk::Result> {
            let mut var_ci = vk::DescriptorSetVariableDescriptorCountAllocateInfo::default()
                .descriptor_counts(&var_counts);
            let mut ai = vk::DescriptorSetAllocateInfo::default()
                .descriptor_pool(pool)
                .set_layouts(std::slice::from_ref(&layout));
            if use_var {
                ai = ai.push_next(&mut var_ci);
            }
            // SAFETY: `pool` and `layout` belong to `self.device`.
            let mut sets = unsafe { self.device.allocate_descriptor_sets(&ai)? };
            Ok(sets.remove(0))
        };

        match try_alloc_from(active_pool) {
            Ok(set) => Ok((set, active_pool)),
            Err(vk::Result::ERROR_FRAGMENTED_POOL | vk::Result::ERROR_OUT_OF_POOL_MEMORY) => {
                // Retry any earlier pools that may have space after `vkFreeDescriptorSets`
                // or `vkResetDescriptorPool`.
                for &pool in entry.pools[..active_idx].iter().rev() {
                    if let Ok(set) = try_alloc_from(pool) {
                        return Ok((set, pool));
                    }
                }
                // Cap chained overflow pools per handle to prevent unbounded memory growth.
                if entry.pools.len() >= 16 {
                    return Err(vk::Result::ERROR_OUT_OF_POOL_MEMORY);
                }
                let mutable_lists: Vec<vk::MutableDescriptorTypeListEXT<'_>> = entry
                    .mutable_type_lists
                    .iter()
                    .map(|ts| vk::MutableDescriptorTypeListEXT::default().descriptor_types(ts))
                    .collect();
                let mut mutable_ci = vk::MutableDescriptorTypeCreateInfoEXT::default()
                    .mutable_descriptor_type_lists(&mutable_lists);
                let mut ci = vk::DescriptorPoolCreateInfo::default()
                    .flags(entry.flags)
                    .max_sets(entry.max_sets.max(16))
                    .pool_sizes(&entry.pool_sizes);
                if !mutable_lists.is_empty() && self.caps.supports_mutable_descriptor_type_feature {
                    ci = ci.push_next(&mut mutable_ci);
                }
                // SAFETY: `ci` borrows valid `entry.pool_sizes` and `mutable_lists`.
                let overflow_pool = unsafe { self.device.create_descriptor_pool(&ci, None)? };
                match try_alloc_from(overflow_pool) {
                    Ok(set) => {
                        entry.pools.push(overflow_pool);
                        Ok((set, overflow_pool))
                    }
                    Err(e) => {
                        // Destroy unused overflow pool immediately instead of leaking it on
                        // incompatible layout / pool size mismatches.
                        // SAFETY: `overflow_pool` was just created and has no allocated sets.
                        unsafe {
                            self.device.destroy_descriptor_pool(overflow_pool, None);
                        }
                        Err(e)
                    }
                }
            }
            Err(e) => Err(e),
        }
    }

    // -----------------------------------------------------------------------
    // Descriptor Set Layouts, Descriptor Pools, Descriptor Sets & Updates
    // -----------------------------------------------------------------------

    pub(crate) fn handle_create_desc_set_layout(
        &mut self,
        req: CreateDescriptorSetLayoutReq,
        wants_reply: bool,
        seq_id: u64,
        queue_id: u16,
        status_block: Option<StatusBlockRef<'_>>,
    ) -> DispatchOutcome {
        // Resolve all immutable sampler arrays first so slices stay pinned during `create_descriptor_set_layout`.
        let mut imm_samplers_vecs: Vec<Vec<vk::Sampler>> = Vec::with_capacity(req.bindings.len());
        let mut binding_flags: Vec<vk::DescriptorBindingFlags> =
            Vec::with_capacity(req.bindings.len());
        let mut any_binding_flags = false;
        for b in &req.bindings {
            let mut sams = Vec::with_capacity(b.immutable_samplers.len());
            for &sh in &b.immutable_samplers {
                if let Ok(&s) = self.samplers.get(sh) {
                    sams.push(s);
                }
            }
            imm_samplers_vecs.push(sams);
            let bf = vk::DescriptorBindingFlags::from_raw(b.binding_flags);
            if !bf.is_empty() {
                any_binding_flags = true;
            }
            binding_flags.push(bf);
        }

        let mut vk_bindings = Vec::with_capacity(req.bindings.len());
        for (idx, b) in req.bindings.iter().enumerate() {
            let mut vb = vk::DescriptorSetLayoutBinding::default()
                .binding(b.binding)
                .descriptor_type(vk::DescriptorType::from_raw(b.descriptor_type))
                .descriptor_count(b.descriptor_count)
                .stage_flags(vk::ShaderStageFlags::from_raw(b.stage_flags));
            if !imm_samplers_vecs[idx].is_empty() {
                vb = vb.immutable_samplers(&imm_samplers_vecs[idx]);
            }
            vk_bindings.push(vb);
        }

        let mutable_type_vecs: Vec<Vec<vk::DescriptorType>> = req
            .mutable_descriptor_type_lists
            .iter()
            .map(|list| {
                list.iter()
                    .map(|&raw| vk::DescriptorType::from_raw(raw))
                    .collect()
            })
            .collect();
        let mutable_lists: Vec<vk::MutableDescriptorTypeListEXT<'_>> = mutable_type_vecs
            .iter()
            .map(|ts| vk::MutableDescriptorTypeListEXT::default().descriptor_types(ts))
            .collect();
        let mut mutable_ci = vk::MutableDescriptorTypeCreateInfoEXT::default()
            .mutable_descriptor_type_lists(&mutable_lists);
        let mut flags_ci =
            vk::DescriptorSetLayoutBindingFlagsCreateInfo::default().binding_flags(&binding_flags);
        let mut dsl_ci = vk::DescriptorSetLayoutCreateInfo::default()
            .flags(vk::DescriptorSetLayoutCreateFlags::from_raw(req.flags))
            .bindings(&vk_bindings);
        if any_binding_flags && self.caps.supported_features12.descriptor_indexing {
            dsl_ci = dsl_ci.push_next(&mut flags_ci);
        }
        if !mutable_lists.is_empty() && self.caps.supports_mutable_descriptor_type_feature {
            dsl_ci = dsl_ci.push_next(&mut mutable_ci);
        }

        // SAFETY: `vk_bindings`, `imm_samplers_vecs`, and `binding_flags` remain live across this call.
        match unsafe { self.device.create_descriptor_set_layout(&dsl_ci, None) } {
            Ok(vk_dsl) => {
                if let Err(e) = self
                    .descriptor_set_layouts
                    .insert(req.layout_handle, vk_dsl)
                {
                    // SAFETY: Clean up layout on slab insert failure.
                    unsafe {
                        self.device.destroy_descriptor_set_layout(vk_dsl, None);
                    }
                    return self.fail_or_poison(
                        wants_reply,
                        seq_id,
                        queue_id,
                        op::OP_VK_CREATE_DESC_SET_LAYOUT,
                        req.layout_handle,
                        e.vk_result(),
                        HeliosErrorCode::InvalidHandle,
                        format!("CreateDescriptorSetLayout slab insert failed: {e:?}"),
                        status_block,
                    );
                }
                self.ok_if_sync(wants_reply)
            }
            Err(e) => {
                let _ = self
                    .descriptor_set_layouts
                    .insert_poisoned(req.layout_handle, e.as_raw());
                self.fail_or_poison(
                    wants_reply,
                    seq_id,
                    queue_id,
                    op::OP_VK_CREATE_DESC_SET_LAYOUT,
                    req.layout_handle,
                    e.as_raw(),
                    HeliosErrorCode::InternalError,
                    format!("vkCreateDescriptorSetLayout failed: {e:?}"),
                    status_block,
                )
            }
        }
    }

    pub(crate) fn handle_create_desc_pool(
        &mut self,
        req: CreateDescriptorPoolReq,
        wants_reply: bool,
        seq_id: u64,
        queue_id: u16,
        status_block: Option<StatusBlockRef<'_>>,
    ) -> DispatchOutcome {
        let pool_sizes: Vec<vk::DescriptorPoolSize> = req
            .pool_sizes
            .iter()
            .map(|s| vk::DescriptorPoolSize {
                ty: vk::DescriptorType::from_raw(s.descriptor_type),
                descriptor_count: s.descriptor_count.max(1),
            })
            .collect();
        let mutable_type_lists: Vec<Vec<vk::DescriptorType>> = req
            .mutable_descriptor_type_lists
            .iter()
            .map(|list| {
                list.iter()
                    .map(|&raw| vk::DescriptorType::from_raw(raw))
                    .collect()
            })
            .collect();
        let mutable_lists: Vec<vk::MutableDescriptorTypeListEXT<'_>> = mutable_type_lists
            .iter()
            .map(|ts| vk::MutableDescriptorTypeListEXT::default().descriptor_types(ts))
            .collect();
        let mut mutable_ci = vk::MutableDescriptorTypeCreateInfoEXT::default()
            .mutable_descriptor_type_lists(&mutable_lists);
        let flags = vk::DescriptorPoolCreateFlags::from_raw(req.flags);
        let max_sets = req.max_sets.max(1);
        let mut ci = vk::DescriptorPoolCreateInfo::default()
            .flags(flags)
            .max_sets(max_sets)
            .pool_sizes(&pool_sizes);
        if !mutable_lists.is_empty() && self.caps.supports_mutable_descriptor_type_feature {
            ci = ci.push_next(&mut mutable_ci);
        }
        // SAFETY: `ci` borrows valid `pool_sizes` and `mutable_lists`.
        match unsafe { self.device.create_descriptor_pool(&ci, None) } {
            Ok(vk_pool) => {
                let entry = HostDescriptorPoolEntry {
                    flags,
                    max_sets,
                    pool_sizes,
                    mutable_type_lists,
                    pools: vec![vk_pool],
                    owned_sets: HashSet::new(),
                };
                if let Err(e) = self.descriptor_pools.insert(req.pool_handle, entry) {
                    // SAFETY: Clean up pool on slab insert error.
                    unsafe {
                        self.device.destroy_descriptor_pool(vk_pool, None);
                    }
                    return self.fail_or_poison(
                        wants_reply,
                        seq_id,
                        queue_id,
                        op::OP_VK_CREATE_DESC_POOL,
                        req.pool_handle,
                        e.vk_result(),
                        HeliosErrorCode::InvalidHandle,
                        format!("CreateDescriptorPool slab insert failed: {e:?}"),
                        status_block,
                    );
                }
                self.ok_if_sync(wants_reply)
            }
            Err(e) => {
                let _ = self
                    .descriptor_pools
                    .insert_poisoned(req.pool_handle, e.as_raw());
                self.fail_or_poison(
                    wants_reply,
                    seq_id,
                    queue_id,
                    op::OP_VK_CREATE_DESC_POOL,
                    req.pool_handle,
                    e.as_raw(),
                    HeliosErrorCode::InternalError,
                    format!("vkCreateDescriptorPool failed: {e:?}"),
                    status_block,
                )
            }
        }
    }

    pub(crate) fn handle_reset_desc_pool(
        &mut self,
        req: ResetDescriptorPoolReq,
        wants_reply: bool,
    ) -> DispatchOutcome {
        let evicted: Vec<HeliosHandle> =
            if let Ok(entry) = self.descriptor_pools.get_mut(req.pool_handle) {
                let sets: Vec<HeliosHandle> = entry.owned_sets.drain().collect();
                let flags = vk::DescriptorPoolResetFlags::from_raw(req.flags);
                // Destroy chained overflow pools on reset and keep the primary pool clean
                // so `entry.pools.len()` never saturates at the cap after repeated resets.
                if entry.pools.len() > 1 {
                    for overflow in entry.pools.drain(1..) {
                        // SAFETY: `overflow` belongs to `self.device` and all its sets are
                        // being implicitly freed by `vkResetDescriptorPool`.
                        unsafe {
                            self.device.destroy_descriptor_pool(overflow, None);
                        }
                    }
                }
                for &pool in &entry.pools {
                    // SAFETY: `pool` belongs to `self.device`.
                    let _ = unsafe { self.device.reset_descriptor_pool(pool, flags) };
                }
                sets
            } else {
                Vec::new()
            };
        // Evict all descriptor sets that belonged to the reset pool so stale handles cannot UAF!
        for sh in evicted {
            let _ = self.descriptor_sets.remove(sh);
        }
        self.ok_if_sync(wants_reply)
    }

    pub(crate) fn handle_allocate_desc_sets(
        &mut self,
        req: AllocateDescriptorSetsReq,
        wants_reply: bool,
        seq_id: u64,
        queue_id: u16,
        status_block: Option<StatusBlockRef<'_>>,
    ) -> DispatchOutcome {
        if req.set_handles.len() != req.set_layouts.len() {
            return self.malformed(wants_reply);
        }
        let mut allocated_this_batch: Vec<HeliosHandle> = Vec::new();
        for (idx, (&set_h, &layout_h)) in req
            .set_handles
            .iter()
            .zip(req.set_layouts.iter())
            .enumerate()
        {
            let Ok(&vk_layout) = self.descriptor_set_layouts.get(layout_h) else {
                let err = vk::Result::ERROR_INITIALIZATION_FAILED.as_raw();
                let _ = self.descriptor_sets.insert_poisoned(set_h, err);
                return self.fail_or_poison(
                    wants_reply,
                    seq_id,
                    queue_id,
                    op::OP_VK_ALLOCATE_DESC_SETS,
                    set_h,
                    err,
                    HeliosErrorCode::InvalidHandle,
                    "unknown descriptor set layout",
                    status_block,
                );
            };
            let var_count = req.variable_descriptor_counts.get(idx).copied();
            match self.allocate_descriptor_set_with_chaining_opt_var(
                req.pool_handle,
                vk_layout,
                var_count,
            ) {
                Ok((vk_set, actual_pool)) => {
                    if let Err(e) = self.descriptor_sets.insert(
                        set_h,
                        DescriptorSetEntry {
                            vk_set,
                            pool_handle: req.pool_handle,
                            actual_vk_pool: actual_pool,
                        },
                    ) {
                        return self.fail_or_poison(
                            wants_reply,
                            seq_id,
                            queue_id,
                            op::OP_VK_ALLOCATE_DESC_SETS,
                            set_h,
                            e.vk_result(),
                            HeliosErrorCode::InvalidHandle,
                            format!("AllocateDescriptorSets slab insert failed: {e:?}"),
                            status_block,
                        );
                    }
                    if let Ok(pool_entry) = self.descriptor_pools.get_mut(req.pool_handle) {
                        pool_entry.owned_sets.insert(set_h);
                    }
                    allocated_this_batch.push(set_h);
                }
                Err(e) => {
                    // Per Vulkan spec, `VK_ERROR_OUT_OF_POOL_MEMORY` / `VK_ERROR_FRAGMENTED_POOL`
                    // is normal application control flow (app creates a new pool and retries) —
                    // never poison handles or send `FLAG_ERROR` on a sync reply!
                    if wants_reply
                        && matches!(
                            e,
                            vk::Result::ERROR_OUT_OF_POOL_MEMORY
                                | vk::Result::ERROR_FRAGMENTED_POOL
                        )
                    {
                        let can_free = self.descriptor_pools.get(req.pool_handle).is_ok_and(|p| {
                            p.flags
                                .contains(vk::DescriptorPoolCreateFlags::FREE_DESCRIPTOR_SET)
                        });
                        for prev_h in allocated_this_batch {
                            if let Ok(Some(ds)) = self.descriptor_sets.remove(prev_h) {
                                if let Ok(pool_entry) =
                                    self.descriptor_pools.get_mut(ds.pool_handle)
                                {
                                    pool_entry.owned_sets.remove(&prev_h);
                                }
                                if can_free {
                                    // SAFETY: `ds.actual_vk_pool` has `FREE_DESCRIPTOR_SET`.
                                    let _ = unsafe {
                                        self.device
                                            .free_descriptor_sets(ds.actual_vk_pool, &[ds.vk_set])
                                    };
                                }
                            }
                        }
                        let mut w = BinWriter::with_capacity(8);
                        VkResultResp {
                            vk_result: e.as_raw(),
                        }
                        .encode(&mut w);
                        return DispatchOutcome::ok_reply(w.into_vec());
                    }
                    let _ = self.descriptor_sets.insert_poisoned(set_h, e.as_raw());
                    return self.fail_or_poison(
                        wants_reply,
                        seq_id,
                        queue_id,
                        op::OP_VK_ALLOCATE_DESC_SETS,
                        set_h,
                        e.as_raw(),
                        HeliosErrorCode::InternalError,
                        format!("vkAllocateDescriptorSets failed: {e:?}"),
                        status_block,
                    );
                }
            }
        }
        self.ok_if_sync(wants_reply)
    }

    pub(crate) fn handle_free_desc_sets(
        &mut self,
        req: FreeDescriptorSetsReq,
        wants_reply: bool,
    ) -> DispatchOutcome {
        let can_free = self.descriptor_pools.get(req.pool_handle).is_ok_and(|p| {
            p.flags
                .contains(vk::DescriptorPoolCreateFlags::FREE_DESCRIPTOR_SET)
        });
        for sh in req.set_handles {
            if let Ok(Some(ds)) = self.descriptor_sets.remove(sh) {
                if let Ok(pool_entry) = self.descriptor_pools.get_mut(ds.pool_handle) {
                    pool_entry.owned_sets.remove(&sh);
                }
                if can_free && ds.pool_handle == req.pool_handle {
                    // SAFETY: `ds.actual_vk_pool` was created with `FREE_DESCRIPTOR_SET`.
                    let _ = unsafe {
                        self.device
                            .free_descriptor_sets(ds.actual_vk_pool, &[ds.vk_set])
                    };
                }
            }
        }
        self.ok_if_sync(wants_reply)
    }

    pub(crate) fn handle_update_desc_sets(
        &mut self,
        req: UpdateDescriptorSetsReq,
        wants_reply: bool,
    ) -> DispatchOutcome {
        // Flatten all backing descriptor arrays into reusable `self.scratch` buffers (0 heap
        // allocations per call in the common `<= 32` writes case).
        self.scratch.desc_images.clear();
        self.scratch.desc_buffers.clear();
        self.scratch.desc_views.clear();
        self.scratch.desc_as.clear();
        self.scratch.desc_write_ranges.clear();
        self.scratch.desc_as_ranges.clear();
        self.scratch.desc_inline_indices.clear();
        self.scratch.desc_copies.clear();

        for (idx, wr) in req.writes.iter().enumerate() {
            let Ok(dst_entry) = self.descriptor_sets.get(wr.dst_set) else {
                continue;
            };
            let img_start = self.scratch.desc_images.len();
            for ii in &wr.image_infos {
                let sampler = if ii.sampler.is_null() {
                    vk::Sampler::null()
                } else {
                    self.samplers
                        .get(ii.sampler)
                        .copied()
                        .unwrap_or(vk::Sampler::null())
                };
                let image_view = if ii.image_view.is_null() {
                    vk::ImageView::null()
                } else {
                    self.image_views
                        .get(ii.image_view)
                        .copied()
                        .unwrap_or(vk::ImageView::null())
                };
                self.scratch.desc_images.push(vk::DescriptorImageInfo {
                    sampler,
                    image_view,
                    image_layout: vk::ImageLayout::from_raw(ii.image_layout),
                });
            }
            let img_len = self.scratch.desc_images.len() - img_start;

            let buf_start = self.scratch.desc_buffers.len();
            for bi in &wr.buffer_infos {
                let buffer = if bi.buffer.is_null() {
                    vk::Buffer::null()
                } else {
                    self.buffers
                        .get(bi.buffer)
                        .ok()
                        .and_then(|b| b.vk_buffer)
                        .unwrap_or(vk::Buffer::null())
                };
                self.scratch.desc_buffers.push(vk::DescriptorBufferInfo {
                    buffer,
                    offset: bi.offset,
                    range: bi.range,
                });
            }
            let buf_len = self.scratch.desc_buffers.len() - buf_start;

            let view_start = self.scratch.desc_views.len();
            for &vh in &wr.texel_buffer_views {
                let bv = if vh.is_null() {
                    vk::BufferView::null()
                } else {
                    self.buffer_views
                        .get(vh)
                        .copied()
                        .unwrap_or(vk::BufferView::null())
                };
                self.scratch.desc_views.push(bv);
            }
            let view_len = self.scratch.desc_views.len() - view_start;

            let as_struct_idx = if !wr.acceleration_structures.is_empty() {
                let as_start = self.scratch.desc_as.len();
                for &ah in &wr.acceleration_structures {
                    let vk_as = if ah.is_null() {
                        vk::AccelerationStructureKHR::null()
                    } else {
                        self.acceleration_structures
                            .get(ah)
                            .copied()
                            .unwrap_or(vk::AccelerationStructureKHR::null())
                    };
                    self.scratch.desc_as.push(vk_as);
                }
                let as_len = self.scratch.desc_as.len() - as_start;
                let sidx = self.scratch.desc_as_ranges.len();
                self.scratch.desc_as_ranges.push((as_start, as_len));
                Some(sidx)
            } else {
                None
            };

            let inline_struct_idx = if !wr.inline_uniform_block.is_empty() {
                let iidx = self.scratch.desc_inline_indices.len();
                self.scratch.desc_inline_indices.push(idx);
                Some(iidx)
            } else {
                None
            };

            self.scratch.desc_write_ranges.push(DescWriteRanges {
                dst_set: dst_entry.vk_set,
                dst_binding: wr.dst_binding,
                dst_array_element: wr.dst_array_element,
                descriptor_type: vk::DescriptorType::from_raw(wr.descriptor_type),
                img_start,
                img_len,
                buf_start,
                buf_len,
                view_start,
                view_len,
                as_struct_idx,
                inline_struct_idx,
                inline_len: wr.inline_uniform_block.len() as u32,
                as_len: wr.acceleration_structures.len() as u32,
            });
        }

        for cp in &req.copies {
            let (Ok(src), Ok(dst)) = (
                self.descriptor_sets.get(cp.src_set),
                self.descriptor_sets.get(cp.dst_set),
            ) else {
                continue;
            };
            self.scratch.desc_copies.push(
                vk::CopyDescriptorSet::default()
                    .src_set(src.vk_set)
                    .src_binding(cp.src_binding)
                    .src_array_element(cp.src_array_element)
                    .dst_set(dst.vk_set)
                    .dst_binding(cp.dst_binding)
                    .dst_array_element(cp.dst_array_element)
                    .descriptor_count(cp.descriptor_count),
            );
        }

        // Only allocate `pNext` vectors when inline uniform blocks or acceleration structures are present.
        let mut inline_structs: Vec<vk::WriteDescriptorSetInlineUniformBlock<'_>> =
            if self.scratch.desc_inline_indices.is_empty() {
                Vec::new()
            } else {
                self.scratch
                    .desc_inline_indices
                    .iter()
                    .map(|&wr_idx| {
                        vk::WriteDescriptorSetInlineUniformBlock::default()
                            .data(&req.writes[wr_idx].inline_uniform_block)
                    })
                    .collect()
            };
        let mut as_structs: Vec<vk::WriteDescriptorSetAccelerationStructureKHR<'_>> =
            if self.scratch.desc_as_ranges.is_empty() {
                Vec::new()
            } else {
                self.scratch
                    .desc_as_ranges
                    .iter()
                    .map(|&(start, len)| {
                        vk::WriteDescriptorSetAccelerationStructureKHR::default()
                            .acceleration_structures(&self.scratch.desc_as[start..start + len])
                    })
                    .collect()
            };

        const STACK_WRITES_CAP: usize = 32;
        let mut inline_iter = inline_structs.iter_mut();
        let mut as_iter = as_structs.iter_mut();

        macro_rules! build_wds {
            ($r:expr) => {{
                let mut wds = vk::WriteDescriptorSet::default()
                    .dst_set($r.dst_set)
                    .dst_binding($r.dst_binding)
                    .dst_array_element($r.dst_array_element)
                    .descriptor_type($r.descriptor_type);
                if $r.img_len > 0 {
                    wds = wds.image_info(
                        &self.scratch.desc_images[$r.img_start..$r.img_start + $r.img_len],
                    );
                }
                if $r.buf_len > 0 {
                    wds = wds.buffer_info(
                        &self.scratch.desc_buffers[$r.buf_start..$r.buf_start + $r.buf_len],
                    );
                }
                if $r.view_len > 0 {
                    wds = wds.texel_buffer_view(
                        &self.scratch.desc_views[$r.view_start..$r.view_start + $r.view_len],
                    );
                }
                if $r.inline_struct_idx.is_some() {
                    if let Some(iub) = inline_iter.next() {
                        wds = wds.descriptor_count($r.inline_len).push_next(iub);
                    }
                }
                if $r.as_struct_idx.is_some() {
                    if let Some(as_w) = as_iter.next() {
                        wds = wds.descriptor_count($r.as_len).push_next(as_w);
                    }
                }
                wds
            }};
        }

        if self.scratch.desc_write_ranges.len() <= STACK_WRITES_CAP {
            let mut stack_writes = [vk::WriteDescriptorSet::default(); STACK_WRITES_CAP];
            let mut count = 0usize;
            for r in &self.scratch.desc_write_ranges {
                let wds = build_wds!(r);
                // Never pass a WriteDescriptorSet with descriptor_count > 0 and all NULL info pointers!
                if wds.descriptor_count == 0 {
                    continue;
                }
                stack_writes[count] = wds;
                count += 1;
            }
            if count > 0 || !self.scratch.desc_copies.is_empty() {
                // SAFETY: All backing slices in `self.scratch`, `inline_structs`, and `as_structs`
                // remain live across `update_descriptor_sets`.
                unsafe {
                    self.device
                        .update_descriptor_sets(&stack_writes[..count], &self.scratch.desc_copies);
                }
            }
        } else {
            let mut vk_writes = Vec::with_capacity(self.scratch.desc_write_ranges.len());
            for r in &self.scratch.desc_write_ranges {
                let wds = build_wds!(r);
                if wds.descriptor_count == 0 {
                    continue;
                }
                vk_writes.push(wds);
            }
            if !vk_writes.is_empty() || !self.scratch.desc_copies.is_empty() {
                // SAFETY: All backing slices in `self.scratch`, `inline_structs`, and `as_structs`
                // remain live across `update_descriptor_sets`.
                unsafe {
                    self.device
                        .update_descriptor_sets(&vk_writes, &self.scratch.desc_copies);
                }
            }
        }
        self.ok_if_sync(wants_reply)
    }
}
