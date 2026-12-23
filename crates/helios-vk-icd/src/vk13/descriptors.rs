//! Descriptor set layouts, descriptor pools, descriptor sets, and updates.

use super::*;

// ---------------------------------------------------------------------------
// Descriptor Set Layouts, Descriptor Pools & Descriptor Sets
// ---------------------------------------------------------------------------

pub(crate) unsafe extern "system" fn vk_create_descriptor_set_layout(
    device: vk::Device,
    p_create_info: *const vk::DescriptorSetLayoutCreateInfo<'_>,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
    p_set_layout: *mut vk::DescriptorSetLayout,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_OUT_OF_HOST_MEMORY, || {
        // SAFETY: `device` is a valid dispatchable `IcdDevice`.
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        if p_create_info.is_null() || p_set_layout.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        // SAFETY: `p_create_info` checked non-null above.
        let ci = unsafe { &*p_create_info };
        let layout_h = {
            let mut h = dev.handles.lock();
            match h.alloc(HandleType::DescriptorSetLayout, |q| {
                dev.transport.consumed_cmd_seq(q)
            }) {
                Some(handle) => handle,
                None => return vk::Result::ERROR_TOO_MANY_OBJECTS,
            }
        };

        // Optional `VkDescriptorSetLayoutBindingFlagsCreateInfo` in `pNext`.
        // SAFETY: Valid Vulkan `pNext` chain.
        let binding_flags: &[vk::DescriptorBindingFlags] = unsafe {
            find_pnext_const::<vk::DescriptorSetLayoutBindingFlagsCreateInfo<'_>>(
                ci.p_next,
                vk::StructureType::DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO,
            )
            .and_then(|bf| {
                if bf.binding_count > 0 && !bf.p_binding_flags.is_null() {
                    Some(slice::from_raw_parts(
                        bf.p_binding_flags,
                        bf.binding_count as usize,
                    ))
                } else {
                    None
                }
            })
            .unwrap_or(&[])
        };

        let mut bindings = Vec::new();
        let mut deps = Vec::new();
        if ci.binding_count > 0 && !ci.p_bindings.is_null() {
            // SAFETY: Caller supplies `binding_count` bindings.
            let raw_b = unsafe { slice::from_raw_parts(ci.p_bindings, ci.binding_count as usize) };
            for (idx, b) in raw_b.iter().enumerate() {
                let mut immutable_samplers = Vec::new();
                if b.descriptor_count > 0 && !b.p_immutable_samplers.is_null() {
                    // SAFETY: Caller supplies `descriptor_count` samplers.
                    for &s in unsafe {
                        slice::from_raw_parts(b.p_immutable_samplers, b.descriptor_count as usize)
                    } {
                        let sh = HeliosHandle(s.as_raw());
                        deps.push(sh);
                        immutable_samplers.push(sh);
                    }
                }
                bindings.push(DescriptorSetLayoutBindingDesc {
                    binding: b.binding,
                    descriptor_type: b.descriptor_type.as_raw(),
                    descriptor_count: b.descriptor_count,
                    stage_flags: b.stage_flags.as_raw(),
                    binding_flags: binding_flags.get(idx).map(|f| f.as_raw()).unwrap_or(0),
                    immutable_samplers,
                });
            }
        }

        let q = dev.transport.select_thread_queue();
        ensure_deps_on_queue(&dev, q, &deps);

        // SAFETY: `ci.p_next` is a valid Vulkan `pNext` chain.
        let mutable_descriptor_type_lists =
            unsafe { extract_mutable_descriptor_type_lists(ci.p_next) };

        let req = CreateDescriptorSetLayoutReq {
            layout_handle: layout_h,
            flags: ci.flags.as_raw(),
            bindings,
            mutable_descriptor_type_lists,
        };
        let mut w = BinWriter::with_capacity(128);
        if req.encode(&mut w).is_err() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        let Ok((q_used, seq)) = dev.transport.send_async_on_queue(
            q,
            OP_VK_CREATE_DESC_SET_LAYOUT,
            0,
            dev.context_id,
            w.as_slice(),
        ) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        dev.handles.lock().stamp_origin(layout_h, q_used, seq);
        // SAFETY: `p_set_layout` checked non-null above.
        unsafe {
            *p_set_layout = vk::DescriptorSetLayout::from_raw(layout_h.raw());
        }
        vk::Result::SUCCESS
    })
}

/// Extracts optional `VkMutableDescriptorTypeCreateInfoEXT` (`_VALVE` shares the exact same
/// `sType` and ABI layout) from a `VkDescriptorSetLayoutCreateInfo` or `VkDescriptorPoolCreateInfo`
/// `pNext` chain.
unsafe fn extract_mutable_descriptor_type_lists(p_next: *const c_void) -> Vec<Vec<i32>> {
    // SAFETY: Caller passes a valid Vulkan `pNext` chain.
    let Some(mdt) = (unsafe {
        find_pnext_const::<vk::MutableDescriptorTypeCreateInfoEXT<'_>>(
            p_next,
            vk::StructureType::MUTABLE_DESCRIPTOR_TYPE_CREATE_INFO_EXT,
        )
    }) else {
        return Vec::new();
    };
    if mdt.mutable_descriptor_type_list_count == 0 || mdt.p_mutable_descriptor_type_lists.is_null()
    {
        return Vec::new();
    }
    // SAFETY: Caller supplies `mutable_descriptor_type_list_count` list descriptors.
    let lists = unsafe {
        slice::from_raw_parts(
            mdt.p_mutable_descriptor_type_lists,
            mdt.mutable_descriptor_type_list_count as usize,
        )
    };
    lists
        .iter()
        .map(|l| {
            if l.descriptor_type_count > 0 && !l.p_descriptor_types.is_null() {
                // SAFETY: Each list supplies `descriptor_type_count` `VkDescriptorType` entries.
                unsafe {
                    slice::from_raw_parts(l.p_descriptor_types, l.descriptor_type_count as usize)
                }
                .iter()
                .map(|t| t.as_raw())
                .collect()
            } else {
                Vec::new()
            }
        })
        .collect()
}

pub(crate) unsafe extern "system" fn vk_destroy_descriptor_set_layout(
    device: vk::Device,
    descriptor_set_layout: vk::DescriptorSetLayout,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
) {
    ffi_guard((), || {
        destroy_simple_handle(
            device,
            HandleType::DescriptorSetLayout,
            OP_VK_DESTROY_DESC_SET_LAYOUT,
            descriptor_set_layout.as_raw(),
        );
    });
}

pub(crate) unsafe extern "system" fn vk_create_descriptor_pool(
    device: vk::Device,
    p_create_info: *const vk::DescriptorPoolCreateInfo<'_>,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
    p_descriptor_pool: *mut vk::DescriptorPool,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_OUT_OF_HOST_MEMORY, || {
        // SAFETY: `device` is a valid dispatchable `IcdDevice`.
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        if p_create_info.is_null() || p_descriptor_pool.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        // SAFETY: `p_create_info` checked non-null above.
        let ci = unsafe { &*p_create_info };
        let pool_h = {
            let mut h = dev.handles.lock();
            match h.alloc(HandleType::DescriptorPool, |q| {
                dev.transport.consumed_cmd_seq(q)
            }) {
                Some(handle) => handle,
                None => return vk::Result::ERROR_TOO_MANY_OBJECTS,
            }
        };
        let pool_sizes = if ci.pool_size_count > 0 && !ci.p_pool_sizes.is_null() {
            // SAFETY: Caller supplies `pool_size_count` pool sizes.
            unsafe { slice::from_raw_parts(ci.p_pool_sizes, ci.pool_size_count as usize) }
                .iter()
                .map(|s| DescriptorPoolSizeDesc {
                    descriptor_type: s.ty.as_raw(),
                    descriptor_count: s.descriptor_count,
                })
                .collect()
        } else {
            Vec::new()
        };
        // SAFETY: `ci.p_next` is a valid Vulkan `pNext` chain.
        let mutable_descriptor_type_lists =
            unsafe { extract_mutable_descriptor_type_lists(ci.p_next) };
        let req = CreateDescriptorPoolReq {
            pool_handle: pool_h,
            flags: ci.flags.as_raw(),
            max_sets: ci.max_sets,
            pool_sizes,
            mutable_descriptor_type_lists,
        };
        let mut w = BinWriter::with_capacity(64);
        if req.encode(&mut w).is_err() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        let Ok((q, seq)) =
            dev.transport
                .send_async(OP_VK_CREATE_DESC_POOL, 0, dev.context_id, w.as_slice())
        else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        dev.handles.lock().stamp_origin(pool_h, q, seq);
        // SAFETY: `p_descriptor_pool` checked non-null above.
        unsafe {
            *p_descriptor_pool = vk::DescriptorPool::from_raw(pool_h.raw());
        }
        vk::Result::SUCCESS
    })
}

pub(crate) unsafe extern "system" fn vk_destroy_descriptor_pool(
    device: vk::Device,
    descriptor_pool: vk::DescriptorPool,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
) {
    ffi_guard((), || {
        if descriptor_pool == vk::DescriptorPool::null() {
            return;
        }
        // SAFETY: `device` is a valid dispatchable `IcdDevice`.
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return;
        };
        let pool_h = HeliosHandle(descriptor_pool.as_raw());
        let q = dev.transport.select_thread_queue();
        dev.transport.barrier_all_queues_on(q, dev.context_id);
        let mut w = BinWriter::with_capacity(16);
        DestroyHandleReq { handle: pool_h }.encode(&mut w);
        let (q_used, seq) = dev
            .transport
            .send_async_on_queue(q, OP_VK_DESTROY_DESC_POOL, 0, dev.context_id, w.as_slice())
            .unwrap_or((0, 0));
        let mut h = dev.handles.lock();
        h.release_pool_descriptor_sets(pool_h, q_used, seq);
        h.free_quarantined(HandleType::DescriptorPool, pool_h, q_used, seq);
    });
}

pub(crate) unsafe extern "system" fn vk_reset_descriptor_pool(
    device: vk::Device,
    descriptor_pool: vk::DescriptorPool,
    flags: vk::DescriptorPoolResetFlags,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_DEVICE_LOST, || {
        // SAFETY: `device` is a valid dispatchable `IcdDevice`.
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        let pool_h = HeliosHandle(descriptor_pool.as_raw());
        let q = dev.transport.select_thread_queue();
        dev.transport.barrier_all_queues_on(q, dev.context_id);
        let mut w = BinWriter::with_capacity(16);
        ResetDescriptorPoolReq {
            pool_handle: pool_h,
            flags: flags.as_raw(),
        }
        .encode(&mut w);
        match dev.transport.send_async_on_queue(
            q,
            OP_VK_RESET_DESC_POOL,
            0,
            dev.context_id,
            w.as_slice(),
        ) {
            Ok((q_used, seq)) => {
                let mut h = dev.handles.lock();
                h.release_pool_descriptor_sets(pool_h, q_used, seq);
                h.stamp_origin(pool_h, q_used, seq);
                vk::Result::SUCCESS
            }
            Err(_) => vk::Result::ERROR_DEVICE_LOST,
        }
    })
}

pub(crate) unsafe extern "system" fn vk_allocate_descriptor_sets(
    device: vk::Device,
    p_allocate_info: *const vk::DescriptorSetAllocateInfo<'_>,
    p_descriptor_sets: *mut vk::DescriptorSet,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_OUT_OF_POOL_MEMORY, || {
        // SAFETY: `device` is a valid dispatchable `IcdDevice`.
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        if p_allocate_info.is_null() || p_descriptor_sets.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        // SAFETY: `p_allocate_info` checked non-null above.
        let ai = unsafe { &*p_allocate_info };
        let count = ai.descriptor_set_count as usize;
        if count == 0 {
            return vk::Result::SUCCESS;
        }
        if ai.p_set_layouts.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        let pool_h = HeliosHandle(ai.descriptor_pool.as_raw());
        // SAFETY: Caller supplies `descriptor_set_count` layouts.
        let set_layouts: Vec<HeliosHandle> =
            unsafe { slice::from_raw_parts(ai.p_set_layouts, count) }
                .iter()
                .map(|l| HeliosHandle(l.as_raw()))
                .collect();

        // SAFETY: Valid Vulkan `pNext` chain.
        let variable_descriptor_counts: Vec<u32> = unsafe {
            find_pnext_const::<vk::DescriptorSetVariableDescriptorCountAllocateInfo<'_>>(
                ai.p_next,
                vk::StructureType::DESCRIPTOR_SET_VARIABLE_DESCRIPTOR_COUNT_ALLOCATE_INFO,
            )
            .and_then(|v| {
                if v.descriptor_set_count > 0 && !v.p_descriptor_counts.is_null() {
                    Some(
                        slice::from_raw_parts(
                            v.p_descriptor_counts,
                            v.descriptor_set_count as usize,
                        )
                        .to_vec(),
                    )
                } else {
                    None
                }
            })
            .unwrap_or_default()
        };

        let mut set_handles = Vec::with_capacity(count);
        {
            let mut h = dev.handles.lock();
            for _ in 0..count {
                match h.alloc(HandleType::DescriptorSet, |q| {
                    dev.transport.consumed_cmd_seq(q)
                }) {
                    Some(sh) => set_handles.push(sh),
                    None => return vk::Result::ERROR_TOO_MANY_OBJECTS,
                }
            }
        }

        let q = dev.transport.select_thread_queue();
        let mut deps = Vec::with_capacity(1 + set_layouts.len());
        deps.push(pool_h);
        deps.extend_from_slice(&set_layouts);
        ensure_deps_on_queue(&dev, q, &deps);

        let req = AllocateDescriptorSetsReq {
            pool_handle: pool_h,
            set_handles: set_handles.clone(),
            set_layouts,
            variable_descriptor_counts,
        };
        let mut w = BinWriter::with_capacity(64 + count * 16);
        if req.encode(&mut w).is_err() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        // Class C Sync because pool exhaustion (`VK_ERROR_OUT_OF_POOL_MEMORY`) is a normal
        // application control-flow signal (e.g. Blender/DXVK/VKD3D allocate a new pool on OOM!).
        let res = match dev.transport.call_sync_on_queue(
            q,
            OP_VK_ALLOCATE_DESC_SETS,
            0,
            dev.context_id,
            w.as_slice(),
        ) {
            Ok((_, resp_bytes)) => {
                let mut r = BinReader::new(&resp_bytes);
                VkResultResp::decode(&mut r)
                    .map(|vr| vk::Result::from_raw(vr.vk_result))
                    .unwrap_or(vk::Result::ERROR_DEVICE_LOST)
            }
            Err(crate::transport::TransportError::HostError { payload, .. }) => {
                let mut r = BinReader::new(&payload);
                helios_proto::ErrorReplyPayload::decode(&mut r)
                    .map(|ep| vk::Result::from_raw(ep.vk_result))
                    .unwrap_or(vk::Result::ERROR_OUT_OF_POOL_MEMORY)
            }
            Err(_) => vk::Result::ERROR_DEVICE_LOST,
        };
        if res != vk::Result::SUCCESS {
            let mut h = dev.handles.lock();
            for sh in set_handles {
                h.free_quarantined(HandleType::DescriptorSet, sh, q, 0);
            }
            return res;
        }
        {
            let mut h = dev.handles.lock();
            h.pool_descriptor_sets
                .entry(pool_h.raw())
                .or_default()
                .extend_from_slice(&set_handles);
        }
        // SAFETY: Caller supplies array of `count` `VkDescriptorSet` outputs.
        unsafe {
            for (i, sh) in set_handles.iter().enumerate() {
                *p_descriptor_sets.add(i) = vk::DescriptorSet::from_raw(sh.raw());
            }
        }
        vk::Result::SUCCESS
    })
}

pub(crate) unsafe extern "system" fn vk_free_descriptor_sets(
    device: vk::Device,
    descriptor_pool: vk::DescriptorPool,
    descriptor_set_count: u32,
    p_descriptor_sets: *const vk::DescriptorSet,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_DEVICE_LOST, || {
        // SAFETY: `device` is a valid dispatchable `IcdDevice`.
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        if descriptor_set_count == 0 || p_descriptor_sets.is_null() {
            return vk::Result::SUCCESS;
        }
        // SAFETY: Caller supplies `descriptor_set_count` sets.
        let set_handles: Vec<HeliosHandle> =
            unsafe { slice::from_raw_parts(p_descriptor_sets, descriptor_set_count as usize) }
                .iter()
                .filter(|s| **s != vk::DescriptorSet::null())
                .map(|s| HeliosHandle(s.as_raw()))
                .collect();
        if set_handles.is_empty() {
            return vk::Result::SUCCESS;
        }
        let pool_h = HeliosHandle(descriptor_pool.as_raw());
        let q = dev.transport.select_thread_queue();
        let mut deps = Vec::with_capacity(1 + set_handles.len());
        deps.push(pool_h);
        deps.extend_from_slice(&set_handles);
        ensure_deps_on_queue(&dev, q, &deps);
        let req = FreeDescriptorSetsReq {
            pool_handle: pool_h,
            set_handles: set_handles.clone(),
        };
        let mut w = BinWriter::with_capacity(32 + set_handles.len() * 8);
        if req.encode(&mut w).is_err() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        let Ok((q_used, seq)) = dev.transport.send_async_on_queue(
            q,
            OP_VK_FREE_DESC_SETS,
            0,
            dev.context_id,
            w.as_slice(),
        ) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        let mut h = dev.handles.lock();
        if let Some(owned) = h.pool_descriptor_sets.get_mut(&pool_h.raw()) {
            owned.retain(|s| !set_handles.contains(s));
        }
        for sh in set_handles {
            h.free_quarantined(HandleType::DescriptorSet, sh, q_used, seq);
        }
        vk::Result::SUCCESS
    })
}

pub(crate) unsafe extern "system" fn vk_update_descriptor_sets(
    device: vk::Device,
    descriptor_write_count: u32,
    p_descriptor_writes: *const vk::WriteDescriptorSet<'_>,
    descriptor_copy_count: u32,
    p_descriptor_copies: *const vk::CopyDescriptorSet<'_>,
) {
    ffi_guard((), || {
        // SAFETY: `device` is a valid dispatchable `IcdDevice`.
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return;
        };
        let writes = if descriptor_write_count > 0 && !p_descriptor_writes.is_null() {
            // SAFETY: Caller supplies `descriptor_write_count` write descriptors.
            let slice_w = unsafe {
                slice::from_raw_parts(p_descriptor_writes, descriptor_write_count as usize)
            };
            unsafe { encode_write_descriptor_sets(slice_w) }
        } else {
            Vec::new()
        };
        let copies = if descriptor_copy_count > 0 && !p_descriptor_copies.is_null() {
            // SAFETY: Caller supplies `descriptor_copy_count` copy descriptors.
            unsafe { slice::from_raw_parts(p_descriptor_copies, descriptor_copy_count as usize) }
                .iter()
                .map(|c| CopyDescriptorSetDesc {
                    src_set: HeliosHandle(c.src_set.as_raw()),
                    src_binding: c.src_binding,
                    src_array_element: c.src_array_element,
                    dst_set: HeliosHandle(c.dst_set.as_raw()),
                    dst_binding: c.dst_binding,
                    dst_array_element: c.dst_array_element,
                    descriptor_count: c.descriptor_count,
                })
                .collect()
        } else {
            Vec::new()
        };
        if writes.is_empty() && copies.is_empty() {
            return;
        }

        let q = dev.transport.select_thread_queue();
        let track_shadows = crate::memory::GuestMemoryManager::any_host_shadow_active();
        let mut deps = Vec::new();
        let mut storage_buf_bindings: Vec<(HeliosHandle, u64, u64, bool)> = Vec::new();
        let mut storage_texel_views: Vec<HeliosHandle> = Vec::new();
        for wr in &writes {
            deps.push(wr.dst_set);
            for i in &wr.image_infos {
                if !i.sampler.is_null() {
                    deps.push(i.sampler);
                }
                if !i.image_view.is_null() {
                    deps.push(i.image_view);
                }
            }
            let is_storage_buf =
                track_shadows && wr.descriptor_type == vk::DescriptorType::STORAGE_BUFFER.as_raw();
            let is_storage_dyn = track_shadows
                && wr.descriptor_type == vk::DescriptorType::STORAGE_BUFFER_DYNAMIC.as_raw();
            for b in &wr.buffer_infos {
                if !b.buffer.is_null() {
                    deps.push(b.buffer);
                    if is_storage_buf || is_storage_dyn {
                        storage_buf_bindings.push((b.buffer, b.offset, b.range, is_storage_dyn));
                    }
                }
            }
            if track_shadows
                && wr.descriptor_type == vk::DescriptorType::STORAGE_TEXEL_BUFFER.as_raw()
            {
                for &vh in &wr.texel_buffer_views {
                    if !vh.is_null() {
                        storage_texel_views.push(vh);
                    }
                }
            }
            deps.extend_from_slice(&wr.texel_buffer_views);
            deps.extend_from_slice(&wr.acceleration_structures);
        }
        if !storage_buf_bindings.is_empty() || !storage_texel_views.is_empty() {
            let mem_ranges: Vec<(HeliosHandle, u64, u64)> = {
                let h = dev.handles.lock();
                let mut out = Vec::new();
                for (bh, off, rng, is_dyn) in storage_buf_bindings {
                    if let Some(m) = h.buffers.get(&bh.raw()) {
                        if !m.bound_memory.is_null() && m.size > 0 {
                            if is_dyn {
                                out.push((m.bound_memory, m.bound_offset, m.size));
                            } else if off < m.size {
                                let avail = m.size.saturating_sub(off);
                                let eff = if rng == vk::WHOLE_SIZE {
                                    avail
                                } else {
                                    rng.min(avail)
                                };
                                if eff > 0 {
                                    out.push((
                                        m.bound_memory,
                                        m.bound_offset.saturating_add(off),
                                        eff,
                                    ));
                                }
                            }
                        }
                    }
                }
                for vh in storage_texel_views {
                    if let Some(&(bh, off, rng)) = h.buffer_views.get(&vh.raw()) {
                        if let Some(m) = h.buffers.get(&bh.raw()) {
                            if !m.bound_memory.is_null() && m.size > 0 && off < m.size {
                                let avail = m.size.saturating_sub(off);
                                let eff = if rng == vk::WHOLE_SIZE {
                                    avail
                                } else {
                                    rng.min(avail)
                                };
                                if eff > 0 {
                                    out.push((
                                        m.bound_memory,
                                        m.bound_offset.saturating_add(off),
                                        eff,
                                    ));
                                }
                            }
                        }
                    }
                }
                out
            };
            if !mem_ranges.is_empty() {
                let mut mem = dev.memory.lock();
                for (mh, off, sz) in mem_ranges {
                    mem.mark_storage_writable_range(mh, off, sz);
                }
            }
        }
        for c in &copies {
            if !c.src_set.is_null() {
                deps.push(c.src_set);
            }
            if !c.dst_set.is_null() {
                deps.push(c.dst_set);
            }
        }
        ensure_deps_on_queue(&dev, q, &deps);

        // Split arbitrarily large `vkUpdateDescriptorSets` calls (e.g. Blender EEVEE render-graph
        // batches with >8,192 writes across 16-64+ TAA samples) into bounded chunks that stay
        // comfortably within a single SHM bulk arena (<= 512 KiB, <= 1024 entries per packet).
        // Per the Vulkan spec, all writes are emitted strictly before all copies.
        const MAX_DESC_WRITES_PER_CHUNK: usize = 1024;
        const MAX_DESC_INFOS_PER_WRITE: usize = 1024;
        const MAX_DESC_BYTES_PER_CHUNK: usize = 512 * 1024;

        let mut normalized_writes: Vec<WriteDescriptorSetDesc> = Vec::with_capacity(writes.len());
        for wr in writes {
            if wr.image_infos.len() > MAX_DESC_INFOS_PER_WRITE {
                let mut elem = wr.dst_array_element;
                for chunk in wr.image_infos.chunks(MAX_DESC_INFOS_PER_WRITE) {
                    normalized_writes.push(WriteDescriptorSetDesc {
                        dst_set: wr.dst_set,
                        dst_binding: wr.dst_binding,
                        dst_array_element: elem,
                        descriptor_count: chunk.len() as u32,
                        descriptor_type: wr.descriptor_type,
                        image_infos: chunk.to_vec(),
                        buffer_infos: Vec::new(),
                        texel_buffer_views: Vec::new(),
                        inline_uniform_block: Vec::new(),
                        acceleration_structures: Vec::new(),
                    });
                    elem = elem.saturating_add(chunk.len() as u32);
                }
            } else if wr.buffer_infos.len() > MAX_DESC_INFOS_PER_WRITE {
                let mut elem = wr.dst_array_element;
                for chunk in wr.buffer_infos.chunks(MAX_DESC_INFOS_PER_WRITE) {
                    normalized_writes.push(WriteDescriptorSetDesc {
                        dst_set: wr.dst_set,
                        dst_binding: wr.dst_binding,
                        dst_array_element: elem,
                        descriptor_count: chunk.len() as u32,
                        descriptor_type: wr.descriptor_type,
                        image_infos: Vec::new(),
                        buffer_infos: chunk.to_vec(),
                        texel_buffer_views: Vec::new(),
                        inline_uniform_block: Vec::new(),
                        acceleration_structures: Vec::new(),
                    });
                    elem = elem.saturating_add(chunk.len() as u32);
                }
            } else if wr.texel_buffer_views.len() > MAX_DESC_INFOS_PER_WRITE {
                let mut elem = wr.dst_array_element;
                for chunk in wr.texel_buffer_views.chunks(MAX_DESC_INFOS_PER_WRITE) {
                    normalized_writes.push(WriteDescriptorSetDesc {
                        dst_set: wr.dst_set,
                        dst_binding: wr.dst_binding,
                        dst_array_element: elem,
                        descriptor_count: chunk.len() as u32,
                        descriptor_type: wr.descriptor_type,
                        image_infos: Vec::new(),
                        buffer_infos: Vec::new(),
                        texel_buffer_views: chunk.to_vec(),
                        inline_uniform_block: Vec::new(),
                        acceleration_structures: Vec::new(),
                    });
                    elem = elem.saturating_add(chunk.len() as u32);
                }
            } else if wr.acceleration_structures.len() > MAX_DESC_INFOS_PER_WRITE {
                let mut elem = wr.dst_array_element;
                for chunk in wr.acceleration_structures.chunks(MAX_DESC_INFOS_PER_WRITE) {
                    normalized_writes.push(WriteDescriptorSetDesc {
                        dst_set: wr.dst_set,
                        dst_binding: wr.dst_binding,
                        dst_array_element: elem,
                        descriptor_count: chunk.len() as u32,
                        descriptor_type: wr.descriptor_type,
                        image_infos: Vec::new(),
                        buffer_infos: Vec::new(),
                        texel_buffer_views: Vec::new(),
                        inline_uniform_block: Vec::new(),
                        acceleration_structures: chunk.to_vec(),
                    });
                    elem = elem.saturating_add(chunk.len() as u32);
                }
            } else {
                normalized_writes.push(wr);
            }
        }

        let flush_chunk = |chunk_writes: Vec<WriteDescriptorSetDesc>,
                           chunk_copies: Vec<CopyDescriptorSetDesc>| {
            if chunk_writes.is_empty() && chunk_copies.is_empty() {
                return;
            }
            let req = UpdateDescriptorSetsReq {
                writes: chunk_writes,
                copies: chunk_copies,
            };
            let mut w = BinWriter::with_capacity(1024);
            if let Err(e) = req.encode(&mut w) {
                log::warn!("helios-vk-icd: UpdateDescriptorSetsReq encode failed: {e:?}");
                return;
            }
            match dev.transport.send_async_on_queue(
                q,
                OP_VK_UPDATE_DESC_SETS,
                0,
                dev.context_id,
                w.as_slice(),
            ) {
                Ok((q_used, seq)) => {
                    let mut h = dev.handles.lock();
                    for wr in &req.writes {
                        h.stamp_origin(wr.dst_set, q_used, seq);
                    }
                    for c in &req.copies {
                        h.stamp_origin(c.dst_set, q_used, seq);
                    }
                }
                Err(e) => {
                    log::warn!("helios-vk-icd: OP_VK_UPDATE_DESC_SETS send failed: {e:?}");
                }
            }
        };

        let mut cur_writes: Vec<WriteDescriptorSetDesc> = Vec::new();
        let mut cur_bytes: usize = 16;
        for wr in normalized_writes {
            let est = 48
                + wr.image_infos.len() * 20
                + wr.buffer_infos.len() * 24
                + wr.texel_buffer_views.len() * 8
                + wr.inline_uniform_block.len()
                + wr.acceleration_structures.len() * 8;
            if !cur_writes.is_empty()
                && (cur_writes.len() >= MAX_DESC_WRITES_PER_CHUNK
                    || cur_bytes.saturating_add(est) > MAX_DESC_BYTES_PER_CHUNK)
            {
                flush_chunk(std::mem::take(&mut cur_writes), Vec::new());
                cur_bytes = 16;
            }
            cur_bytes = cur_bytes.saturating_add(est);
            cur_writes.push(wr);
        }

        if copies.is_empty() {
            flush_chunk(cur_writes, Vec::new());
        } else if cur_writes.len() + copies.len() <= MAX_DESC_WRITES_PER_CHUNK
            && cur_bytes + copies.len() * 36 <= MAX_DESC_BYTES_PER_CHUNK
        {
            flush_chunk(cur_writes, copies);
        } else {
            flush_chunk(cur_writes, Vec::new());
            for chunk in copies.chunks(MAX_DESC_WRITES_PER_CHUNK) {
                flush_chunk(Vec::new(), chunk.to_vec());
            }
        }
    });
}
