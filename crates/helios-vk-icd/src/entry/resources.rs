//! Buffer, image, memory requirements, bind2, and shader module entrypoints.

use crate::*;

// ---------------------------------------------------------------------------
// Buffers, Images & Shaders (Class B Fire-and-Forget + Local Req Cache)
// ---------------------------------------------------------------------------

pub(crate) unsafe extern "system" fn vk_create_buffer(
    device: vk::Device,
    p_create_info: *const vk::BufferCreateInfo<'_>,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
    p_buffer: *mut vk::Buffer,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_OUT_OF_HOST_MEMORY, || {
        // SAFETY: `device` is a valid dispatchable `IcdDevice`.
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        if p_create_info.is_null() || p_buffer.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        // SAFETY: `p_create_info` checked non-null above.
        let ci = unsafe { &*p_create_info };
        let buf_h = {
            let mut h = dev.handles.lock();
            match h.alloc(HandleType::Buffer, |q| dev.transport.consumed_cmd_seq(q)) {
                Some(handle) => handle,
                None => return vk::Result::ERROR_TOO_MANY_OBJECTS,
            }
        };

        let queue_family_indices = if ci.sharing_mode == vk::SharingMode::CONCURRENT
            && ci.queue_family_index_count > 0
            && !ci.p_queue_family_indices.is_null()
        {
            // SAFETY: Caller supplies `queue_family_index_count` queue family indices when `CONCURRENT`.
            unsafe {
                slice::from_raw_parts(
                    ci.p_queue_family_indices,
                    ci.queue_family_index_count as usize,
                )
            }
            .to_vec()
        } else {
            Vec::new()
        };

        // `VK_KHR_maintenance5`: optional 64-bit `VkBufferUsageFlags2CreateInfoKHR` in `pNext`.
        // SAFETY: `ci.p_next` is a valid Vulkan `pNext` chain.
        let usage2 = unsafe {
            find_pnext_const::<vk::BufferUsageFlags2CreateInfoKHR<'_>>(
                ci.p_next,
                vk::StructureType::BUFFER_USAGE_FLAGS_2_CREATE_INFO_KHR,
            )
            .map(|u| u.usage.as_raw())
            .unwrap_or(0)
        };
        let eff_usage_u32 = if usage2 != 0 {
            usage2 as u32
        } else {
            ci.usage.as_raw()
        };

        let mut w = BinWriter::with_capacity(56 + queue_family_indices.len() * 4);
        CreateBufferReq {
            buffer_handle: buf_h,
            flags: ci.flags.as_raw(),
            size: ci.size,
            usage: ci.usage.as_raw(),
            usage2,
            sharing_mode: ci.sharing_mode.as_raw() as u32,
            queue_family_indices,
        }
        .encode(&mut w);

        let Ok((q, seq)) =
            dev.transport
                .send_async(OP_VK_CREATE_BUFFER, 0, dev.context_id, w.as_slice())
        else {
            return vk::Result::ERROR_DEVICE_LOST;
        };

        let mut h = dev.handles.lock();
        h.buffers.insert(
            buf_h.raw(),
            BufferMeta {
                size: ci.size,
                usage: eff_usage_u32,
                flags: ci.flags.as_raw(),
                bound_memory: HeliosHandle::NULL,
                bound_offset: 0,
                cached_device_address: None,
                origin: OriginStamp {
                    origin_queue: q,
                    origin_seq: seq,
                },
            },
        );
        h.stamp_origin(buf_h, q, seq);
        // SAFETY: `p_buffer` checked non-null above.
        unsafe {
            *p_buffer = vk::Buffer::from_raw(buf_h.raw());
        }
        vk::Result::SUCCESS
    })
}

pub(crate) unsafe extern "system" fn vk_destroy_buffer(
    device: vk::Device,
    buffer: vk::Buffer,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
) {
    ffi_guard((), || {
        if buffer == vk::Buffer::null() {
            return;
        }
        // SAFETY: `device` is a valid dispatchable `IcdDevice`.
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return;
        };
        let buf_h = HeliosHandle(buffer.as_raw());
        let q = dev.transport.select_thread_queue();
        dev.transport.barrier_all_queues_on(q, dev.context_id);
        let mut w = BinWriter::with_capacity(16);
        DestroyHandleReq { handle: buf_h }.encode(&mut w);
        let (q_used, seq) = dev
            .transport
            .send_async_on_queue(q, OP_VK_DESTROY_BUFFER, 0, dev.context_id, w.as_slice())
            .unwrap_or((q, 0));
        let mut h = dev.handles.lock();
        h.buffers.remove(&buf_h.raw());
        h.free_quarantined(HandleType::Buffer, buf_h, q_used, seq);
    });
}

pub(crate) fn get_buffer_mem_reqs_impl(
    dev: &Arc<IcdDeviceInner>,
    buffer: vk::Buffer,
) -> vk::MemoryRequirements {
    let buf_h = HeliosHandle(buffer.as_raw());
    let meta = dev.handles.lock().buffers.get(&buf_h.raw()).copied();
    if let Some(m) = meta {
        let is_sparse = (m.flags & vk::BufferCreateFlags::SPARSE_BINDING.as_raw()) != 0;
        // Class A Pure Local O(1) lookup via `BufferMemoryReqTable` (0 round-trips!).
        // Sparse buffers bypass the local table so the host reports real sparse tile alignment.
        if !is_sparse {
            if let Some((size, alignment, memory_type_bits)) =
                dev.buffer_req_table.lookup_local(m.usage, m.size)
            {
                return vk::MemoryRequirements {
                    size,
                    alignment,
                    memory_type_bits,
                };
            }
        }
    }
    // Class C Sync fallback when usage class is marked `sync_fallback` or table empty.
    let q = dev.transport.select_thread_queue();
    if let Some(m) = meta {
        let _ = dev.transport.ensure_cross_queue_order(
            q,
            dev.context_id,
            m.origin.origin_queue,
            m.origin.origin_seq,
        );
    }
    let mut w = BinWriter::with_capacity(16);
    DestroyHandleReq { handle: buf_h }.encode(&mut w);
    if let Ok((_, resp_bytes)) = dev.transport.call_sync_on_queue(
        q,
        OP_VK_GET_BUFFER_MEM_REQS,
        0,
        dev.context_id,
        w.as_slice(),
    ) {
        let mut r = BinReader::new(&resp_bytes);
        if let Ok(req) = MemoryRequirementsResp::decode(&mut r) {
            return vk::MemoryRequirements {
                size: req.size,
                alignment: req.alignment,
                memory_type_bits: req.memory_type_bits,
            };
        }
    }
    let fallback_sz = meta.map(|m| m.size).unwrap_or(256);
    vk::MemoryRequirements {
        size: fallback_sz.div_ceil(256) * 256,
        alignment: 256,
        memory_type_bits: u32::MAX,
    }
}

pub(crate) unsafe extern "system" fn vk_get_buffer_memory_requirements(
    device: vk::Device,
    buffer: vk::Buffer,
    p_memory_requirements: *mut vk::MemoryRequirements,
) {
    ffi_guard((), || {
        // SAFETY: `device` is a valid dispatchable `IcdDevice`.
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return;
        };
        if p_memory_requirements.is_null() {
            return;
        }
        let reqs = get_buffer_mem_reqs_impl(&dev, buffer);
        // SAFETY: `p_memory_requirements` checked non-null above.
        unsafe {
            *p_memory_requirements = reqs;
        }
    });
}

pub(crate) unsafe extern "system" fn vk_get_buffer_memory_requirements2(
    device: vk::Device,
    p_info: *const vk::BufferMemoryRequirementsInfo2<'_>,
    p_memory_requirements: *mut vk::MemoryRequirements2<'_>,
) {
    ffi_guard((), || {
        // SAFETY: `device` is a valid dispatchable `IcdDevice`.
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return;
        };
        if p_info.is_null() || p_memory_requirements.is_null() {
            return;
        }
        // SAFETY: Both pointers checked non-null above.
        let info = unsafe { &*p_info };
        let reqs = get_buffer_mem_reqs_impl(&dev, info.buffer);
        unsafe {
            let out = &mut *p_memory_requirements;
            out.memory_requirements = reqs;
            if let Some(ded) = find_pnext_mut::<vk::MemoryDedicatedRequirements<'_>>(
                out.p_next,
                vk::StructureType::MEMORY_DEDICATED_REQUIREMENTS,
            ) {
                ded.prefers_dedicated_allocation = vk::FALSE;
                ded.requires_dedicated_allocation = vk::FALSE;
            }
        }
    });
}

pub(crate) unsafe extern "system" fn vk_bind_buffer_memory(
    device: vk::Device,
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    memory_offset: vk::DeviceSize,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_DEVICE_LOST, || {
        let bind = vk::BindBufferMemoryInfo::default()
            .buffer(buffer)
            .memory(memory)
            .memory_offset(memory_offset);
        // SAFETY: Valid single-element slice passed to `vk_bind_buffer_memory2`.
        unsafe { vk_bind_buffer_memory2(device, 1, &bind) }
    })
}

pub(crate) unsafe extern "system" fn vk_bind_buffer_memory2(
    device: vk::Device,
    bind_info_count: u32,
    p_bind_infos: *const vk::BindBufferMemoryInfo<'_>,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_DEVICE_LOST, || {
        // SAFETY: `device` is a valid dispatchable `IcdDevice`.
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        if bind_info_count == 0 {
            return vk::Result::SUCCESS;
        }
        if p_bind_infos.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        // SAFETY: Caller supplies `bind_info_count` entries.
        let infos = unsafe { slice::from_raw_parts(p_bind_infos, bind_info_count as usize) };
        let q = dev.transport.select_thread_queue();
        let mut binds = Vec::with_capacity(infos.len());
        let mut deps = Vec::with_capacity(infos.len() * 2);
        for info in infos {
            let bh = HeliosHandle(info.buffer.as_raw());
            let mh = HeliosHandle(info.memory.as_raw());
            deps.push(bh);
            deps.push(mh);
            binds.push(BindMemoryEntry {
                resource_handle: bh,
                memory_handle: mh,
                memory_offset: info.memory_offset,
            });
        }
        vk13::ensure_deps_on_queue(&dev, q, &deps);
        let mut w = BinWriter::with_capacity(16 + binds.len() * 24);
        let batch = BindMemoryBatchReq { binds };
        if batch.encode(&mut w).is_err() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        let Ok((q_used, seq)) = dev.transport.send_async_on_queue(
            q,
            OP_VK_BIND_BUFFER_MEMORY2,
            0,
            dev.context_id,
            w.as_slice(),
        ) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        {
            let mut h = dev.handles.lock();
            for info in infos {
                let bh = HeliosHandle(info.buffer.as_raw());
                let mh = HeliosHandle(info.memory.as_raw());
                if let Some(meta) = h.buffers.get_mut(&bh.raw()) {
                    meta.bound_memory = mh;
                    meta.bound_offset = info.memory_offset;
                    meta.origin = OriginStamp {
                        origin_queue: q_used,
                        origin_seq: seq,
                    };
                }
                h.stamp_origin(bh, q_used, seq);
            }
        }
        vk::Result::SUCCESS
    })
}

pub(crate) unsafe fn build_create_image_req(
    image_handle: HeliosHandle,
    ci: &vk::ImageCreateInfo<'_>,
    clamp_dims: bool,
) -> CreateImageReq {
    let queue_family_indices = if ci.sharing_mode == vk::SharingMode::CONCURRENT
        && ci.queue_family_index_count > 0
        && !ci.p_queue_family_indices.is_null()
    {
        // SAFETY: Caller supplies `queue_family_index_count` queue family indices when `CONCURRENT`.
        unsafe {
            slice::from_raw_parts(
                ci.p_queue_family_indices,
                ci.queue_family_index_count as usize,
            )
        }
        .to_vec()
    } else {
        Vec::new()
    };
    let view_formats = unsafe {
        if let Some(fl) = find_pnext_const::<vk::ImageFormatListCreateInfo<'_>>(
            ci.p_next,
            vk::StructureType::IMAGE_FORMAT_LIST_CREATE_INFO,
        ) {
            if fl.view_format_count > 0 && !fl.p_view_formats.is_null() {
                slice::from_raw_parts(fl.p_view_formats, fl.view_format_count as usize)
                    .iter()
                    .map(|f| f.as_raw())
                    .collect()
            } else {
                Vec::new()
            }
        } else {
            Vec::new()
        }
    };
    let stencil_usage = unsafe {
        find_pnext_const::<vk::ImageStencilUsageCreateInfo<'_>>(
            ci.p_next,
            vk::StructureType::IMAGE_STENCIL_USAGE_CREATE_INFO,
        )
        .map(|su| su.stencil_usage.as_raw())
        .unwrap_or(0)
    };
    CreateImageReq {
        image_handle,
        flags: ci.flags.as_raw(),
        image_type: ci.image_type.as_raw(),
        format: ci.format.as_raw(),
        width: if clamp_dims {
            ci.extent.width.max(1)
        } else {
            ci.extent.width
        },
        height: if clamp_dims {
            ci.extent.height.max(1)
        } else {
            ci.extent.height
        },
        depth: if clamp_dims {
            ci.extent.depth.max(1)
        } else {
            ci.extent.depth
        },
        mip_levels: if clamp_dims {
            ci.mip_levels.max(1)
        } else {
            ci.mip_levels
        },
        array_layers: if clamp_dims {
            ci.array_layers.max(1)
        } else {
            ci.array_layers
        },
        samples: if clamp_dims {
            ci.samples.as_raw().max(1)
        } else {
            ci.samples.as_raw()
        },
        tiling: ci.tiling.as_raw(),
        usage: ci.usage.as_raw(),
        initial_layout: ci.initial_layout.as_raw(),
        sharing_mode: ci.sharing_mode.as_raw() as u32,
        queue_family_indices,
        view_formats,
        stencil_usage,
    }
}

pub(crate) unsafe extern "system" fn vk_create_image(
    device: vk::Device,
    p_create_info: *const vk::ImageCreateInfo<'_>,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
    p_image: *mut vk::Image,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_OUT_OF_HOST_MEMORY, || {
        // SAFETY: `device` is a valid dispatchable `IcdDevice`.
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        if p_create_info.is_null() || p_image.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        // SAFETY: `p_create_info` checked non-null above.
        let ci = unsafe { &*p_create_info };
        let img_h = {
            let mut h = dev.handles.lock();
            match h.alloc(HandleType::Image, |q| dev.transport.consumed_cmd_seq(q)) {
                Some(handle) => handle,
                None => return vk::Result::ERROR_TOO_MANY_OBJECTS,
            }
        };
        let req = unsafe { build_create_image_req(img_h, ci, false) };
        let mut w = BinWriter::with_capacity(
            80 + req.queue_family_indices.len() * 4 + req.view_formats.len() * 4,
        );
        req.encode(&mut w);
        let Ok((q, seq)) =
            dev.transport
                .send_async(OP_VK_CREATE_IMAGE, 0, dev.context_id, w.as_slice())
        else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        let mut h = dev.handles.lock();
        h.images.insert(
            img_h.raw(),
            ImageMeta {
                format: ci.format.as_raw(),
                width: ci.extent.width,
                height: ci.extent.height,
                depth: ci.extent.depth,
                mip_levels: ci.mip_levels,
                array_layers: ci.array_layers,
                usage: ci.usage.as_raw(),
                tiling: ci.tiling.as_raw(),
                cached_reqs: None,
                origin: OriginStamp {
                    origin_queue: q,
                    origin_seq: seq,
                },
            },
        );
        h.stamp_origin(img_h, q, seq);
        // SAFETY: `p_image` checked non-null above.
        unsafe {
            *p_image = vk::Image::from_raw(img_h.raw());
        }
        vk::Result::SUCCESS
    })
}

pub(crate) unsafe extern "system" fn vk_destroy_image(
    device: vk::Device,
    image: vk::Image,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
) {
    ffi_guard((), || {
        if image == vk::Image::null() {
            return;
        }
        // SAFETY: `device` is a valid dispatchable `IcdDevice`.
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return;
        };
        let img_h = HeliosHandle(image.as_raw());
        let q = dev.transport.select_thread_queue();
        dev.transport.barrier_all_queues_on(q, dev.context_id);
        let mut w = BinWriter::with_capacity(16);
        DestroyHandleReq { handle: img_h }.encode(&mut w);
        let (q_used, seq) = dev
            .transport
            .send_async_on_queue(q, OP_VK_DESTROY_IMAGE, 0, dev.context_id, w.as_slice())
            .unwrap_or((q, 0));
        dev.image_sparse_reqs_cache.lock().remove(&img_h.raw());
        let mut h = dev.handles.lock();
        h.images.remove(&img_h.raw());
        h.free_quarantined(HandleType::Image, img_h, q_used, seq);
    });
}

pub(crate) fn get_image_mem_reqs_impl(
    dev: &Arc<IcdDeviceInner>,
    image: vk::Image,
) -> vk::MemoryRequirements {
    let img_h = HeliosHandle(image.as_raw());
    let origin = {
        let h = dev.handles.lock();
        if let Some(m) = h.images.get(&img_h.raw()) {
            if let Some((size, alignment, memory_type_bits)) = m.cached_reqs {
                return vk::MemoryRequirements {
                    size,
                    alignment,
                    memory_type_bits,
                };
            }
            Some(m.origin)
        } else {
            None
        }
    };
    let q = dev.transport.select_thread_queue();
    if let Some(o) = origin {
        let _ =
            dev.transport
                .ensure_cross_queue_order(q, dev.context_id, o.origin_queue, o.origin_seq);
    }
    let mut w = BinWriter::with_capacity(16);
    DestroyHandleReq { handle: img_h }.encode(&mut w);
    if let Ok((_, resp_bytes)) = dev.transport.call_sync_on_queue(
        q,
        OP_VK_GET_IMAGE_MEM_REQS,
        0,
        dev.context_id,
        w.as_slice(),
    ) {
        let mut r = BinReader::new(&resp_bytes);
        if let Ok(req) = MemoryRequirementsResp::decode(&mut r) {
            if let Some(m) = dev.handles.lock().images.get_mut(&img_h.raw()) {
                m.cached_reqs = Some((req.size, req.alignment, req.memory_type_bits));
            }
            return vk::MemoryRequirements {
                size: req.size,
                alignment: req.alignment,
                memory_type_bits: req.memory_type_bits,
            };
        }
    }
    vk::MemoryRequirements {
        size: 4096,
        alignment: 4096,
        memory_type_bits: u32::MAX,
    }
}

pub(crate) unsafe extern "system" fn vk_get_image_memory_requirements(
    device: vk::Device,
    image: vk::Image,
    p_memory_requirements: *mut vk::MemoryRequirements,
) {
    ffi_guard((), || {
        // SAFETY: `device` is a valid dispatchable `IcdDevice`.
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return;
        };
        if p_memory_requirements.is_null() {
            return;
        }
        let reqs = get_image_mem_reqs_impl(&dev, image);
        // SAFETY: `p_memory_requirements` checked non-null above.
        unsafe {
            *p_memory_requirements = reqs;
        }
    });
}

pub(crate) unsafe extern "system" fn vk_get_image_memory_requirements2(
    device: vk::Device,
    p_info: *const vk::ImageMemoryRequirementsInfo2<'_>,
    p_memory_requirements: *mut vk::MemoryRequirements2<'_>,
) {
    ffi_guard((), || {
        // SAFETY: `device` is a valid dispatchable `IcdDevice`.
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return;
        };
        if p_info.is_null() || p_memory_requirements.is_null() {
            return;
        }
        // SAFETY: Both pointers checked non-null above.
        let info = unsafe { &*p_info };
        let reqs = get_image_mem_reqs_impl(&dev, info.image);
        unsafe {
            let out = &mut *p_memory_requirements;
            out.memory_requirements = reqs;
            if let Some(ded) = find_pnext_mut::<vk::MemoryDedicatedRequirements<'_>>(
                out.p_next,
                vk::StructureType::MEMORY_DEDICATED_REQUIREMENTS,
            ) {
                ded.prefers_dedicated_allocation = vk::FALSE;
                ded.requires_dedicated_allocation = vk::FALSE;
            }
        }
    });
}

pub(crate) unsafe extern "system" fn vk_bind_image_memory(
    device: vk::Device,
    image: vk::Image,
    memory: vk::DeviceMemory,
    memory_offset: vk::DeviceSize,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_DEVICE_LOST, || {
        let bind = vk::BindImageMemoryInfo::default()
            .image(image)
            .memory(memory)
            .memory_offset(memory_offset);
        // SAFETY: Valid single-element slice passed to `vk_bind_image_memory2`.
        unsafe { vk_bind_image_memory2(device, 1, &bind) }
    })
}

pub(crate) unsafe extern "system" fn vk_bind_image_memory2(
    device: vk::Device,
    bind_info_count: u32,
    p_bind_infos: *const vk::BindImageMemoryInfo<'_>,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_DEVICE_LOST, || {
        // SAFETY: `device` is a valid dispatchable `IcdDevice`.
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        if bind_info_count == 0 {
            return vk::Result::SUCCESS;
        }
        if p_bind_infos.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        // SAFETY: Caller supplies `bind_info_count` entries.
        let infos = unsafe { slice::from_raw_parts(p_bind_infos, bind_info_count as usize) };
        let q = dev.transport.select_thread_queue();
        let mut binds = Vec::with_capacity(infos.len());
        let mut deps = Vec::with_capacity(infos.len() * 2);
        for info in infos {
            let ih = HeliosHandle(info.image.as_raw());
            let mh = HeliosHandle(info.memory.as_raw());
            deps.push(ih);
            deps.push(mh);
            binds.push(BindMemoryEntry {
                resource_handle: ih,
                memory_handle: mh,
                memory_offset: info.memory_offset,
            });
        }
        vk13::ensure_deps_on_queue(&dev, q, &deps);
        let mut w = BinWriter::with_capacity(16 + binds.len() * 24);
        let batch = BindMemoryBatchReq { binds };
        if batch.encode(&mut w).is_err() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        let Ok((q_used, seq)) = dev.transport.send_async_on_queue(
            q,
            OP_VK_BIND_IMAGE_MEMORY2,
            0,
            dev.context_id,
            w.as_slice(),
        ) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        {
            let mut h = dev.handles.lock();
            for info in infos {
                h.stamp_origin(HeliosHandle(info.image.as_raw()), q_used, seq);
            }
        }
        {
            let mut mem = dev.memory.lock();
            for info in infos {
                mem.mark_storage_writable(HeliosHandle(info.memory.as_raw()));
            }
        }
        vk::Result::SUCCESS
    })
}

pub(crate) unsafe extern "system" fn vk_create_shader_module(
    device: vk::Device,
    p_create_info: *const vk::ShaderModuleCreateInfo<'_>,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
    p_shader_module: *mut vk::ShaderModule,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_OUT_OF_HOST_MEMORY, || {
        // SAFETY: `device` is a valid dispatchable `IcdDevice`.
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        if p_create_info.is_null() || p_shader_module.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        // SAFETY: `p_create_info` checked non-null above.
        let ci = unsafe { &*p_create_info };
        if ci.code_size == 0 || !ci.code_size.is_multiple_of(4) || ci.p_code.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        // SAFETY: Caller supplies `code_size` valid bytes of SPIR-V bytecode.
        let spirv_bytes = unsafe { slice::from_raw_parts(ci.p_code.cast::<u8>(), ci.code_size) };
        let shader_h = {
            let mut h = dev.handles.lock();
            match h.alloc(HandleType::ShaderModule, |q| {
                dev.transport.consumed_cmd_seq(q)
            }) {
                Some(handle) => handle,
                None => return vk::Result::ERROR_TOO_MANY_OBJECTS,
            }
        };
        // Host computes authoritative BLAKE3 hash; send zeroed guest hint + bytecode.
        let req = CreateShaderModuleReq {
            shader_handle: shader_h,
            blake3_hash: [0u8; 32],
            spirv_bytes: spirv_bytes.to_vec(),
        };
        let mut w = BinWriter::with_capacity(64 + spirv_bytes.len());
        if req.encode(&mut w).is_err() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        let Ok((q, seq)) =
            dev.transport
                .send_async(OP_VK_CREATE_SHADER_MODULE, 0, dev.context_id, w.as_slice())
        else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        dev.handles.lock().stamp_origin(shader_h, q, seq);
        // SAFETY: `p_shader_module` checked non-null above.
        unsafe {
            *p_shader_module = vk::ShaderModule::from_raw(shader_h.raw());
        }
        vk::Result::SUCCESS
    })
}

pub(crate) unsafe extern "system" fn vk_destroy_shader_module(
    device: vk::Device,
    shader_module: vk::ShaderModule,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
) {
    ffi_guard((), || {
        if shader_module == vk::ShaderModule::null() {
            return;
        }
        // SAFETY: `device` is a valid dispatchable `IcdDevice`.
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return;
        };
        let sh = HeliosHandle(shader_module.as_raw());
        let q = dev.transport.select_thread_queue();
        dev.transport.barrier_all_queues_on(q, dev.context_id);
        let mut w = BinWriter::with_capacity(16);
        DestroyHandleReq { handle: sh }.encode(&mut w);
        let (q_used, seq) = dev
            .transport
            .send_async_on_queue(
                q,
                OP_VK_DESTROY_SHADER_MODULE,
                0,
                dev.context_id,
                w.as_slice(),
            )
            .unwrap_or((q, 0));
        dev.handles
            .lock()
            .free_quarantined(HandleType::ShaderModule, sh, q_used, seq);
    });
}
