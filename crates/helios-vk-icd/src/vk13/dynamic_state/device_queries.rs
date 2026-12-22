//! Vertex/index bind2, command pool trim, descriptor layout support, device memory reqs, and private data.

use super::super::*;

pub(crate) unsafe extern "system" fn vk_cmd_bind_vertex_buffers2(
    cb: vk::CommandBuffer,
    first_binding: u32,
    binding_count: u32,
    p_buffers: *const vk::Buffer,
    p_offsets: *const vk::DeviceSize,
    p_sizes: *const vk::DeviceSize,
    p_strides: *const vk::DeviceSize,
) {
    ffi_guard((), || {
        if binding_count == 0 || p_buffers.is_null() || p_offsets.is_null() {
            return;
        }
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            let n = binding_count as usize;
            let bufs = unsafe { slice::from_raw_parts(p_buffers, n) };
            let offs = unsafe { slice::from_raw_parts(p_offsets, n) };
            let sizes = if p_sizes.is_null() {
                &[]
            } else {
                unsafe { slice::from_raw_parts(p_sizes, n) }
            };
            let strides = if p_strides.is_null() {
                &[]
            } else {
                unsafe { slice::from_raw_parts(p_strides, n) }
            };
            cmd.recorder
                .lock()
                .cmd_bind_vertex_buffers2(first_binding, bufs, offs, sizes, strides);
        }
    });
}

pub(crate) unsafe extern "system" fn vk_cmd_bind_index_buffer2_khr(
    cb: vk::CommandBuffer,
    buffer: vk::Buffer,
    offset: vk::DeviceSize,
    size: vk::DeviceSize,
    index_type: vk::IndexType,
) {
    ffi_guard((), || {
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            cmd.recorder
                .lock()
                .cmd_bind_index_buffer2(buffer, offset, size, index_type);
        }
    });
}

pub(crate) unsafe extern "system" fn vk_trim_command_pool(
    _device: vk::Device,
    _command_pool: vk::CommandPool,
    _flags: vk::CommandPoolTrimFlags,
) {
    ffi_guard((), || {});
}

pub(crate) unsafe extern "system" fn vk_get_descriptor_set_layout_support(
    _device: vk::Device,
    _p_create_info: *const vk::DescriptorSetLayoutCreateInfo<'_>,
    p_support: *mut vk::DescriptorSetLayoutSupport<'_>,
) {
    ffi_guard((), || {
        if !p_support.is_null() {
            // SAFETY: `p_support` checked non-null above.
            unsafe {
                (*p_support).supported = vk::TRUE;
            }
        }
    });
}

pub(crate) unsafe extern "system" fn vk_get_device_buffer_memory_requirements(
    device: vk::Device,
    p_info: *const vk::DeviceBufferMemoryRequirements<'_>,
    p_memory_requirements: *mut vk::MemoryRequirements2<'_>,
) {
    ffi_guard((), || {
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return;
        };
        if p_info.is_null() || p_memory_requirements.is_null() {
            return;
        }
        // SAFETY: Both pointers checked non-null above.
        let info = unsafe { &*p_info };
        if info.p_create_info.is_null() {
            return;
        }
        let bci = unsafe { &*info.p_create_info };
        let reqs = if let Some((size, alignment, memory_type_bits)) = dev
            .buffer_req_table
            .lookup_local(bci.usage.as_raw(), bci.size)
        {
            vk::MemoryRequirements {
                size,
                alignment,
                memory_type_bits,
            }
        } else {
            let align = dev.buffer_req_table.max_coherent_buffer_alignment.max(256);
            vk::MemoryRequirements {
                size: bci.size.max(align).div_ceil(align) * align,
                alignment: align,
                memory_type_bits: (1u32 << dev.snapshot.memory_types.len().min(31))
                    .saturating_sub(1)
                    .max(1),
            }
        };
        unsafe {
            (*p_memory_requirements).memory_requirements = reqs;
            if let Some(ded) = find_pnext_mut::<vk::MemoryDedicatedRequirements<'_>>(
                (*p_memory_requirements).p_next,
                vk::StructureType::MEMORY_DEDICATED_REQUIREMENTS,
            ) {
                ded.prefers_dedicated_allocation = vk::FALSE;
                ded.requires_dedicated_allocation = vk::FALSE;
            }
        }
    });
}

pub(crate) unsafe extern "system" fn vk_get_device_image_memory_requirements(
    device: vk::Device,
    p_info: *const vk::DeviceImageMemoryRequirements<'_>,
    p_memory_requirements: *mut vk::MemoryRequirements2<'_>,
) {
    ffi_guard((), || {
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return;
        };
        if p_info.is_null() || p_memory_requirements.is_null() {
            return;
        }
        // SAFETY: Both pointers checked non-null above.
        let info = unsafe { &*p_info };
        if info.p_create_info.is_null() {
            return;
        }
        let ici = unsafe { &*info.p_create_info };
        let req = unsafe { crate::build_create_image_req(HeliosHandle::NULL, ici, true) };
        let cache_key = crate::ImageReqCacheKey::from_create_image_req(&req);
        let cached_reqs = dev
            .device_image_mem_reqs_cache
            .lock()
            .get(&cache_key)
            .copied();
        let (reqs, prefers_ded, requires_ded) = if let Some(cached) = cached_reqs {
            (cached, vk::FALSE, vk::FALSE)
        } else {
            let q = dev.transport.select_thread_queue();
            let mut w = BinWriter::with_capacity(64);
            req.encode(&mut w);
            if let Ok((_, resp_bytes)) = dev.transport.call_sync_on_queue(
                q,
                OP_VK_GET_DEVICE_IMAGE_MEM_REQS,
                0,
                dev.context_id,
                w.as_slice(),
            ) {
                let mut r = BinReader::new(&resp_bytes);
                if let Ok(resp) = MemoryRequirementsResp::decode(&mut r) {
                    let mr = vk::MemoryRequirements {
                        size: resp.size,
                        alignment: resp.alignment,
                        memory_type_bits: resp.memory_type_bits,
                    };
                    let mut cache = dev.device_image_mem_reqs_cache.lock();
                    if cache.len() < 2048 {
                        cache.insert(cache_key, mr);
                    }
                    (mr, vk::FALSE, vk::FALSE)
                } else {
                    let pixels = (ici.extent.width.max(1) as u64)
                        .saturating_mul(ici.extent.height.max(1) as u64)
                        .saturating_mul(ici.extent.depth.max(1) as u64)
                        .saturating_mul(ici.array_layers.max(1) as u64);
                    let est = pixels.saturating_mul(16).div_ceil(4096) * 4096;
                    let mem_bits = (1u32 << dev.snapshot.memory_types.len().min(31))
                        .saturating_sub(1)
                        .max(1);
                    (
                        vk::MemoryRequirements {
                            size: est.max(4096),
                            alignment: 4096,
                            memory_type_bits: mem_bits,
                        },
                        vk::FALSE,
                        vk::FALSE,
                    )
                }
            } else {
                let pixels = (ici.extent.width.max(1) as u64)
                    .saturating_mul(ici.extent.height.max(1) as u64)
                    .saturating_mul(ici.extent.depth.max(1) as u64)
                    .saturating_mul(ici.array_layers.max(1) as u64);
                let est = pixels.saturating_mul(16).div_ceil(4096) * 4096;
                let mem_bits = (1u32 << dev.snapshot.memory_types.len().min(31))
                    .saturating_sub(1)
                    .max(1);
                (
                    vk::MemoryRequirements {
                        size: est.max(4096),
                        alignment: 4096,
                        memory_type_bits: mem_bits,
                    },
                    vk::FALSE,
                    vk::FALSE,
                )
            }
        };
        unsafe {
            (*p_memory_requirements).memory_requirements = reqs;
            if let Some(ded) = find_pnext_mut::<vk::MemoryDedicatedRequirements<'_>>(
                (*p_memory_requirements).p_next,
                vk::StructureType::MEMORY_DEDICATED_REQUIREMENTS,
            ) {
                ded.prefers_dedicated_allocation = prefers_ded;
                ded.requires_dedicated_allocation = requires_ded;
            }
        }
    });
}

pub(crate) unsafe extern "system" fn vk_create_private_data_slot(
    device: vk::Device,
    _p_create_info: *const vk::PrivateDataSlotCreateInfo<'_>,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
    p_slot: *mut vk::PrivateDataSlot,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_OUT_OF_HOST_MEMORY, || {
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        if p_slot.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        let slot_h = {
            let mut h = dev.handles.lock();
            match h.alloc(HandleType::PrivateDataSlot, |q| {
                dev.transport.consumed_cmd_seq(q)
            }) {
                Some(handle) => handle,
                None => return vk::Result::ERROR_TOO_MANY_OBJECTS,
            }
        };
        // SAFETY: `p_slot` checked non-null above.
        unsafe {
            *p_slot = vk::PrivateDataSlot::from_raw(slot_h.raw());
        }
        vk::Result::SUCCESS
    })
}

pub(crate) unsafe extern "system" fn vk_destroy_private_data_slot(
    device: vk::Device,
    slot: vk::PrivateDataSlot,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
) {
    ffi_guard((), || {
        if slot == vk::PrivateDataSlot::null() {
            return;
        }
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return;
        };
        let slot_raw = slot.as_raw();
        dev.private_data
            .lock()
            .retain(|&(s, _, _), _| s != slot_raw);
        dev.handles.lock().free_quarantined(
            HandleType::PrivateDataSlot,
            HeliosHandle(slot_raw),
            0,
            0,
        );
    });
}

pub(crate) unsafe extern "system" fn vk_set_private_data(
    device: vk::Device,
    object_type: vk::ObjectType,
    object_handle: u64,
    slot: vk::PrivateDataSlot,
    data: u64,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_OUT_OF_HOST_MEMORY, || {
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        dev.private_data
            .lock()
            .insert((slot.as_raw(), object_type.as_raw(), object_handle), data);
        vk::Result::SUCCESS
    })
}

pub(crate) unsafe extern "system" fn vk_get_private_data(
    device: vk::Device,
    object_type: vk::ObjectType,
    object_handle: u64,
    slot: vk::PrivateDataSlot,
    p_data: *mut u64,
) {
    ffi_guard((), || {
        if p_data.is_null() {
            return;
        }
        let val = unsafe { device_inner_from_vk(device) }
            .and_then(|dev| {
                dev.private_data
                    .lock()
                    .get(&(slot.as_raw(), object_type.as_raw(), object_handle))
                    .copied()
            })
            .unwrap_or(0);
        // SAFETY: `p_data` checked non-null above.
        unsafe {
            *p_data = val;
        }
    });
}
