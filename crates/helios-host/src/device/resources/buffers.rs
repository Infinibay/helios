//! Host Vulkan buffer creation, memory requirements, binding, and BDA handlers.

use super::super::*;

impl VmVkDevice {
    pub(in crate::device) fn handle_create_buffer(
        &mut self,
        req: CreateBufferReq,
        wants_reply: bool,
        seq_id: u64,
        queue_id: u16,
        status_block: Option<StatusBlockRef<'_>>,
    ) -> DispatchOutcome {
        // Lazy VkBuffer materialization at BindBufferMemory2 (Spec 03 §2.1.3), EXCEPT for
        // `SPARSE_BINDING` buffers which are bound via `vkQueueBindSparse` (never `vkBindBufferMemory2`)
        // and therefore must be materialized eagerly here.
        let cond_bit = vk::BufferUsageFlags::CONDITIONAL_RENDERING_EXT.as_raw();
        let allow_cond = self.conditional_rendering_ext.is_some();
        let sanitized_usage = if allow_cond {
            req.usage
        } else {
            req.usage & !cond_bit
        };
        let sanitized_usage2 = if allow_cond {
            req.usage2
        } else {
            req.usage2 & !(cond_bit as u64)
        };
        let is_sparse = (req.flags & vk::BufferCreateFlags::SPARSE_BINDING.as_raw()) != 0;
        let eager_vk_buffer = if is_sparse {
            let (sharing_mode, qfis) =
                self.sanitize_sharing_mode(req.sharing_mode, &req.queue_family_indices);
            let mut usage2_ci = vk::BufferUsageFlags2CreateInfoKHR::default()
                .usage(vk::BufferUsageFlags2KHR::from_raw(sanitized_usage2));
            let mut bci = vk::BufferCreateInfo::default()
                .flags(vk::BufferCreateFlags::from_raw(req.flags))
                .size(req.size.max(1))
                .usage(vk::BufferUsageFlags::from_raw(sanitized_usage))
                .sharing_mode(sharing_mode);
            if sharing_mode == vk::SharingMode::CONCURRENT {
                bci = bci.queue_family_indices(&qfis);
            }
            if sanitized_usage2 != 0 && self.maintenance5_ext.is_some() {
                bci = bci.push_next(&mut usage2_ci);
            }
            // SAFETY: `bci` and optional `pNext` structs live on the stack for `create_buffer`.
            match unsafe { self.device.create_buffer(&bci, None) } {
                Ok(b) => Some(b),
                Err(e) => {
                    let _ = self.buffers.insert_poisoned(req.buffer_handle, e.as_raw());
                    return self.fail_or_poison(
                        wants_reply,
                        seq_id,
                        queue_id,
                        op::OP_VK_CREATE_BUFFER,
                        req.buffer_handle,
                        e.as_raw(),
                        HeliosErrorCode::InternalError,
                        format!("sparse vkCreateBuffer failed: {e:?}"),
                        status_block,
                    );
                }
            }
        } else {
            None
        };
        let entry = BufferEntry {
            flags: req.flags,
            size: req.size,
            usage: sanitized_usage,
            usage2: sanitized_usage2,
            sharing_mode: req.sharing_mode,
            queue_family_indices: req.queue_family_indices,
            vk_buffer: eager_vk_buffer,
            bound_to_shm: false,
            shm_binding: None,
        };
        if let Err(e) = self.buffers.insert(req.buffer_handle, entry) {
            if let Some(vb) = eager_vk_buffer {
                // SAFETY: Clean up eagerly created sparse buffer on slab insert failure.
                unsafe {
                    self.device.destroy_buffer(vb, None);
                }
            }
            if wants_reply {
                return DispatchOutcome::err_reply(
                    e.vk_result(),
                    HeliosErrorCode::InvalidHandle,
                    format!("CreateBuffer slab insert failed: {e:?}"),
                );
            }
            return DispatchOutcome {
                reply: None,
                async_event: Some(self.record_async_poison(
                    seq_id,
                    queue_id,
                    op::OP_VK_CREATE_BUFFER,
                    req.buffer_handle,
                    e.vk_result(),
                    status_block,
                )),
            };
        }
        self.ok_if_sync(wants_reply)
    }

    pub(in crate::device) fn handle_destroy_buffer(
        &mut self,
        handle: HeliosHandle,
        wants_reply: bool,
    ) -> DispatchOutcome {
        if let Ok(Some(b)) = self.buffers.remove(handle) {
            if let Some(vk_buf) = b.vk_buffer {
                // SAFETY: `vk_buf` belongs to `self.device`.
                unsafe {
                    self.device.destroy_buffer(vk_buf, None);
                }
            }
        }
        self.ok_if_sync(wants_reply)
    }

    pub(in crate::device) fn map_host_mem_type_bits_to_guest(
        &self,
        host_bits: u32,
        allow_shm: bool,
    ) -> u32 {
        map_host_bits_to_guest_bits(
            host_bits,
            self.host_device_local_mem_type,
            self.host_visible_cached_mem_type,
            self.coherent_shm.as_ref().map(|c| c.host_memory_type_index),
            self.coherent_shm.as_ref().is_some_and(|c| c.is_host_cached),
            allow_shm && self.coherent_shm.is_some(),
        )
    }

    pub(in crate::device) fn handle_get_buffer_mem_reqs(
        &mut self,
        handle: HeliosHandle,
    ) -> DispatchOutcome {
        let Ok(entry) = self.buffers.get(handle) else {
            return DispatchOutcome::err_reply(
                vk::Result::ERROR_INITIALIZATION_FAILED.as_raw(),
                HeliosErrorCode::InvalidHandle,
                "unknown buffer handle",
            );
        };
        let (sharing_mode, qfis) =
            self.sanitize_sharing_mode(entry.sharing_mode, &entry.queue_family_indices);
        let mut usage2_ci = vk::BufferUsageFlags2CreateInfoKHR::default()
            .usage(vk::BufferUsageFlags2KHR::from_raw(entry.usage2));
        let mut bci = vk::BufferCreateInfo::default()
            .flags(vk::BufferCreateFlags::from_raw(entry.flags))
            .size(entry.size.max(1))
            .usage(vk::BufferUsageFlags::from_raw(entry.usage))
            .sharing_mode(sharing_mode);
        if sharing_mode == vk::SharingMode::CONCURRENT {
            bci = bci.queue_family_indices(&qfis);
        }
        if entry.usage2 != 0 && self.maintenance5_ext.is_some() {
            bci = bci.push_next(&mut usage2_ci);
        }
        let mr = if self.supports_1_3 {
            let info = vk::DeviceBufferMemoryRequirements::default().create_info(&bci);
            let mut reqs2 = vk::MemoryRequirements2::default();
            // SAFETY: `info` borrows valid stack `BufferCreateInfo` and Vulkan 1.3 is active.
            unsafe {
                self.device
                    .get_device_buffer_memory_requirements(&info, &mut reqs2);
            }
            reqs2.memory_requirements
        } else {
            // SAFETY: Temporary buffer creation & destruction fallback on Vulkan < 1.3.
            match unsafe { self.device.create_buffer(&bci, None) } {
                Ok(tmp) => {
                    let reqs = unsafe { self.device.get_buffer_memory_requirements(tmp) };
                    unsafe {
                        self.device.destroy_buffer(tmp, None);
                    }
                    reqs
                }
                Err(e) => {
                    return DispatchOutcome::err_reply(
                        e.as_raw(),
                        HeliosErrorCode::InternalError,
                        format!("GetBufferMemoryRequirements fallback failed: {e:?}"),
                    );
                }
            }
        };
        let is_bda = (entry.usage & vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS.as_raw()) != 0;
        let allow_shm = !is_bda || self.coherent_shm.as_ref().is_some_and(|c| c.bda_compatible);
        let mem_bits = self.map_host_mem_type_bits_to_guest(mr.memory_type_bits, allow_shm);
        let mut w = BinWriter::new();
        MemoryRequirementsResp {
            vk_result: 0,
            size: mr.size,
            alignment: mr.alignment,
            memory_type_bits: mem_bits,
        }
        .encode(&mut w);
        DispatchOutcome::ok_reply(w.into_vec())
    }

    pub(in crate::device) fn handle_bind_buffer_memory2(
        &mut self,
        req: BindMemoryBatchReq,
        wants_reply: bool,
        seq_id: u64,
        queue_id: u16,
        status_block: Option<StatusBlockRef<'_>>,
    ) -> DispatchOutcome {
        for bind in req.binds {
            // H7: Reject double-bind and validate checked offsets against backing allocation bounds!
            let buf_size = match self.buffers.get(bind.resource_handle) {
                Ok(b) => {
                    if b.vk_buffer.is_some() {
                        let err = vk::Result::ERROR_INITIALIZATION_FAILED.as_raw();
                        return self.fail_or_poison(
                            wants_reply,
                            seq_id,
                            queue_id,
                            op::OP_VK_BIND_BUFFER_MEMORY2,
                            bind.resource_handle,
                            err,
                            HeliosErrorCode::InvalidHandle,
                            "buffer is already bound to memory",
                            status_block,
                        );
                    }
                    b.size
                }
                Err(_) => continue,
            };

            let mem_info = match self.memories.get(bind.memory_handle) {
                Ok(MemoryBacking::HostAllocated {
                    vk_memory, size, ..
                }) => {
                    let in_bounds = bind
                        .memory_offset
                        .checked_add(buf_size)
                        .is_some_and(|end| end <= *size);
                    if !in_bounds {
                        let err = vk::Result::ERROR_OUT_OF_DEVICE_MEMORY.as_raw();
                        let _ = self.buffers.insert_poisoned(bind.resource_handle, err);
                        return self.fail_or_poison(
                            wants_reply,
                            seq_id,
                            queue_id,
                            op::OP_VK_BIND_BUFFER_MEMORY2,
                            bind.resource_handle,
                            err,
                            HeliosErrorCode::InvalidArenaRef,
                            "BindBufferMemory offset + size exceeds allocation bounds",
                            status_block,
                        );
                    }
                    (*vk_memory, bind.memory_offset, None)
                }
                Ok(MemoryBacking::CoherentShm {
                    super_slab_id,
                    slab_offset,
                    size,
                }) => {
                    let Some(slab) = self
                        .coherent_shm
                        .as_ref()
                        .and_then(|c| c.get_slab(*super_slab_id))
                    else {
                        let err = vk::Result::ERROR_OUT_OF_DEVICE_MEMORY.as_raw();
                        let _ = self.buffers.insert_poisoned(bind.resource_handle, err);
                        continue;
                    };
                    let real_offset = slab_offset.checked_add(bind.memory_offset);
                    let in_alloc = bind
                        .memory_offset
                        .checked_add(buf_size)
                        .is_some_and(|end| end <= *size);
                    let in_slab = real_offset
                        .and_then(|ro| ro.checked_add(buf_size))
                        .is_some_and(|end| end <= slab.size);
                    let Some(ro) = real_offset.filter(|_| in_alloc && in_slab) else {
                        let err = vk::Result::ERROR_OUT_OF_DEVICE_MEMORY.as_raw();
                        let _ = self.buffers.insert_poisoned(bind.resource_handle, err);
                        return self.fail_or_poison(
                            wants_reply,
                            seq_id,
                            queue_id,
                            op::OP_VK_BIND_BUFFER_MEMORY2,
                            bind.resource_handle,
                            err,
                            HeliosErrorCode::InvalidArenaRef,
                            "BindBufferMemory COHERENT_SHM offset + size out of bounds",
                            status_block,
                        );
                    };
                    (slab.vk_memory, ro, Some((*super_slab_id, ro)))
                }
                Err(SlabError::Poisoned(err)) => {
                    let _ = self.buffers.insert_poisoned(bind.resource_handle, err);
                    continue;
                }
                Err(e) => {
                    if wants_reply {
                        return DispatchOutcome::err_reply(
                            e.vk_result(),
                            HeliosErrorCode::InvalidHandle,
                            format!("BindBufferMemory unknown memory: {e:?}"),
                        );
                    }
                    continue;
                }
            };

            let (vk_mem, real_offset, shm_binding) = mem_info;
            let is_shm = shm_binding.is_some();
            let (buf_flags, buf_size_eff, buf_usage, buf_usage2, sharing_mode, qfis) =
                match self.buffers.get(bind.resource_handle) {
                    Ok(b) => {
                        let (sm, qfis) =
                            self.sanitize_sharing_mode(b.sharing_mode, &b.queue_family_indices);
                        (b.flags, b.size.max(1), b.usage, b.usage2, sm, qfis)
                    }
                    Err(_) => continue,
                };

            // Materialize host VkBuffer WITH VkExternalMemoryBufferCreateInfo iff bound to COHERENT_SHM!
            let mut ext_buf_ci = vk::ExternalMemoryBufferCreateInfo::default()
                .handle_types(vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT);
            let mut usage2_ci = vk::BufferUsageFlags2CreateInfoKHR::default()
                .usage(vk::BufferUsageFlags2KHR::from_raw(buf_usage2));
            let mut bci = vk::BufferCreateInfo::default()
                .flags(vk::BufferCreateFlags::from_raw(buf_flags))
                .size(buf_size_eff)
                .usage(vk::BufferUsageFlags::from_raw(buf_usage))
                .sharing_mode(sharing_mode);
            if sharing_mode == vk::SharingMode::CONCURRENT {
                bci = bci.queue_family_indices(&qfis);
            }
            if buf_usage2 != 0 && self.maintenance5_ext.is_some() {
                bci = bci.push_next(&mut usage2_ci);
            }
            if is_shm {
                bci = bci.push_next(&mut ext_buf_ci);
            }

            // SAFETY: `bci` (and optional `ext_buf_ci`/`qfis`) live on the stack for `create_buffer`.
            let vk_buf = match unsafe { self.device.create_buffer(&bci, None) } {
                Ok(b) => b,
                Err(e) => {
                    let _ = self
                        .buffers
                        .insert_poisoned(bind.resource_handle, e.as_raw());
                    if wants_reply {
                        return DispatchOutcome::err_reply(
                            e.as_raw(),
                            HeliosErrorCode::InternalError,
                            format!("lazy vkCreateBuffer failed: {e:?}"),
                        );
                    }
                    return DispatchOutcome {
                        reply: None,
                        async_event: Some(self.record_async_poison(
                            seq_id,
                            queue_id,
                            op::OP_VK_BIND_BUFFER_MEMORY2,
                            bind.resource_handle,
                            e.as_raw(),
                            status_block,
                        )),
                    };
                }
            };

            // SAFETY: `vk_buf` and `vk_mem` belong to `self.device`, and external handle types match.
            if let Err(e) = unsafe { self.device.bind_buffer_memory(vk_buf, vk_mem, real_offset) } {
                // SAFETY: Destroy un-bound buffer on error.
                unsafe {
                    self.device.destroy_buffer(vk_buf, None);
                }
                let _ = self
                    .buffers
                    .insert_poisoned(bind.resource_handle, e.as_raw());
                if wants_reply {
                    return DispatchOutcome::err_reply(
                        e.as_raw(),
                        HeliosErrorCode::InternalError,
                        format!("vkBindBufferMemory failed: {e:?}"),
                    );
                }
                return DispatchOutcome {
                    reply: None,
                    async_event: Some(self.record_async_poison(
                        seq_id,
                        queue_id,
                        op::OP_VK_BIND_BUFFER_MEMORY2,
                        bind.resource_handle,
                        e.as_raw(),
                        status_block,
                    )),
                };
            }

            if let Ok(buf_entry) = self.buffers.get_mut(bind.resource_handle) {
                buf_entry.vk_buffer = Some(vk_buf);
                buf_entry.bound_to_shm = is_shm;
                buf_entry.shm_binding = shm_binding;
            }
        }
        self.ok_if_sync(wants_reply)
    }

    pub(in crate::device) fn handle_get_buffer_device_address(
        &self,
        handle: HeliosHandle,
    ) -> DispatchOutcome {
        if !self.bda_active {
            return DispatchOutcome::err_reply(
                vk::Result::ERROR_FEATURE_NOT_PRESENT.as_raw(),
                HeliosErrorCode::UnsupportedFeature,
                "BDA disabled by sandbox policy",
            );
        }
        let Some(vk_buf) = self.buffers.get(handle).ok().and_then(|b| b.vk_buffer) else {
            return DispatchOutcome::err_reply(
                vk::Result::ERROR_INITIALIZATION_FAILED.as_raw(),
                HeliosErrorCode::InvalidHandle,
                "buffer not bound or unknown",
            );
        };
        let info = vk::BufferDeviceAddressInfo::default().buffer(vk_buf);
        // SAFETY: `vk_buf` is bound and BDA was enabled on `self.device`.
        let addr = unsafe { self.device.get_buffer_device_address(&info) };
        let mut w = BinWriter::new();
        GetBufferDeviceAddressResp {
            vk_result: 0,
            device_address: addr,
        }
        .encode(&mut w);
        DispatchOutcome::ok_reply(w.into_vec())
    }

    pub(in crate::device) fn handle_get_buffer_opaque_capture_address(
        &self,
        handle: HeliosHandle,
    ) -> DispatchOutcome {
        if !self.bda_active {
            return DispatchOutcome::err_reply(
                vk::Result::ERROR_FEATURE_NOT_PRESENT.as_raw(),
                HeliosErrorCode::UnsupportedFeature,
                "BDA disabled by sandbox policy",
            );
        }
        let Some(vk_buf) = self.buffers.get(handle).ok().and_then(|b| b.vk_buffer) else {
            return DispatchOutcome::err_reply(
                vk::Result::ERROR_INITIALIZATION_FAILED.as_raw(),
                HeliosErrorCode::InvalidHandle,
                "buffer not bound or unknown",
            );
        };
        let info = vk::BufferDeviceAddressInfo::default().buffer(vk_buf);
        // SAFETY: `vk_buf` is bound and BDA was enabled on `self.device`.
        let addr = unsafe { self.device.get_buffer_opaque_capture_address(&info) };
        let mut w = BinWriter::new();
        GetBufferDeviceAddressResp {
            vk_result: 0,
            device_address: addr,
        }
        .encode(&mut w);
        DispatchOutcome::ok_reply(w.into_vec())
    }

    pub(in crate::device) fn handle_get_device_memory_opaque_capture_address(
        &self,
        handle: HeliosHandle,
    ) -> DispatchOutcome {
        if !self.bda_active {
            return DispatchOutcome::err_reply(
                vk::Result::ERROR_FEATURE_NOT_PRESENT.as_raw(),
                HeliosErrorCode::UnsupportedFeature,
                "BDA disabled by sandbox policy",
            );
        }
        let vk_mem = match self.memories.get(handle) {
            Ok(MemoryBacking::HostAllocated { vk_memory, .. }) => *vk_memory,
            Ok(MemoryBacking::CoherentShm { super_slab_id, .. }) => {
                match self
                    .coherent_shm
                    .as_ref()
                    .and_then(|c| c.get_slab(*super_slab_id))
                {
                    Some(slab) => slab.vk_memory,
                    None => {
                        return DispatchOutcome::err_reply(
                            vk::Result::ERROR_INITIALIZATION_FAILED.as_raw(),
                            HeliosErrorCode::InvalidHandle,
                            "unknown SHM slab for opaque capture address",
                        );
                    }
                }
            }
            Err(_) => {
                return DispatchOutcome::err_reply(
                    vk::Result::ERROR_INITIALIZATION_FAILED.as_raw(),
                    HeliosErrorCode::InvalidHandle,
                    "unknown device memory handle",
                );
            }
        };
        let info = vk::DeviceMemoryOpaqueCaptureAddressInfo::default().memory(vk_mem);
        // SAFETY: `vk_mem` belongs to `self.device` and BDA is active.
        let addr = unsafe { self.device.get_device_memory_opaque_capture_address(&info) };
        let mut w = BinWriter::new();
        GetBufferDeviceAddressResp {
            vk_result: 0,
            device_address: addr,
        }
        .encode(&mut w);
        DispatchOutcome::ok_reply(w.into_vec())
    }
}
