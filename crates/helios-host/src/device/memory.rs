//! Device memory allocation, `COHERENT_SHM` slab registration, and staged host memory read/write.

use super::*;

impl VmVkDevice {
    // -----------------------------------------------------------------------
    // Memory, Buffers & Images
    // -----------------------------------------------------------------------

    pub(super) fn handle_allocate_memory(
        &mut self,
        req: AllocateMemoryReq,
        wants_reply: bool,
        seq_id: u64,
        queue_id: u16,
        status_block: Option<StatusBlockRef<'_>>,
    ) -> DispatchOutcome {
        if req.allocation_size == 0 || self.host_device_memory_count >= self.max_host_device_memory
        {
            let err = vk::Result::ERROR_OUT_OF_DEVICE_MEMORY.as_raw();
            let _ = self.memories.insert_poisoned(req.memory_handle, err);
            if wants_reply {
                return DispatchOutcome::err_reply(
                    err,
                    HeliosErrorCode::HandleCapExceeded,
                    "host memory allocation cap exceeded",
                );
            }
            return DispatchOutcome {
                reply: None,
                async_event: Some(self.record_async_poison(
                    seq_id,
                    queue_id,
                    op::OP_VK_ALLOCATE_MEMORY,
                    req.memory_handle,
                    err,
                    status_block,
                )),
            };
        }

        let is_device_local = req.memory_type_index == 0;
        let host_mem_type = if is_device_local {
            self.host_device_local_mem_type
        } else {
            self.host_visible_cached_mem_type
        };

        // Charge unified HeliosVramLedger for DEVICE_LOCAL allocations.
        let mut pressure_evt = None;
        if is_device_local {
            match self
                .vram_ledger
                .try_reserve(&self.vm_id, req.allocation_size, status_block)
            {
                Ok(outcome) => {
                    if let Some(pe) = outcome.pressure_event {
                        pressure_evt =
                            Some((op::OP_EVT_VRAM_PRESSURE, bytemuck::bytes_of(&pe).to_vec()));
                    }
                }
                Err(
                    VramError::HardQuotaExceeded { .. }
                    | VramError::HostPoolExhausted { .. }
                    | VramError::UnknownVm(_),
                ) => {
                    let err = vk::Result::ERROR_OUT_OF_DEVICE_MEMORY.as_raw();
                    let _ = self.memories.insert_poisoned(req.memory_handle, err);
                    if wants_reply {
                        return DispatchOutcome::err_reply(
                            err,
                            HeliosErrorCode::VramQuotaExceeded,
                            "VM VRAM quota exceeded or unknown VM",
                        );
                    }
                    return DispatchOutcome {
                        reply: None,
                        async_event: Some(self.record_async_poison(
                            seq_id,
                            queue_id,
                            op::OP_VK_ALLOCATE_MEMORY,
                            req.memory_handle,
                            err,
                            status_block,
                        )),
                    };
                }
            }
        }

        // M2: Mask guest allocate_flags strictly to allowed bits (`DEVICE_ADDRESS` iff BDA active)
        // and wire `dedicated_image` / `dedicated_buffer` via `VkMemoryDedicatedAllocateInfo`.
        let allowed_mask = if self.bda_active {
            vk::MemoryAllocateFlags::DEVICE_ADDRESS
        } else {
            vk::MemoryAllocateFlags::empty()
        };
        let sanitized_flags = vk::MemoryAllocateFlags::from_raw(req.allocate_flags) & allowed_mask;
        let mut flags_info = vk::MemoryAllocateFlagsInfo::default().flags(sanitized_flags);

        let ded_img = if !req.dedicated_image.is_null() {
            self.images
                .get(req.dedicated_image)
                .ok()
                .map(|i| i.vk_image)
        } else {
            None
        };
        let ded_buf = if !req.dedicated_buffer.is_null() {
            self.buffers
                .get(req.dedicated_buffer)
                .ok()
                .and_then(|b| b.vk_buffer)
        } else {
            None
        };
        let mut dedicated_info = vk::MemoryDedicatedAllocateInfo::default();
        if let Some(img) = ded_img {
            dedicated_info = dedicated_info.image(img);
        } else if let Some(buf) = ded_buf {
            dedicated_info = dedicated_info.buffer(buf);
        }

        let mut alloc_info = vk::MemoryAllocateInfo::default()
            .allocation_size(req.allocation_size)
            .memory_type_index(host_mem_type);
        if !sanitized_flags.is_empty() {
            alloc_info = alloc_info.push_next(&mut flags_info);
        }
        if ded_img.is_some() || ded_buf.is_some() {
            alloc_info = alloc_info.push_next(&mut dedicated_info);
        }

        // SAFETY: `alloc_info` references valid stack structs.
        match unsafe { self.device.allocate_memory(&alloc_info, None) } {
            Ok(vk_memory) => {
                // Zero-initialize fallback `HOST_VISIBLE` allocations on the host GPU so they
                // match the guest `HostShadow` zero-initialized invariant across ALL allocation
                // sizes (including > 64 KiB DXVK staging/constant chunks). Without this, untouched
                // or all-zero 4 KiB pages skipped by dirty-page hashing would read uninitialized
                // host RAM/VRAM garbage (UI glitches and shader hangs / Xid 109).
                let mut mapped_ptr: *mut u8 = std::ptr::null_mut();
                if !is_device_local {
                    if let Ok(len_usize) = usize::try_from(req.allocation_size) {
                        // SAFETY: `vk_memory` is `HOST_VISIBLE` and `req.allocation_size > 0`.
                        // Keep persistently mapped for zero-ioctl `OP_VK_WRITE/READ_MEMORY_RANGE`.
                        unsafe {
                            if let Ok(ptr) = self.device.map_memory(
                                vk_memory,
                                0,
                                vk::WHOLE_SIZE,
                                vk::MemoryMapFlags::empty(),
                            ) {
                                mapped_ptr = ptr.cast::<u8>();
                                core::ptr::write_bytes(mapped_ptr, 0, len_usize);
                                if !self.host_visible_cached_is_coherent {
                                    let range = vk::MappedMemoryRange::default()
                                        .memory(vk_memory)
                                        .offset(0)
                                        .size(vk::WHOLE_SIZE);
                                    let _ = self.device.flush_mapped_memory_ranges(&[range]);
                                }
                            }
                        }
                    }
                }
                let backing = MemoryBacking::HostAllocated {
                    vk_memory,
                    size: req.allocation_size,
                    is_device_local,
                    is_host_visible: !is_device_local,
                    mapped_ptr,
                };
                if let Err(e) = self.memories.insert(req.memory_handle, backing) {
                    // SAFETY: Clean up newly allocated memory on slab insertion failure.
                    unsafe {
                        if !mapped_ptr.is_null() {
                            self.device.unmap_memory(vk_memory);
                        }
                        self.device.free_memory(vk_memory, None);
                    }
                    if is_device_local {
                        self.vram_ledger
                            .release(&self.vm_id, req.allocation_size, status_block);
                    }
                    if wants_reply {
                        return DispatchOutcome::err_reply(
                            e.vk_result(),
                            HeliosErrorCode::InvalidHandle,
                            format!("memory handle insert failed: {e:?}"),
                        );
                    }
                    return DispatchOutcome::none();
                }
                self.host_device_memory_count += 1;
                let mut out = self.ok_if_sync(wants_reply);
                out.async_event = pressure_evt;
                out
            }
            Err(e) => {
                if is_device_local {
                    self.vram_ledger
                        .release(&self.vm_id, req.allocation_size, status_block);
                }
                let _ = self.memories.insert_poisoned(req.memory_handle, e.as_raw());
                if wants_reply {
                    return DispatchOutcome::err_reply(
                        e.as_raw(),
                        HeliosErrorCode::VramQuotaExceeded,
                        format!("vkAllocateMemory failed: {e:?}"),
                    );
                }
                DispatchOutcome {
                    reply: None,
                    async_event: Some(self.record_async_poison(
                        seq_id,
                        queue_id,
                        op::OP_VK_ALLOCATE_MEMORY,
                        req.memory_handle,
                        e.as_raw(),
                        status_block,
                    )),
                }
            }
        }
    }

    pub(super) fn handle_register_shm_memory(
        &mut self,
        req: RegisterShmMemoryReq,
        wants_reply: bool,
        seq_id: u64,
        queue_id: u16,
        status_block: Option<StatusBlockRef<'_>>,
    ) -> DispatchOutcome {
        let valid_bounds = self
            .coherent_shm
            .as_mut()
            .and_then(|c| c.ensure_slab(&self.device, req.super_slab_id))
            .is_some_and(|slab| {
                req.size > 0
                    && req
                        .slab_offset
                        .checked_add(req.size)
                        .is_some_and(|end| end <= slab.size)
            });

        if !valid_bounds {
            let err = vk::Result::ERROR_OUT_OF_DEVICE_MEMORY.as_raw();
            let _ = self.memories.insert_poisoned(req.memory_handle, err);
            if wants_reply {
                return DispatchOutcome::err_reply(
                    err,
                    HeliosErrorCode::InvalidArenaRef,
                    "invalid COHERENT_SHM slab bounds",
                );
            }
            return DispatchOutcome {
                reply: None,
                async_event: Some(self.record_async_poison(
                    seq_id,
                    queue_id,
                    op::OP_VK_REGISTER_SHM_MEMORY,
                    req.memory_handle,
                    err,
                    status_block,
                )),
            };
        }

        let backing = MemoryBacking::CoherentShm {
            super_slab_id: req.super_slab_id,
            slab_offset: req.slab_offset,
            size: req.size,
        };
        if let Err(e) = self.memories.insert(req.memory_handle, backing) {
            if wants_reply {
                return DispatchOutcome::err_reply(
                    e.vk_result(),
                    HeliosErrorCode::InvalidHandle,
                    format!("SHM memory handle rejected: {e:?}"),
                );
            }
        }
        self.ok_if_sync(wants_reply)
    }

    pub(super) fn handle_free_memory(
        &mut self,
        handle: HeliosHandle,
        wants_reply: bool,
        status_block: Option<StatusBlockRef<'_>>,
    ) -> DispatchOutcome {
        if let Ok(Some(backing)) = self.memories.remove(handle) {
            match backing {
                MemoryBacking::HostAllocated {
                    vk_memory,
                    size,
                    is_device_local,
                    mapped_ptr,
                    ..
                } => {
                    // SAFETY: `vk_memory` belongs to `self.device`; unmap persistent mapping before free.
                    unsafe {
                        if !mapped_ptr.is_null() {
                            self.device.unmap_memory(vk_memory);
                        }
                        self.device.free_memory(vk_memory, None);
                    }
                    self.host_device_memory_count = self.host_device_memory_count.saturating_sub(1);
                    if is_device_local {
                        self.vram_ledger.release(&self.vm_id, size, status_block);
                    }
                }
                MemoryBacking::CoherentShm { .. } => {
                    // Pre-imported super-slab stays pinned until Stage 19 teardown;
                    // removing the handle is O(1) with 0 Vulkan calls!
                }
            }
        }
        self.ok_if_sync(wants_reply)
    }

    pub(super) fn handle_write_memory_range(
        &mut self,
        handle: HeliosHandle,
        offset: u64,
        data: &[u8],
        wants_reply: bool,
    ) -> DispatchOutcome {
        let Ok(backing) = self.memories.get(handle) else {
            return self.ok_if_sync(wants_reply);
        };
        if let MemoryBacking::HostAllocated {
            vk_memory,
            size,
            is_host_visible: true,
            mapped_ptr,
            ..
        } = *backing
        {
            if offset
                .checked_add(data.len() as u64)
                .is_some_and(|end| end <= size)
                && !data.is_empty()
            {
                let (map_off, map_len, rel_off, flush_sz) = if self.host_visible_cached_is_coherent
                {
                    (offset, data.len() as u64, 0usize, 0u64)
                } else {
                    let atom = self.non_coherent_atom_size.max(1);
                    let aligned_start = (offset / atom) * atom;
                    let end = offset + data.len() as u64;
                    let aligned_end = end.div_ceil(atom).saturating_mul(atom);
                    let clamped_end = aligned_end.min(size);
                    let fsz = if clamped_end >= size {
                        vk::WHOLE_SIZE
                    } else {
                        clamped_end - aligned_start
                    };
                    (
                        aligned_start,
                        clamped_end - aligned_start,
                        (offset - aligned_start) as usize,
                        fsz,
                    )
                };
                // SAFETY: `vk_memory` is `HOST_VISIBLE` and `[offset..offset+data.len()]` is in bounds.
                unsafe {
                    if !mapped_ptr.is_null() {
                        core::ptr::copy_nonoverlapping(
                            data.as_ptr(),
                            mapped_ptr.add(offset as usize),
                            data.len(),
                        );
                        if !self.host_visible_cached_is_coherent {
                            let range = vk::MappedMemoryRange::default()
                                .memory(vk_memory)
                                .offset(map_off)
                                .size(flush_sz);
                            let _ = self.device.flush_mapped_memory_ranges(&[range]);
                        }
                    } else if let Ok(ptr) = self.device.map_memory(
                        vk_memory,
                        map_off,
                        map_len,
                        vk::MemoryMapFlags::empty(),
                    ) {
                        core::ptr::copy_nonoverlapping(
                            data.as_ptr(),
                            ptr.cast::<u8>().add(rel_off),
                            data.len(),
                        );
                        if !self.host_visible_cached_is_coherent {
                            let range = vk::MappedMemoryRange::default()
                                .memory(vk_memory)
                                .offset(map_off)
                                .size(flush_sz);
                            let _ = self.device.flush_mapped_memory_ranges(&[range]);
                        }
                        self.device.unmap_memory(vk_memory);
                    }
                }
            }
        }
        self.ok_if_sync(wants_reply)
    }

    pub(super) fn handle_read_memory_range(&mut self, req: ReadMemoryRangeReq) -> DispatchOutcome {
        let Ok(backing) = self.memories.get(req.memory_handle) else {
            return DispatchOutcome::err_reply(
                vk::Result::ERROR_MEMORY_MAP_FAILED.as_raw(),
                HeliosErrorCode::InvalidHandle,
                format!("unknown memory handle 0x{:x}", req.memory_handle.raw()),
            );
        };
        let MemoryBacking::HostAllocated {
            vk_memory,
            size,
            is_host_visible: true,
            mapped_ptr,
            ..
        } = *backing
        else {
            return DispatchOutcome::err_reply(
                vk::Result::ERROR_MEMORY_MAP_FAILED.as_raw(),
                HeliosErrorCode::InvalidHandle,
                "memory handle is not fallback host-visible",
            );
        };
        let Some(end) = req.offset.checked_add(req.size) else {
            return self.malformed(true);
        };
        if end > size || req.size > 15 * 1024 * 1024 {
            return self.malformed(true);
        }
        let byte_len = req.size as usize;
        // Wire layout of `ReadMemoryRangeResp`: `[vk_result: i32 LE, len: u32 LE, data...]`.
        // Write directly into the reply buffer to avoid zero-filling + copying `data` twice.
        let mut out = Vec::with_capacity(8 + byte_len);
        ReadMemoryRangeResp::write_raw_header(&mut out, 0, byte_len as u32);
        if byte_len > 0 {
            let (map_off, map_len, rel_off, inv_sz) = if self.host_visible_cached_is_coherent {
                (req.offset, req.size, 0usize, 0u64)
            } else {
                let atom = self.non_coherent_atom_size.max(1);
                let aligned_start = (req.offset / atom) * atom;
                let aligned_end = end.div_ceil(atom).saturating_mul(atom);
                let clamped_end = aligned_end.min(size);
                let isz = if clamped_end >= size {
                    vk::WHOLE_SIZE
                } else {
                    clamped_end - aligned_start
                };
                (
                    aligned_start,
                    clamped_end - aligned_start,
                    (req.offset - aligned_start) as usize,
                    isz,
                )
            };
            // SAFETY: `[req.offset..req.offset+req.size]` is verified in bounds of `vk_memory`,
            // and `out` has capacity for at least `8 + byte_len` bytes.
            unsafe {
                let dst = out.as_mut_ptr().add(8);
                if !mapped_ptr.is_null() {
                    if !self.host_visible_cached_is_coherent {
                        let range = vk::MappedMemoryRange::default()
                            .memory(vk_memory)
                            .offset(map_off)
                            .size(inv_sz);
                        let _ = self.device.invalidate_mapped_memory_ranges(&[range]);
                    }
                    core::ptr::copy_nonoverlapping(
                        mapped_ptr.add(req.offset as usize),
                        dst,
                        byte_len,
                    );
                    out.set_len(8 + byte_len);
                } else {
                    match self.device.map_memory(
                        vk_memory,
                        map_off,
                        map_len,
                        vk::MemoryMapFlags::empty(),
                    ) {
                        Ok(ptr) => {
                            if !self.host_visible_cached_is_coherent {
                                let range = vk::MappedMemoryRange::default()
                                    .memory(vk_memory)
                                    .offset(map_off)
                                    .size(inv_sz);
                                let _ = self.device.invalidate_mapped_memory_ranges(&[range]);
                            }
                            core::ptr::copy_nonoverlapping(
                                ptr.cast::<u8>().add(rel_off),
                                dst,
                                byte_len,
                            );
                            out.set_len(8 + byte_len);
                            self.device.unmap_memory(vk_memory);
                        }
                        Err(e) => {
                            return DispatchOutcome::err_reply(
                                e.as_raw(),
                                HeliosErrorCode::InternalError,
                                format!("vkMapMemory failed: {e:?}"),
                            );
                        }
                    }
                }
            }
        }
        DispatchOutcome::ok_reply(out)
    }

    /// Sanitizes guest `sharing_mode` + `queue_family_indices`: only uses `SHARING_MODE_CONCURRENT`
    /// when at least 2 distinct valid host queue family indices are provided; otherwise forces
    /// `SHARING_MODE_EXCLUSIVE` (`VUID-VkBufferCreateInfo-sharingMode-00914`,
    /// `VUID-VkImageCreateInfo-sharingMode-00942`).
    pub(super) fn sanitize_sharing_mode(
        &self,
        sharing_mode: u32,
        raw_qfis: &[u32],
    ) -> (vk::SharingMode, Vec<u32>) {
        if sharing_mode == vk::SharingMode::CONCURRENT.as_raw() as u32 {
            let mut unique: Vec<u32> = Vec::with_capacity(raw_qfis.len().min(16));
            for &q in raw_qfis {
                if self
                    .caps
                    .queue_families
                    .get(q as usize)
                    .is_some_and(|qf| qf.queue_count > 0)
                    && !unique.contains(&q)
                {
                    unique.push(q);
                }
            }
            if unique.len() >= 2 {
                return (vk::SharingMode::CONCURRENT, unique);
            }
        }
        (vk::SharingMode::EXCLUSIVE, Vec::new())
    }
}
