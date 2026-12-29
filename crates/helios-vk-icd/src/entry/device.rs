//! Logical `VkDevice` creation/destruction and `VkQueue` retrieval entrypoints.

use crate::*;

// ---------------------------------------------------------------------------
// Logical Device & Queue Entrypoints
// ---------------------------------------------------------------------------

pub(crate) unsafe extern "system" fn vk_create_device(
    physical_device: vk::PhysicalDevice,
    p_create_info: *const vk::DeviceCreateInfo<'_>,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
    p_device: *mut vk::Device,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_INITIALIZATION_FAILED, || {
        let raw = physical_device.as_raw() as usize as *const IcdPhysicalDevice;
        if raw.is_null() || p_create_info.is_null() || p_device.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        // SAFETY: All pointers verified non-null above.
        let pd = unsafe { &*raw };
        let ci = unsafe { &*p_create_info };

        let mut enabled_extensions = Vec::new();
        if ci.enabled_extension_count > 0 && !ci.pp_enabled_extension_names.is_null() {
            // SAFETY: Caller supplies `enabled_extension_count` valid C strings.
            let slice_ptrs = unsafe {
                slice::from_raw_parts(
                    ci.pp_enabled_extension_names,
                    ci.enabled_extension_count as usize,
                )
            };
            for &p in slice_ptrs {
                let name = unsafe { cstr_to_string(p, "") };
                // Client-emulated Win32 external semaphore extension is handled inside the ICD.
                if name != "VK_KHR_external_semaphore_win32" {
                    enabled_extensions.push(name);
                }
            }
        }

        let mut queue_families = Vec::new();
        if ci.queue_create_info_count > 0 && !ci.p_queue_create_infos.is_null() {
            // SAFETY: Caller supplies `queue_create_info_count` queue create infos.
            let qcis = unsafe {
                slice::from_raw_parts(ci.p_queue_create_infos, ci.queue_create_info_count as usize)
            };
            for qci in qcis {
                queue_families.push((qci.queue_family_index, qci.queue_count));
            }
        }

        let request_bda = enabled_extensions.iter().any(|e| {
            e == "VK_KHR_buffer_device_address"
                || e == "VK_KHR_acceleration_structure"
                || e == "VK_KHR_ray_tracing_pipeline"
                || e == "VK_KHR_ray_query"
        }) || unsafe {
            find_pnext_const::<vk::PhysicalDeviceVulkan12Features<'_>>(
                ci.p_next,
                vk::StructureType::PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
            )
            .is_some_and(|f| f.buffer_device_address != vk::FALSE)
                || find_pnext_const::<vk::PhysicalDeviceBufferDeviceAddressFeatures<'_>>(
                    ci.p_next,
                    vk::StructureType::PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES,
                )
                .is_some_and(|f| f.buffer_device_address != vk::FALSE)
        };
        let Some(device_slot) = try_alloc_device_slot() else {
            return vk::Result::ERROR_TOO_MANY_OBJECTS;
        };
        let device_handle = HeliosHandle::pack(HandleType::Device, device_slot, 1, 0);
        // Pack `(instance_context_id << 8) | device_slot` so every `(VkInstance, VkDevice)` across
        // all concurrent guest processes gets a globally unique host device key in `VmSession`.
        let device_context_id = if pd.context_id != 0 {
            (pd.context_id << 8) | (device_slot as u64)
        } else {
            device_slot as u64
        };

        let req = CreateDeviceReq {
            device_handle,
            physical_device_index: pd.physical_device_index,
            enabled_extensions,
            queue_families,
            request_bda,
        };
        let mut w = BinWriter::with_capacity(256);
        if req.encode(&mut w).is_err() {
            free_device_slot(device_slot);
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        let Ok((_, resp_bytes)) = pd.transport.call_sync_on_queue(
            0,
            OP_VK_CREATE_DEVICE,
            0,
            device_context_id,
            w.as_slice(),
        ) else {
            free_device_slot(device_slot);
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        };
        let mut r = BinReader::new(&resp_bytes);
        let Ok(resp) = CreateDeviceResp::decode(&mut r) else {
            free_device_slot(device_slot);
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        };
        let vk_res = vk::Result::from_raw(resp.vk_result);
        if vk_res != vk::Result::SUCCESS {
            free_device_slot(device_slot);
            return vk_res;
        }

        // If `helios-guest-agent` leased a disjoint super-slab sub-range, preserve the FULL SHM
        // heap base and set `slab_id_base = slab_start` so guest pointers and host `super_slab_id`
        // match 1:1. When the broker supports on-demand 8/16/32 MiB sub-slab chunks (`slab_start
        // == u32::MAX, slab_count == 0`), keep `COHERENT_SHM` enabled with 0 upfront chunks so
        // idle/probe processes consume 0 B and active workloads grow dynamically on demand.
        let (heap_raw_effective, eff_coherent, eff_slab_base, eff_slab_count) = if pd
            .transport
            .supports_ondemand_chunks()
        {
            match pd.transport.coherent_heap_raw() {
                Some((base, len)) if resp.coherent_shm_active && resp.super_slab_size > 0 => {
                    (Some((base, len)), true, 0u16, 0u32)
                }
                _ => (None, false, 0u16, 0u32),
            }
        } else {
            match (
                pd.transport.coherent_heap_raw(),
                pd.transport.leased_slab_range(),
            ) {
                (_, Some((_, 0))) => (None, false, 0u16, 0u32),
                (Some((base, len)), Some((slab_start, leased_cnt))) if resp.super_slab_size > 0 => {
                    let end_off = (slab_start as u64)
                        .saturating_add(leased_cnt as u64)
                        .saturating_mul(resp.super_slab_size);
                    if end_off <= len as u64 {
                        (
                            Some((base, len)),
                            resp.coherent_shm_active,
                            slab_start as u16,
                            leased_cnt,
                        )
                    } else {
                        (None, false, 0u16, 0u32)
                    }
                }
                (heap, None) => (heap, resp.coherent_shm_active, 0u16, resp.super_slab_count),
                _ => (None, false, 0u16, 0u32),
            }
        };

        let shared_pool = if eff_coherent {
            pd.transport.get_or_init_shm_pool(
                resp.super_slab_size,
                eff_slab_base,
                eff_slab_count,
                resp.buffer_req_table.max_coherent_buffer_alignment,
                resp.buffer_req_table.min_memory_map_alignment,
            )
        } else {
            None
        };
        let mem_mgr = GuestMemoryManager::new_with_shared_pool(
            heap_raw_effective,
            pd.snapshot.coherent_shm_memory_type_index,
            shared_pool,
        );

        // Share the process's partitioned `HostStatusBlock::sync_slots` pool across sibling
        // `VkDevice`s in the same process so fences/semaphores never collide on sync slots.
        let handle_table = DeviceHandleTable::new_with_shared_sync_slots(
            device_slot,
            pd.transport.shared_sync_slots(),
        );

        let inner = Arc::new(IcdDeviceInner {
            transport: pd.transport.clone(),
            context_id: device_context_id,
            device_handle,
            snapshot: pd.snapshot.clone(),
            buffer_req_table: resp.buffer_req_table,
            bda_active: resp.bda_active,
            handles: Mutex::new(handle_table),
            memory: Mutex::new(mem_mgr),
            shadow_readback_lock: Mutex::new(()),
            private_data: Mutex::new(HashMap::new()),
            device_image_mem_reqs_cache: Mutex::new(HashMap::new()),
            device_image_sparse_reqs_cache: Mutex::new(HashMap::new()),
            image_sparse_reqs_cache: Mutex::new(HashMap::new()),
            started_at: Instant::now(),
        });

        let dev = Box::new(IcdDevice {
            loader_magic: ICD_LOADER_MAGIC,
            inner,
            queues: Mutex::new(HashMap::new()),
        });
        // SAFETY: `p_device` checked non-null above.
        unsafe {
            *p_device = vk::Device::from_raw(Box::into_raw(dev) as usize as u64);
        }
        vk::Result::SUCCESS
    })
}

pub(crate) unsafe extern "system" fn vk_destroy_device(
    device: vk::Device,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
) {
    ffi_guard((), || {
        let raw = device.as_raw() as usize as *mut IcdDevice;
        if raw.is_null() {
            return;
        }
        // SAFETY: `raw` was allocated via `Box::into_raw` in `vk_create_device`.
        let dev = unsafe { Box::from_raw(raw) };
        // Ensure all prior async commands striped onto sibling queues are consumed before
        // tearing down the logical device on queue 0.
        dev.inner
            .transport
            .barrier_all_queues_on(0, dev.inner.context_id);
        let mut w = BinWriter::with_capacity(16);
        DestroyHandleReq {
            handle: dev.inner.device_handle,
        }
        .encode(&mut w);
        let _ = dev.inner.transport.call_sync_on_queue(
            0,
            OP_VK_DESTROY_DEVICE,
            0,
            dev.inner.context_id,
            w.as_slice(),
        );
        free_device_slot(dev.inner.device_handle.device_slot());
        drop(dev);
    });
}

pub(crate) unsafe extern "system" fn vk_get_device_queue(
    device: vk::Device,
    queue_family_index: u32,
    queue_index: u32,
    p_queue: *mut vk::Queue,
) {
    ffi_guard((), || {
        let raw = device.as_raw() as usize as *const IcdDevice;
        if raw.is_null() || p_queue.is_null() {
            return;
        }
        // SAFETY: `raw` is a valid `IcdDevice`.
        let dev = unsafe { &*raw };
        let mut queues = dev.queues.lock();
        let entry = queues
            .entry((queue_family_index, queue_index))
            .or_insert_with(|| {
                Box::new(IcdQueue {
                    loader_magic: ICD_LOADER_MAGIC,
                    dev: dev.inner.clone(),
                    queue_family_index,
                    queue_index,
                })
            });
        let q_ptr = (&**entry as *const IcdQueue) as usize as u64;
        // SAFETY: `p_queue` checked non-null above.
        unsafe {
            *p_queue = vk::Queue::from_raw(q_ptr);
        }
    });
}

pub(crate) unsafe extern "system" fn vk_get_device_queue2(
    device: vk::Device,
    p_queue_info: *const vk::DeviceQueueInfo2<'_>,
    p_queue: *mut vk::Queue,
) {
    ffi_guard((), || {
        if p_queue_info.is_null() {
            return;
        }
        // SAFETY: `p_queue_info` checked non-null above.
        let qi = unsafe { &*p_queue_info };
        unsafe { vk_get_device_queue(device, qi.queue_family_index, qi.queue_index, p_queue) };
    });
}
