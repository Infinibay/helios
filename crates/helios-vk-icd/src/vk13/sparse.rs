//! Sparse / tiled resource memory requirement queries and `vkQueueBindSparse` (`0x0204..=0x0206`).

use super::*;

fn decode_sparse_reqs(bytes: &[u8]) -> Vec<vk::SparseImageMemoryRequirements> {
    let Ok(resp) = GetImageSparseMemReqsResp::decode(&mut BinReader::new(bytes)) else {
        return Vec::new();
    };
    resp.requirements
        .into_iter()
        .map(|r| vk::SparseImageMemoryRequirements {
            format_properties: vk::SparseImageFormatProperties {
                aspect_mask: vk::ImageAspectFlags::from_raw(r.format_properties.aspect_mask),
                image_granularity: vk::Extent3D {
                    width: r.format_properties.image_granularity[0],
                    height: r.format_properties.image_granularity[1],
                    depth: r.format_properties.image_granularity[2],
                },
                flags: vk::SparseImageFormatFlags::from_raw(r.format_properties.flags),
            },
            image_mip_tail_first_lod: r.image_mip_tail_first_lod,
            image_mip_tail_size: r.image_mip_tail_size,
            image_mip_tail_offset: r.image_mip_tail_offset,
            image_mip_tail_stride: r.image_mip_tail_stride,
        })
        .collect()
}

fn query_image_sparse_reqs(
    dev: &crate::IcdDeviceInner,
    image: vk::Image,
) -> Vec<vk::SparseImageMemoryRequirements> {
    let img_h = HeliosHandle(image.as_raw());
    if let Some(cached) = dev
        .image_sparse_reqs_cache
        .lock()
        .get(&img_h.raw())
        .cloned()
    {
        return cached;
    }
    let q = dev.transport.select_thread_queue();
    ensure_deps_on_queue(dev, q, &[img_h]);
    let mut w = BinWriter::with_capacity(16);
    GetImageSparseMemReqsReq {
        image_handle: img_h,
    }
    .encode(&mut w);
    match dev.transport.call_sync_on_queue(
        q,
        OP_VK_GET_IMAGE_SPARSE_MEM_REQS,
        0,
        dev.context_id,
        w.as_slice(),
    ) {
        Ok((_, bytes)) => {
            let items = decode_sparse_reqs(&bytes);
            let mut cache = dev.image_sparse_reqs_cache.lock();
            if cache.len() < 4096 {
                cache.insert(img_h.raw(), items.clone());
            }
            items
        }
        Err(_) => Vec::new(),
    }
}

pub(crate) unsafe extern "system" fn vk_get_image_sparse_memory_requirements(
    device: vk::Device,
    image: vk::Image,
    p_sparse_memory_requirement_count: *mut u32,
    p_sparse_memory_requirements: *mut vk::SparseImageMemoryRequirements,
) {
    ffi_guard((), || {
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return;
        };
        if p_sparse_memory_requirement_count.is_null() {
            return;
        }
        let items = query_image_sparse_reqs(&dev, image);
        // SAFETY: Output pointers validated by `enumerate_slice`.
        let _ = unsafe {
            crate::wsi::enumerate_slice(
                &items,
                p_sparse_memory_requirement_count,
                p_sparse_memory_requirements,
            )
        };
    });
}

pub(crate) unsafe extern "system" fn vk_get_image_sparse_memory_requirements2(
    device: vk::Device,
    p_info: *const vk::ImageSparseMemoryRequirementsInfo2<'_>,
    p_sparse_memory_requirement_count: *mut u32,
    p_sparse_memory_requirements: *mut vk::SparseImageMemoryRequirements2<'_>,
) {
    ffi_guard((), || {
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return;
        };
        if p_info.is_null() || p_sparse_memory_requirement_count.is_null() {
            return;
        }
        // SAFETY: `p_info` checked non-null above.
        let info = unsafe { &*p_info };
        let items = query_image_sparse_reqs(&dev, info.image);
        if p_sparse_memory_requirements.is_null() {
            unsafe {
                *p_sparse_memory_requirement_count = items.len() as u32;
            }
            return;
        }
        let cap = unsafe { *p_sparse_memory_requirement_count } as usize;
        let n = cap.min(items.len());
        for (i, item) in items.iter().take(n).enumerate() {
            unsafe {
                (*p_sparse_memory_requirements.add(i)).memory_requirements = *item;
            }
        }
        unsafe {
            *p_sparse_memory_requirement_count = n as u32;
        }
    });
}

pub(crate) unsafe extern "system" fn vk_get_device_image_sparse_memory_requirements(
    device: vk::Device,
    p_info: *const vk::DeviceImageMemoryRequirements<'_>,
    p_sparse_memory_requirement_count: *mut u32,
    p_sparse_memory_requirements: *mut vk::SparseImageMemoryRequirements2<'_>,
) {
    ffi_guard((), || {
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return;
        };
        if p_info.is_null() || p_sparse_memory_requirement_count.is_null() {
            return;
        }
        // SAFETY: `p_info` checked non-null above.
        let info = unsafe { &*p_info };
        if info.p_create_info.is_null() {
            unsafe {
                *p_sparse_memory_requirement_count = 0;
            }
            return;
        }
        let ici = unsafe { &*info.p_create_info };
        let img_req = unsafe { crate::build_create_image_req(HeliosHandle::NULL, ici, true) };
        let cache_key = crate::ImageReqCacheKey::from_create_image_req(&img_req);
        let items = if let Some(cached) = dev
            .device_image_sparse_reqs_cache
            .lock()
            .get(&cache_key)
            .cloned()
        {
            cached
        } else {
            let q = dev.transport.select_thread_queue();
            let req = GetDeviceImageSparseMemReqsReq { image: img_req };
            let mut w = BinWriter::with_capacity(80);
            req.encode(&mut w);
            match dev.transport.call_sync_on_queue(
                q,
                OP_VK_GET_DEVICE_IMAGE_SPARSE_MEM_REQS,
                0,
                dev.context_id,
                w.as_slice(),
            ) {
                Ok((_, bytes)) => {
                    let decoded = decode_sparse_reqs(&bytes);
                    let mut cache = dev.device_image_sparse_reqs_cache.lock();
                    if cache.len() < 2048 {
                        cache.insert(cache_key, decoded.clone());
                    }
                    decoded
                }
                Err(_) => Vec::new(),
            }
        };
        if p_sparse_memory_requirements.is_null() {
            unsafe {
                *p_sparse_memory_requirement_count = items.len() as u32;
            }
            return;
        }
        let cap = unsafe { *p_sparse_memory_requirement_count } as usize;
        let n = cap.min(items.len());
        for (i, item) in items.iter().take(n).enumerate() {
            unsafe {
                (*p_sparse_memory_requirements.add(i)).memory_requirements = *item;
            }
        }
        unsafe {
            *p_sparse_memory_requirement_count = n as u32;
        }
    });
}

fn encode_sparse_mem_bind(b: &vk::SparseMemoryBind) -> SparseMemoryBindDesc {
    SparseMemoryBindDesc {
        resource_offset: b.resource_offset,
        size: b.size,
        memory: HeliosHandle(b.memory.as_raw()),
        memory_offset: b.memory_offset,
        flags: b.flags.as_raw(),
    }
}

pub(crate) unsafe extern "system" fn vk_queue_bind_sparse(
    queue: vk::Queue,
    bind_info_count: u32,
    p_bind_info: *const vk::BindSparseInfo<'_>,
    fence: vk::Fence,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_DEVICE_LOST, || {
        // SAFETY: `queue` is a valid dispatchable `IcdQueue`.
        let Some((dev, qf, qi)) = (unsafe { crate::queue_ref_from_vk(queue) }) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        if dev.transport.is_device_lost() {
            return vk::Result::ERROR_DEVICE_LOST;
        }
        if bind_info_count > 0 && p_bind_info.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        if bind_info_count == 0 && fence == vk::Fence::null() {
            return vk::Result::SUCCESS;
        }

        let mut batches = Vec::with_capacity(bind_info_count as usize);
        let mut deps = Vec::new();
        let mut signal_sem_handles = Vec::new();

        if bind_info_count > 0 {
            // SAFETY: Caller supplies `bind_info_count` entries.
            let infos = unsafe { slice::from_raw_parts(p_bind_info, bind_info_count as usize) };
            for bi in infos {
                let (wait_vals, sig_vals): (&[u64], &[u64]) = unsafe {
                    find_pnext_const::<vk::TimelineSemaphoreSubmitInfo<'_>>(
                        bi.p_next,
                        vk::StructureType::TIMELINE_SEMAPHORE_SUBMIT_INFO,
                    )
                    .map(|tl| {
                        let wv = if tl.wait_semaphore_value_count > 0
                            && !tl.p_wait_semaphore_values.is_null()
                        {
                            slice::from_raw_parts(
                                tl.p_wait_semaphore_values,
                                tl.wait_semaphore_value_count as usize,
                            )
                        } else {
                            &[]
                        };
                        let sv = if tl.signal_semaphore_value_count > 0
                            && !tl.p_signal_semaphore_values.is_null()
                        {
                            slice::from_raw_parts(
                                tl.p_signal_semaphore_values,
                                tl.signal_semaphore_value_count as usize,
                            )
                        } else {
                            &[]
                        };
                        (wv, sv)
                    })
                    .unwrap_or((&[], &[]))
                };

                let mut wait_semaphores = Vec::new();
                if bi.wait_semaphore_count > 0 && !bi.p_wait_semaphores.is_null() {
                    let sems = unsafe {
                        slice::from_raw_parts(
                            bi.p_wait_semaphores,
                            bi.wait_semaphore_count as usize,
                        )
                    };
                    let h = dev.handles.lock();
                    for (i, &s) in sems.iter().enumerate() {
                        let sh = h.resolve_semaphore_host_handle(HeliosHandle(s.as_raw()));
                        deps.push(sh);
                        wait_semaphores.push(SemaphoreSubmitDesc {
                            semaphore_handle: sh,
                            value: wait_vals.get(i).copied().unwrap_or(0),
                            stage_mask: 0,
                        });
                    }
                }

                let mut signal_semaphores = Vec::new();
                if bi.signal_semaphore_count > 0 && !bi.p_signal_semaphores.is_null() {
                    let sems = unsafe {
                        slice::from_raw_parts(
                            bi.p_signal_semaphores,
                            bi.signal_semaphore_count as usize,
                        )
                    };
                    let h = dev.handles.lock();
                    for (i, &s) in sems.iter().enumerate() {
                        let sh = h.resolve_semaphore_host_handle(HeliosHandle(s.as_raw()));
                        deps.push(sh);
                        signal_sem_handles.push(sh);
                        signal_semaphores.push(SemaphoreSubmitDesc {
                            semaphore_handle: sh,
                            value: sig_vals.get(i).copied().unwrap_or(0),
                            stage_mask: 0,
                        });
                    }
                }

                let mut buffer_binds = Vec::new();
                if bi.buffer_bind_count > 0 && !bi.p_buffer_binds.is_null() {
                    let bbs = unsafe {
                        slice::from_raw_parts(bi.p_buffer_binds, bi.buffer_bind_count as usize)
                    };
                    for bb in bbs {
                        let bh = HeliosHandle(bb.buffer.as_raw());
                        deps.push(bh);
                        let binds = if bb.bind_count > 0 && !bb.p_binds.is_null() {
                            unsafe { slice::from_raw_parts(bb.p_binds, bb.bind_count as usize) }
                                .iter()
                                .map(|b| {
                                    let d = encode_sparse_mem_bind(b);
                                    if !d.memory.is_null() {
                                        deps.push(d.memory);
                                    }
                                    d
                                })
                                .collect()
                        } else {
                            Vec::new()
                        };
                        buffer_binds.push(SparseBufferMemoryBindInfoDesc { buffer: bh, binds });
                    }
                }

                let mut image_opaque_binds = Vec::new();
                if bi.image_opaque_bind_count > 0 && !bi.p_image_opaque_binds.is_null() {
                    let iobs = unsafe {
                        slice::from_raw_parts(
                            bi.p_image_opaque_binds,
                            bi.image_opaque_bind_count as usize,
                        )
                    };
                    for iob in iobs {
                        let ih = HeliosHandle(iob.image.as_raw());
                        deps.push(ih);
                        let binds = if iob.bind_count > 0 && !iob.p_binds.is_null() {
                            unsafe { slice::from_raw_parts(iob.p_binds, iob.bind_count as usize) }
                                .iter()
                                .map(|b| {
                                    let d = encode_sparse_mem_bind(b);
                                    if !d.memory.is_null() {
                                        deps.push(d.memory);
                                    }
                                    d
                                })
                                .collect()
                        } else {
                            Vec::new()
                        };
                        image_opaque_binds
                            .push(SparseImageOpaqueMemoryBindInfoDesc { image: ih, binds });
                    }
                }

                let mut image_binds = Vec::new();
                if bi.image_bind_count > 0 && !bi.p_image_binds.is_null() {
                    let ibs = unsafe {
                        slice::from_raw_parts(bi.p_image_binds, bi.image_bind_count as usize)
                    };
                    for ib in ibs {
                        let ih = HeliosHandle(ib.image.as_raw());
                        deps.push(ih);
                        let binds = if ib.bind_count > 0 && !ib.p_binds.is_null() {
                            unsafe { slice::from_raw_parts(ib.p_binds, ib.bind_count as usize) }
                                .iter()
                                .map(|b| {
                                    let mh = HeliosHandle(b.memory.as_raw());
                                    if !mh.is_null() {
                                        deps.push(mh);
                                    }
                                    SparseImageMemoryBindDesc {
                                        aspect_mask: b.subresource.aspect_mask.as_raw(),
                                        mip_level: b.subresource.mip_level,
                                        array_layer: b.subresource.array_layer,
                                        offset: [b.offset.x, b.offset.y, b.offset.z],
                                        extent: [b.extent.width, b.extent.height, b.extent.depth],
                                        memory: mh,
                                        memory_offset: b.memory_offset,
                                        flags: b.flags.as_raw(),
                                    }
                                })
                                .collect()
                        } else {
                            Vec::new()
                        };
                        image_binds.push(SparseImageMemoryBindInfoDesc { image: ih, binds });
                    }
                }

                batches.push(BindSparseBatchDesc {
                    wait_semaphores,
                    signal_semaphores,
                    buffer_binds,
                    image_opaque_binds,
                    image_binds,
                });
            }
        }

        let fence_h = HeliosHandle(fence.as_raw());
        if !fence_h.is_null() {
            deps.push(fence_h);
        }

        let q = dev.transport.select_thread_queue();
        dev.transport.barrier_all_queues_on(q, dev.context_id);
        ensure_deps_on_queue(&dev, q, &deps);

        let fence_signal_epoch = if !fence_h.is_null() {
            dev.handles
                .lock()
                .fences
                .get(&fence_h.raw())
                .map(|f| f.expected_epoch)
                .unwrap_or(1)
        } else {
            0
        };

        let req = QueueBindSparseReq {
            queue_family_index: qf,
            queue_index: qi,
            fence_handle: fence_h,
            fence_signal_epoch,
            batches,
        };
        let mut w = BinWriter::with_capacity(256);
        if req.encode(&mut w).is_err() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        match dev.transport.call_sync_on_queue(
            q,
            OP_VK_QUEUE_BIND_SPARSE,
            0,
            dev.context_id,
            w.as_slice(),
        ) {
            Ok((_, bytes)) => {
                let vr = VkResultResp::decode(&mut BinReader::new(&bytes))
                    .map(|r| vk::Result::from_raw(r.vk_result))
                    .unwrap_or(vk::Result::ERROR_DEVICE_LOST);
                if vr == vk::Result::SUCCESS {
                    let mut h = dev.handles.lock();
                    let seq = dev.transport.consumed_cmd_seq(q);
                    if !fence_h.is_null() {
                        h.stamp_origin(fence_h, q, seq);
                    }
                    for sh in signal_sem_handles {
                        h.stamp_origin(sh, q, seq);
                    }
                }
                vr
            }
            Err(_) => vk::Result::ERROR_DEVICE_LOST,
        }
    })
}
