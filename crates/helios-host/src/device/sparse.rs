//! Sparse/tiled resource memory requirement queries and `vkQueueBindSparse` execution (`0x0204..=0x0206`).

use super::*;

fn to_sparse_fmt_desc(p: vk::SparseImageFormatProperties) -> SparseImageFormatPropsDesc {
    SparseImageFormatPropsDesc {
        aspect_mask: p.aspect_mask.as_raw(),
        image_granularity: [
            p.image_granularity.width,
            p.image_granularity.height,
            p.image_granularity.depth,
        ],
        flags: p.flags.as_raw(),
    }
}

fn to_sparse_mem_req_desc(r: vk::SparseImageMemoryRequirements) -> SparseImageMemReqDesc {
    SparseImageMemReqDesc {
        format_properties: to_sparse_fmt_desc(r.format_properties),
        image_mip_tail_first_lod: r.image_mip_tail_first_lod,
        image_mip_tail_size: r.image_mip_tail_size,
        image_mip_tail_offset: r.image_mip_tail_offset,
        image_mip_tail_stride: r.image_mip_tail_stride,
    }
}

impl VmVkDevice {
    pub(crate) fn handle_get_image_sparse_mem_reqs(
        &self,
        req: GetImageSparseMemReqsReq,
    ) -> DispatchOutcome {
        let Ok(img) = self.images.get(req.image_handle) else {
            return DispatchOutcome::err_reply(
                vk::Result::ERROR_INITIALIZATION_FAILED.as_raw(),
                HeliosErrorCode::InvalidHandle,
                "unknown image handle for GetImageSparseMemoryRequirements",
            );
        };
        // SAFETY: `img.vk_image` belongs to `self.device`.
        let raw = unsafe {
            self.device
                .get_image_sparse_memory_requirements(img.vk_image)
        };
        let resp = GetImageSparseMemReqsResp {
            requirements: raw.into_iter().map(to_sparse_mem_req_desc).collect(),
        };
        let mut w = BinWriter::new();
        let _ = resp.encode(&mut w);
        DispatchOutcome::ok_reply(w.into_vec())
    }

    pub(crate) fn handle_get_device_image_sparse_mem_reqs(
        &self,
        req: GetDeviceImageSparseMemReqsReq,
    ) -> DispatchOutcome {
        let (sharing_mode, qfis) =
            self.sanitize_sharing_mode(req.image.sharing_mode, &req.image.queue_family_indices);
        let view_formats: Vec<vk::Format> = req
            .image
            .view_formats
            .iter()
            .map(|&f| vk::Format::from_raw(f))
            .collect();
        let mut fmt_list_ci = vk::ImageFormatListCreateInfo::default().view_formats(&view_formats);
        let mut stencil_usage_ci = vk::ImageStencilUsageCreateInfo::default()
            .stencil_usage(vk::ImageUsageFlags::from_raw(req.image.stencil_usage));
        let mut ici = vk::ImageCreateInfo::default()
            .flags(vk::ImageCreateFlags::from_raw(req.image.flags))
            .image_type(vk::ImageType::from_raw(req.image.image_type))
            .format(vk::Format::from_raw(req.image.format))
            .extent(vk::Extent3D {
                width: req.image.width.max(1),
                height: req.image.height.max(1),
                depth: req.image.depth.max(1),
            })
            .mip_levels(req.image.mip_levels.max(1))
            .array_layers(req.image.array_layers.max(1))
            .samples(vk::SampleCountFlags::from_raw(req.image.samples.max(1)))
            .tiling(vk::ImageTiling::from_raw(req.image.tiling))
            .usage(vk::ImageUsageFlags::from_raw(req.image.usage))
            .sharing_mode(sharing_mode)
            .initial_layout(vk::ImageLayout::from_raw(req.image.initial_layout));
        if sharing_mode == vk::SharingMode::CONCURRENT {
            ici = ici.queue_family_indices(&qfis);
        }
        if !view_formats.is_empty() {
            ici = ici.push_next(&mut fmt_list_ci);
        }
        if req.image.stencil_usage != 0 {
            ici = ici.push_next(&mut stencil_usage_ci);
        }

        let requirements = if self.supports_1_3 {
            let info = vk::DeviceImageMemoryRequirements::default().create_info(&ici);
            // SAFETY: `info` borrows valid stack `ici` and Vulkan 1.3 is active.
            let len = unsafe {
                self.device
                    .get_device_image_sparse_memory_requirements_len(&info)
            };
            let mut raw = vec![vk::SparseImageMemoryRequirements2::default(); len];
            if !raw.is_empty() {
                // SAFETY: `raw` is properly sized with valid `sType` headers.
                unsafe {
                    self.device
                        .get_device_image_sparse_memory_requirements(&info, &mut raw);
                }
            }
            raw.into_iter()
                .map(|r| to_sparse_mem_req_desc(r.memory_requirements))
                .collect()
        } else {
            // SAFETY: Temporary image creation fallback on Vulkan < 1.3.
            match unsafe { self.device.create_image(&ici, None) } {
                Ok(tmp) => {
                    let raw = unsafe { self.device.get_image_sparse_memory_requirements(tmp) };
                    unsafe {
                        self.device.destroy_image(tmp, None);
                    }
                    raw.into_iter().map(to_sparse_mem_req_desc).collect()
                }
                Err(_) => Vec::new(),
            }
        };

        let resp = GetImageSparseMemReqsResp { requirements };
        let mut w = BinWriter::new();
        let _ = resp.encode(&mut w);
        DispatchOutcome::ok_reply(w.into_vec())
    }

    pub(crate) fn handle_queue_bind_sparse(
        &mut self,
        req: QueueBindSparseReq,
        wants_reply: bool,
        seq_id: u64,
        queue_id: u16,
        status_block: Option<StatusBlockRef<'_>>,
    ) -> DispatchOutcome {
        if self.caps.supported_features10.sparse_binding == 0 {
            return self.fail_or_poison(
                wants_reply,
                seq_id,
                queue_id,
                op::OP_VK_QUEUE_BIND_SPARSE,
                HeliosHandle::NULL,
                vk::Result::ERROR_FEATURE_NOT_PRESENT.as_raw(),
                HeliosErrorCode::UnsupportedFeature,
                "sparseBinding is not supported by host GPU",
                status_block,
            );
        }

        // Resolve a queue supporting SPARSE_BINDING (prefer requested queue if valid).
        let qkey = {
            let requested = self.resolve_queue_key(req.queue_family_index, req.queue_index);
            let req_supports_sparse = self
                .caps
                .queue_families
                .get(requested.0 as usize)
                .is_some_and(|qf| qf.queue_flags.contains(vk::QueueFlags::SPARSE_BINDING));
            if req_supports_sparse {
                requested
            } else {
                self.queues
                    .keys()
                    .copied()
                    .find(|&(qfi, _)| {
                        self.caps
                            .queue_families
                            .get(qfi as usize)
                            .is_some_and(|qf| {
                                qf.queue_flags.contains(vk::QueueFlags::SPARSE_BINDING)
                            })
                    })
                    .unwrap_or(requested)
            }
        };

        let resolve_sparse_mem = |mem_handle: HeliosHandle,
                                  mem_offset: u64|
         -> Result<(vk::DeviceMemory, u64), i32> {
            if mem_handle.is_null() {
                return Ok((vk::DeviceMemory::null(), 0));
            }
            match self.memories.get(mem_handle) {
                Ok(MemoryBacking::HostAllocated { vk_memory, .. }) => Ok((*vk_memory, mem_offset)),
                Ok(MemoryBacking::CoherentShm {
                    super_slab_id,
                    slab_offset,
                    ..
                }) => {
                    if let Some(slab) = self
                        .coherent_shm
                        .as_ref()
                        .and_then(|c| c.get_slab(*super_slab_id))
                    {
                        Ok((slab.vk_memory, slab_offset.saturating_add(mem_offset)))
                    } else {
                        Err(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY.as_raw())
                    }
                }
                Err(e) => Err(e.vk_result()),
            }
        };

        let (vk_fence, fence_slot) = if !req.fence_handle.is_null() {
            match self.fences.get_mut(req.fence_handle) {
                Ok(f) => {
                    f.pending_epoch = req.fence_signal_epoch;
                    (f.vk_fence, f.sync_slot_idx)
                }
                Err(_) => (vk::Fence::null(), None),
            }
        } else {
            (vk::Fence::null(), None)
        };

        // Pre-build owned storage for every batch so all pointers stay valid across `queue_bind_sparse`.
        struct OwnedBatch {
            wait_sems: Vec<vk::Semaphore>,
            wait_vals: Vec<u64>,
            signal_sems: Vec<vk::Semaphore>,
            signal_vals: Vec<u64>,
            has_timeline: bool,
            buf_handles: Vec<vk::Buffer>,
            buf_binds: Vec<Vec<vk::SparseMemoryBind>>,
            img_opaque_handles: Vec<vk::Image>,
            img_opaque_binds: Vec<Vec<vk::SparseMemoryBind>>,
            img_handles: Vec<vk::Image>,
            img_binds: Vec<Vec<vk::SparseImageMemoryBind>>,
        }

        let mut owned_batches: Vec<OwnedBatch> = Vec::with_capacity(req.batches.len().max(1));
        let mut timeline_updates: Vec<(u16, u64)> = Vec::new();

        for batch in &req.batches {
            let mut ob = OwnedBatch {
                wait_sems: Vec::with_capacity(batch.wait_semaphores.len()),
                wait_vals: Vec::with_capacity(batch.wait_semaphores.len()),
                signal_sems: Vec::with_capacity(batch.signal_semaphores.len() + 1),
                signal_vals: Vec::with_capacity(batch.signal_semaphores.len() + 1),
                has_timeline: false,
                buf_handles: Vec::with_capacity(batch.buffer_binds.len()),
                buf_binds: Vec::with_capacity(batch.buffer_binds.len()),
                img_opaque_handles: Vec::with_capacity(batch.image_opaque_binds.len()),
                img_opaque_binds: Vec::with_capacity(batch.image_opaque_binds.len()),
                img_handles: Vec::with_capacity(batch.image_binds.len()),
                img_binds: Vec::with_capacity(batch.image_binds.len()),
            };
            for ws in &batch.wait_semaphores {
                if let Ok(sem) = self.semaphores.get(ws.semaphore_handle) {
                    ob.wait_sems.push(sem.vk_semaphore);
                    ob.wait_vals
                        .push(if sem.is_timeline { ws.value } else { 0 });
                    if sem.is_timeline {
                        ob.has_timeline = true;
                    }
                }
            }
            for ss in &batch.signal_semaphores {
                if let Ok(sem) = self.semaphores.get(ss.semaphore_handle) {
                    ob.signal_sems.push(sem.vk_semaphore);
                    ob.signal_vals
                        .push(if sem.is_timeline { ss.value } else { 0 });
                    if sem.is_timeline {
                        ob.has_timeline = true;
                        if let Some(slot) = sem.sync_slot_idx {
                            timeline_updates.push((slot, ss.value));
                        }
                    }
                }
            }
            for bb in &batch.buffer_binds {
                let Some(vk_buf) = self.buffers.get(bb.buffer).ok().and_then(|b| b.vk_buffer)
                else {
                    continue;
                };
                let mut binds = Vec::with_capacity(bb.binds.len());
                for m in &bb.binds {
                    if let Ok((vk_mem, off)) = resolve_sparse_mem(m.memory, m.memory_offset) {
                        binds.push(vk::SparseMemoryBind {
                            resource_offset: m.resource_offset,
                            size: m.size,
                            memory: vk_mem,
                            memory_offset: off,
                            flags: vk::SparseMemoryBindFlags::from_raw(m.flags),
                        });
                    }
                }
                if !binds.is_empty() {
                    ob.buf_handles.push(vk_buf);
                    ob.buf_binds.push(binds);
                }
            }
            for io in &batch.image_opaque_binds {
                let Ok(img) = self.images.get(io.image) else {
                    continue;
                };
                let mut binds = Vec::with_capacity(io.binds.len());
                for m in &io.binds {
                    if let Ok((vk_mem, off)) = resolve_sparse_mem(m.memory, m.memory_offset) {
                        binds.push(vk::SparseMemoryBind {
                            resource_offset: m.resource_offset,
                            size: m.size,
                            memory: vk_mem,
                            memory_offset: off,
                            flags: vk::SparseMemoryBindFlags::from_raw(m.flags),
                        });
                    }
                }
                if !binds.is_empty() {
                    ob.img_opaque_handles.push(img.vk_image);
                    ob.img_opaque_binds.push(binds);
                }
            }
            for ib in &batch.image_binds {
                let Ok(img) = self.images.get(ib.image) else {
                    continue;
                };
                let mut binds = Vec::with_capacity(ib.binds.len());
                for m in &ib.binds {
                    if let Ok((vk_mem, off)) = resolve_sparse_mem(m.memory, m.memory_offset) {
                        binds.push(vk::SparseImageMemoryBind {
                            subresource: vk::ImageSubresource {
                                aspect_mask: vk::ImageAspectFlags::from_raw(m.aspect_mask),
                                mip_level: m.mip_level,
                                array_layer: m.array_layer,
                            },
                            offset: vk::Offset3D {
                                x: m.offset[0],
                                y: m.offset[1],
                                z: m.offset[2],
                            },
                            extent: vk::Extent3D {
                                width: m.extent[0],
                                height: m.extent[1],
                                depth: m.extent[2],
                            },
                            memory: vk_mem,
                            memory_offset: off,
                            flags: vk::SparseMemoryBindFlags::from_raw(m.flags),
                        });
                    }
                }
                if !binds.is_empty() {
                    ob.img_handles.push(img.vk_image);
                    ob.img_binds.push(binds);
                }
            }
            owned_batches.push(ob);
        }

        // Attach queue's internal timeline recycle semaphore to the final batch so `RetirePoller`
        // reliably mirrors fence_epoch and timeline semaphore updates into `HostStatusBlock`.
        let qs = self.queues.get_mut(&qkey).expect("queue exists");
        let queue = qs.queue;
        let recycle_sem = qs.recycle_sem;
        let retire_val = if self.supports_timeline_sem {
            let rv = qs.next_retire_val;
            qs.next_retire_val = qs.next_retire_val.wrapping_add(1).max(1);
            if owned_batches.is_empty() {
                owned_batches.push(OwnedBatch {
                    wait_sems: Vec::new(),
                    wait_vals: Vec::new(),
                    signal_sems: vec![recycle_sem],
                    signal_vals: vec![rv],
                    has_timeline: true,
                    buf_handles: Vec::new(),
                    buf_binds: Vec::new(),
                    img_opaque_handles: Vec::new(),
                    img_opaque_binds: Vec::new(),
                    img_handles: Vec::new(),
                    img_binds: Vec::new(),
                });
            } else if let Some(last) = owned_batches.last_mut() {
                last.signal_sems.push(recycle_sem);
                last.signal_vals.push(rv);
                last.has_timeline = true;
            }
            Some(rv)
        } else {
            None
        };

        let mut buf_infos_per_batch: Vec<Vec<vk::SparseBufferMemoryBindInfo<'_>>> =
            Vec::with_capacity(owned_batches.len());
        let mut opaque_infos_per_batch: Vec<Vec<vk::SparseImageOpaqueMemoryBindInfo<'_>>> =
            Vec::with_capacity(owned_batches.len());
        let mut img_infos_per_batch: Vec<Vec<vk::SparseImageMemoryBindInfo<'_>>> =
            Vec::with_capacity(owned_batches.len());
        let mut timeline_infos: Vec<Option<vk::TimelineSemaphoreSubmitInfo<'_>>> =
            Vec::with_capacity(owned_batches.len());

        for ob in &owned_batches {
            buf_infos_per_batch.push(
                ob.buf_handles
                    .iter()
                    .zip(ob.buf_binds.iter())
                    .map(|(&buf, binds)| {
                        vk::SparseBufferMemoryBindInfo::default()
                            .buffer(buf)
                            .binds(binds)
                    })
                    .collect(),
            );
            opaque_infos_per_batch.push(
                ob.img_opaque_handles
                    .iter()
                    .zip(ob.img_opaque_binds.iter())
                    .map(|(&img, binds)| {
                        vk::SparseImageOpaqueMemoryBindInfo::default()
                            .image(img)
                            .binds(binds)
                    })
                    .collect(),
            );
            img_infos_per_batch.push(
                ob.img_handles
                    .iter()
                    .zip(ob.img_binds.iter())
                    .map(|(&img, binds)| {
                        vk::SparseImageMemoryBindInfo::default()
                            .image(img)
                            .binds(binds)
                    })
                    .collect(),
            );
            timeline_infos.push(if ob.has_timeline {
                Some(
                    vk::TimelineSemaphoreSubmitInfo::default()
                        .wait_semaphore_values(&ob.wait_vals)
                        .signal_semaphore_values(&ob.signal_vals),
                )
            } else {
                None
            });
        }

        let mut bind_infos: Vec<vk::BindSparseInfo<'_>> = Vec::with_capacity(owned_batches.len());
        for (i, (ob, tl_opt)) in owned_batches
            .iter()
            .zip(timeline_infos.iter_mut())
            .enumerate()
        {
            let mut bi = vk::BindSparseInfo::default()
                .wait_semaphores(&ob.wait_sems)
                .signal_semaphores(&ob.signal_sems)
                .buffer_binds(&buf_infos_per_batch[i])
                .image_opaque_binds(&opaque_infos_per_batch[i])
                .image_binds(&img_infos_per_batch[i]);
            if let Some(tl) = tl_opt.as_mut() {
                bi = bi.push_next(tl);
            }
            bind_infos.push(bi);
        }

        // SAFETY: All handles and slices live on the stack for the duration of `queue_bind_sparse`.
        let res = unsafe { self.device.queue_bind_sparse(queue, &bind_infos, vk_fence) };
        match res {
            Ok(()) => {
                if let (Some(rv), Some(poller)) = (retire_val, self.retire_poller.as_ref()) {
                    let fence_slot_entry = fence_slot.map(|s| (s, req.fence_signal_epoch));
                    if fence_slot_entry.is_some() || !timeline_updates.is_empty() {
                        poller.enqueue(PendingRetire {
                            recycle_sem,
                            retire_val: rv,
                            fence_slot: fence_slot_entry,
                            timeline_updates,
                            ts_query: None,
                            provisional_ns: 0,
                        });
                    }
                } else if vk_fence != vk::Fence::null() {
                    if let (Some(slot), Some(sb)) = (fence_slot, status_block) {
                        if unsafe {
                            self.device
                                .wait_for_fences(&[vk_fence], true, 1_000_000_000)
                        }
                        .is_ok()
                        {
                            sb.write_sync_slot(slot, req.fence_signal_epoch);
                        }
                    }
                }
                self.ok_if_sync(wants_reply)
            }
            Err(vk::Result::ERROR_DEVICE_LOST) => {
                let evt = self.mark_device_lost(
                    seq_id,
                    queue_id,
                    op::OP_VK_QUEUE_BIND_SPARSE,
                    status_block,
                );
                let mut out = if wants_reply {
                    DispatchOutcome::err_reply(
                        vk::Result::ERROR_DEVICE_LOST.as_raw(),
                        HeliosErrorCode::DeviceLost,
                        "VK_ERROR_DEVICE_LOST in vkQueueBindSparse",
                    )
                } else {
                    DispatchOutcome::none()
                };
                out.async_event = Some(evt);
                out
            }
            Err(e) => self.fail_or_poison(
                wants_reply,
                seq_id,
                queue_id,
                op::OP_VK_QUEUE_BIND_SPARSE,
                req.fence_handle,
                e.as_raw(),
                HeliosErrorCode::InternalError,
                format!("vkQueueBindSparse failed: {e:?}"),
                status_block,
            ),
        }
    }
}
