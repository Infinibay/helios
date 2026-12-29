//! WSI swapchain lifecycle, `ReadbackShm`, and zero-copy HPRS present handlers (`0x0801..=0x0805`).

use super::*;

/// Returns `true` when zero-copy HPRS swapchain export should be attempted.
///
/// Gated strictly on `GpuVendor::Nvidia` until a non-CUDA HPRS encoder sink exists, so AMD RADV
/// and Intel ANV hosts immediately report `direct_present_capable = false` and use zero-drop
/// `ReadbackShm`.
#[inline]
pub(crate) fn should_want_direct_export(
    present_mode: PresentMode,
    allow_direct_export: bool,
    vendor: crate::capabilities::GpuVendor,
    supports_external_memory_fd: bool,
    present_ipc_connected: bool,
) -> bool {
    (present_mode == PresentMode::DirectZeroCopy || allow_direct_export)
        && vendor == crate::capabilities::GpuVendor::Nvidia
        && supports_external_memory_fd
        && present_ipc_connected
}

impl VmVkDevice {
    // -----------------------------------------------------------------------
    // WSI & Zero-Copy Present (`0x0801..=0x0805`)
    // -----------------------------------------------------------------------

    pub(super) fn alloc_wsi_sync_slot_pair(&mut self) -> Option<(u16, u16)> {
        self.wsi_pool.lock().alloc_pair()
    }

    pub(super) fn alloc_surface_id(&mut self) -> u64 {
        self.wsi_pool.lock().alloc_surface_id()
    }

    pub(super) fn free_wsi_sync_slot_pair(&mut self, pair: (u16, u16)) {
        self.wsi_pool.lock().free_pair(pair);
    }

    /// Verifies via `vkGetPhysicalDeviceImageFormatProperties2` that the host GPU actually
    /// supports exporting a 2D swapchain image with the given `(tiling, usage, flags, handle_type)`
    /// (`VkExternalMemoryFeatureFlagBits::EXPORTABLE`) before creating exportable swapchain images.
    fn is_image_format_exportable(
        &self,
        format: vk::Format,
        tiling: vk::ImageTiling,
        usage: vk::ImageUsageFlags,
        flags: vk::ImageCreateFlags,
        handle_type: vk::ExternalMemoryHandleTypeFlags,
    ) -> bool {
        let mut ext_info =
            vk::PhysicalDeviceExternalImageFormatInfo::default().handle_type(handle_type);
        let fmt_info = vk::PhysicalDeviceImageFormatInfo2::default()
            .format(format)
            .ty(vk::ImageType::TYPE_2D)
            .tiling(tiling)
            .usage(usage)
            .flags(flags)
            .push_next(&mut ext_info);
        let mut ext_props = vk::ExternalImageFormatProperties::default();
        let mut props2 = vk::ImageFormatProperties2::default().push_next(&mut ext_props);
        // SAFETY: `self.physical_device` belongs to `self.vk_instance` and `fmt_info`/`props2`
        // reference valid stack structs.
        let res = unsafe {
            self.vk_instance
                .instance()
                .get_physical_device_image_format_properties2(
                    self.caps.physical_device,
                    &fmt_info,
                    &mut props2,
                )
        };
        res.is_ok()
            && ext_props
                .external_memory_properties
                .external_memory_features
                .contains(vk::ExternalMemoryFeatureFlags::EXPORTABLE)
    }

    pub(super) fn handle_wsi_create_swapchain(
        &mut self,
        req: WsiCreateSwapchainReq,
        status_block: Option<StatusBlockRef<'_>>,
    ) -> DispatchOutcome {
        if req.width == 0
            || req.height == 0
            || req.width > MAX_SWAPCHAIN_DIM
            || req.height > MAX_SWAPCHAIN_DIM
            || req.image_handles.is_empty()
            || req.image_handles.len() > MAX_SWAPCHAIN_IMAGES
        {
            return DispatchOutcome::err_reply(
                vk::Result::ERROR_INITIALIZATION_FAILED.as_raw(),
                HeliosErrorCode::MalformedPayload,
                "invalid swapchain dimensions or image count",
            );
        }

        let surface_id = self.alloc_surface_id();
        let (timeline_sync_slot, present_id_sync_slot) = self
            .alloc_wsi_sync_slot_pair()
            .unwrap_or((u16::MAX, u16::MAX));
        let vk_fmt = vk::Format::from_raw(req.vk_format);
        // Always include TRANSFER_SRC | TRANSFER_DST | COLOR_ATTACHMENT so a Hybrid swapchain
        // switches seamlessly between DirectZeroCopy and ReadbackShm without recreation.
        let img_usage = vk::ImageUsageFlags::from_raw(req.image_usage)
            | vk::ImageUsageFlags::TRANSFER_SRC
            | vk::ImageUsageFlags::TRANSFER_DST
            | vk::ImageUsageFlags::COLOR_ATTACHMENT;
        let img_flags = vk::ImageCreateFlags::MUTABLE_FORMAT;
        let want_export = should_want_direct_export(
            req.helios_present_mode,
            req.allow_direct_export,
            self.caps.vendor,
            self.caps.supports_external_memory_fd,
            self.present_ipc.is_connected(),
        );
        let want_dma_buf = want_export
            && self.caps.vendor != crate::capabilities::GpuVendor::Nvidia
            && self.caps.supports_external_memory_dma_buf;
        let (export_mem, mut use_dma_buf, mut export_handle_type) = if want_export {
            if want_dma_buf
                && self.is_image_format_exportable(
                    vk_fmt,
                    vk::ImageTiling::LINEAR,
                    img_usage,
                    img_flags,
                    vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT,
                )
            {
                (true, true, vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT)
            } else if self.is_image_format_exportable(
                vk_fmt,
                vk::ImageTiling::OPTIMAL,
                img_usage,
                img_flags,
                vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD,
            ) {
                (true, false, vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD)
            } else {
                log::warn!(
                    "helios-host: swapchain format {vk_fmt:?} not EXPORTABLE; disabling HPRS DirectZeroCopy for surface_id={surface_id}"
                );
                (false, false, vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD)
            }
        } else {
            (false, false, vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD)
        };

        // Create per-swapchain timeline semaphore (optionally exportable via OPAQUE_FD).
        let mut sem_type = vk::SemaphoreTypeCreateInfo::default()
            .semaphore_type(vk::SemaphoreType::TIMELINE)
            .initial_value(0);
        let mut ext_sem_ci = vk::ExportSemaphoreCreateInfo::default()
            .handle_types(vk::ExternalSemaphoreHandleTypeFlags::OPAQUE_FD);
        let mut sem_ci = vk::SemaphoreCreateInfo::default();
        if self.supports_timeline_sem {
            sem_ci = sem_ci.push_next(&mut sem_type);
        }
        if export_mem && self.caps.supports_external_semaphore_fd {
            sem_ci = sem_ci.push_next(&mut ext_sem_ci);
        }
        // SAFETY: `sem_ci` references valid stack data.
        let timeline_sem = match unsafe { self.device.create_semaphore(&sem_ci, None) } {
            Ok(s) => s,
            Err(e) => {
                self.free_wsi_sync_slot_pair((timeline_sync_slot, present_id_sync_slot));
                return DispatchOutcome::err_reply(
                    e.as_raw(),
                    HeliosErrorCode::InternalError,
                    format!("swapchain timeline semaphore failed: {e:?}"),
                );
            }
        };

        let exported_sem_fd = if export_mem && self.caps.supports_external_semaphore_fd {
            let ext_sem = ash::khr::external_semaphore_fd::Device::new(
                self.vk_instance.instance(),
                &self.device,
            );
            let info = vk::SemaphoreGetFdInfoKHR::default()
                .semaphore(timeline_sem)
                .handle_type(vk::ExternalSemaphoreHandleTypeFlags::OPAQUE_FD);
            // SAFETY: `timeline_sem` was created with `OPAQUE_FD` export handle type.
            unsafe { ext_sem.get_semaphore_fd(&info) }.ok()
        } else {
            None
        };

        // M2: Rollback helper destroys any partially created images/memory/FDs/semaphore on error!
        let mut images: Vec<SwapchainImageEntry> = Vec::with_capacity(req.image_handles.len());
        let bpp = HostSwapchainEntry::bytes_per_pixel(req.vk_format);
        let tight_stride = req.width.saturating_mul(bpp);

        let mut fail_err: Option<(i32, HeliosErrorCode, String)> = None;
        let mut all_slots_registered = export_mem && exported_sem_fd.is_some();
        for (slot_idx, &img_handle) in req.image_handles.iter().enumerate() {
            // For non-NVIDIA DMA-BUF export, use LINEAR tiling + queried subresource row_pitch so
            // cross-vendor compositors/encoders receive an exact stride + DRM_FORMAT_MOD_LINEAR (0)
            // instead of driver-private OPTIMAL tiling metadata. Fall back to OPAQUE_FD + OPTIMAL
            // if LINEAR image creation isn't supported for this format/usage.
            let mut img_tiling = if use_dma_buf {
                vk::ImageTiling::LINEAR
            } else {
                vk::ImageTiling::OPTIMAL
            };
            let view_formats: Vec<vk::Format> = req
                .view_formats
                .iter()
                .map(|&f| vk::Format::from_raw(f))
                .collect();
            let mut fmt_list_ci =
                vk::ImageFormatListCreateInfo::default().view_formats(&view_formats);
            let mut ext_img_ci =
                vk::ExternalMemoryImageCreateInfo::default().handle_types(export_handle_type);
            let mut ici = vk::ImageCreateInfo::default()
                .flags(img_flags)
                .image_type(vk::ImageType::TYPE_2D)
                .format(vk_fmt)
                .extent(vk::Extent3D {
                    width: req.width,
                    height: req.height,
                    depth: 1,
                })
                .mip_levels(1)
                .array_layers(1)
                .samples(vk::SampleCountFlags::TYPE_1)
                .tiling(img_tiling)
                .usage(img_usage)
                .initial_layout(vk::ImageLayout::UNDEFINED);
            if !view_formats.is_empty() {
                ici = ici.push_next(&mut fmt_list_ci);
            }
            if export_mem {
                ici = ici.push_next(&mut ext_img_ci);
            }

            // SAFETY: `ici` is valid.
            let vk_image = match unsafe { self.device.create_image(&ici, None) } {
                Ok(img) => img,
                Err(e) if use_dma_buf && slot_idx == 0 => {
                    // Retry with OPTIMAL + OPAQUE_FD if LINEAR DMA-BUF is unsupported.
                    use_dma_buf = false;
                    export_handle_type = vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD;
                    img_tiling = vk::ImageTiling::OPTIMAL;
                    let mut fallback_ext = vk::ExternalMemoryImageCreateInfo::default()
                        .handle_types(export_handle_type);
                    let mut fallback_ici = vk::ImageCreateInfo::default()
                        .image_type(vk::ImageType::TYPE_2D)
                        .format(vk::Format::from_raw(req.vk_format))
                        .extent(vk::Extent3D {
                            width: req.width,
                            height: req.height,
                            depth: 1,
                        })
                        .mip_levels(1)
                        .array_layers(1)
                        .samples(vk::SampleCountFlags::TYPE_1)
                        .tiling(img_tiling)
                        .usage(
                            vk::ImageUsageFlags::from_raw(req.image_usage)
                                | vk::ImageUsageFlags::TRANSFER_SRC
                                | vk::ImageUsageFlags::TRANSFER_DST
                                | vk::ImageUsageFlags::COLOR_ATTACHMENT,
                        )
                        .initial_layout(vk::ImageLayout::UNDEFINED);
                    if export_mem {
                        fallback_ici = fallback_ici.push_next(&mut fallback_ext);
                    }
                    // SAFETY: `fallback_ici` is valid.
                    match unsafe { self.device.create_image(&fallback_ici, None) } {
                        Ok(img) => img,
                        Err(e2) => {
                            fail_err = Some((
                                e2.as_raw(),
                                HeliosErrorCode::InternalError,
                                format!(
                                    "swapchain image create failed (linear={e:?}, optimal={e2:?})"
                                ),
                            ));
                            break;
                        }
                    }
                }
                Err(e) => {
                    fail_err = Some((
                        e.as_raw(),
                        HeliosErrorCode::InternalError,
                        format!("swapchain image create failed: {e:?}"),
                    ));
                    break;
                }
            };
            // SAFETY: `vk_image` belongs to `self.device`.
            let mr = unsafe { self.device.get_image_memory_requirements(vk_image) };
            let export_stride = if img_tiling == vk::ImageTiling::LINEAR {
                let sub = vk::ImageSubresource {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: 0,
                    array_layer: 0,
                };
                // SAFETY: `vk_image` was created with `LINEAR` tiling.
                let layout = unsafe { self.device.get_image_subresource_layout(vk_image, sub) };
                (layout.row_pitch as u32).max(tight_stride)
            } else {
                tight_stride
            };
            if let Err(e) = self
                .vram_ledger
                .try_reserve(&self.vm_id, mr.size, status_block)
            {
                // SAFETY: Clean up image on VRAM quota rejection.
                unsafe {
                    self.device.destroy_image(vk_image, None);
                }
                fail_err = Some((
                    vk::Result::ERROR_OUT_OF_DEVICE_MEMORY.as_raw(),
                    HeliosErrorCode::VramQuotaExceeded,
                    format!("swapchain VRAM quota exceeded: {e}"),
                ));
                break;
            }

            let mut export_alloc =
                vk::ExportMemoryAllocateInfo::default().handle_types(export_handle_type);
            let mut dedicated = vk::MemoryDedicatedAllocateInfo::default().image(vk_image);
            let mem_type = if (mr.memory_type_bits & (1u32 << self.host_device_local_mem_type)) != 0
            {
                self.host_device_local_mem_type
            } else {
                mr.memory_type_bits.trailing_zeros().min(31)
            };
            let mut ai = vk::MemoryAllocateInfo::default()
                .allocation_size(mr.size)
                .memory_type_index(mem_type);
            if export_mem {
                ai = ai.push_next(&mut export_alloc).push_next(&mut dedicated);
            }

            // SAFETY: `ai` references valid stack data.
            let vk_memory = match unsafe { self.device.allocate_memory(&ai, None) } {
                Ok(m) => m,
                Err(e) => {
                    self.vram_ledger.release(&self.vm_id, mr.size, status_block);
                    // SAFETY: Clean up image on allocation error.
                    unsafe {
                        self.device.destroy_image(vk_image, None);
                    }
                    fail_err = Some((
                        e.as_raw(),
                        HeliosErrorCode::VramQuotaExceeded,
                        format!("swapchain memory alloc failed: {e:?}"),
                    ));
                    break;
                }
            };
            // SAFETY: `vk_image` and `vk_memory` belong to `self.device`.
            if let Err(e) = unsafe { self.device.bind_image_memory(vk_image, vk_memory, 0) } {
                self.vram_ledger.release(&self.vm_id, mr.size, status_block);
                // SAFETY: Clean up on bind failure.
                unsafe {
                    self.device.destroy_image(vk_image, None);
                    self.device.free_memory(vk_memory, None);
                }
                fail_err = Some((
                    e.as_raw(),
                    HeliosErrorCode::InternalError,
                    format!("swapchain bind failed: {e:?}"),
                ));
                break;
            }

            let exported_mem_fd = if export_mem {
                let ext_mem = ash::khr::external_memory_fd::Device::new(
                    self.vk_instance.instance(),
                    &self.device,
                );
                let info = vk::MemoryGetFdInfoKHR::default()
                    .memory(vk_memory)
                    .handle_type(export_handle_type);
                // SAFETY: `vk_memory` was created with matching `export_handle_type`.
                unsafe { ext_mem.get_memory_fd(&info) }.ok()
            } else {
                None
            };

            if let Some(mfd) = exported_mem_fd {
                // Send `exported_sem_fd` ONLY on slot 0 so `infinigpu-host` imports one shared
                // timeline semaphore per `(vm_id_hash, surface_id)` without redundant CUDA imports.
                let slot_sem_fd = if slot_idx == 0 { exported_sem_fd } else { None };
                let reg_msg = build_register_swapchain_msg(
                    &self.vm_id,
                    surface_id,
                    slot_idx as u32,
                    req.width,
                    req.height,
                    req.vk_format,
                    export_stride,
                    mr.size,
                    mem_type,
                    self.caps.gpu_index,
                    self.caps.device_uuid,
                    slot_sem_fd.is_some(),
                    0, // DRM_FORMAT_MOD_LINEAR when use_dma_buf is true
                    use_dma_buf,
                );
                if let Err(e) =
                    self.present_ipc
                        .register_swapchain_image(&reg_msg, mfd, slot_sem_fd)
                {
                    log::warn!(
                        "helios-host: HPRS register_swapchain_image failed surface_id={surface_id} slot={slot_idx}: {e}"
                    );
                    all_slots_registered = false;
                }
            } else if export_mem {
                all_slots_registered = false;
            }

            if let Err(e) = self.images.insert(
                img_handle,
                ImageEntry {
                    vk_image,
                    owned_by_swapchain: true,
                    bound: true,
                },
            ) {
                #[cfg(unix)]
                if let Some(fd) = exported_mem_fd {
                    // SAFETY: `fd` was just exported and is not stored anywhere.
                    unsafe {
                        libc::close(fd);
                    }
                }
                self.vram_ledger.release(&self.vm_id, mr.size, status_block);
                // SAFETY: Clean up image and memory on slab insert failure.
                unsafe {
                    self.device.destroy_image(vk_image, None);
                    self.device.free_memory(vk_memory, None);
                }
                fail_err = Some((
                    e.vk_result(),
                    HeliosErrorCode::InvalidHandle,
                    format!("swapchain image handle rejected: {e:?}"),
                ));
                break;
            }
            images.push(SwapchainImageEntry {
                image_handle: img_handle,
                vk_image,
                vk_memory,
                memory_size: mr.size,
                exported_mem_fd,
                initialized: false,
            });
        }

        if let Some((vk_res, code, msg)) = fail_err {
            let partial = HostSwapchainEntry {
                surface_id,
                width: req.width,
                height: req.height,
                vk_format: req.vk_format,
                mode: req.helios_present_mode,
                direct_present_capable: false,
                hprs_downgraded: false,
                timeline_sync_slot,
                present_id_sync_slot,
                timeline_sem,
                exported_sem_fd,
                timeline_counter: 0,
                last_completed_present_id: 0,
                images,
                stream_staging_buf: vk::Buffer::null(),
                stream_staging_mem: vk::DeviceMemory::null(),
                stream_staging_size: 0,
                stream_staging_ptr: std::ptr::null_mut(),
                readback_fence: vk::Fence::null(),
                prev_readback_frame: Vec::new(),
                rle_skip_countdown: 0,
                consecutive_full_dirty: 0,
                dirty_diff_bypass_countdown: 0,
            };
            self.destroy_swapchain_entry(partial, status_block);
            return DispatchOutcome::err_reply(vk_res, code, msg);
        }

        if let Some(sb) = status_block {
            if (timeline_sync_slot as usize) < SYNC_SLOT_COUNT {
                sb.reset_sync_slot(timeline_sync_slot, 0);
            }
            if (present_id_sync_slot as usize) < SYNC_SLOT_COUNT {
                sb.reset_sync_slot(present_id_sync_slot, 0);
            }
        }

        let image_count = images.len() as u32;
        let direct_present_capable = export_mem
            && all_slots_registered
            && !images.is_empty()
            && images.iter().all(|i| i.exported_mem_fd.is_some());
        if export_mem && !direct_present_capable {
            // Release any partially registered slots on `infinigpu-host`.
            self.present_ipc
                .unregister_surface(crate::present::hash_vm_id(&self.vm_id), surface_id);
        }
        let sc = HostSwapchainEntry {
            surface_id,
            width: req.width,
            height: req.height,
            vk_format: req.vk_format,
            mode: req.helios_present_mode,
            direct_present_capable,
            hprs_downgraded: false,
            timeline_sync_slot,
            present_id_sync_slot,
            timeline_sem,
            exported_sem_fd,
            timeline_counter: 0,
            last_completed_present_id: 0,
            images,
            stream_staging_buf: vk::Buffer::null(),
            stream_staging_mem: vk::DeviceMemory::null(),
            stream_staging_size: 0,
            stream_staging_ptr: std::ptr::null_mut(),
            readback_fence: vk::Fence::null(),
            prev_readback_frame: Vec::new(),
            rle_skip_countdown: 0,
            consecutive_full_dirty: 0,
            dirty_diff_bypass_countdown: 0,
        };
        if let Err((e, sc)) = self.swapchains.try_insert(req.swapchain_handle, sc) {
            self.destroy_swapchain_entry(sc, status_block);
            return DispatchOutcome::err_reply(
                e.vk_result(),
                HeliosErrorCode::InvalidHandle,
                format!("swapchain handle rejected: {e:?}"),
            );
        }

        let mut w = BinWriter::new();
        WsiCreateSwapchainResp {
            vk_result: 0,
            timeline_sync_slot,
            present_id_sync_slot,
            image_count,
            direct_present_capable,
        }
        .encode(&mut w);
        DispatchOutcome::ok_reply(w.into_vec())
    }

    pub(super) fn handle_wsi_destroy_swapchain(
        &mut self,
        handle: HeliosHandle,
        wants_reply: bool,
        status_block: Option<StatusBlockRef<'_>>,
    ) -> DispatchOutcome {
        if let Ok(Some(sc)) = self.swapchains.remove(handle) {
            self.destroy_swapchain_entry(sc, status_block);
        }
        self.ok_if_sync(wants_reply)
    }

    pub(super) fn destroy_swapchain_entry(
        &mut self,
        sc: HostSwapchainEntry,
        status_block: Option<StatusBlockRef<'_>>,
    ) {
        self.free_wsi_sync_slot_pair((sc.timeline_sync_slot, sc.present_id_sync_slot));
        // Crash/OOM-proof timeline teardown: signal `sc.timeline_sem` up to the highest issued
        // value (`2 * timeline_counter`) BEFORE `RetirePoller::drain_semaphore` and
        // `unregister_surface` so in-flight CUDA external waits and `RetirePoller` always unblock.
        self.signal_timeline_semaphore_to_at_least(
            sc.timeline_sem,
            sc.timeline_counter.saturating_mul(2),
        );
        // Drain any in-flight `RetirePoller` waits on `sc.timeline_sem` BEFORE destroying the
        // semaphore handle (100% UAF-free teardown for HPRS & pipelined `ReadbackShm`).
        if let Some(ref poller) = self.retire_poller {
            poller.drain_semaphore(sc.timeline_sem);
        }
        self.present_ipc
            .unregister_surface(crate::present::hash_vm_id(&self.vm_id), sc.surface_id);
        if !sc.stream_staging_ptr.is_null() && sc.stream_staging_mem != vk::DeviceMemory::null() {
            // SAFETY: Persistently mapped staging memory belongs to `self.device`.
            unsafe {
                self.device.unmap_memory(sc.stream_staging_mem);
            }
        }
        if sc.stream_staging_buf != vk::Buffer::null() {
            // SAFETY: Staging buffer/memory belong to `self.device`.
            unsafe {
                self.device.destroy_buffer(sc.stream_staging_buf, None);
                self.device.free_memory(sc.stream_staging_mem, None);
            }
        }
        if sc.readback_fence != vk::Fence::null() {
            // SAFETY: `sc.readback_fence` belongs to `self.device`.
            unsafe {
                self.device.destroy_fence(sc.readback_fence, None);
            }
        }
        for img in sc.images {
            let _ = self.images.remove(img.image_handle);
            #[cfg(unix)]
            if let Some(fd) = img.exported_mem_fd {
                // SAFETY: `fd` was exported by `get_memory_fd` and owned by this entry.
                unsafe {
                    libc::close(fd);
                }
            }
            // SAFETY: Image and memory belong to `self.device`.
            unsafe {
                self.device.destroy_image(img.vk_image, None);
                self.device.free_memory(img.vk_memory, None);
            }
            self.vram_ledger
                .release(&self.vm_id, img.memory_size, status_block);
        }
        #[cfg(unix)]
        if let Some(fd) = sc.exported_sem_fd {
            // SAFETY: `fd` was exported by `get_semaphore_fd` and owned by this entry.
            unsafe {
                libc::close(fd);
            }
        }
        // SAFETY: `sc.timeline_sem` belongs to `self.device`.
        unsafe {
            self.device.destroy_semaphore(sc.timeline_sem, None);
        }
    }

    pub(super) fn handle_wsi_acquire_sync(
        &mut self,
        req: WsiAcquireSyncReq,
        wants_reply: bool,
        status_block: Option<StatusBlockRef<'_>>,
    ) -> DispatchOutcome {
        // Signal acquire binary semaphore & fence cleanly via an empty queue_submit on primary queue.
        let vk_sem = if !req.semaphore_handle.is_null() {
            self.semaphores
                .get(req.semaphore_handle)
                .ok()
                .map(|s| s.vk_semaphore)
        } else {
            None
        };
        let (vk_fence, fence_slot) = if !req.fence_handle.is_null() {
            match self.fences.get_mut(req.fence_handle) {
                Ok(f) => {
                    f.pending_epoch = req.fence_epoch;
                    (f.vk_fence, f.sync_slot_idx)
                }
                Err(_) => (vk::Fence::null(), None),
            }
        } else {
            (vk::Fence::null(), None)
        };

        let q = self.resolve_queue_handle(self.primary_queue_family, 0);
        if vk_sem.is_some() || vk_fence != vk::Fence::null() {
            let sems: Vec<vk::Semaphore> = vk_sem.into_iter().collect();
            let si = vk::SubmitInfo::default().signal_semaphores(&sems);
            // SAFETY: `q`, `sems`, and `vk_fence` belong to `self.device`.
            let acq_res = unsafe { self.device.queue_submit(q, &[si], vk_fence) };
            if let Some(ref poller) = self.retire_poller {
                poller.record_sync_op(format!(
                    "ACQUIRE img={} sig_sem={:?}({:?}) fence={:?} res={:?}",
                    req.image_index, req.semaphore_handle, vk_sem, req.fence_handle, acq_res
                ));
            }
            if vk_fence != vk::Fence::null() {
                // SAFETY: `vk_fence` belongs to `self.device`.
                if unsafe {
                    self.device
                        .wait_for_fences(&[vk_fence], true, 1_000_000_000)
                }
                .is_ok()
                {
                    if let (Some(slot), Some(sb)) = (fence_slot, status_block) {
                        sb.write_sync_slot(slot, req.fence_epoch);
                    }
                }
            }
        }
        self.ok_if_sync(wants_reply)
    }

    pub(super) fn ensure_swapchain_readback_fence(
        &mut self,
        sc_handle: HeliosHandle,
    ) -> Result<vk::Fence, vk::Result> {
        let sc = self
            .swapchains
            .get_mut(sc_handle)
            .map_err(|_| vk::Result::ERROR_OUT_OF_DATE_KHR)?;
        if sc.readback_fence == vk::Fence::null() {
            let fci = vk::FenceCreateInfo::default();
            // SAFETY: `fci` is valid.
            sc.readback_fence = unsafe { self.device.create_fence(&fci, None)? };
        }
        Ok(sc.readback_fence)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn readback_image_to_vec(
        &mut self,
        sc_handle: HeliosHandle,
        qkey: (u32, u32),
        vk_image: vk::Image,
        width: u32,
        height: u32,
        frame_bytes: u64,
        allow_rle4: bool,
        wait_sems: &[vk::Semaphore],
        wait_stages: &[vk::PipelineStageFlags],
    ) -> Result<(Vec<u8>, u8), vk::Result> {
        use helios_proto::present::{
            compress_pixels_rle4, PIXEL_ENCODING_RAW, PIXEL_ENCODING_RLE4,
        };
        let readback_fence = self.ensure_swapchain_readback_fence(sc_handle)?;
        // Ensure lazy persistently mapped HOST_CACHED staging buffer exists for ReadbackStream.
        let (staging_buf, staging_mem, staging_ptr) = {
            let sc = self
                .swapchains
                .get_mut(sc_handle)
                .map_err(|_| vk::Result::ERROR_OUT_OF_DATE_KHR)?;
            if sc.stream_staging_buf == vk::Buffer::null()
                || sc.stream_staging_size < frame_bytes
                || sc.stream_staging_ptr.is_null()
            {
                if !sc.stream_staging_ptr.is_null()
                    && sc.stream_staging_mem != vk::DeviceMemory::null()
                {
                    // SAFETY: Old staging memory belongs to `self.device` and is mapped.
                    unsafe {
                        self.device.unmap_memory(sc.stream_staging_mem);
                    }
                    sc.stream_staging_ptr = std::ptr::null_mut();
                }
                if sc.stream_staging_buf != vk::Buffer::null() {
                    // SAFETY: Old staging buffer belongs to `self.device`.
                    unsafe {
                        self.device.destroy_buffer(sc.stream_staging_buf, None);
                        self.device.free_memory(sc.stream_staging_mem, None);
                    }
                    sc.stream_staging_buf = vk::Buffer::null();
                    sc.stream_staging_mem = vk::DeviceMemory::null();
                    sc.stream_staging_size = 0;
                }
                let bci = vk::BufferCreateInfo::default()
                    .size(frame_bytes)
                    .usage(vk::BufferUsageFlags::TRANSFER_DST);
                // SAFETY: `bci` is valid.
                let buf = unsafe { self.device.create_buffer(&bci, None)? };
                // SAFETY: `buf` belongs to `self.device`.
                let mr = unsafe { self.device.get_buffer_memory_requirements(buf) };
                let mem_type =
                    if (mr.memory_type_bits & (1u32 << self.host_visible_cached_mem_type)) != 0 {
                        self.host_visible_cached_mem_type
                    } else {
                        mr.memory_type_bits.trailing_zeros().min(31)
                    };
                let ai = vk::MemoryAllocateInfo::default()
                    .allocation_size(mr.size)
                    .memory_type_index(mem_type);
                // SAFETY: `ai` is valid.
                let mem = match unsafe { self.device.allocate_memory(&ai, None) } {
                    Ok(m) => m,
                    Err(e) => {
                        // SAFETY: Clean up `buf` on allocation failure.
                        unsafe {
                            self.device.destroy_buffer(buf, None);
                        }
                        return Err(e);
                    }
                };
                // SAFETY: `buf` and `mem` belong to `self.device`.
                if let Err(e) = unsafe { self.device.bind_buffer_memory(buf, mem, 0) } {
                    // SAFETY: Clean up `buf` and `mem` on bind failure.
                    unsafe {
                        self.device.destroy_buffer(buf, None);
                        self.device.free_memory(mem, None);
                    }
                    return Err(e);
                }
                // Persistently map once for the lifetime of this staging buffer (0 per-frame map/unmap ioctls).
                // SAFETY: `mem` is HOST_VISIBLE and freshly allocated with `mr.size >= frame_bytes`.
                let ptr = match unsafe {
                    self.device
                        .map_memory(mem, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())
                } {
                    Ok(p) => p.cast::<u8>(),
                    Err(e) => {
                        // SAFETY: Clean up `buf` and `mem` on map failure.
                        unsafe {
                            self.device.destroy_buffer(buf, None);
                            self.device.free_memory(mem, None);
                        }
                        return Err(e);
                    }
                };
                sc.stream_staging_buf = buf;
                sc.stream_staging_mem = mem;
                sc.stream_staging_size = mr.size;
                sc.stream_staging_ptr = ptr;
            }
            (
                sc.stream_staging_buf,
                sc.stream_staging_mem,
                sc.stream_staging_ptr,
            )
        };

        self.copy_image_to_buffer_sync(
            qkey,
            vk_image,
            staging_buf,
            width,
            height,
            wait_sems,
            wait_stages,
            readback_fence,
        )?;

        if !self.host_visible_cached_is_coherent {
            let range = vk::MappedMemoryRange::default()
                .memory(staging_mem)
                .offset(0)
                .size(vk::WHOLE_SIZE);
            // SAFETY: `staging_mem` is persistently mapped for `WHOLE_SIZE`.
            unsafe {
                self.device.invalidate_mapped_memory_ranges(&[range])?;
            }
        }
        // SAFETY: `staging_ptr` is persistently mapped for `>= frame_bytes`, and `readback_fence`
        // signaled after the GPU copy + HOST_READ memory barrier completed.
        let raw_slice =
            unsafe { core::slice::from_raw_parts(staging_ptr as *const u8, frame_bytes as usize) };
        if allow_rle4 {
            if let Some(rle) = compress_pixels_rle4(raw_slice) {
                return Ok((rle, PIXEL_ENCODING_RLE4));
            }
        }
        Ok((raw_slice.to_vec(), PIXEL_ENCODING_RAW))
    }

    pub(super) fn handle_wsi_wait_for_present(&self, req: WsiWaitForPresentReq) -> DispatchOutcome {
        let vk_res = match self.swapchains.get(req.swapchain_handle) {
            Ok(sc) if sc.last_completed_present_id >= req.present_id => 0,
            Ok(_) => vk::Result::TIMEOUT.as_raw(),
            Err(_) => vk::Result::ERROR_OUT_OF_DATE_KHR.as_raw(),
        };
        let mut w = BinWriter::new();
        VkResultResp { vk_result: vk_res }.encode(&mut w);
        DispatchOutcome::ok_reply(w.into_vec())
    }

    pub(super) fn handle_wsi_set_cursor(
        &self,
        req: WsiSetCursorReq,
        wants_reply: bool,
    ) -> DispatchOutcome {
        if let Ok(sc) = self.swapchains.get(req.swapchain_handle) {
            self.present_ipc.send_set_cursor(
                crate::present::hash_vm_id(&self.vm_id),
                sc.surface_id,
                req.visible,
                req.width,
                req.height,
                req.hotspot_x,
                req.hotspot_y,
                &req.rgba,
            );
        }
        self.ok_if_sync(wants_reply)
    }
}
