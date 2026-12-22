//! Host Vulkan image creation, memory requirements, binding, and shader module handlers.

use super::super::*;

impl VmVkDevice {
    pub(in crate::device) fn handle_get_device_image_mem_reqs(
        &self,
        req: CreateImageReq,
    ) -> DispatchOutcome {
        let (sharing_mode, qfis) =
            self.sanitize_sharing_mode(req.sharing_mode, &req.queue_family_indices);
        let view_formats: Vec<vk::Format> = req
            .view_formats
            .iter()
            .map(|&f| vk::Format::from_raw(f))
            .collect();
        let mut fmt_list_ci = vk::ImageFormatListCreateInfo::default().view_formats(&view_formats);
        let mut stencil_usage_ci = vk::ImageStencilUsageCreateInfo::default()
            .stencil_usage(vk::ImageUsageFlags::from_raw(req.stencil_usage));
        let mut ici = vk::ImageCreateInfo::default()
            .flags(vk::ImageCreateFlags::from_raw(req.flags))
            .image_type(vk::ImageType::from_raw(req.image_type))
            .format(vk::Format::from_raw(req.format))
            .extent(vk::Extent3D {
                width: req.width.max(1),
                height: req.height.max(1),
                depth: req.depth.max(1),
            })
            .mip_levels(req.mip_levels.max(1))
            .array_layers(req.array_layers.max(1))
            .samples(vk::SampleCountFlags::from_raw(req.samples.max(1)))
            .tiling(vk::ImageTiling::from_raw(req.tiling))
            .usage(vk::ImageUsageFlags::from_raw(req.usage))
            .sharing_mode(sharing_mode)
            .initial_layout(vk::ImageLayout::from_raw(req.initial_layout));
        if sharing_mode == vk::SharingMode::CONCURRENT {
            ici = ici.queue_family_indices(&qfis);
        }
        if !view_formats.is_empty() {
            ici = ici.push_next(&mut fmt_list_ci);
        }
        if req.stencil_usage != 0 {
            ici = ici.push_next(&mut stencil_usage_ci);
        }
        let mr = if self.supports_1_3 {
            let info = vk::DeviceImageMemoryRequirements::default().create_info(&ici);
            let mut reqs2 = vk::MemoryRequirements2::default();
            // SAFETY: `info` borrows valid stack `ici` and Vulkan 1.3 is active.
            unsafe {
                self.device
                    .get_device_image_memory_requirements(&info, &mut reqs2);
            }
            reqs2.memory_requirements
        } else {
            // SAFETY: Temporary image fallback on Vulkan < 1.3.
            match unsafe { self.device.create_image(&ici, None) } {
                Ok(tmp) => {
                    let reqs = unsafe { self.device.get_image_memory_requirements(tmp) };
                    unsafe {
                        self.device.destroy_image(tmp, None);
                    }
                    reqs
                }
                Err(e) => {
                    return DispatchOutcome::err_reply(
                        e.as_raw(),
                        HeliosErrorCode::InternalError,
                        format!("GetDeviceImageMemoryRequirements failed: {e:?}"),
                    );
                }
            }
        };
        let mem_bits = self.map_host_mem_type_bits_to_guest(mr.memory_type_bits, false);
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

    pub(in crate::device) fn handle_get_device_image_subresource_layout(
        &self,
        req: GetDeviceImageSubresourceLayoutReq,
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
        let subres = vk::ImageSubresource {
            aspect_mask: vk::ImageAspectFlags::from_raw(req.aspect_mask),
            mip_level: req.mip_level,
            array_layer: req.array_layer,
        };
        // SAFETY: Create a temporary image, query exact driver subresource layout, destroy immediately.
        let layout = match unsafe { self.device.create_image(&ici, None) } {
            Ok(tmp) => {
                let l = unsafe { self.device.get_image_subresource_layout(tmp, subres) };
                unsafe {
                    self.device.destroy_image(tmp, None);
                }
                l
            }
            Err(e) => {
                return DispatchOutcome::err_reply(
                    e.as_raw(),
                    HeliosErrorCode::InternalError,
                    format!("GetDeviceImageSubresourceLayout failed: {e:?}"),
                );
            }
        };
        let mut w = BinWriter::new();
        ImageSubresourceLayoutResp {
            vk_result: 0,
            offset: layout.offset,
            size: layout.size,
            row_pitch: layout.row_pitch,
            array_pitch: layout.array_pitch,
            depth_pitch: layout.depth_pitch,
        }
        .encode(&mut w);
        DispatchOutcome::ok_reply(w.into_vec())
    }

    pub(in crate::device) fn handle_create_image(
        &mut self,
        req: CreateImageReq,
        wants_reply: bool,
        seq_id: u64,
        queue_id: u16,
        status_block: Option<StatusBlockRef<'_>>,
    ) -> DispatchOutcome {
        let (sharing_mode, qfis) =
            self.sanitize_sharing_mode(req.sharing_mode, &req.queue_family_indices);
        let view_formats: Vec<vk::Format> = req
            .view_formats
            .iter()
            .map(|&f| vk::Format::from_raw(f))
            .collect();
        let mut fmt_list_ci = vk::ImageFormatListCreateInfo::default().view_formats(&view_formats);
        let mut stencil_usage_ci = vk::ImageStencilUsageCreateInfo::default()
            .stencil_usage(vk::ImageUsageFlags::from_raw(req.stencil_usage));
        let mut ici = vk::ImageCreateInfo::default()
            .flags(vk::ImageCreateFlags::from_raw(req.flags))
            .image_type(vk::ImageType::from_raw(req.image_type))
            .format(vk::Format::from_raw(req.format))
            .extent(vk::Extent3D {
                width: req.width.max(1),
                height: req.height.max(1),
                depth: req.depth.max(1),
            })
            .mip_levels(req.mip_levels.max(1))
            .array_layers(req.array_layers.max(1))
            .samples(vk::SampleCountFlags::from_raw(req.samples.max(1)))
            .tiling(vk::ImageTiling::from_raw(req.tiling))
            .usage(vk::ImageUsageFlags::from_raw(req.usage))
            .sharing_mode(sharing_mode)
            .initial_layout(vk::ImageLayout::from_raw(req.initial_layout));
        if sharing_mode == vk::SharingMode::CONCURRENT {
            ici = ici.queue_family_indices(&qfis);
        }
        if !view_formats.is_empty() {
            ici = ici.push_next(&mut fmt_list_ci);
        }
        if req.stencil_usage != 0 {
            ici = ici.push_next(&mut stencil_usage_ci);
        }
        // SAFETY: `ici` is valid.
        match unsafe { self.device.create_image(&ici, None) } {
            Ok(vk_image) => {
                if let Err(e) = self.images.insert(
                    req.image_handle,
                    ImageEntry {
                        vk_image,
                        owned_by_swapchain: false,
                        bound: false,
                    },
                ) {
                    // SAFETY: Free unused image on slab insert error.
                    unsafe {
                        self.device.destroy_image(vk_image, None);
                    }
                    if wants_reply {
                        return DispatchOutcome::err_reply(
                            e.vk_result(),
                            HeliosErrorCode::InvalidHandle,
                            format!("CreateImage slab insert failed: {e:?}"),
                        );
                    }
                }
                self.ok_if_sync(wants_reply)
            }
            Err(e) => {
                let _ = self.images.insert_poisoned(req.image_handle, e.as_raw());
                if wants_reply {
                    return DispatchOutcome::err_reply(
                        e.as_raw(),
                        HeliosErrorCode::InternalError,
                        format!("vkCreateImage failed: {e:?}"),
                    );
                }
                DispatchOutcome {
                    reply: None,
                    async_event: Some(self.record_async_poison(
                        seq_id,
                        queue_id,
                        op::OP_VK_CREATE_IMAGE,
                        req.image_handle,
                        e.as_raw(),
                        status_block,
                    )),
                }
            }
        }
    }

    pub(in crate::device) fn handle_destroy_image(
        &mut self,
        handle: HeliosHandle,
        wants_reply: bool,
    ) -> DispatchOutcome {
        if let Ok(Some(img)) = self.images.remove(handle) {
            if !img.owned_by_swapchain {
                // SAFETY: `img.vk_image` belongs to `self.device` and is not swapchain-owned.
                unsafe {
                    self.device.destroy_image(img.vk_image, None);
                }
            }
        }
        self.ok_if_sync(wants_reply)
    }

    pub(in crate::device) fn handle_get_image_mem_reqs(
        &self,
        handle: HeliosHandle,
    ) -> DispatchOutcome {
        let Ok(img) = self.images.get(handle) else {
            return DispatchOutcome::err_reply(
                vk::Result::ERROR_INITIALIZATION_FAILED.as_raw(),
                HeliosErrorCode::InvalidHandle,
                "unknown image handle",
            );
        };
        // SAFETY: `img.vk_image` belongs to `self.device`.
        let mr = unsafe { self.device.get_image_memory_requirements(img.vk_image) };
        let mem_bits = self.map_host_mem_type_bits_to_guest(mr.memory_type_bits, false);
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

    pub(in crate::device) fn handle_bind_image_memory2(
        &mut self,
        req: BindMemoryBatchReq,
        wants_reply: bool,
        seq_id: u64,
        queue_id: u16,
        status_block: Option<StatusBlockRef<'_>>,
    ) -> DispatchOutcome {
        for bind in req.binds {
            let (vk_mem, mem_size) = match self.memories.get(bind.memory_handle) {
                Ok(MemoryBacking::HostAllocated {
                    vk_memory, size, ..
                }) => (*vk_memory, *size),
                Ok(MemoryBacking::CoherentShm { .. }) => {
                    log::warn!(
                        "helios-host BindImageMemory2 rejected COHERENT_SHM memory handle=0x{:x} for image=0x{:x} (images cannot bind to external host-pointer SHM slabs)",
                        bind.memory_handle.raw(),
                        bind.resource_handle.raw()
                    );
                    let err = vk::Result::ERROR_INITIALIZATION_FAILED.as_raw();
                    if let Ok(Some(img)) = self.images.remove(bind.resource_handle) {
                        if !img.owned_by_swapchain {
                            // SAFETY: Destroy unbound non-swapchain image before poisoning slot.
                            unsafe {
                                self.device.destroy_image(img.vk_image, None);
                            }
                        }
                    }
                    let _ = self.images.insert_poisoned(bind.resource_handle, err);
                    return self.fail_or_poison(
                        wants_reply,
                        seq_id,
                        queue_id,
                        op::OP_VK_BIND_IMAGE_MEMORY2,
                        bind.resource_handle,
                        err,
                        HeliosErrorCode::InvalidHandle,
                        "VkImage cannot be bound to COHERENT_SHM memory",
                        status_block,
                    );
                }
                Err(SlabError::Poisoned(err)) => {
                    if let Ok(Some(img)) = self.images.remove(bind.resource_handle) {
                        if !img.owned_by_swapchain {
                            // SAFETY: Destroy unbound non-swapchain image before propagating poison.
                            unsafe {
                                self.device.destroy_image(img.vk_image, None);
                            }
                        }
                    }
                    let _ = self.images.insert_poisoned(bind.resource_handle, err);
                    return self.fail_or_poison(
                        wants_reply,
                        seq_id,
                        queue_id,
                        op::OP_VK_BIND_IMAGE_MEMORY2,
                        bind.resource_handle,
                        err,
                        HeliosErrorCode::InvalidHandle,
                        "BindImageMemory2 referenced poisoned memory handle",
                        status_block,
                    );
                }
                Err(e) => {
                    return self.fail_or_poison(
                        wants_reply,
                        seq_id,
                        queue_id,
                        op::OP_VK_BIND_IMAGE_MEMORY2,
                        bind.resource_handle,
                        e.vk_result(),
                        HeliosErrorCode::InvalidHandle,
                        format!("BindImageMemory2 unknown memory handle: {e:?}"),
                        status_block,
                    );
                }
            };
            if bind.memory_offset >= mem_size {
                let err = vk::Result::ERROR_OUT_OF_DEVICE_MEMORY.as_raw();
                return self.fail_or_poison(
                    wants_reply,
                    seq_id,
                    queue_id,
                    op::OP_VK_BIND_IMAGE_MEMORY2,
                    bind.resource_handle,
                    err,
                    HeliosErrorCode::InvalidArenaRef,
                    "BindImageMemory offset exceeds allocation size",
                    status_block,
                );
            }
            let Ok(img) = self.images.get_mut(bind.resource_handle) else {
                continue;
            };
            if img.bound {
                let err = vk::Result::ERROR_INITIALIZATION_FAILED.as_raw();
                return self.fail_or_poison(
                    wants_reply,
                    seq_id,
                    queue_id,
                    op::OP_VK_BIND_IMAGE_MEMORY2,
                    bind.resource_handle,
                    err,
                    HeliosErrorCode::InvalidHandle,
                    "image is already bound to memory",
                    status_block,
                );
            }
            let vk_image = img.vk_image;
            // SAFETY: `vk_image` and `vk_mem` belong to `self.device`.
            if let Err(e) = unsafe {
                self.device
                    .bind_image_memory(vk_image, vk_mem, bind.memory_offset)
            } {
                if wants_reply {
                    return DispatchOutcome::err_reply(
                        e.as_raw(),
                        HeliosErrorCode::InternalError,
                        format!("vkBindImageMemory failed: {e:?}"),
                    );
                }
                return DispatchOutcome {
                    reply: None,
                    async_event: Some(self.record_async_poison(
                        seq_id,
                        queue_id,
                        op::OP_VK_BIND_IMAGE_MEMORY2,
                        bind.resource_handle,
                        e.as_raw(),
                        status_block,
                    )),
                };
            }
            if let Ok(img) = self.images.get_mut(bind.resource_handle) {
                img.bound = true;
            }
        }
        self.ok_if_sync(wants_reply)
    }

    #[allow(clippy::too_many_arguments)]
    pub(in crate::device) fn handle_create_shader_module(
        &mut self,
        req: CreateShaderModuleReq,
        bulk_data: Option<&[u8]>,
        by_hash: bool,
        wants_reply: bool,
        seq_id: u64,
        queue_id: u16,
        status_block: Option<StatusBlockRef<'_>>,
    ) -> DispatchOutcome {
        let validated = if by_hash {
            self.spirv_cas
                .get(&req.blake3_hash)
                .ok_or(crate::cache::SpirvValidationError::NotCached)
        } else {
            let bytes = bulk_data.unwrap_or(&req.spirv_bytes);
            self.spirv_cas.insert_and_validate(req.blake3_hash, bytes)
        };

        let validated = match validated {
            Ok(v) => v,
            Err(e) => {
                let err = vk::Result::ERROR_INVALID_SHADER_NV.as_raw();
                let _ = self.shader_modules.insert_poisoned(req.shader_handle, err);
                if wants_reply {
                    return DispatchOutcome::err_reply(
                        err,
                        HeliosErrorCode::SpirvValidationFailed,
                        format!("SPIR-V validation failed: {e}"),
                    );
                }
                return DispatchOutcome {
                    reply: None,
                    async_event: Some(self.record_async_poison(
                        seq_id,
                        queue_id,
                        op::OP_VK_CREATE_SHADER_MODULE,
                        req.shader_handle,
                        err,
                        status_block,
                    )),
                };
            }
        };

        let sm_ci = vk::ShaderModuleCreateInfo::default().code(&validated.words);
        // SAFETY: `validated.words` is a validated non-empty SPIR-V word slice.
        match unsafe { self.device.create_shader_module(&sm_ci, None) } {
            Ok(vk_module) => {
                if let Err(e) = self.shader_modules.insert(
                    req.shader_handle,
                    ShaderEntry {
                        vk_module,
                        blake3_hash: validated.blake3_hash,
                    },
                ) {
                    // SAFETY: Clean up shader module on handle table rejection.
                    unsafe {
                        self.device.destroy_shader_module(vk_module, None);
                    }
                    if wants_reply {
                        return DispatchOutcome::err_reply(
                            e.vk_result(),
                            HeliosErrorCode::InvalidHandle,
                            format!("CreateShaderModule slab insert failed: {e:?}"),
                        );
                    }
                }
                self.ok_if_sync(wants_reply)
            }
            Err(e) => {
                let _ = self
                    .shader_modules
                    .insert_poisoned(req.shader_handle, e.as_raw());
                if wants_reply {
                    return DispatchOutcome::err_reply(
                        e.as_raw(),
                        HeliosErrorCode::InternalError,
                        format!("vkCreateShaderModule failed: {e:?}"),
                    );
                }
                DispatchOutcome {
                    reply: None,
                    async_event: Some(self.record_async_poison(
                        seq_id,
                        queue_id,
                        op::OP_VK_CREATE_SHADER_MODULE,
                        req.shader_handle,
                        e.as_raw(),
                        status_block,
                    )),
                }
            }
        }
    }
}
