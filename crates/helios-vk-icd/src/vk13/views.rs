//! Vulkan 1.3 image views, buffer views, samplers, and subresource layout entrypoints.

use super::*;

// ---------------------------------------------------------------------------
// Image Views, Buffer Views, Samplers & Subresource Layout
// ---------------------------------------------------------------------------

pub(crate) unsafe extern "system" fn vk_create_image_view(
    device: vk::Device,
    p_create_info: *const vk::ImageViewCreateInfo<'_>,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
    p_view: *mut vk::ImageView,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_OUT_OF_HOST_MEMORY, || {
        // SAFETY: `device` is a valid dispatchable `IcdDevice`.
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        if p_create_info.is_null() || p_view.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        // SAFETY: `p_create_info` checked non-null above.
        let ci = unsafe { &*p_create_info };
        let view_h = {
            let mut h = dev.handles.lock();
            match h.alloc(HandleType::ImageView, |q| dev.transport.consumed_cmd_seq(q)) {
                Some(handle) => handle,
                None => return vk::Result::ERROR_TOO_MANY_OBJECTS,
            }
        };
        let img_h = HeliosHandle(ci.image.as_raw());
        let q = dev.transport.select_thread_queue();
        ensure_deps_on_queue(&dev, q, &[img_h]);

        let usage = unsafe {
            find_pnext_const::<vk::ImageViewUsageCreateInfo<'_>>(
                ci.p_next,
                vk::StructureType::IMAGE_VIEW_USAGE_CREATE_INFO,
            )
            .map(|u| u.usage.as_raw())
            .unwrap_or(0)
        };
        let min_lod = unsafe {
            find_pnext_const::<vk::ImageViewMinLodCreateInfoEXT<'_>>(
                ci.p_next,
                vk::StructureType::IMAGE_VIEW_MIN_LOD_CREATE_INFO_EXT,
            )
            .map(|m| m.min_lod)
            .unwrap_or(0.0)
        };

        let mut w = BinWriter::with_capacity(88);
        CreateImageViewReq {
            view_handle: view_h,
            flags: ci.flags.as_raw(),
            image_handle: img_h,
            view_type: ci.view_type.as_raw(),
            format: ci.format.as_raw(),
            components: [
                ci.components.r.as_raw(),
                ci.components.g.as_raw(),
                ci.components.b.as_raw(),
                ci.components.a.as_raw(),
            ],
            aspect_mask: ci.subresource_range.aspect_mask.as_raw(),
            base_mip_level: ci.subresource_range.base_mip_level,
            level_count: ci.subresource_range.level_count,
            base_array_layer: ci.subresource_range.base_array_layer,
            layer_count: ci.subresource_range.layer_count,
            usage,
            min_lod,
        }
        .encode(&mut w);

        let Ok((q_used, seq)) = dev.transport.send_async_on_queue(
            q,
            OP_VK_CREATE_IMAGE_VIEW,
            0,
            dev.context_id,
            w.as_slice(),
        ) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        dev.handles.lock().stamp_origin(view_h, q_used, seq);
        // SAFETY: `p_view` checked non-null above.
        unsafe {
            *p_view = vk::ImageView::from_raw(view_h.raw());
        }
        vk::Result::SUCCESS
    })
}

pub(crate) unsafe extern "system" fn vk_destroy_image_view(
    device: vk::Device,
    image_view: vk::ImageView,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
) {
    ffi_guard((), || {
        destroy_simple_handle(
            device,
            HandleType::ImageView,
            OP_VK_DESTROY_IMAGE_VIEW,
            image_view.as_raw(),
        );
    });
}

pub(crate) unsafe extern "system" fn vk_create_buffer_view(
    device: vk::Device,
    p_create_info: *const vk::BufferViewCreateInfo<'_>,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
    p_view: *mut vk::BufferView,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_OUT_OF_HOST_MEMORY, || {
        // SAFETY: `device` is a valid dispatchable `IcdDevice`.
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        if p_create_info.is_null() || p_view.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        // SAFETY: `p_create_info` checked non-null above.
        let ci = unsafe { &*p_create_info };
        let view_h = {
            let mut h = dev.handles.lock();
            match h.alloc(HandleType::BufferView, |q| {
                dev.transport.consumed_cmd_seq(q)
            }) {
                Some(handle) => handle,
                None => return vk::Result::ERROR_TOO_MANY_OBJECTS,
            }
        };
        let buf_h = HeliosHandle(ci.buffer.as_raw());
        let q = dev.transport.select_thread_queue();
        ensure_deps_on_queue(&dev, q, &[buf_h]);

        let mut w = BinWriter::with_capacity(48);
        CreateBufferViewReq {
            view_handle: view_h,
            flags: ci.flags.as_raw(),
            buffer_handle: buf_h,
            format: ci.format.as_raw(),
            offset: ci.offset,
            range: ci.range,
        }
        .encode(&mut w);
        let Ok((q_used, seq)) = dev.transport.send_async_on_queue(
            q,
            OP_VK_CREATE_BUFFER_VIEW,
            0,
            dev.context_id,
            w.as_slice(),
        ) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        {
            let mut h = dev.handles.lock();
            h.buffer_views
                .insert(view_h.raw(), (buf_h, ci.offset, ci.range));
            h.stamp_origin(view_h, q_used, seq);
        }
        // SAFETY: `p_view` checked non-null above.
        unsafe {
            *p_view = vk::BufferView::from_raw(view_h.raw());
        }
        vk::Result::SUCCESS
    })
}

pub(crate) unsafe extern "system" fn vk_destroy_buffer_view(
    device: vk::Device,
    buffer_view: vk::BufferView,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
) {
    ffi_guard((), || {
        if let Some(dev) = unsafe { device_inner_from_vk(device) } {
            dev.handles
                .lock()
                .buffer_views
                .remove(&buffer_view.as_raw());
        }
        destroy_simple_handle(
            device,
            HandleType::BufferView,
            OP_VK_DESTROY_BUFFER_VIEW,
            buffer_view.as_raw(),
        );
    });
}

pub(crate) unsafe extern "system" fn vk_create_sampler(
    device: vk::Device,
    p_create_info: *const vk::SamplerCreateInfo<'_>,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
    p_sampler: *mut vk::Sampler,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_OUT_OF_HOST_MEMORY, || {
        // SAFETY: `device` is a valid dispatchable `IcdDevice`.
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        if p_create_info.is_null() || p_sampler.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        // SAFETY: `p_create_info` checked non-null above.
        let ci = unsafe { &*p_create_info };
        let samp_h = {
            let mut h = dev.handles.lock();
            match h.alloc(HandleType::Sampler, |q| dev.transport.consumed_cmd_seq(q)) {
                Some(handle) => handle,
                None => return vk::Result::ERROR_TOO_MANY_OBJECTS,
            }
        };
        let (has_custom_border_color, custom_border_color, custom_border_format) = unsafe {
            if let Some(cbc) = find_pnext_const::<vk::SamplerCustomBorderColorCreateInfoEXT<'_>>(
                ci.p_next,
                vk::StructureType::SAMPLER_CUSTOM_BORDER_COLOR_CREATE_INFO_EXT,
            ) {
                (true, cbc.custom_border_color.uint32, cbc.format.as_raw())
            } else {
                (false, [0; 4], 0)
            }
        };
        let reduction_mode = unsafe {
            find_pnext_const::<vk::SamplerReductionModeCreateInfo<'_>>(
                ci.p_next,
                vk::StructureType::SAMPLER_REDUCTION_MODE_CREATE_INFO,
            )
            .map(|rm| rm.reduction_mode.as_raw())
            .unwrap_or(0)
        };
        let (has_border_swizzle, border_swizzle, border_swizzle_srgb) = unsafe {
            if let Some(bc) =
                find_pnext_const::<vk::SamplerBorderColorComponentMappingCreateInfoEXT<'_>>(
                    ci.p_next,
                    vk::StructureType::SAMPLER_BORDER_COLOR_COMPONENT_MAPPING_CREATE_INFO_EXT,
                )
            {
                (
                    true,
                    [
                        bc.components.r.as_raw(),
                        bc.components.g.as_raw(),
                        bc.components.b.as_raw(),
                        bc.components.a.as_raw(),
                    ],
                    bc.srgb != vk::FALSE,
                )
            } else {
                (false, [0; 4], false)
            }
        };
        let mut w = BinWriter::with_capacity(128);
        CreateSamplerReq {
            sampler_handle: samp_h,
            flags: ci.flags.as_raw(),
            mag_filter: ci.mag_filter.as_raw(),
            min_filter: ci.min_filter.as_raw(),
            mipmap_mode: ci.mipmap_mode.as_raw(),
            address_mode_u: ci.address_mode_u.as_raw(),
            address_mode_v: ci.address_mode_v.as_raw(),
            address_mode_w: ci.address_mode_w.as_raw(),
            mip_lod_bias: ci.mip_lod_bias,
            anisotropy_enable: ci.anisotropy_enable != vk::FALSE,
            max_anisotropy: ci.max_anisotropy,
            compare_enable: ci.compare_enable != vk::FALSE,
            compare_op: ci.compare_op.as_raw(),
            min_lod: ci.min_lod,
            max_lod: ci.max_lod,
            border_color: ci.border_color.as_raw(),
            unnormalized_coordinates: ci.unnormalized_coordinates != vk::FALSE,
            has_custom_border_color,
            custom_border_color,
            custom_border_format,
            reduction_mode,
            has_border_swizzle,
            border_swizzle,
            border_swizzle_srgb,
        }
        .encode(&mut w);
        let Ok((q, seq)) =
            dev.transport
                .send_async(OP_VK_CREATE_SAMPLER, 0, dev.context_id, w.as_slice())
        else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        dev.handles.lock().stamp_origin(samp_h, q, seq);
        // SAFETY: `p_sampler` checked non-null above.
        unsafe {
            *p_sampler = vk::Sampler::from_raw(samp_h.raw());
        }
        vk::Result::SUCCESS
    })
}

pub(crate) unsafe extern "system" fn vk_destroy_sampler(
    device: vk::Device,
    sampler: vk::Sampler,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
) {
    ffi_guard((), || {
        destroy_simple_handle(
            device,
            HandleType::Sampler,
            OP_VK_DESTROY_SAMPLER,
            sampler.as_raw(),
        );
    });
}

pub(crate) unsafe extern "system" fn vk_create_sampler_ycbcr_conversion(
    device: vk::Device,
    p_create_info: *const vk::SamplerYcbcrConversionCreateInfo<'_>,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
    p_ycbcr_conversion: *mut vk::SamplerYcbcrConversion,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_OUT_OF_HOST_MEMORY, || {
        // SAFETY: `device` is a valid dispatchable `IcdDevice`.
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        if p_create_info.is_null() || p_ycbcr_conversion.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        // SAFETY: `p_create_info` checked non-null above.
        let ci = unsafe { &*p_create_info };
        let conv_h = {
            let mut h = dev.handles.lock();
            match h.alloc(HandleType::SamplerYcbcrConversion, |q| {
                dev.transport.consumed_cmd_seq(q)
            }) {
                Some(handle) => handle,
                None => return vk::Result::ERROR_TOO_MANY_OBJECTS,
            }
        };
        let mut w = BinWriter::with_capacity(64);
        CreateSamplerYcbcrConversionReq {
            conversion_handle: conv_h,
            format: ci.format.as_raw(),
            ycbcr_model: ci.ycbcr_model.as_raw(),
            ycbcr_range: ci.ycbcr_range.as_raw(),
            components: [
                ci.components.r.as_raw(),
                ci.components.g.as_raw(),
                ci.components.b.as_raw(),
                ci.components.a.as_raw(),
            ],
            x_chroma_offset: ci.x_chroma_offset.as_raw(),
            y_chroma_offset: ci.y_chroma_offset.as_raw(),
            chroma_filter: ci.chroma_filter.as_raw(),
            force_explicit_reconstruction: ci.force_explicit_reconstruction != vk::FALSE,
        }
        .encode(&mut w);
        let q = dev.transport.select_thread_queue();
        let Ok((_, resp_bytes)) = dev.transport.call_sync_on_queue(
            q,
            OP_VK_CREATE_SAMPLER_YCBCR,
            0,
            dev.context_id,
            w.as_slice(),
        ) else {
            dev.handles
                .lock()
                .free_quarantined(HandleType::SamplerYcbcrConversion, conv_h, q, 0);
            return vk::Result::ERROR_DEVICE_LOST;
        };
        let mut r = BinReader::new(&resp_bytes);
        let vr = VkResultResp::decode(&mut r)
            .map(|vr| vk::Result::from_raw(vr.vk_result))
            .unwrap_or(vk::Result::ERROR_INITIALIZATION_FAILED);
        if vr != vk::Result::SUCCESS {
            dev.handles
                .lock()
                .free_quarantined(HandleType::SamplerYcbcrConversion, conv_h, q, 0);
            return vr;
        }
        // SAFETY: `p_ycbcr_conversion` checked non-null above.
        unsafe {
            *p_ycbcr_conversion = vk::SamplerYcbcrConversion::from_raw(conv_h.raw());
        }
        vk::Result::SUCCESS
    })
}

pub(crate) unsafe extern "system" fn vk_destroy_sampler_ycbcr_conversion(
    device: vk::Device,
    ycbcr_conversion: vk::SamplerYcbcrConversion,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
) {
    ffi_guard((), || {
        destroy_simple_handle(
            device,
            HandleType::SamplerYcbcrConversion,
            OP_VK_DESTROY_SAMPLER_YCBCR,
            ycbcr_conversion.as_raw(),
        );
    });
}

pub(crate) unsafe extern "system" fn vk_get_device_group_peer_memory_features(
    _device: vk::Device,
    _heap_index: u32,
    _local_device_index: u32,
    _remote_device_index: u32,
    p_peer_memory_features: *mut vk::PeerMemoryFeatureFlags,
) {
    ffi_guard((), || {
        if !p_peer_memory_features.is_null() {
            // SAFETY: Single-device group; `p_peer_memory_features` checked non-null.
            unsafe {
                *p_peer_memory_features = vk::PeerMemoryFeatureFlags::COPY_SRC
                    | vk::PeerMemoryFeatureFlags::COPY_DST
                    | vk::PeerMemoryFeatureFlags::GENERIC_SRC
                    | vk::PeerMemoryFeatureFlags::GENERIC_DST;
            }
        }
    });
}

pub(crate) unsafe extern "system" fn vk_get_image_subresource_layout(
    device: vk::Device,
    image: vk::Image,
    p_subresource: *const vk::ImageSubresource,
    p_layout: *mut vk::SubresourceLayout,
) {
    ffi_guard((), || {
        // SAFETY: `device` is a valid dispatchable `IcdDevice`.
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return;
        };
        if p_subresource.is_null() || p_layout.is_null() {
            return;
        }
        // SAFETY: `p_subresource` checked non-null above.
        let sub = unsafe { &*p_subresource };
        let img_h = HeliosHandle(image.as_raw());
        let q = dev.transport.select_thread_queue();
        ensure_deps_on_queue(&dev, q, &[img_h]);
        let mut w = BinWriter::with_capacity(24);
        GetImageSubresourceLayoutReq {
            image_handle: img_h,
            aspect_mask: sub.aspect_mask.as_raw(),
            mip_level: sub.mip_level,
            array_layer: sub.array_layer,
        }
        .encode(&mut w);
        if let Ok((_, resp_bytes)) = dev.transport.call_sync_on_queue(
            q,
            OP_VK_GET_IMAGE_SUBRESOURCE_LAYOUT,
            0,
            dev.context_id,
            w.as_slice(),
        ) {
            let mut r = BinReader::new(&resp_bytes);
            if let Ok(resp) = ImageSubresourceLayoutResp::decode(&mut r) {
                // SAFETY: `p_layout` checked non-null above.
                unsafe {
                    *p_layout = vk::SubresourceLayout {
                        offset: resp.offset,
                        size: resp.size,
                        row_pitch: resp.row_pitch,
                        array_pitch: resp.array_pitch,
                        depth_pitch: resp.depth_pitch,
                    };
                }
            }
        }
    });
}
