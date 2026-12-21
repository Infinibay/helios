//! Image views, buffer views, samplers, YCbCr conversions, and image subresource layouts.

use super::*;

impl VmVkDevice {
    // -----------------------------------------------------------------------
    // Image Views, Buffer Views, Samplers & Subresource Layouts
    // -----------------------------------------------------------------------

    pub(crate) fn handle_create_image_view(
        &mut self,
        req: CreateImageViewReq,
        wants_reply: bool,
        seq_id: u64,
        queue_id: u16,
        status_block: Option<StatusBlockRef<'_>>,
    ) -> DispatchOutcome {
        let Ok(img) = self.images.get(req.image_handle) else {
            let err = vk::Result::ERROR_INITIALIZATION_FAILED.as_raw();
            let _ = self.image_views.insert_poisoned(req.view_handle, err);
            return self.fail_or_poison(
                wants_reply,
                seq_id,
                queue_id,
                op::OP_VK_CREATE_IMAGE_VIEW,
                req.view_handle,
                err,
                HeliosErrorCode::InvalidHandle,
                "unknown image handle for CreateImageView",
                status_block,
            );
        };
        let mut usage_ci =
            vk::ImageViewUsageCreateInfo::default().usage(vk::ImageUsageFlags::from_raw(req.usage));
        let mut min_lod_ci = vk::ImageViewMinLodCreateInfoEXT::default().min_lod(req.min_lod);
        let mut ivci = vk::ImageViewCreateInfo::default()
            .flags(vk::ImageViewCreateFlags::from_raw(req.flags))
            .image(img.vk_image)
            .view_type(vk::ImageViewType::from_raw(req.view_type))
            .format(vk::Format::from_raw(req.format))
            .components(vk::ComponentMapping {
                r: vk::ComponentSwizzle::from_raw(req.components[0]),
                g: vk::ComponentSwizzle::from_raw(req.components[1]),
                b: vk::ComponentSwizzle::from_raw(req.components[2]),
                a: vk::ComponentSwizzle::from_raw(req.components[3]),
            })
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::from_raw(req.aspect_mask),
                base_mip_level: req.base_mip_level,
                level_count: req.level_count,
                base_array_layer: req.base_array_layer,
                layer_count: req.layer_count,
            });
        if req.usage != 0 {
            ivci = ivci.push_next(&mut usage_ci);
        }
        if req.min_lod > 0.0 && self.active_image_view_min_lod {
            ivci = ivci.push_next(&mut min_lod_ci);
        }
        // SAFETY: `img.vk_image` belongs to `self.device` and `ivci` is a valid stack struct.
        match unsafe { self.device.create_image_view(&ivci, None) } {
            Ok(vk_view) => {
                if let Err(e) = self.image_views.insert(req.view_handle, vk_view) {
                    // SAFETY: Clean up created image view on slab insert error.
                    unsafe {
                        self.device.destroy_image_view(vk_view, None);
                    }
                    return self.fail_or_poison(
                        wants_reply,
                        seq_id,
                        queue_id,
                        op::OP_VK_CREATE_IMAGE_VIEW,
                        req.view_handle,
                        e.vk_result(),
                        HeliosErrorCode::InvalidHandle,
                        format!("CreateImageView slab insert failed: {e:?}"),
                        status_block,
                    );
                }
                self.ok_if_sync(wants_reply)
            }
            Err(e) => {
                let _ = self
                    .image_views
                    .insert_poisoned(req.view_handle, e.as_raw());
                self.fail_or_poison(
                    wants_reply,
                    seq_id,
                    queue_id,
                    op::OP_VK_CREATE_IMAGE_VIEW,
                    req.view_handle,
                    e.as_raw(),
                    HeliosErrorCode::InternalError,
                    format!("vkCreateImageView failed: {e:?}"),
                    status_block,
                )
            }
        }
    }

    pub(crate) fn handle_create_buffer_view(
        &mut self,
        req: CreateBufferViewReq,
        wants_reply: bool,
        seq_id: u64,
        queue_id: u16,
        status_block: Option<StatusBlockRef<'_>>,
    ) -> DispatchOutcome {
        let Some(vk_buf) = self
            .buffers
            .get(req.buffer_handle)
            .ok()
            .and_then(|b| b.vk_buffer)
        else {
            let err = vk::Result::ERROR_INITIALIZATION_FAILED.as_raw();
            let _ = self.buffer_views.insert_poisoned(req.view_handle, err);
            return self.fail_or_poison(
                wants_reply,
                seq_id,
                queue_id,
                op::OP_VK_CREATE_BUFFER_VIEW,
                req.view_handle,
                err,
                HeliosErrorCode::InvalidHandle,
                "buffer not bound or unknown for CreateBufferView",
                status_block,
            );
        };
        let bvci = vk::BufferViewCreateInfo::default()
            .flags(vk::BufferViewCreateFlags::from_raw(req.flags))
            .buffer(vk_buf)
            .format(vk::Format::from_raw(req.format))
            .offset(req.offset)
            .range(req.range);
        // SAFETY: `vk_buf` belongs to `self.device`.
        match unsafe { self.device.create_buffer_view(&bvci, None) } {
            Ok(vk_bv) => {
                if let Err(e) = self.buffer_views.insert(req.view_handle, vk_bv) {
                    // SAFETY: Clean up created buffer view on slab insert error.
                    unsafe {
                        self.device.destroy_buffer_view(vk_bv, None);
                    }
                    return self.fail_or_poison(
                        wants_reply,
                        seq_id,
                        queue_id,
                        op::OP_VK_CREATE_BUFFER_VIEW,
                        req.view_handle,
                        e.vk_result(),
                        HeliosErrorCode::InvalidHandle,
                        format!("CreateBufferView slab insert failed: {e:?}"),
                        status_block,
                    );
                }
                self.ok_if_sync(wants_reply)
            }
            Err(e) => {
                let _ = self
                    .buffer_views
                    .insert_poisoned(req.view_handle, e.as_raw());
                self.fail_or_poison(
                    wants_reply,
                    seq_id,
                    queue_id,
                    op::OP_VK_CREATE_BUFFER_VIEW,
                    req.view_handle,
                    e.as_raw(),
                    HeliosErrorCode::InternalError,
                    format!("vkCreateBufferView failed: {e:?}"),
                    status_block,
                )
            }
        }
    }

    pub(crate) fn handle_create_sampler(
        &mut self,
        req: CreateSamplerReq,
        wants_reply: bool,
        seq_id: u64,
        queue_id: u16,
        status_block: Option<StatusBlockRef<'_>>,
    ) -> DispatchOutcome {
        let anisotropy_ok = self.caps.supported_features10.sampler_anisotropy != 0;
        let is_custom_border = matches!(
            vk::BorderColor::from_raw(req.border_color),
            vk::BorderColor::FLOAT_CUSTOM_EXT | vk::BorderColor::INT_CUSTOM_EXT
        );
        let cbc_ok = self.caps.supports_custom_border_color_feature
            && req.has_custom_border_color
            && is_custom_border;
        let eff_border_color = if is_custom_border && !cbc_ok {
            vk::BorderColor::FLOAT_TRANSPARENT_BLACK
        } else {
            vk::BorderColor::from_raw(req.border_color)
        };
        let mut cbc_info = vk::SamplerCustomBorderColorCreateInfoEXT::default()
            .custom_border_color(vk::ClearColorValue {
                uint32: req.custom_border_color,
            })
            .format(vk::Format::from_raw(req.custom_border_format));
        let mut reduction_info = vk::SamplerReductionModeCreateInfo::default()
            .reduction_mode(vk::SamplerReductionMode::from_raw(req.reduction_mode));
        let mut border_swizzle_info =
            vk::SamplerBorderColorComponentMappingCreateInfoEXT::default()
                .components(vk::ComponentMapping {
                    r: vk::ComponentSwizzle::from_raw(req.border_swizzle[0]),
                    g: vk::ComponentSwizzle::from_raw(req.border_swizzle[1]),
                    b: vk::ComponentSwizzle::from_raw(req.border_swizzle[2]),
                    a: vk::ComponentSwizzle::from_raw(req.border_swizzle[3]),
                })
                .srgb(req.border_swizzle_srgb);
        let mut sci = vk::SamplerCreateInfo::default()
            .flags(vk::SamplerCreateFlags::from_raw(req.flags))
            .mag_filter(vk::Filter::from_raw(req.mag_filter))
            .min_filter(vk::Filter::from_raw(req.min_filter))
            .mipmap_mode(vk::SamplerMipmapMode::from_raw(req.mipmap_mode))
            .address_mode_u(vk::SamplerAddressMode::from_raw(req.address_mode_u))
            .address_mode_v(vk::SamplerAddressMode::from_raw(req.address_mode_v))
            .address_mode_w(vk::SamplerAddressMode::from_raw(req.address_mode_w))
            .mip_lod_bias(req.mip_lod_bias)
            .anisotropy_enable(req.anisotropy_enable && anisotropy_ok)
            .max_anisotropy(req.max_anisotropy.max(1.0))
            .compare_enable(req.compare_enable)
            .compare_op(vk::CompareOp::from_raw(req.compare_op))
            .min_lod(req.min_lod)
            .max_lod(req.max_lod)
            .border_color(eff_border_color)
            .unnormalized_coordinates(req.unnormalized_coordinates);
        if cbc_ok {
            sci = sci.push_next(&mut cbc_info);
        }
        if req.reduction_mode != 0 && self.caps.supported_features12.sampler_filter_minmax {
            sci = sci.push_next(&mut reduction_info);
        }
        if req.has_border_swizzle && self.active_border_color_swizzle {
            sci = sci.push_next(&mut border_swizzle_info);
        }
        // SAFETY: `sci` is a valid stack struct.
        match unsafe { self.device.create_sampler(&sci, None) } {
            Ok(vk_sampler) => {
                if let Err(e) = self.samplers.insert(req.sampler_handle, vk_sampler) {
                    // SAFETY: Clean up sampler on slab insert error.
                    unsafe {
                        self.device.destroy_sampler(vk_sampler, None);
                    }
                    return self.fail_or_poison(
                        wants_reply,
                        seq_id,
                        queue_id,
                        op::OP_VK_CREATE_SAMPLER,
                        req.sampler_handle,
                        e.vk_result(),
                        HeliosErrorCode::InvalidHandle,
                        format!("CreateSampler slab insert failed: {e:?}"),
                        status_block,
                    );
                }
                self.ok_if_sync(wants_reply)
            }
            Err(e) => {
                let _ = self
                    .samplers
                    .insert_poisoned(req.sampler_handle, e.as_raw());
                self.fail_or_poison(
                    wants_reply,
                    seq_id,
                    queue_id,
                    op::OP_VK_CREATE_SAMPLER,
                    req.sampler_handle,
                    e.as_raw(),
                    HeliosErrorCode::InternalError,
                    format!("vkCreateSampler failed: {e:?}"),
                    status_block,
                )
            }
        }
    }

    pub(crate) fn handle_create_sampler_ycbcr(
        &mut self,
        req: CreateSamplerYcbcrConversionReq,
        wants_reply: bool,
        seq_id: u64,
        queue_id: u16,
        status_block: Option<StatusBlockRef<'_>>,
    ) -> DispatchOutcome {
        if !self.caps.supported_features11.sampler_ycbcr_conversion {
            let err = vk::Result::ERROR_FEATURE_NOT_PRESENT.as_raw();
            let _ = self
                .ycbcr_conversions
                .insert_poisoned(req.conversion_handle, err);
            return self.fail_or_poison(
                wants_reply,
                seq_id,
                queue_id,
                op::OP_VK_CREATE_SAMPLER_YCBCR,
                req.conversion_handle,
                err,
                HeliosErrorCode::UnsupportedFeature,
                "samplerYcbcrConversion feature not supported on host GPU",
                status_block,
            );
        }
        let ci = vk::SamplerYcbcrConversionCreateInfo::default()
            .format(vk::Format::from_raw(req.format))
            .ycbcr_model(vk::SamplerYcbcrModelConversion::from_raw(req.ycbcr_model))
            .ycbcr_range(vk::SamplerYcbcrRange::from_raw(req.ycbcr_range))
            .components(vk::ComponentMapping {
                r: vk::ComponentSwizzle::from_raw(req.components[0]),
                g: vk::ComponentSwizzle::from_raw(req.components[1]),
                b: vk::ComponentSwizzle::from_raw(req.components[2]),
                a: vk::ComponentSwizzle::from_raw(req.components[3]),
            })
            .x_chroma_offset(vk::ChromaLocation::from_raw(req.x_chroma_offset))
            .y_chroma_offset(vk::ChromaLocation::from_raw(req.y_chroma_offset))
            .chroma_filter(vk::Filter::from_raw(req.chroma_filter))
            .force_explicit_reconstruction(req.force_explicit_reconstruction);
        // SAFETY: `ci` is a valid stack struct and `sampler_ycbcr_conversion` is enabled.
        match unsafe { self.device.create_sampler_ycbcr_conversion(&ci, None) } {
            Ok(conv) => {
                if let Err(e) = self.ycbcr_conversions.insert(req.conversion_handle, conv) {
                    // SAFETY: Clean up conversion on slab insert failure.
                    unsafe {
                        self.device.destroy_sampler_ycbcr_conversion(conv, None);
                    }
                    return self.fail_or_poison(
                        wants_reply,
                        seq_id,
                        queue_id,
                        op::OP_VK_CREATE_SAMPLER_YCBCR,
                        req.conversion_handle,
                        e.vk_result(),
                        HeliosErrorCode::InvalidHandle,
                        format!("CreateSamplerYcbcrConversion slab insert failed: {e:?}"),
                        status_block,
                    );
                }
                self.ok_if_sync(wants_reply)
            }
            Err(e) => {
                let _ = self
                    .ycbcr_conversions
                    .insert_poisoned(req.conversion_handle, e.as_raw());
                self.fail_or_poison(
                    wants_reply,
                    seq_id,
                    queue_id,
                    op::OP_VK_CREATE_SAMPLER_YCBCR,
                    req.conversion_handle,
                    e.as_raw(),
                    HeliosErrorCode::InternalError,
                    format!("vkCreateSamplerYcbcrConversion failed: {e:?}"),
                    status_block,
                )
            }
        }
    }

    pub(crate) fn handle_get_image_subresource_layout(
        &self,
        req: GetImageSubresourceLayoutReq,
    ) -> DispatchOutcome {
        let Ok(img) = self.images.get(req.image_handle) else {
            return DispatchOutcome::err_reply(
                vk::Result::ERROR_INITIALIZATION_FAILED.as_raw(),
                HeliosErrorCode::InvalidHandle,
                "unknown image handle for GetImageSubresourceLayout",
            );
        };
        let subres = vk::ImageSubresource {
            aspect_mask: vk::ImageAspectFlags::from_raw(req.aspect_mask),
            mip_level: req.mip_level,
            array_layer: req.array_layer,
        };
        // SAFETY: `img.vk_image` belongs to `self.device`.
        let layout = unsafe {
            self.device
                .get_image_subresource_layout(img.vk_image, subres)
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
}
