//! Full Vulkan 1.3 object creation, query, descriptor, pipeline, render pass, framebuffer,
//! query pool, event, and timeline semaphore handlers for `VmVkDevice` (C7, Spec 03).

use crate::device::{
    DescriptorSetEntry, DispatchOutcome, HostDescriptorPoolEntry, QueryPoolEntry, VmVkDevice,
};
use ash::vk;
use helios_proto::codec::BinWriter;
use helios_proto::handle::HeliosHandle;
use helios_proto::opcodes::{self as op, HeliosErrorCode};
use helios_proto::vulkan::{
    AllocateDescriptorSetsReq, CreateBufferViewReq, CreateComputePipelinesReq,
    CreateDescriptorPoolReq, CreateDescriptorSetLayoutReq, CreateEventReq, CreateFramebufferReq,
    CreateGraphicsPipelinesReq, CreateImageViewReq, CreatePipelineCacheReq,
    CreatePipelineLayoutReq, CreateQueryPoolReq, CreateRenderPassReq, CreateSamplerReq,
    CreateSamplerYcbcrConversionReq, FreeDescriptorSetsReq, GetEventStatusReq,
    GetImageSubresourceLayoutReq, GetPipelineCacheDataReq, GetPipelineCacheDataResp,
    GetQueryPoolResultsReq, GetQueryPoolResultsResp, GetSemaphoreCounterReq,
    GetSemaphoreCounterResp, ImageSubresourceLayoutResp, MergePipelineCachesReq,
    ResetDescriptorPoolReq, ResetEventReq, ResetQueryPoolReq, SetEventReq, SignalSemaphoreReq,
    UpdateDescriptorSetsReq, VkResultResp, WaitSemaphoresReq,
};
use helios_shm::StatusBlockRef;
use std::collections::HashSet;
use std::ffi::CString;

fn validate_spec_map_entries(
    entries: &[helios_proto::vulkan::SpecializationMapEntryDesc],
    spec_data_len: usize,
) -> bool {
    entries.iter().all(|e| {
        (e.offset as usize)
            .checked_add(e.size as usize)
            .is_some_and(|end| end <= spec_data_len)
    })
}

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
        let mut usage_ci = vk::ImageViewUsageCreateInfo::default()
            .usage(vk::ImageUsageFlags::from_raw(req.usage));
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
                let _ = self.image_views.insert_poisoned(req.view_handle, e.as_raw());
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
        let mut border_swizzle_info = vk::SamplerBorderColorComponentMappingCreateInfoEXT::default()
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

    // -----------------------------------------------------------------------
    // Descriptor Set Layouts, Descriptor Pools, Descriptor Sets & Updates
    // -----------------------------------------------------------------------

    pub(crate) fn handle_create_desc_set_layout(
        &mut self,
        req: CreateDescriptorSetLayoutReq,
        wants_reply: bool,
        seq_id: u64,
        queue_id: u16,
        status_block: Option<StatusBlockRef<'_>>,
    ) -> DispatchOutcome {
        // Resolve all immutable sampler arrays first so slices stay pinned during `create_descriptor_set_layout`.
        let mut imm_samplers_vecs: Vec<Vec<vk::Sampler>> = Vec::with_capacity(req.bindings.len());
        let mut binding_flags: Vec<vk::DescriptorBindingFlags> =
            Vec::with_capacity(req.bindings.len());
        let mut any_binding_flags = false;
        for b in &req.bindings {
            let mut sams = Vec::with_capacity(b.immutable_samplers.len());
            for &sh in &b.immutable_samplers {
                if let Ok(&s) = self.samplers.get(sh) {
                    sams.push(s);
                }
            }
            imm_samplers_vecs.push(sams);
            let bf = vk::DescriptorBindingFlags::from_raw(b.binding_flags);
            if !bf.is_empty() {
                any_binding_flags = true;
            }
            binding_flags.push(bf);
        }

        let mut vk_bindings = Vec::with_capacity(req.bindings.len());
        for (idx, b) in req.bindings.iter().enumerate() {
            let mut vb = vk::DescriptorSetLayoutBinding::default()
                .binding(b.binding)
                .descriptor_type(vk::DescriptorType::from_raw(b.descriptor_type))
                .descriptor_count(b.descriptor_count)
                .stage_flags(vk::ShaderStageFlags::from_raw(b.stage_flags));
            if !imm_samplers_vecs[idx].is_empty() {
                vb = vb.immutable_samplers(&imm_samplers_vecs[idx]);
            }
            vk_bindings.push(vb);
        }

        let mutable_type_vecs: Vec<Vec<vk::DescriptorType>> = req
            .mutable_descriptor_type_lists
            .iter()
            .map(|list| {
                list.iter()
                    .map(|&raw| vk::DescriptorType::from_raw(raw))
                    .collect()
            })
            .collect();
        let mutable_lists: Vec<vk::MutableDescriptorTypeListEXT<'_>> = mutable_type_vecs
            .iter()
            .map(|ts| vk::MutableDescriptorTypeListEXT::default().descriptor_types(ts))
            .collect();
        let mut mutable_ci = vk::MutableDescriptorTypeCreateInfoEXT::default()
            .mutable_descriptor_type_lists(&mutable_lists);
        let mut flags_ci =
            vk::DescriptorSetLayoutBindingFlagsCreateInfo::default().binding_flags(&binding_flags);
        let mut dsl_ci = vk::DescriptorSetLayoutCreateInfo::default()
            .flags(vk::DescriptorSetLayoutCreateFlags::from_raw(req.flags))
            .bindings(&vk_bindings);
        if any_binding_flags && self.caps.supported_features12.descriptor_indexing {
            dsl_ci = dsl_ci.push_next(&mut flags_ci);
        }
        if !mutable_lists.is_empty() && self.caps.supports_mutable_descriptor_type_feature {
            dsl_ci = dsl_ci.push_next(&mut mutable_ci);
        }

        // SAFETY: `vk_bindings`, `imm_samplers_vecs`, and `binding_flags` remain live across this call.
        match unsafe { self.device.create_descriptor_set_layout(&dsl_ci, None) } {
            Ok(vk_dsl) => {
                if let Err(e) = self
                    .descriptor_set_layouts
                    .insert(req.layout_handle, vk_dsl)
                {
                    // SAFETY: Clean up layout on slab insert failure.
                    unsafe {
                        self.device.destroy_descriptor_set_layout(vk_dsl, None);
                    }
                    return self.fail_or_poison(
                        wants_reply,
                        seq_id,
                        queue_id,
                        op::OP_VK_CREATE_DESC_SET_LAYOUT,
                        req.layout_handle,
                        e.vk_result(),
                        HeliosErrorCode::InvalidHandle,
                        format!("CreateDescriptorSetLayout slab insert failed: {e:?}"),
                        status_block,
                    );
                }
                self.ok_if_sync(wants_reply)
            }
            Err(e) => {
                let _ = self
                    .descriptor_set_layouts
                    .insert_poisoned(req.layout_handle, e.as_raw());
                self.fail_or_poison(
                    wants_reply,
                    seq_id,
                    queue_id,
                    op::OP_VK_CREATE_DESC_SET_LAYOUT,
                    req.layout_handle,
                    e.as_raw(),
                    HeliosErrorCode::InternalError,
                    format!("vkCreateDescriptorSetLayout failed: {e:?}"),
                    status_block,
                )
            }
        }
    }

    pub(crate) fn handle_create_desc_pool(
        &mut self,
        req: CreateDescriptorPoolReq,
        wants_reply: bool,
        seq_id: u64,
        queue_id: u16,
        status_block: Option<StatusBlockRef<'_>>,
    ) -> DispatchOutcome {
        let pool_sizes: Vec<vk::DescriptorPoolSize> = req
            .pool_sizes
            .iter()
            .map(|s| vk::DescriptorPoolSize {
                ty: vk::DescriptorType::from_raw(s.descriptor_type),
                descriptor_count: s.descriptor_count.max(1),
            })
            .collect();
        let mutable_type_lists: Vec<Vec<vk::DescriptorType>> = req
            .mutable_descriptor_type_lists
            .iter()
            .map(|list| {
                list.iter()
                    .map(|&raw| vk::DescriptorType::from_raw(raw))
                    .collect()
            })
            .collect();
        let mutable_lists: Vec<vk::MutableDescriptorTypeListEXT<'_>> = mutable_type_lists
            .iter()
            .map(|ts| vk::MutableDescriptorTypeListEXT::default().descriptor_types(ts))
            .collect();
        let mut mutable_ci = vk::MutableDescriptorTypeCreateInfoEXT::default()
            .mutable_descriptor_type_lists(&mutable_lists);
        let flags = vk::DescriptorPoolCreateFlags::from_raw(req.flags);
        let max_sets = req.max_sets.max(1);
        let mut ci = vk::DescriptorPoolCreateInfo::default()
            .flags(flags)
            .max_sets(max_sets)
            .pool_sizes(&pool_sizes);
        if !mutable_lists.is_empty() && self.caps.supports_mutable_descriptor_type_feature {
            ci = ci.push_next(&mut mutable_ci);
        }
        // SAFETY: `ci` borrows valid `pool_sizes` and `mutable_lists`.
        match unsafe { self.device.create_descriptor_pool(&ci, None) } {
            Ok(vk_pool) => {
                let entry = HostDescriptorPoolEntry {
                    flags,
                    max_sets,
                    pool_sizes,
                    mutable_type_lists,
                    pools: vec![vk_pool],
                    owned_sets: HashSet::new(),
                };
                if let Err(e) = self.descriptor_pools.insert(req.pool_handle, entry) {
                    // SAFETY: Clean up pool on slab insert error.
                    unsafe {
                        self.device.destroy_descriptor_pool(vk_pool, None);
                    }
                    return self.fail_or_poison(
                        wants_reply,
                        seq_id,
                        queue_id,
                        op::OP_VK_CREATE_DESC_POOL,
                        req.pool_handle,
                        e.vk_result(),
                        HeliosErrorCode::InvalidHandle,
                        format!("CreateDescriptorPool slab insert failed: {e:?}"),
                        status_block,
                    );
                }
                self.ok_if_sync(wants_reply)
            }
            Err(e) => {
                let _ = self
                    .descriptor_pools
                    .insert_poisoned(req.pool_handle, e.as_raw());
                self.fail_or_poison(
                    wants_reply,
                    seq_id,
                    queue_id,
                    op::OP_VK_CREATE_DESC_POOL,
                    req.pool_handle,
                    e.as_raw(),
                    HeliosErrorCode::InternalError,
                    format!("vkCreateDescriptorPool failed: {e:?}"),
                    status_block,
                )
            }
        }
    }

    pub(crate) fn handle_reset_desc_pool(
        &mut self,
        req: ResetDescriptorPoolReq,
        wants_reply: bool,
    ) -> DispatchOutcome {
        let evicted: Vec<HeliosHandle> =
            if let Ok(entry) = self.descriptor_pools.get_mut(req.pool_handle) {
                let sets: Vec<HeliosHandle> = entry.owned_sets.drain().collect();
                let flags = vk::DescriptorPoolResetFlags::from_raw(req.flags);
                // Destroy chained overflow pools on reset and keep the primary pool clean
                // so `entry.pools.len()` never saturates at the cap after repeated resets.
                if entry.pools.len() > 1 {
                    for overflow in entry.pools.drain(1..) {
                        // SAFETY: `overflow` belongs to `self.device` and all its sets are
                        // being implicitly freed by `vkResetDescriptorPool`.
                        unsafe {
                            self.device.destroy_descriptor_pool(overflow, None);
                        }
                    }
                }
                for &pool in &entry.pools {
                    // SAFETY: `pool` belongs to `self.device`.
                    let _ = unsafe { self.device.reset_descriptor_pool(pool, flags) };
                }
                sets
            } else {
                Vec::new()
            };
        // Evict all descriptor sets that belonged to the reset pool so stale handles cannot UAF!
        for sh in evicted {
            let _ = self.descriptor_sets.remove(sh);
        }
        self.ok_if_sync(wants_reply)
    }

    pub(crate) fn handle_allocate_desc_sets(
        &mut self,
        req: AllocateDescriptorSetsReq,
        wants_reply: bool,
        seq_id: u64,
        queue_id: u16,
        status_block: Option<StatusBlockRef<'_>>,
    ) -> DispatchOutcome {
        if req.set_handles.len() != req.set_layouts.len() {
            return self.malformed(wants_reply);
        }
        let mut allocated_this_batch: Vec<HeliosHandle> = Vec::new();
        for (idx, (&set_h, &layout_h)) in req
            .set_handles
            .iter()
            .zip(req.set_layouts.iter())
            .enumerate()
        {
            let Ok(&vk_layout) = self.descriptor_set_layouts.get(layout_h) else {
                let err = vk::Result::ERROR_INITIALIZATION_FAILED.as_raw();
                let _ = self.descriptor_sets.insert_poisoned(set_h, err);
                return self.fail_or_poison(
                    wants_reply,
                    seq_id,
                    queue_id,
                    op::OP_VK_ALLOCATE_DESC_SETS,
                    set_h,
                    err,
                    HeliosErrorCode::InvalidHandle,
                    "unknown descriptor set layout",
                    status_block,
                );
            };
            let var_count = req.variable_descriptor_counts.get(idx).copied();
            match self.allocate_descriptor_set_with_chaining_opt_var(
                req.pool_handle,
                vk_layout,
                var_count,
            ) {
                Ok((vk_set, actual_pool)) => {
                    if let Err(e) = self.descriptor_sets.insert(
                        set_h,
                        DescriptorSetEntry {
                            vk_set,
                            pool_handle: req.pool_handle,
                            actual_vk_pool: actual_pool,
                        },
                    ) {
                        return self.fail_or_poison(
                            wants_reply,
                            seq_id,
                            queue_id,
                            op::OP_VK_ALLOCATE_DESC_SETS,
                            set_h,
                            e.vk_result(),
                            HeliosErrorCode::InvalidHandle,
                            format!("AllocateDescriptorSets slab insert failed: {e:?}"),
                            status_block,
                        );
                    }
                    if let Ok(pool_entry) = self.descriptor_pools.get_mut(req.pool_handle) {
                        pool_entry.owned_sets.insert(set_h);
                    }
                    allocated_this_batch.push(set_h);
                }
                Err(e) => {
                    // Per Vulkan spec, `VK_ERROR_OUT_OF_POOL_MEMORY` / `VK_ERROR_FRAGMENTED_POOL`
                    // is normal application control flow (app creates a new pool and retries) —
                    // never poison handles or send `FLAG_ERROR` on a sync reply!
                    if wants_reply
                        && matches!(
                            e,
                            vk::Result::ERROR_OUT_OF_POOL_MEMORY
                                | vk::Result::ERROR_FRAGMENTED_POOL
                        )
                    {
                        let can_free = self.descriptor_pools.get(req.pool_handle).is_ok_and(|p| {
                            p.flags
                                .contains(vk::DescriptorPoolCreateFlags::FREE_DESCRIPTOR_SET)
                        });
                        for prev_h in allocated_this_batch {
                            if let Ok(Some(ds)) = self.descriptor_sets.remove(prev_h) {
                                if let Ok(pool_entry) =
                                    self.descriptor_pools.get_mut(ds.pool_handle)
                                {
                                    pool_entry.owned_sets.remove(&prev_h);
                                }
                                if can_free {
                                    // SAFETY: `ds.actual_vk_pool` has `FREE_DESCRIPTOR_SET`.
                                    let _ = unsafe {
                                        self.device
                                            .free_descriptor_sets(ds.actual_vk_pool, &[ds.vk_set])
                                    };
                                }
                            }
                        }
                        let mut w = BinWriter::with_capacity(8);
                        VkResultResp {
                            vk_result: e.as_raw(),
                        }
                        .encode(&mut w);
                        return DispatchOutcome::ok_reply(w.into_vec());
                    }
                    let _ = self.descriptor_sets.insert_poisoned(set_h, e.as_raw());
                    return self.fail_or_poison(
                        wants_reply,
                        seq_id,
                        queue_id,
                        op::OP_VK_ALLOCATE_DESC_SETS,
                        set_h,
                        e.as_raw(),
                        HeliosErrorCode::InternalError,
                        format!("vkAllocateDescriptorSets failed: {e:?}"),
                        status_block,
                    );
                }
            }
        }
        self.ok_if_sync(wants_reply)
    }

    pub(crate) fn handle_free_desc_sets(
        &mut self,
        req: FreeDescriptorSetsReq,
        wants_reply: bool,
    ) -> DispatchOutcome {
        let can_free = self.descriptor_pools.get(req.pool_handle).is_ok_and(|p| {
            p.flags
                .contains(vk::DescriptorPoolCreateFlags::FREE_DESCRIPTOR_SET)
        });
        for sh in req.set_handles {
            if let Ok(Some(ds)) = self.descriptor_sets.remove(sh) {
                if let Ok(pool_entry) = self.descriptor_pools.get_mut(ds.pool_handle) {
                    pool_entry.owned_sets.remove(&sh);
                }
                if can_free && ds.pool_handle == req.pool_handle {
                    // SAFETY: `ds.actual_vk_pool` was created with `FREE_DESCRIPTOR_SET`.
                    let _ = unsafe {
                        self.device
                            .free_descriptor_sets(ds.actual_vk_pool, &[ds.vk_set])
                    };
                }
            }
        }
        self.ok_if_sync(wants_reply)
    }

    pub(crate) fn handle_update_desc_sets(
        &mut self,
        req: UpdateDescriptorSetsReq,
        wants_reply: bool,
    ) -> DispatchOutcome {
        // Pre-resolve backing arrays so references inside `vk::WriteDescriptorSet` stay live.
        let mut image_vecs: Vec<Vec<vk::DescriptorImageInfo>> =
            Vec::with_capacity(req.writes.len());
        let mut buffer_vecs: Vec<Vec<vk::DescriptorBufferInfo>> =
            Vec::with_capacity(req.writes.len());
        let mut view_vecs: Vec<Vec<vk::BufferView>> = Vec::with_capacity(req.writes.len());
        let mut inline_structs: Vec<Option<vk::WriteDescriptorSetInlineUniformBlock<'_>>> =
            Vec::with_capacity(req.writes.len());

        for wr in &req.writes {
            let mut imgs = Vec::with_capacity(wr.image_infos.len());
            for ii in &wr.image_infos {
                let sampler = if ii.sampler.is_null() {
                    vk::Sampler::null()
                } else {
                    self.samplers
                        .get(ii.sampler)
                        .copied()
                        .unwrap_or(vk::Sampler::null())
                };
                let image_view = if ii.image_view.is_null() {
                    vk::ImageView::null()
                } else {
                    self.image_views
                        .get(ii.image_view)
                        .copied()
                        .unwrap_or(vk::ImageView::null())
                };
                imgs.push(vk::DescriptorImageInfo {
                    sampler,
                    image_view,
                    image_layout: vk::ImageLayout::from_raw(ii.image_layout),
                });
            }
            image_vecs.push(imgs);

            let mut bufs = Vec::with_capacity(wr.buffer_infos.len());
            for bi in &wr.buffer_infos {
                let buffer = if bi.buffer.is_null() {
                    vk::Buffer::null()
                } else {
                    self.buffers
                        .get(bi.buffer)
                        .ok()
                        .and_then(|b| b.vk_buffer)
                        .unwrap_or(vk::Buffer::null())
                };
                bufs.push(vk::DescriptorBufferInfo {
                    buffer,
                    offset: bi.offset,
                    range: bi.range,
                });
            }
            buffer_vecs.push(bufs);

            let mut views = Vec::with_capacity(wr.texel_buffer_views.len());
            for &vh in &wr.texel_buffer_views {
                let bv = if vh.is_null() {
                    vk::BufferView::null()
                } else {
                    self.buffer_views
                        .get(vh)
                        .copied()
                        .unwrap_or(vk::BufferView::null())
                };
                views.push(bv);
            }
            view_vecs.push(views);

            if !wr.inline_uniform_block.is_empty() {
                inline_structs.push(Some(
                    vk::WriteDescriptorSetInlineUniformBlock::default()
                        .data(&wr.inline_uniform_block),
                ));
            } else {
                inline_structs.push(None);
            }
        }

        let mut vk_writes = Vec::with_capacity(req.writes.len());
        for ((idx, wr), inline_opt) in req
            .writes
            .iter()
            .enumerate()
            .zip(inline_structs.iter_mut())
        {
            let Ok(dst_entry) = self.descriptor_sets.get(wr.dst_set) else {
                continue;
            };
            let mut wds = vk::WriteDescriptorSet::default()
                .dst_set(dst_entry.vk_set)
                .dst_binding(wr.dst_binding)
                .dst_array_element(wr.dst_array_element)
                .descriptor_type(vk::DescriptorType::from_raw(wr.descriptor_type));
            if !image_vecs[idx].is_empty() {
                wds = wds.image_info(&image_vecs[idx]);
            }
            if !buffer_vecs[idx].is_empty() {
                wds = wds.buffer_info(&buffer_vecs[idx]);
            }
            if !view_vecs[idx].is_empty() {
                wds = wds.texel_buffer_view(&view_vecs[idx]);
            }
            if let Some(iub) = inline_opt.as_mut() {
                wds = wds
                    .descriptor_count(wr.inline_uniform_block.len() as u32)
                    .push_next(iub);
            }
            // Never pass a WriteDescriptorSet with descriptor_count > 0 and all NULL info pointers!
            if wds.descriptor_count == 0 {
                continue;
            }
            vk_writes.push(wds);
        }

        let mut vk_copies = Vec::with_capacity(req.copies.len());
        for cp in &req.copies {
            let (Ok(src), Ok(dst)) = (
                self.descriptor_sets.get(cp.src_set),
                self.descriptor_sets.get(cp.dst_set),
            ) else {
                continue;
            };
            vk_copies.push(
                vk::CopyDescriptorSet::default()
                    .src_set(src.vk_set)
                    .src_binding(cp.src_binding)
                    .src_array_element(cp.src_array_element)
                    .dst_set(dst.vk_set)
                    .dst_binding(cp.dst_binding)
                    .dst_array_element(cp.dst_array_element)
                    .descriptor_count(cp.descriptor_count),
            );
        }

        if !vk_writes.is_empty() || !vk_copies.is_empty() {
            // SAFETY: All backing descriptor info vectors remain live across `update_descriptor_sets`.
            unsafe {
                self.device.update_descriptor_sets(&vk_writes, &vk_copies);
            }
        }
        self.ok_if_sync(wants_reply)
    }

    // -----------------------------------------------------------------------
    // Pipeline Layouts, Pipeline Caches & Graphics/Compute Pipelines
    // -----------------------------------------------------------------------

    pub(crate) fn handle_create_pipeline_layout(
        &mut self,
        req: CreatePipelineLayoutReq,
        wants_reply: bool,
        seq_id: u64,
        queue_id: u16,
        status_block: Option<StatusBlockRef<'_>>,
    ) -> DispatchOutcome {
        let mut set_layouts = Vec::with_capacity(req.set_layouts.len());
        for &lh in &req.set_layouts {
            match self.descriptor_set_layouts.get(lh) {
                Ok(&l) => set_layouts.push(l),
                Err(e) => {
                    let _ = self
                        .pipeline_layouts
                        .insert_poisoned(req.layout_handle, e.vk_result());
                    return self.fail_or_poison(
                        wants_reply,
                        seq_id,
                        queue_id,
                        op::OP_VK_CREATE_PIPELINE_LAYOUT,
                        req.layout_handle,
                        e.vk_result(),
                        HeliosErrorCode::InvalidHandle,
                        format!("unknown descriptor set layout in PipelineLayout: {e:?}"),
                        status_block,
                    );
                }
            }
        }
        let push_ranges: Vec<vk::PushConstantRange> = req
            .push_constant_ranges
            .iter()
            .map(|p| vk::PushConstantRange {
                stage_flags: vk::ShaderStageFlags::from_raw(p.stage_flags),
                offset: p.offset,
                size: p.size,
            })
            .collect();
        let ci = vk::PipelineLayoutCreateInfo::default()
            .flags(vk::PipelineLayoutCreateFlags::from_raw(req.flags))
            .set_layouts(&set_layouts)
            .push_constant_ranges(&push_ranges);
        // SAFETY: `set_layouts` and `push_ranges` remain live across `create_pipeline_layout`.
        match unsafe { self.device.create_pipeline_layout(&ci, None) } {
            Ok(vk_pl) => {
                if let Err(e) = self.pipeline_layouts.insert(req.layout_handle, vk_pl) {
                    // SAFETY: Clean up pipeline layout on slab insert failure.
                    unsafe {
                        self.device.destroy_pipeline_layout(vk_pl, None);
                    }
                    return self.fail_or_poison(
                        wants_reply,
                        seq_id,
                        queue_id,
                        op::OP_VK_CREATE_PIPELINE_LAYOUT,
                        req.layout_handle,
                        e.vk_result(),
                        HeliosErrorCode::InvalidHandle,
                        format!("CreatePipelineLayout slab insert failed: {e:?}"),
                        status_block,
                    );
                }
                self.ok_if_sync(wants_reply)
            }
            Err(e) => {
                let _ = self
                    .pipeline_layouts
                    .insert_poisoned(req.layout_handle, e.as_raw());
                self.fail_or_poison(
                    wants_reply,
                    seq_id,
                    queue_id,
                    op::OP_VK_CREATE_PIPELINE_LAYOUT,
                    req.layout_handle,
                    e.as_raw(),
                    HeliosErrorCode::InternalError,
                    format!("vkCreatePipelineLayout failed: {e:?}"),
                    status_block,
                )
            }
        }
    }

    pub(crate) fn handle_create_pipeline_cache(
        &mut self,
        req: CreatePipelineCacheReq,
        wants_reply: bool,
        seq_id: u64,
        queue_id: u16,
        status_block: Option<StatusBlockRef<'_>>,
    ) -> DispatchOutcome {
        // Security invariant (Spec 03 §4.2): NEVER ingest guest pInitialData; seed ONLY from trusted host PipelineCas!
        let host_seed = self.pipeline_cas.read_initial_data();
        let ci = vk::PipelineCacheCreateInfo::default()
            .flags(vk::PipelineCacheCreateFlags::from_raw(req.flags))
            .initial_data(&host_seed);
        // SAFETY: `host_seed` was produced exclusively by the trusted host Vulkan driver.
        match unsafe { self.device.create_pipeline_cache(&ci, None) } {
            Ok(vk_pc) => {
                if let Err(e) = self.pipeline_caches.insert(req.cache_handle, vk_pc) {
                    // SAFETY: Clean up pipeline cache on slab insert failure.
                    unsafe {
                        self.device.destroy_pipeline_cache(vk_pc, None);
                    }
                    return self.fail_or_poison(
                        wants_reply,
                        seq_id,
                        queue_id,
                        op::OP_VK_CREATE_PIPELINE_CACHE,
                        req.cache_handle,
                        e.vk_result(),
                        HeliosErrorCode::InvalidHandle,
                        format!("CreatePipelineCache slab insert failed: {e:?}"),
                        status_block,
                    );
                }
                self.ok_if_sync(wants_reply)
            }
            Err(e) => {
                let _ = self
                    .pipeline_caches
                    .insert_poisoned(req.cache_handle, e.as_raw());
                self.fail_or_poison(
                    wants_reply,
                    seq_id,
                    queue_id,
                    op::OP_VK_CREATE_PIPELINE_CACHE,
                    req.cache_handle,
                    e.as_raw(),
                    HeliosErrorCode::InternalError,
                    format!("vkCreatePipelineCache failed: {e:?}"),
                    status_block,
                )
            }
        }
    }

    pub(crate) fn handle_merge_pipeline_caches(
        &mut self,
        req: MergePipelineCachesReq,
        wants_reply: bool,
    ) -> DispatchOutcome {
        if let Ok(&dst) = self.pipeline_caches.get(req.dst_cache) {
            let mut srcs = Vec::with_capacity(req.src_caches.len());
            for &sh in &req.src_caches {
                if let Ok(&sc) = self.pipeline_caches.get(sh) {
                    srcs.push(sc);
                }
            }
            if !srcs.is_empty() {
                // SAFETY: `dst` and `srcs` belong to `self.device`.
                let _ = unsafe { self.device.merge_pipeline_caches(dst, &srcs) };
            }
        }
        self.ok_if_sync(wants_reply)
    }

    pub(crate) fn handle_get_pipeline_cache_data(
        &self,
        req: GetPipelineCacheDataReq,
    ) -> DispatchOutcome {
        let Ok(&cache) = self.pipeline_caches.get(req.cache_handle) else {
            return DispatchOutcome::err_reply(
                vk::Result::ERROR_INITIALIZATION_FAILED.as_raw(),
                HeliosErrorCode::InvalidHandle,
                "unknown pipeline cache handle",
            );
        };
        // SAFETY: `cache` belongs to `self.device`.
        match unsafe { self.device.get_pipeline_cache_data(cache) } {
            Ok(mut data) => {
                // Opportunistically feed newly compiled pipelines into cross-VM PipelineCas.
                let _ = self.pipeline_cas.store_host_generated_blob(&data);
                // Keep guest wire replies safely within the SHM H2G bulk arena max slice
                // (1 MiB on canonical 4 MiB/queue 50/50 split). Because the host already
                // persists the full native binary blob in `self.pipeline_cas`, returning an
                // empty guest cache blob when the native cache exceeds the wire cap is 100%
                // Vulkan-spec compliant and never truncates or overflows H2G bulk transport.
                const MAX_GUEST_PIPELINE_CACHE_WIRE_BYTES: usize = 768 * 1024;
                if data.len() > MAX_GUEST_PIPELINE_CACHE_WIRE_BYTES {
                    log::debug!(
                        "vkGetPipelineCacheData blob ({} bytes) exceeds guest H2G wire cap ({}); persisted in host PipelineCas",
                        data.len(),
                        MAX_GUEST_PIPELINE_CACHE_WIRE_BYTES
                    );
                    data.clear();
                } else if req.max_bytes > 0 && data.len() > req.max_bytes as usize {
                    data.truncate(req.max_bytes as usize);
                }
                let mut w = BinWriter::new();
                let _ = GetPipelineCacheDataResp { vk_result: 0, data }.encode(&mut w);
                DispatchOutcome::ok_reply(w.into_vec())
            }
            Err(e) => DispatchOutcome::err_reply(
                e.as_raw(),
                HeliosErrorCode::InternalError,
                format!("vkGetPipelineCacheData failed: {e:?}"),
            ),
        }
    }

    pub(crate) fn handle_create_compute_pipelines(
        &mut self,
        req: CreateComputePipelinesReq,
        wants_reply: bool,
        seq_id: u64,
        queue_id: u16,
        status_block: Option<StatusBlockRef<'_>>,
    ) -> DispatchOutcome {
        let cache = if req.pipeline_cache.is_null() {
            self.shared_pipeline_cache
        } else {
            self.pipeline_caches
                .get(req.pipeline_cache)
                .copied()
                .unwrap_or(self.shared_pipeline_cache)
        };

        for desc in req.pipelines {
            let Ok(sh) = self.shader_modules.get(desc.stage.module) else {
                let err = vk::Result::ERROR_INITIALIZATION_FAILED.as_raw();
                let _ = self.pipelines.insert_poisoned(desc.pipeline_handle, err);
                return self.fail_or_poison(
                    wants_reply,
                    seq_id,
                    queue_id,
                    op::OP_VK_CREATE_COMPUTE_PIPELINES,
                    desc.pipeline_handle,
                    err,
                    HeliosErrorCode::InvalidHandle,
                    "unknown shader module in CreateComputePipelines",
                    status_block,
                );
            };
            let vk_module = sh.vk_module;
            let Ok(&layout) = self.pipeline_layouts.get(desc.layout) else {
                let err = vk::Result::ERROR_INITIALIZATION_FAILED.as_raw();
                let _ = self.pipelines.insert_poisoned(desc.pipeline_handle, err);
                return self.fail_or_poison(
                    wants_reply,
                    seq_id,
                    queue_id,
                    op::OP_VK_CREATE_COMPUTE_PIPELINES,
                    desc.pipeline_handle,
                    err,
                    HeliosErrorCode::InvalidHandle,
                    "unknown pipeline layout in CreateComputePipelines",
                    status_block,
                );
            };
            if !validate_spec_map_entries(&desc.stage.spec_map_entries, desc.stage.spec_data.len())
            {
                let err = vk::Result::ERROR_INITIALIZATION_FAILED.as_raw();
                let _ = self.pipelines.insert_poisoned(desc.pipeline_handle, err);
                return self.fail_or_poison(
                    wants_reply,
                    seq_id,
                    queue_id,
                    op::OP_VK_CREATE_COMPUTE_PIPELINES,
                    desc.pipeline_handle,
                    err,
                    HeliosErrorCode::MalformedPayload,
                    "specialization map entry offset + size exceeds spec_data",
                    status_block,
                );
            }

            match compile_compute_pipeline_raw(&self.device, cache, vk_module, layout, &desc) {
                Ok(vk_pipe) => {
                    if let Err(e) = self.pipelines.insert(desc.pipeline_handle, vk_pipe) {
                        // SAFETY: Clean up created pipeline on slab insert failure.
                        unsafe {
                            self.device.destroy_pipeline(vk_pipe, None);
                        }
                        return self.fail_or_poison(
                            wants_reply,
                            seq_id,
                            queue_id,
                            op::OP_VK_CREATE_COMPUTE_PIPELINES,
                            desc.pipeline_handle,
                            e.vk_result(),
                            HeliosErrorCode::InvalidHandle,
                            format!("CreateComputePipelines slab insert failed: {e:?}"),
                            status_block,
                        );
                    }
                }
                Err(e) => {
                    let _ = self
                        .pipelines
                        .insert_poisoned(desc.pipeline_handle, e.as_raw());
                    return self.fail_or_poison(
                        wants_reply,
                        seq_id,
                        queue_id,
                        op::OP_VK_CREATE_COMPUTE_PIPELINES,
                        desc.pipeline_handle,
                        e.as_raw(),
                        HeliosErrorCode::InternalError,
                        format!("vkCreateComputePipelines failed: {e:?}"),
                        status_block,
                    );
                }
            }
        }
        self.ok_if_sync(wants_reply)
    }

    /// Unlocked compute pipeline compilation: resolves handles under `dev_mutex`, drops
    /// `dev_mutex` while invoking `vkCreateComputePipelines` (caller holds `pipeline_dep_lock.read()`),
    /// then re-locks to insert created handles.
    pub(crate) fn handle_create_compute_pipelines_with_mutex(
        dev_mutex: &parking_lot::Mutex<VmVkDevice>,
        req: CreateComputePipelinesReq,
        wants_reply: bool,
        seq_id: u64,
        queue_id: u16,
        status_block: Option<StatusBlockRef<'_>>,
    ) -> DispatchOutcome {
        let (vk_dev, cache, resolved) = {
            let mut dev = dev_mutex.lock();
            if dev.is_device_lost() {
                return dev.device_lost_outcome(wants_reply);
            }
            let cache = if req.pipeline_cache.is_null() {
                dev.shared_pipeline_cache
            } else {
                dev.pipeline_caches
                    .get(req.pipeline_cache)
                    .copied()
                    .unwrap_or(dev.shared_pipeline_cache)
            };
            let mut resolved = Vec::with_capacity(req.pipelines.len());
            for desc in req.pipelines {
                let Ok(sh) = dev.shader_modules.get(desc.stage.module) else {
                    let err = vk::Result::ERROR_INITIALIZATION_FAILED.as_raw();
                    let _ = dev.pipelines.insert_poisoned(desc.pipeline_handle, err);
                    return dev.fail_or_poison(
                        wants_reply,
                        seq_id,
                        queue_id,
                        op::OP_VK_CREATE_COMPUTE_PIPELINES,
                        desc.pipeline_handle,
                        err,
                        HeliosErrorCode::InvalidHandle,
                        "unknown shader module in CreateComputePipelines",
                        status_block,
                    );
                };
                let vk_module = sh.vk_module;
                let Ok(&layout) = dev.pipeline_layouts.get(desc.layout) else {
                    let err = vk::Result::ERROR_INITIALIZATION_FAILED.as_raw();
                    let _ = dev.pipelines.insert_poisoned(desc.pipeline_handle, err);
                    return dev.fail_or_poison(
                        wants_reply,
                        seq_id,
                        queue_id,
                        op::OP_VK_CREATE_COMPUTE_PIPELINES,
                        desc.pipeline_handle,
                        err,
                        HeliosErrorCode::InvalidHandle,
                        "unknown pipeline layout in CreateComputePipelines",
                        status_block,
                    );
                };
                if !validate_spec_map_entries(
                    &desc.stage.spec_map_entries,
                    desc.stage.spec_data.len(),
                ) {
                    let err = vk::Result::ERROR_INITIALIZATION_FAILED.as_raw();
                    let _ = dev.pipelines.insert_poisoned(desc.pipeline_handle, err);
                    return dev.fail_or_poison(
                        wants_reply,
                        seq_id,
                        queue_id,
                        op::OP_VK_CREATE_COMPUTE_PIPELINES,
                        desc.pipeline_handle,
                        err,
                        HeliosErrorCode::MalformedPayload,
                        "specialization map entry offset + size exceeds spec_data",
                        status_block,
                    );
                }
                resolved.push((vk_module, layout, desc));
            }
            (std::sync::Arc::clone(&dev.device), cache, resolved)
        };

        let mut compiled = Vec::with_capacity(resolved.len());
        let mut first_err: Option<(HeliosHandle, vk::Result)> = None;
        for (vk_module, layout, desc) in &resolved {
            match compile_compute_pipeline_raw(&vk_dev, cache, *vk_module, *layout, desc) {
                Ok(vk_pipe) => compiled.push((desc.pipeline_handle, vk_pipe)),
                Err(e) => {
                    first_err = Some((desc.pipeline_handle, e));
                    break;
                }
            }
        }

        let mut dev = dev_mutex.lock();
        if let Some((bad_handle, e)) = first_err {
            for (_, p) in compiled {
                // SAFETY: Clean up compiled pipelines before returning error.
                unsafe {
                    dev.device.destroy_pipeline(p, None);
                }
            }
            let _ = dev.pipelines.insert_poisoned(bad_handle, e.as_raw());
            return dev.fail_or_poison(
                wants_reply,
                seq_id,
                queue_id,
                op::OP_VK_CREATE_COMPUTE_PIPELINES,
                bad_handle,
                e.as_raw(),
                HeliosErrorCode::InternalError,
                format!("vkCreateComputePipelines failed: {e:?}"),
                status_block,
            );
        }
        let mut iter = compiled.into_iter();
        while let Some((h, vk_pipe)) = iter.next() {
            if let Err(e) = dev.pipelines.insert(h, vk_pipe) {
                // SAFETY: Clean up this and any remaining uninserted pipelines.
                unsafe {
                    dev.device.destroy_pipeline(vk_pipe, None);
                    for (_, rem) in iter {
                        dev.device.destroy_pipeline(rem, None);
                    }
                }
                return dev.fail_or_poison(
                    wants_reply,
                    seq_id,
                    queue_id,
                    op::OP_VK_CREATE_COMPUTE_PIPELINES,
                    h,
                    e.vk_result(),
                    HeliosErrorCode::InvalidHandle,
                    format!("CreateComputePipelines slab insert failed: {e:?}"),
                    status_block,
                );
            }
        }
        dev.ok_if_sync(wants_reply)
    }

    pub(crate) fn handle_create_graphics_pipelines(
        &mut self,
        req: CreateGraphicsPipelinesReq,
        wants_reply: bool,
        seq_id: u64,
        queue_id: u16,
        status_block: Option<StatusBlockRef<'_>>,
    ) -> DispatchOutcome {
        let cache = if req.pipeline_cache.is_null() {
            self.shared_pipeline_cache
        } else {
            self.pipeline_caches
                .get(req.pipeline_cache)
                .copied()
                .unwrap_or(self.shared_pipeline_cache)
        };
        let pipe_caps = self.graphics_pipeline_caps();

        for desc in req.pipelines {
            let Ok(&layout) = self.pipeline_layouts.get(desc.layout) else {
                let err = vk::Result::ERROR_INITIALIZATION_FAILED.as_raw();
                let _ = self.pipelines.insert_poisoned(desc.pipeline_handle, err);
                return self.fail_or_poison(
                    wants_reply,
                    seq_id,
                    queue_id,
                    op::OP_VK_CREATE_GRAPHICS_PIPELINES,
                    desc.pipeline_handle,
                    err,
                    HeliosErrorCode::InvalidHandle,
                    "unknown pipeline layout in CreateGraphicsPipelines",
                    status_block,
                );
            };
            let render_pass = if desc.render_pass.is_null() {
                vk::RenderPass::null()
            } else {
                match self.render_passes.get(desc.render_pass) {
                    Ok(&rp) => rp,
                    Err(e) => {
                        let _ = self
                            .pipelines
                            .insert_poisoned(desc.pipeline_handle, e.vk_result());
                        return self.fail_or_poison(
                            wants_reply,
                            seq_id,
                            queue_id,
                            op::OP_VK_CREATE_GRAPHICS_PIPELINES,
                            desc.pipeline_handle,
                            e.vk_result(),
                            HeliosErrorCode::InvalidHandle,
                            format!("unknown render pass in CreateGraphicsPipelines: {e:?}"),
                            status_block,
                        );
                    }
                }
            };

            let mut stage_modules: Vec<vk::ShaderModule> = Vec::with_capacity(desc.stages.len());
            for s in &desc.stages {
                let Ok(sh) = self.shader_modules.get(s.module) else {
                    let err = vk::Result::ERROR_INITIALIZATION_FAILED.as_raw();
                    let _ = self.pipelines.insert_poisoned(desc.pipeline_handle, err);
                    return self.fail_or_poison(
                        wants_reply,
                        seq_id,
                        queue_id,
                        op::OP_VK_CREATE_GRAPHICS_PIPELINES,
                        desc.pipeline_handle,
                        err,
                        HeliosErrorCode::InvalidHandle,
                        "unknown shader module in CreateGraphicsPipelines",
                        status_block,
                    );
                };
                if !validate_spec_map_entries(&s.spec_map_entries, s.spec_data.len()) {
                    let err = vk::Result::ERROR_INITIALIZATION_FAILED.as_raw();
                    let _ = self.pipelines.insert_poisoned(desc.pipeline_handle, err);
                    return self.fail_or_poison(
                        wants_reply,
                        seq_id,
                        queue_id,
                        op::OP_VK_CREATE_GRAPHICS_PIPELINES,
                        desc.pipeline_handle,
                        err,
                        HeliosErrorCode::MalformedPayload,
                        "specialization map entry offset + size exceeds spec_data",
                        status_block,
                    );
                }
                stage_modules.push(sh.vk_module);
            }
            let raster_samples = desc.rasterization_samples.max(1);
            let min_sample_mask_words = raster_samples.div_ceil(32) as usize;
            if !desc.sample_mask.is_empty() && desc.sample_mask.len() < min_sample_mask_words {
                let err = vk::Result::ERROR_INITIALIZATION_FAILED.as_raw();
                let _ = self.pipelines.insert_poisoned(desc.pipeline_handle, err);
                return self.fail_or_poison(
                    wants_reply,
                    seq_id,
                    queue_id,
                    op::OP_VK_CREATE_GRAPHICS_PIPELINES,
                    desc.pipeline_handle,
                    err,
                    HeliosErrorCode::MalformedPayload,
                    "pSampleMask length smaller than ceil(rasterizationSamples / 32)",
                    status_block,
                );
            }

            match compile_graphics_pipeline_raw(
                &self.device,
                cache,
                layout,
                render_pass,
                &stage_modules,
                pipe_caps,
                &desc,
            ) {
                Ok(vk_pipe) => {
                    if let Err(e) = self.pipelines.insert(desc.pipeline_handle, vk_pipe) {
                        // SAFETY: Clean up created pipeline on slab insert failure.
                        unsafe {
                            self.device.destroy_pipeline(vk_pipe, None);
                        }
                        return self.fail_or_poison(
                            wants_reply,
                            seq_id,
                            queue_id,
                            op::OP_VK_CREATE_GRAPHICS_PIPELINES,
                            desc.pipeline_handle,
                            e.vk_result(),
                            HeliosErrorCode::InvalidHandle,
                            format!("CreateGraphicsPipelines slab insert failed: {e:?}"),
                            status_block,
                        );
                    }
                }
                Err(e) => {
                    let _ = self
                        .pipelines
                        .insert_poisoned(desc.pipeline_handle, e.as_raw());
                    return self.fail_or_poison(
                        wants_reply,
                        seq_id,
                        queue_id,
                        op::OP_VK_CREATE_GRAPHICS_PIPELINES,
                        desc.pipeline_handle,
                        e.as_raw(),
                        HeliosErrorCode::InternalError,
                        format!("vkCreateGraphicsPipelines failed: {e:?}"),
                        status_block,
                    );
                }
            }
        }
        self.ok_if_sync(wants_reply)
    }

    /// Unlocked graphics pipeline compilation: resolves handles under `dev_mutex`, drops
    /// `dev_mutex` while invoking `vkCreateGraphicsPipelines` (caller holds `pipeline_dep_lock.read()`),
    /// then re-locks to insert created handles.
    pub(crate) fn handle_create_graphics_pipelines_with_mutex(
        dev_mutex: &parking_lot::Mutex<VmVkDevice>,
        req: CreateGraphicsPipelinesReq,
        wants_reply: bool,
        seq_id: u64,
        queue_id: u16,
        status_block: Option<StatusBlockRef<'_>>,
    ) -> DispatchOutcome {
        let (vk_dev, cache, pipe_caps, resolved) = {
            let mut dev = dev_mutex.lock();
            if dev.is_device_lost() {
                return dev.device_lost_outcome(wants_reply);
            }
            let cache = if req.pipeline_cache.is_null() {
                dev.shared_pipeline_cache
            } else {
                dev.pipeline_caches
                    .get(req.pipeline_cache)
                    .copied()
                    .unwrap_or(dev.shared_pipeline_cache)
            };
            let pipe_caps = dev.graphics_pipeline_caps();
            let mut resolved = Vec::with_capacity(req.pipelines.len());
            for desc in req.pipelines {
                let Ok(&layout) = dev.pipeline_layouts.get(desc.layout) else {
                    let err = vk::Result::ERROR_INITIALIZATION_FAILED.as_raw();
                    let _ = dev.pipelines.insert_poisoned(desc.pipeline_handle, err);
                    return dev.fail_or_poison(
                        wants_reply,
                        seq_id,
                        queue_id,
                        op::OP_VK_CREATE_GRAPHICS_PIPELINES,
                        desc.pipeline_handle,
                        err,
                        HeliosErrorCode::InvalidHandle,
                        "unknown pipeline layout in CreateGraphicsPipelines",
                        status_block,
                    );
                };
                let render_pass = if desc.render_pass.is_null() {
                    vk::RenderPass::null()
                } else {
                    match dev.render_passes.get(desc.render_pass) {
                        Ok(&rp) => rp,
                        Err(e) => {
                            let _ = dev
                                .pipelines
                                .insert_poisoned(desc.pipeline_handle, e.vk_result());
                            return dev.fail_or_poison(
                                wants_reply,
                                seq_id,
                                queue_id,
                                op::OP_VK_CREATE_GRAPHICS_PIPELINES,
                                desc.pipeline_handle,
                                e.vk_result(),
                                HeliosErrorCode::InvalidHandle,
                                format!("unknown render pass in CreateGraphicsPipelines: {e:?}"),
                                status_block,
                            );
                        }
                    }
                };
                let mut stage_modules = Vec::with_capacity(desc.stages.len());
                for s in &desc.stages {
                    let Ok(sh) = dev.shader_modules.get(s.module) else {
                        let err = vk::Result::ERROR_INITIALIZATION_FAILED.as_raw();
                        let _ = dev.pipelines.insert_poisoned(desc.pipeline_handle, err);
                        return dev.fail_or_poison(
                            wants_reply,
                            seq_id,
                            queue_id,
                            op::OP_VK_CREATE_GRAPHICS_PIPELINES,
                            desc.pipeline_handle,
                            err,
                            HeliosErrorCode::InvalidHandle,
                            "unknown shader module in CreateGraphicsPipelines",
                            status_block,
                        );
                    };
                    if !validate_spec_map_entries(&s.spec_map_entries, s.spec_data.len()) {
                        let err = vk::Result::ERROR_INITIALIZATION_FAILED.as_raw();
                        let _ = dev.pipelines.insert_poisoned(desc.pipeline_handle, err);
                        return dev.fail_or_poison(
                            wants_reply,
                            seq_id,
                            queue_id,
                            op::OP_VK_CREATE_GRAPHICS_PIPELINES,
                            desc.pipeline_handle,
                            err,
                            HeliosErrorCode::MalformedPayload,
                            "specialization map entry offset + size exceeds spec_data",
                            status_block,
                        );
                    }
                    stage_modules.push(sh.vk_module);
                }
                let raster_samples = desc.rasterization_samples.max(1);
                let min_sample_mask_words = raster_samples.div_ceil(32) as usize;
                if !desc.sample_mask.is_empty() && desc.sample_mask.len() < min_sample_mask_words {
                    let err = vk::Result::ERROR_INITIALIZATION_FAILED.as_raw();
                    let _ = dev.pipelines.insert_poisoned(desc.pipeline_handle, err);
                    return dev.fail_or_poison(
                        wants_reply,
                        seq_id,
                        queue_id,
                        op::OP_VK_CREATE_GRAPHICS_PIPELINES,
                        desc.pipeline_handle,
                        err,
                        HeliosErrorCode::MalformedPayload,
                        "pSampleMask length smaller than ceil(rasterizationSamples / 32)",
                        status_block,
                    );
                }
                resolved.push((layout, render_pass, stage_modules, desc));
            }
            (
                std::sync::Arc::clone(&dev.device),
                cache,
                pipe_caps,
                resolved,
            )
        };

        let mut compiled = Vec::with_capacity(resolved.len());
        let mut first_err: Option<(HeliosHandle, vk::Result)> = None;
        for (layout, render_pass, stage_modules, desc) in &resolved {
            match compile_graphics_pipeline_raw(
                &vk_dev,
                cache,
                *layout,
                *render_pass,
                stage_modules,
                pipe_caps,
                desc,
            ) {
                Ok(vk_pipe) => compiled.push((desc.pipeline_handle, vk_pipe)),
                Err(e) => {
                    first_err = Some((desc.pipeline_handle, e));
                    break;
                }
            }
        }

        let mut dev = dev_mutex.lock();
        if let Some((bad_handle, e)) = first_err {
            for (_, p) in compiled {
                // SAFETY: Clean up compiled pipelines before returning error.
                unsafe {
                    dev.device.destroy_pipeline(p, None);
                }
            }
            let _ = dev.pipelines.insert_poisoned(bad_handle, e.as_raw());
            return dev.fail_or_poison(
                wants_reply,
                seq_id,
                queue_id,
                op::OP_VK_CREATE_GRAPHICS_PIPELINES,
                bad_handle,
                e.as_raw(),
                HeliosErrorCode::InternalError,
                format!("vkCreateGraphicsPipelines failed: {e:?}"),
                status_block,
            );
        }
        let mut iter = compiled.into_iter();
        while let Some((h, vk_pipe)) = iter.next() {
            if let Err(e) = dev.pipelines.insert(h, vk_pipe) {
                // SAFETY: Clean up this and any remaining uninserted pipelines.
                unsafe {
                    dev.device.destroy_pipeline(vk_pipe, None);
                    for (_, rem) in iter {
                        dev.device.destroy_pipeline(rem, None);
                    }
                }
                return dev.fail_or_poison(
                    wants_reply,
                    seq_id,
                    queue_id,
                    op::OP_VK_CREATE_GRAPHICS_PIPELINES,
                    h,
                    e.vk_result(),
                    HeliosErrorCode::InvalidHandle,
                    format!("CreateGraphicsPipelines slab insert failed: {e:?}"),
                    status_block,
                );
            }
        }
        dev.ok_if_sync(wants_reply)
    }

    // -----------------------------------------------------------------------
    // Render Passes & Framebuffers
    // -----------------------------------------------------------------------

    pub(crate) fn handle_create_render_pass2(
        &mut self,
        req: CreateRenderPassReq,
        wants_reply: bool,
        seq_id: u64,
        queue_id: u16,
        status_block: Option<StatusBlockRef<'_>>,
    ) -> DispatchOutcome {
        let attachments: Vec<vk::AttachmentDescription2<'_>> = req
            .attachments
            .iter()
            .map(|a| {
                vk::AttachmentDescription2::default()
                    .flags(vk::AttachmentDescriptionFlags::from_raw(a.flags))
                    .format(vk::Format::from_raw(a.format))
                    .samples(vk::SampleCountFlags::from_raw(a.samples.max(1)))
                    .load_op(vk::AttachmentLoadOp::from_raw(a.load_op))
                    .store_op(vk::AttachmentStoreOp::from_raw(a.store_op))
                    .stencil_load_op(vk::AttachmentLoadOp::from_raw(a.stencil_load_op))
                    .stencil_store_op(vk::AttachmentStoreOp::from_raw(a.stencil_store_op))
                    .initial_layout(vk::ImageLayout::from_raw(a.initial_layout))
                    .final_layout(vk::ImageLayout::from_raw(a.final_layout))
            })
            .collect();

        let to_ref = |a: &helios_proto::vulkan::AttachmentReferenceDesc| {
            vk::AttachmentReference2::default()
                .attachment(a.attachment)
                .layout(vk::ImageLayout::from_raw(a.layout))
                .aspect_mask(vk::ImageAspectFlags::from_raw(a.aspect_mask))
        };

        let mut sp_inputs: Vec<Vec<vk::AttachmentReference2<'_>>> =
            Vec::with_capacity(req.subpasses.len());
        let mut sp_colors: Vec<Vec<vk::AttachmentReference2<'_>>> =
            Vec::with_capacity(req.subpasses.len());
        let mut sp_resolves: Vec<Vec<vk::AttachmentReference2<'_>>> =
            Vec::with_capacity(req.subpasses.len());
        let mut sp_ds: Vec<Option<vk::AttachmentReference2<'_>>> =
            Vec::with_capacity(req.subpasses.len());
        for sp in &req.subpasses {
            sp_inputs.push(sp.input_attachments.iter().map(to_ref).collect());
            sp_colors.push(sp.color_attachments.iter().map(to_ref).collect());
            sp_resolves.push(sp.resolve_attachments.iter().map(to_ref).collect());
            sp_ds.push(sp.depth_stencil_attachment.as_ref().map(to_ref));
        }

        let mut vk_subpasses = Vec::with_capacity(req.subpasses.len());
        for (i, sp) in req.subpasses.iter().enumerate() {
            let mut s = vk::SubpassDescription2::default()
                .flags(vk::SubpassDescriptionFlags::from_raw(sp.flags))
                .pipeline_bind_point(vk::PipelineBindPoint::from_raw(sp.pipeline_bind_point))
                .view_mask(sp.view_mask)
                .input_attachments(&sp_inputs[i])
                .color_attachments(&sp_colors[i])
                .preserve_attachments(&sp.preserve_attachments);
            if !sp_resolves[i].is_empty() {
                s = s.resolve_attachments(&sp_resolves[i]);
            }
            if let Some(ref ds) = sp_ds[i] {
                s = s.depth_stencil_attachment(ds);
            }
            vk_subpasses.push(s);
        }

        let vk_deps: Vec<vk::SubpassDependency2<'_>> = req
            .dependencies
            .iter()
            .map(|d| {
                vk::SubpassDependency2::default()
                    .src_subpass(d.src_subpass)
                    .dst_subpass(d.dst_subpass)
                    .src_stage_mask(vk::PipelineStageFlags::from_raw(d.src_stage_mask))
                    .dst_stage_mask(vk::PipelineStageFlags::from_raw(d.dst_stage_mask))
                    .src_access_mask(vk::AccessFlags::from_raw(d.src_access_mask))
                    .dst_access_mask(vk::AccessFlags::from_raw(d.dst_access_mask))
                    .dependency_flags(vk::DependencyFlags::from_raw(d.dependency_flags))
                    .view_offset(d.view_offset)
            })
            .collect();

        let rp_ci = vk::RenderPassCreateInfo2::default()
            .flags(vk::RenderPassCreateFlags::from_raw(req.flags))
            .attachments(&attachments)
            .subpasses(&vk_subpasses)
            .dependencies(&vk_deps)
            .correlated_view_masks(&req.correlated_view_masks);

        // SAFETY: All attachment/subpass/dependency vectors live across `create_render_pass2`.
        match unsafe { self.device.create_render_pass2(&rp_ci, None) } {
            Ok(vk_rp) => {
                if let Err(e) = self.render_passes.insert(req.render_pass_handle, vk_rp) {
                    // SAFETY: Clean up render pass on slab insert failure.
                    unsafe {
                        self.device.destroy_render_pass(vk_rp, None);
                    }
                    return self.fail_or_poison(
                        wants_reply,
                        seq_id,
                        queue_id,
                        op::OP_VK_CREATE_RENDER_PASS2,
                        req.render_pass_handle,
                        e.vk_result(),
                        HeliosErrorCode::InvalidHandle,
                        format!("CreateRenderPass2 slab insert failed: {e:?}"),
                        status_block,
                    );
                }
                self.ok_if_sync(wants_reply)
            }
            Err(e) => {
                let _ = self
                    .render_passes
                    .insert_poisoned(req.render_pass_handle, e.as_raw());
                self.fail_or_poison(
                    wants_reply,
                    seq_id,
                    queue_id,
                    op::OP_VK_CREATE_RENDER_PASS2,
                    req.render_pass_handle,
                    e.as_raw(),
                    HeliosErrorCode::InternalError,
                    format!("vkCreateRenderPass2 failed: {e:?}"),
                    status_block,
                )
            }
        }
    }

    pub(crate) fn handle_create_framebuffer(
        &mut self,
        req: CreateFramebufferReq,
        wants_reply: bool,
        seq_id: u64,
        queue_id: u16,
        status_block: Option<StatusBlockRef<'_>>,
    ) -> DispatchOutcome {
        let Ok(&rp) = self.render_passes.get(req.render_pass) else {
            let err = vk::Result::ERROR_INITIALIZATION_FAILED.as_raw();
            let _ = self
                .framebuffers
                .insert_poisoned(req.framebuffer_handle, err);
            return self.fail_or_poison(
                wants_reply,
                seq_id,
                queue_id,
                op::OP_VK_CREATE_FRAMEBUFFER,
                req.framebuffer_handle,
                err,
                HeliosErrorCode::InvalidHandle,
                "unknown render pass for CreateFramebuffer",
                status_block,
            );
        };
        let mut views = Vec::with_capacity(req.attachments.len());
        for &ah in &req.attachments {
            match self.image_views.get(ah) {
                Ok(&v) => views.push(v),
                Err(e) => {
                    let _ = self
                        .framebuffers
                        .insert_poisoned(req.framebuffer_handle, e.vk_result());
                    return self.fail_or_poison(
                        wants_reply,
                        seq_id,
                        queue_id,
                        op::OP_VK_CREATE_FRAMEBUFFER,
                        req.framebuffer_handle,
                        e.vk_result(),
                        HeliosErrorCode::InvalidHandle,
                        format!("unknown image view in CreateFramebuffer: {e:?}"),
                        status_block,
                    );
                }
            }
        }
        let fb_ci = vk::FramebufferCreateInfo::default()
            .flags(vk::FramebufferCreateFlags::from_raw(req.flags))
            .render_pass(rp)
            .attachments(&views)
            .width(req.width.max(1))
            .height(req.height.max(1))
            .layers(req.layers.max(1));
        // SAFETY: `rp` and `views` belong to `self.device`.
        match unsafe { self.device.create_framebuffer(&fb_ci, None) } {
            Ok(vk_fb) => {
                if let Err(e) = self.framebuffers.insert(req.framebuffer_handle, vk_fb) {
                    // SAFETY: Clean up framebuffer on slab insert error.
                    unsafe {
                        self.device.destroy_framebuffer(vk_fb, None);
                    }
                    return self.fail_or_poison(
                        wants_reply,
                        seq_id,
                        queue_id,
                        op::OP_VK_CREATE_FRAMEBUFFER,
                        req.framebuffer_handle,
                        e.vk_result(),
                        HeliosErrorCode::InvalidHandle,
                        format!("CreateFramebuffer slab insert failed: {e:?}"),
                        status_block,
                    );
                }
                self.ok_if_sync(wants_reply)
            }
            Err(e) => {
                let _ = self
                    .framebuffers
                    .insert_poisoned(req.framebuffer_handle, e.as_raw());
                self.fail_or_poison(
                    wants_reply,
                    seq_id,
                    queue_id,
                    op::OP_VK_CREATE_FRAMEBUFFER,
                    req.framebuffer_handle,
                    e.as_raw(),
                    HeliosErrorCode::InternalError,
                    format!("vkCreateFramebuffer failed: {e:?}"),
                    status_block,
                )
            }
        }
    }

    // -----------------------------------------------------------------------
    // Query Pools, Events & Timeline Semaphore Operations
    // -----------------------------------------------------------------------

    pub(crate) fn handle_create_query_pool(
        &mut self,
        req: CreateQueryPoolReq,
        wants_reply: bool,
        seq_id: u64,
        queue_id: u16,
        status_block: Option<StatusBlockRef<'_>>,
    ) -> DispatchOutcome {
        let query_count = req.query_count.max(1);
        let query_type = vk::QueryType::from_raw(req.query_type);
        let values_per_query = match query_type {
            vk::QueryType::PIPELINE_STATISTICS => req.pipeline_statistics.count_ones().max(1),
            vk::QueryType::TRANSFORM_FEEDBACK_STREAM_EXT => 2,
            _ => 1,
        };
        let qci = vk::QueryPoolCreateInfo::default()
            .flags(vk::QueryPoolCreateFlags::from_raw(req.flags))
            .query_type(query_type)
            .query_count(query_count)
            .pipeline_statistics(vk::QueryPipelineStatisticFlags::from_raw(
                req.pipeline_statistics,
            ));
        // SAFETY: `qci` is valid.
        match unsafe { self.device.create_query_pool(&qci, None) } {
            Ok(vk_qp) => {
                let entry = QueryPoolEntry {
                    vk_pool: vk_qp,
                    query_count,
                    values_per_query,
                };
                if let Err(e) = self.query_pools.insert(req.query_pool_handle, entry) {
                    // SAFETY: Clean up query pool on slab insert failure.
                    unsafe {
                        self.device.destroy_query_pool(vk_qp, None);
                    }
                    return self.fail_or_poison(
                        wants_reply,
                        seq_id,
                        queue_id,
                        op::OP_VK_CREATE_QUERY_POOL,
                        req.query_pool_handle,
                        e.vk_result(),
                        HeliosErrorCode::InvalidHandle,
                        format!("CreateQueryPool slab insert failed: {e:?}"),
                        status_block,
                    );
                }
                self.ok_if_sync(wants_reply)
            }
            Err(e) => {
                let _ = self
                    .query_pools
                    .insert_poisoned(req.query_pool_handle, e.as_raw());
                self.fail_or_poison(
                    wants_reply,
                    seq_id,
                    queue_id,
                    op::OP_VK_CREATE_QUERY_POOL,
                    req.query_pool_handle,
                    e.as_raw(),
                    HeliosErrorCode::InternalError,
                    format!("vkCreateQueryPool failed: {e:?}"),
                    status_block,
                )
            }
        }
    }

    pub(crate) fn handle_reset_query_pool(
        &self,
        req: ResetQueryPoolReq,
        wants_reply: bool,
    ) -> DispatchOutcome {
        if self.caps.supported_features12.host_query_reset {
            if let Ok(qp) = self.query_pools.get(req.query_pool_handle) {
                let valid = req
                    .first_query
                    .checked_add(req.query_count)
                    .is_some_and(|end| end <= qp.query_count);
                if !valid {
                    return self.malformed(wants_reply);
                }
                if req.query_count > 0 {
                    // SAFETY: `qp.vk_pool` belongs to `self.device`, bounds checked, `host_query_reset` enabled.
                    unsafe {
                        self.device
                            .reset_query_pool(qp.vk_pool, req.first_query, req.query_count);
                    }
                }
            }
        }
        self.ok_if_sync(wants_reply)
    }

    pub(crate) fn handle_get_query_pool_results(
        &self,
        req: GetQueryPoolResultsReq,
    ) -> DispatchOutcome {
        let Ok(qp) = self.query_pools.get(req.query_pool_handle) else {
            return DispatchOutcome::err_reply(
                vk::Result::ERROR_INITIALIZATION_FAILED.as_raw(),
                HeliosErrorCode::InvalidHandle,
                "unknown query pool handle",
            );
        };
        if req.data_size > 15 * 1024 * 1024 {
            return self.malformed(true);
        }
        let valid_range = req
            .first_query
            .checked_add(req.query_count)
            .is_some_and(|end| end <= qp.query_count);
        if !valid_range {
            return self.malformed(true);
        }
        let qflags = vk::QueryResultFlags::from_raw(req.flags);
        if req.query_count > 0 {
            let elem_bytes: u64 = if qflags.contains(vk::QueryResultFlags::TYPE_64) {
                8
            } else {
                4
            };
            let vals = qp.values_per_query as u64
                + u64::from(qflags.contains(vk::QueryResultFlags::WITH_AVAILABILITY));
            let Some(single_bytes) = vals.checked_mul(elem_bytes) else {
                return self.malformed(true);
            };
            if req.query_count > 1 && req.stride < single_bytes {
                return self.malformed(true);
            }
            let Some(required) = ((req.query_count - 1) as u64)
                .checked_mul(req.stride)
                .and_then(|off| off.checked_add(single_bytes))
            else {
                return self.malformed(true);
            };
            if req.data_size < required {
                return self.malformed(true);
            }
        }
        let mut data = vec![0u8; req.data_size as usize];
        let raw_res = if req.query_count == 0 {
            vk::Result::SUCCESS
        } else {
            // SAFETY: `qp.vk_pool` belongs to `self.device`, range and `data` capacity validated above.
            unsafe {
                (self.device.fp_v1_0().get_query_pool_results)(
                    self.device.handle(),
                    qp.vk_pool,
                    req.first_query,
                    req.query_count,
                    data.len(),
                    data.as_mut_ptr().cast(),
                    req.stride,
                    qflags,
                )
            }
        };
        let mut w = BinWriter::new();
        let _ = GetQueryPoolResultsResp {
            vk_result: raw_res.as_raw(),
            data,
        }
        .encode(&mut w);
        DispatchOutcome::ok_reply(w.into_vec())
    }

    pub(crate) fn handle_create_event(
        &mut self,
        req: CreateEventReq,
        wants_reply: bool,
        seq_id: u64,
        queue_id: u16,
        status_block: Option<StatusBlockRef<'_>>,
    ) -> DispatchOutcome {
        let eci =
            vk::EventCreateInfo::default().flags(vk::EventCreateFlags::from_raw(req.flags));
        // SAFETY: `eci` is valid.
        match unsafe { self.device.create_event(&eci, None) } {
            Ok(vk_ev) => {
                if let Err(e) = self.events.insert(req.event_handle, vk_ev) {
                    // SAFETY: Clean up event on slab insert failure.
                    unsafe {
                        self.device.destroy_event(vk_ev, None);
                    }
                    return self.fail_or_poison(
                        wants_reply,
                        seq_id,
                        queue_id,
                        op::OP_VK_CREATE_EVENT,
                        req.event_handle,
                        e.vk_result(),
                        HeliosErrorCode::InvalidHandle,
                        format!("CreateEvent slab insert failed: {e:?}"),
                        status_block,
                    );
                }
                self.ok_if_sync(wants_reply)
            }
            Err(e) => {
                let _ = self.events.insert_poisoned(req.event_handle, e.as_raw());
                self.fail_or_poison(
                    wants_reply,
                    seq_id,
                    queue_id,
                    op::OP_VK_CREATE_EVENT,
                    req.event_handle,
                    e.as_raw(),
                    HeliosErrorCode::InternalError,
                    format!("vkCreateEvent failed: {e:?}"),
                    status_block,
                )
            }
        }
    }

    pub(crate) fn handle_set_event(
        &self,
        req: SetEventReq,
        wants_reply: bool,
    ) -> DispatchOutcome {
        if let Ok(&ev) = self.events.get(req.event_handle) {
            // SAFETY: `ev` belongs to `self.device`.
            let _ = unsafe { self.device.set_event(ev) };
        }
        self.ok_if_sync(wants_reply)
    }

    pub(crate) fn handle_reset_event(
        &self,
        req: ResetEventReq,
        wants_reply: bool,
    ) -> DispatchOutcome {
        if let Ok(&ev) = self.events.get(req.event_handle) {
            // SAFETY: `ev` belongs to `self.device`.
            let _ = unsafe { self.device.reset_event(ev) };
        }
        self.ok_if_sync(wants_reply)
    }

    pub(crate) fn handle_get_event_status(&self, req: GetEventStatusReq) -> DispatchOutcome {
        let Ok(&ev) = self.events.get(req.event_handle) else {
            return DispatchOutcome::err_reply(
                vk::Result::ERROR_INITIALIZATION_FAILED.as_raw(),
                HeliosErrorCode::InvalidHandle,
                "unknown event handle",
            );
        };
        // SAFETY: `ev` belongs to `self.device`.
        let vk_res = match unsafe { self.device.get_event_status(ev) } {
            Ok(true) => vk::Result::EVENT_SET.as_raw(),
            Ok(false) => vk::Result::EVENT_RESET.as_raw(),
            Err(e) => e.as_raw(),
        };
        let mut w = BinWriter::new();
        VkResultResp { vk_result: vk_res }.encode(&mut w);
        DispatchOutcome::ok_reply(w.into_vec())
    }

    pub(crate) fn handle_signal_semaphore(
        &self,
        req: SignalSemaphoreReq,
        wants_reply: bool,
        status_block: Option<StatusBlockRef<'_>>,
    ) -> DispatchOutcome {
        if !self.supports_timeline_sem {
            return self.ok_if_sync(wants_reply);
        }
        let Ok(sem) = self.semaphores.get(req.semaphore_handle) else {
            return if wants_reply {
                DispatchOutcome::err_reply(
                    vk::Result::ERROR_INITIALIZATION_FAILED.as_raw(),
                    HeliosErrorCode::InvalidHandle,
                    "unknown semaphore handle",
                )
            } else {
                DispatchOutcome::none()
            };
        };
        if !sem.is_timeline {
            return if wants_reply {
                DispatchOutcome::err_reply(
                    vk::Result::ERROR_INITIALIZATION_FAILED.as_raw(),
                    HeliosErrorCode::InvalidHandle,
                    "SignalSemaphore requires a timeline semaphore",
                )
            } else {
                DispatchOutcome::none()
            };
        }
        let si = vk::SemaphoreSignalInfo::default()
            .semaphore(sem.vk_semaphore)
            .value(req.value);
        // SAFETY: `sem.vk_semaphore` belongs to `self.device`.
        let res = unsafe { self.device.signal_semaphore(&si) };
        if res.is_ok() {
            if let (Some(slot), Some(sb)) = (sem.sync_slot_idx, status_block) {
                sb.write_sync_slot(slot, req.value);
            }
        }
        if wants_reply {
            let mut w = BinWriter::new();
            VkResultResp {
                vk_result: res.err().map_or(0, |e| e.as_raw()),
            }
            .encode(&mut w);
            DispatchOutcome::ok_reply(w.into_vec())
        } else {
            DispatchOutcome::none()
        }
    }

    pub(crate) fn handle_wait_semaphores(
        &self,
        req: WaitSemaphoresReq,
        status_block: Option<StatusBlockRef<'_>>,
    ) -> DispatchOutcome {
        if !self.supports_timeline_sem {
            let mut w = BinWriter::new();
            VkResultResp {
                vk_result: vk::Result::ERROR_FEATURE_NOT_PRESENT.as_raw(),
            }
            .encode(&mut w);
            return DispatchOutcome::ok_reply(w.into_vec());
        }
        if req.semaphores.len() != req.values.len() {
            return self.malformed(true);
        }
        let mut vk_sems = Vec::with_capacity(req.semaphores.len());
        let mut vals = Vec::with_capacity(req.values.len());
        let mut handles = Vec::with_capacity(req.semaphores.len());
        for (&sh, &v) in req.semaphores.iter().zip(req.values.iter()) {
            let Ok(sem) = self.semaphores.get(sh) else {
                continue;
            };
            if !sem.is_timeline {
                return DispatchOutcome::err_reply(
                    vk::Result::ERROR_INITIALIZATION_FAILED.as_raw(),
                    HeliosErrorCode::InvalidHandle,
                    "WaitSemaphores requires timeline semaphores",
                );
            }
            vk_sems.push(sem.vk_semaphore);
            vals.push(v);
            handles.push(sh);
        }
        let res = if vk_sems.is_empty() {
            Ok(())
        } else {
            let wi = vk::SemaphoreWaitInfo::default()
                .flags(vk::SemaphoreWaitFlags::from_raw(req.flags))
                .semaphores(&vk_sems)
                .values(&vals);
            // SAFETY: All semaphores belong to `self.device`.
            unsafe { self.device.wait_semaphores(&wi, req.timeout_ns) }
        };
        if let Some(sb) = status_block {
            for sh in handles {
                if let Ok(sem) = self.semaphores.get(sh) {
                    if let Some(slot) = sem.sync_slot_idx {
                        // SAFETY: `sem.vk_semaphore` belongs to `self.device`.
                        if let Ok(cur) = unsafe {
                            self.device.get_semaphore_counter_value(sem.vk_semaphore)
                        } {
                            sb.write_sync_slot(slot, cur);
                        }
                    }
                }
            }
        }
        let mut w = BinWriter::new();
        VkResultResp {
            vk_result: res.err().map_or(0, |e| e.as_raw()),
        }
        .encode(&mut w);
        DispatchOutcome::ok_reply(w.into_vec())
    }

    pub(crate) fn handle_get_semaphore_counter(
        &self,
        req: GetSemaphoreCounterReq,
        status_block: Option<StatusBlockRef<'_>>,
    ) -> DispatchOutcome {
        if !self.supports_timeline_sem {
            let mut w = BinWriter::new();
            GetSemaphoreCounterResp {
                vk_result: vk::Result::ERROR_FEATURE_NOT_PRESENT.as_raw(),
                value: 0,
            }
            .encode(&mut w);
            return DispatchOutcome::ok_reply(w.into_vec());
        }
        let Ok(sem) = self.semaphores.get(req.semaphore_handle) else {
            return DispatchOutcome::err_reply(
                vk::Result::ERROR_INITIALIZATION_FAILED.as_raw(),
                HeliosErrorCode::InvalidHandle,
                "unknown semaphore handle",
            );
        };
        if !sem.is_timeline {
            return DispatchOutcome::err_reply(
                vk::Result::ERROR_INITIALIZATION_FAILED.as_raw(),
                HeliosErrorCode::InvalidHandle,
                "GetSemaphoreCounter requires a timeline semaphore",
            );
        }
        // SAFETY: `sem.vk_semaphore` belongs to `self.device`.
        match unsafe { self.device.get_semaphore_counter_value(sem.vk_semaphore) } {
            Ok(value) => {
                if let (Some(slot), Some(sb)) = (sem.sync_slot_idx, status_block) {
                    sb.write_sync_slot(slot, value);
                }
                let mut w = BinWriter::new();
                GetSemaphoreCounterResp {
                    vk_result: 0,
                    value,
                }
                .encode(&mut w);
                DispatchOutcome::ok_reply(w.into_vec())
            }
            Err(e) => {
                let mut w = BinWriter::new();
                GetSemaphoreCounterResp {
                    vk_result: e.as_raw(),
                    value: 0,
                }
                .encode(&mut w);
                DispatchOutcome::ok_reply(w.into_vec())
            }
        }
    }

    /// Helper for uniform sync error vs async poison reporting across object creation handlers.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn fail_or_poison(
        &mut self,
        wants_reply: bool,
        seq_id: u64,
        queue_id: u16,
        opcode: u16,
        handle: HeliosHandle,
        vk_result: i32,
        code: HeliosErrorCode,
        msg: impl Into<String>,
        status_block: Option<StatusBlockRef<'_>>,
    ) -> DispatchOutcome {
        let msg_str = msg.into();
        log::warn!(
            "helios-host op={opcode:#06x} handle={:#x} failed (vk_result={vk_result}, wants_reply={wants_reply}): {msg_str}",
            handle.raw()
        );
        if wants_reply {
            DispatchOutcome::err_reply(vk_result, code, msg_str)
        } else {
            DispatchOutcome {
                reply: None,
                async_event: Some(self.record_async_poison(
                    seq_id,
                    queue_id,
                    opcode,
                    handle,
                    vk_result,
                    status_block,
                )),
            }
        }
    }
}

fn compile_compute_pipeline_raw(
    device: &ash::Device,
    cache: vk::PipelineCache,
    vk_module: vk::ShaderModule,
    layout: vk::PipelineLayout,
    desc: &helios_proto::vulkan::ComputePipelineDesc,
) -> Result<vk::Pipeline, vk::Result> {
    let entry_name = CString::new(if desc.stage.entry_name.is_empty() {
        "main"
    } else {
        desc.stage.entry_name.as_str()
    })
    .unwrap_or_else(|_| CString::new("main").expect("valid CStr"));
    let spec_entries: Vec<vk::SpecializationMapEntry> = desc
        .stage
        .spec_map_entries
        .iter()
        .map(|e| vk::SpecializationMapEntry {
            constant_id: e.constant_id,
            offset: e.offset,
            size: e.size as usize,
        })
        .collect();
    let spec_info = vk::SpecializationInfo::default()
        .map_entries(&spec_entries)
        .data(&desc.stage.spec_data);

    let mut stage_ci = vk::PipelineShaderStageCreateInfo::default()
        .flags(vk::PipelineShaderStageCreateFlags::from_raw(desc.stage.flags))
        .stage(vk::ShaderStageFlags::from_raw(if desc.stage.stage == 0 {
            vk::ShaderStageFlags::COMPUTE.as_raw()
        } else {
            desc.stage.stage
        }))
        .module(vk_module)
        .name(&entry_name);
    if !spec_entries.is_empty() {
        stage_ci = stage_ci.specialization_info(&spec_info);
    }

    // Strip DERIVATIVE_BIT since basePipelineHandle is not forwarded across RPC.
    let flags =
        vk::PipelineCreateFlags::from_raw(desc.flags) & !vk::PipelineCreateFlags::DERIVATIVE;
    let cp_ci = vk::ComputePipelineCreateInfo::default()
        .flags(flags)
        .stage(stage_ci)
        .layout(layout);

    // SAFETY: All stage/specialization pointers live on the stack for `create_compute_pipelines`.
    match unsafe { device.create_compute_pipelines(cache, &[cp_ci], None) } {
        Ok(pipes) => Ok(pipes[0]),
        Err((partial, e)) => {
            for p in partial {
                if p != vk::Pipeline::null() {
                    // SAFETY: Clean up any partial pipeline on error.
                    unsafe {
                        device.destroy_pipeline(p, None);
                    }
                }
            }
            Err(e)
        }
    }
}

#[derive(Clone, Copy)]
struct GraphicsPipelineCaps {
    depth_clamp_supported: bool,
    supports_dynamic_rendering: bool,
    vertex_divisor_active: bool,
    depth_clip_control_active: bool,
    depth_clip_enable_active: bool,
    geometry_streams_active: bool,
    provoking_vertex_active: bool,
    line_rasterization_active: bool,
    color_write_enable_active: bool,
}

impl VmVkDevice {
    fn graphics_pipeline_caps(&self) -> GraphicsPipelineCaps {
        GraphicsPipelineCaps {
            depth_clamp_supported: self.caps.supported_features10.depth_clamp != 0,
            supports_dynamic_rendering: self.supports_dynamic_rendering,
            vertex_divisor_active: self.active_vertex_divisor,
            depth_clip_control_active: self.active_depth_clip_control,
            depth_clip_enable_active: self.active_depth_clip_enable,
            geometry_streams_active: self.active_geometry_streams,
            provoking_vertex_active: self.active_provoking_vertex,
            line_rasterization_active: self.line_rasterization_ext.is_some(),
            color_write_enable_active: self.color_write_enable_ext.is_some(),
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn compile_graphics_pipeline_raw(
    device: &ash::Device,
    cache: vk::PipelineCache,
    layout: vk::PipelineLayout,
    render_pass: vk::RenderPass,
    stage_modules: &[vk::ShaderModule],
    pipe_caps: GraphicsPipelineCaps,
    desc: &helios_proto::vulkan::GraphicsPipelineDesc,
) -> Result<vk::Pipeline, vk::Result> {
    let stage_names: Vec<CString> = desc
        .stages
        .iter()
        .map(|s| {
            CString::new(if s.entry_name.is_empty() {
                "main"
            } else {
                s.entry_name.as_str()
            })
            .unwrap_or_else(|_| CString::new("main").expect("valid CStr"))
        })
        .collect();
    let stage_spec_entries: Vec<Vec<vk::SpecializationMapEntry>> = desc
        .stages
        .iter()
        .map(|s| {
            s.spec_map_entries
                .iter()
                .map(|e| vk::SpecializationMapEntry {
                    constant_id: e.constant_id,
                    offset: e.offset,
                    size: e.size as usize,
                })
                .collect()
        })
        .collect();
    let spec_infos: Vec<Option<vk::SpecializationInfo<'_>>> = desc
        .stages
        .iter()
        .enumerate()
        .map(|(i, s)| {
            if stage_spec_entries[i].is_empty() {
                None
            } else {
                Some(
                    vk::SpecializationInfo::default()
                        .map_entries(&stage_spec_entries[i])
                        .data(&s.spec_data),
                )
            }
        })
        .collect();
    let vk_stages: Vec<vk::PipelineShaderStageCreateInfo<'_>> = desc
        .stages
        .iter()
        .enumerate()
        .map(|(i, s)| {
            let mut st = vk::PipelineShaderStageCreateInfo::default()
                .flags(vk::PipelineShaderStageCreateFlags::from_raw(s.flags))
                .stage(vk::ShaderStageFlags::from_raw(s.stage))
                .module(stage_modules[i])
                .name(&stage_names[i]);
            if let Some(ref si) = spec_infos[i] {
                st = st.specialization_info(si);
            }
            st
        })
        .collect();

    let vertex_bindings: Vec<vk::VertexInputBindingDescription> = desc
        .vertex_bindings
        .iter()
        .map(|b| vk::VertexInputBindingDescription {
            binding: b.binding,
            stride: b.stride,
            input_rate: vk::VertexInputRate::from_raw(b.input_rate),
        })
        .collect();
    let vertex_attrs: Vec<vk::VertexInputAttributeDescription> = desc
        .vertex_attributes
        .iter()
        .map(|a| vk::VertexInputAttributeDescription {
            location: a.location,
            binding: a.binding,
            format: vk::Format::from_raw(a.format),
            offset: a.offset,
        })
        .collect();
    let vertex_divisors: Vec<vk::VertexInputBindingDivisorDescriptionKHR> = desc
        .vertex_binding_divisors
        .iter()
        .map(|&(binding, divisor)| vk::VertexInputBindingDivisorDescriptionKHR { binding, divisor })
        .collect();
    let mut vertex_divisor_ci = vk::PipelineVertexInputDivisorStateCreateInfoKHR::default()
        .vertex_binding_divisors(&vertex_divisors);
    let mut vertex_input_ci = vk::PipelineVertexInputStateCreateInfo::default()
        .vertex_binding_descriptions(&vertex_bindings)
        .vertex_attribute_descriptions(&vertex_attrs);
    if !vertex_divisors.is_empty() && pipe_caps.vertex_divisor_active {
        vertex_input_ci = vertex_input_ci.push_next(&mut vertex_divisor_ci);
    }

    let input_assembly_ci = vk::PipelineInputAssemblyStateCreateInfo::default()
        .topology(vk::PrimitiveTopology::from_raw(desc.topology))
        .primitive_restart_enable(desc.primitive_restart_enable);

    let dynamic_states: Vec<vk::DynamicState> = desc
        .dynamic_states
        .iter()
        .map(|&d| vk::DynamicState::from_raw(d))
        .collect();
    let has_dyn_vp_count = dynamic_states.contains(&vk::DynamicState::VIEWPORT_WITH_COUNT);
    let has_dyn_sc_count = dynamic_states.contains(&vk::DynamicState::SCISSOR_WITH_COUNT);
    let has_dyn_patch_cp = dynamic_states.contains(&vk::DynamicState::PATCH_CONTROL_POINTS_EXT);

    let patch_control_points = if has_dyn_patch_cp {
        desc.patch_control_points
    } else {
        desc.patch_control_points.max(1)
    };
    let mut tess_domain_origin_ci = vk::PipelineTessellationDomainOriginStateCreateInfo::default()
        .domain_origin(vk::TessellationDomainOrigin::from_raw(
            desc.tess_domain_origin,
        ));
    let mut tess_ci = vk::PipelineTessellationStateCreateInfo::default()
        .patch_control_points(patch_control_points);
    if desc.has_tess_domain_origin {
        tess_ci = tess_ci.push_next(&mut tess_domain_origin_ci);
    }

    let viewports: Vec<vk::Viewport> = desc
        .viewports
        .iter()
        .map(|vp| vk::Viewport {
            x: vp.x,
            y: vp.y,
            width: vp.width,
            height: vp.height,
            min_depth: vp.min_depth,
            max_depth: vp.max_depth,
        })
        .collect();
    let scissors: Vec<vk::Rect2D> = desc
        .scissors
        .iter()
        .map(|sc| vk::Rect2D {
            offset: vk::Offset2D { x: sc.x, y: sc.y },
            extent: vk::Extent2D {
                width: sc.width,
                height: sc.height,
            },
        })
        .collect();

    let mut depth_clip_ctrl_ci =
        vk::PipelineViewportDepthClipControlCreateInfoEXT::default().negative_one_to_one(true);
    let mut viewport_ci = vk::PipelineViewportStateCreateInfo::default();
    if !has_dyn_vp_count {
        if !viewports.is_empty() {
            viewport_ci = viewport_ci.viewports(&viewports);
        } else {
            viewport_ci = viewport_ci.viewport_count(desc.viewport_count.max(1));
        }
    }
    if !has_dyn_sc_count {
        if !scissors.is_empty() {
            viewport_ci = viewport_ci.scissors(&scissors);
        } else {
            viewport_ci = viewport_ci.scissor_count(desc.scissor_count.max(1));
        }
    }
    if desc.negative_one_to_one && pipe_caps.depth_clip_control_active {
        viewport_ci = viewport_ci.push_next(&mut depth_clip_ctrl_ci);
    }

    let mut depth_clip_ci = vk::PipelineRasterizationDepthClipStateCreateInfoEXT::default()
        .depth_clip_enable(desc.depth_clip_enable);
    let mut rast_stream_ci = vk::PipelineRasterizationStateStreamCreateInfoEXT::default()
        .rasterization_stream(desc.rasterization_stream);
    let mut provoking_ci = vk::PipelineRasterizationProvokingVertexStateCreateInfoEXT::default()
        .provoking_vertex_mode(vk::ProvokingVertexModeEXT::from_raw(
            desc.provoking_vertex_mode,
        ));
    let mut line_state_ci = vk::PipelineRasterizationLineStateCreateInfoKHR::default()
        .line_rasterization_mode(vk::LineRasterizationModeKHR::from_raw(
            desc.line_rasterization_mode,
        ))
        .stippled_line_enable(desc.stippled_line_enable)
        .line_stipple_factor(if desc.stippled_line_enable {
            desc.line_stipple_factor.clamp(1, 256)
        } else {
            desc.line_stipple_factor
        })
        .line_stipple_pattern(desc.line_stipple_pattern);

    let mut raster_ci = vk::PipelineRasterizationStateCreateInfo::default()
        .depth_clamp_enable(desc.depth_clamp_enable && pipe_caps.depth_clamp_supported)
        .rasterizer_discard_enable(desc.rasterizer_discard_enable)
        .polygon_mode(vk::PolygonMode::from_raw(desc.polygon_mode))
        .cull_mode(vk::CullModeFlags::from_raw(desc.cull_mode))
        .front_face(vk::FrontFace::from_raw(desc.front_face))
        .depth_bias_enable(desc.depth_bias_enable)
        .depth_bias_constant_factor(desc.depth_bias_constant_factor)
        .depth_bias_clamp(desc.depth_bias_clamp)
        .depth_bias_slope_factor(desc.depth_bias_slope_factor)
        .line_width(if desc.line_width > 0.0 {
            desc.line_width
        } else {
            1.0
        });
    if desc.has_depth_clip_enable && pipe_caps.depth_clip_enable_active {
        raster_ci = raster_ci.push_next(&mut depth_clip_ci);
    }
    if desc.has_rasterization_stream && pipe_caps.geometry_streams_active {
        raster_ci = raster_ci.push_next(&mut rast_stream_ci);
    }
    if desc.has_provoking_vertex && pipe_caps.provoking_vertex_active {
        raster_ci = raster_ci.push_next(&mut provoking_ci);
    }
    if desc.has_line_state && pipe_caps.line_rasterization_active {
        raster_ci = raster_ci.push_next(&mut line_state_ci);
    }

    let raster_samples = desc.rasterization_samples.max(1);
    let mut ms_ci = vk::PipelineMultisampleStateCreateInfo::default()
        .rasterization_samples(vk::SampleCountFlags::from_raw(raster_samples))
        .sample_shading_enable(desc.sample_shading_enable)
        .min_sample_shading(desc.min_sample_shading)
        .alpha_to_coverage_enable(desc.alpha_to_coverage_enable)
        .alpha_to_one_enable(desc.alpha_to_one_enable);
    if !desc.sample_mask.is_empty() {
        ms_ci = ms_ci.sample_mask(&desc.sample_mask);
    }

    let to_stencil = |s: &helios_proto::vulkan::StencilOpStateDesc| vk::StencilOpState {
        fail_op: vk::StencilOp::from_raw(s.fail_op),
        pass_op: vk::StencilOp::from_raw(s.pass_op),
        depth_fail_op: vk::StencilOp::from_raw(s.depth_fail_op),
        compare_op: vk::CompareOp::from_raw(s.compare_op),
        compare_mask: s.compare_mask,
        write_mask: s.write_mask,
        reference: s.reference,
    };
    let ds_ci = vk::PipelineDepthStencilStateCreateInfo::default()
        .depth_test_enable(desc.depth_test_enable)
        .depth_write_enable(desc.depth_write_enable)
        .depth_compare_op(vk::CompareOp::from_raw(desc.depth_compare_op))
        .depth_bounds_test_enable(desc.depth_bounds_test_enable)
        .stencil_test_enable(desc.stencil_test_enable)
        .front(to_stencil(&desc.front_stencil))
        .back(to_stencil(&desc.back_stencil))
        .min_depth_bounds(desc.min_depth_bounds)
        .max_depth_bounds(desc.max_depth_bounds);

    let blend_attachments: Vec<vk::PipelineColorBlendAttachmentState> = desc
        .color_blend_attachments
        .iter()
        .map(|a| vk::PipelineColorBlendAttachmentState {
            blend_enable: vk::Bool32::from(a.blend_enable),
            src_color_blend_factor: vk::BlendFactor::from_raw(a.src_color_blend_factor),
            dst_color_blend_factor: vk::BlendFactor::from_raw(a.dst_color_blend_factor),
            color_blend_op: vk::BlendOp::from_raw(a.color_blend_op),
            src_alpha_blend_factor: vk::BlendFactor::from_raw(a.src_alpha_blend_factor),
            dst_alpha_blend_factor: vk::BlendFactor::from_raw(a.dst_alpha_blend_factor),
            alpha_blend_op: vk::BlendOp::from_raw(a.alpha_blend_op),
            color_write_mask: vk::ColorComponentFlags::from_raw(a.color_write_mask),
        })
        .collect();
    let color_write_enables: Vec<vk::Bool32> = desc
        .color_write_enables
        .iter()
        .map(|&e| vk::Bool32::from(e != 0))
        .collect();
    let mut color_write_ci =
        vk::PipelineColorWriteCreateInfoEXT::default().color_write_enables(&color_write_enables);
    let mut blend_ci = vk::PipelineColorBlendStateCreateInfo::default()
        .logic_op_enable(desc.logic_op_enable)
        .logic_op(vk::LogicOp::from_raw(desc.logic_op))
        .attachments(&blend_attachments)
        .blend_constants(desc.blend_constants);
    if !color_write_enables.is_empty() && pipe_caps.color_write_enable_active {
        blend_ci = blend_ci.push_next(&mut color_write_ci);
    }

    let dyn_ci = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic_states);

    let rendering_color_fmts: Vec<vk::Format> = desc
        .rendering_color_formats
        .iter()
        .map(|&f| vk::Format::from_raw(f))
        .collect();
    let mut rendering_ci = vk::PipelineRenderingCreateInfo::default()
        .view_mask(desc.rendering_view_mask)
        .color_attachment_formats(&rendering_color_fmts)
        .depth_attachment_format(vk::Format::from_raw(desc.rendering_depth_format))
        .stencil_attachment_format(vk::Format::from_raw(desc.rendering_stencil_format));

    // Strip DERIVATIVE_BIT since basePipelineHandle is not forwarded across RPC.
    let flags =
        vk::PipelineCreateFlags::from_raw(desc.flags) & !vk::PipelineCreateFlags::DERIVATIVE;
    let mut gp_ci = vk::GraphicsPipelineCreateInfo::default()
        .flags(flags)
        .stages(&vk_stages)
        .vertex_input_state(&vertex_input_ci)
        .input_assembly_state(&input_assembly_ci)
        .viewport_state(&viewport_ci)
        .rasterization_state(&raster_ci)
        .multisample_state(&ms_ci)
        .depth_stencil_state(&ds_ci)
        .color_blend_state(&blend_ci)
        .dynamic_state(&dyn_ci)
        .layout(layout)
        .render_pass(render_pass)
        .subpass(desc.subpass);
    if desc.has_tessellation_state || desc.patch_control_points > 0 {
        gp_ci = gp_ci.tessellation_state(&tess_ci);
    }
    if render_pass == vk::RenderPass::null() && pipe_caps.supports_dynamic_rendering {
        gp_ci = gp_ci.push_next(&mut rendering_ci);
    }

    // SAFETY: All pipeline state structs and vectors live on the stack for `create_graphics_pipelines`.
    match unsafe { device.create_graphics_pipelines(cache, &[gp_ci], None) } {
        Ok(pipes) => Ok(pipes[0]),
        Err((partial, e)) => {
            for p in partial {
                if p != vk::Pipeline::null() {
                    // SAFETY: Clean up partial pipelines on error.
                    unsafe {
                        device.destroy_pipeline(p, None);
                    }
                }
            }
            Err(e)
        }
    }
}
