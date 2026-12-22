//! Descriptor update templates (Vulkan 1.1 core + `VK_KHR_push_descriptor`).

use super::*;

// ---------------------------------------------------------------------------
// Descriptor Update Templates (Vulkan 1.1 core + VK_KHR_push_descriptor)
// ---------------------------------------------------------------------------

pub(crate) struct IcdDescriptorUpdateTemplate {
    pub(super) entries: Vec<vk::DescriptorUpdateTemplateEntry>,
    pub(super) pipeline_bind_point: vk::PipelineBindPoint,
    pub(super) pipeline_layout: vk::PipelineLayout,
    pub(super) set: u32,
}

#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn expand_descriptor_template(
    tmpl: &IcdDescriptorUpdateTemplate,
    dst_set: vk::DescriptorSet,
    p_data: *const c_void,
    image_infos_storage: &mut Vec<Vec<vk::DescriptorImageInfo>>,
    buffer_infos_storage: &mut Vec<Vec<vk::DescriptorBufferInfo>>,
    texel_views_storage: &mut Vec<Vec<vk::BufferView>>,
    inline_blocks_storage: &mut Vec<vk::WriteDescriptorSetInlineUniformBlock<'static>>,
    as_handles_storage: &mut Vec<Vec<vk::AccelerationStructureKHR>>,
    as_structs_storage: &mut Vec<vk::WriteDescriptorSetAccelerationStructureKHR<'static>>,
) -> Vec<vk::WriteDescriptorSet<'static>> {
    let mut writes = Vec::with_capacity(tmpl.entries.len());
    let mut inline_fixups: Vec<(usize, usize)> = Vec::new();
    let mut as_fixups: Vec<(usize, usize)> = Vec::new();
    if p_data.is_null() {
        return writes;
    }
    let base = p_data.cast::<u8>();
    for e in &tmpl.entries {
        let count = e.descriptor_count as usize;
        if count == 0 {
            continue;
        }
        let mut w = vk::WriteDescriptorSet::default()
            .dst_set(dst_set)
            .dst_binding(e.dst_binding)
            .dst_array_element(e.dst_array_element)
            .descriptor_type(e.descriptor_type);
        w.descriptor_count = e.descriptor_count;

        match e.descriptor_type {
            vk::DescriptorType::SAMPLER
            | vk::DescriptorType::COMBINED_IMAGE_SAMPLER
            | vk::DescriptorType::SAMPLED_IMAGE
            | vk::DescriptorType::STORAGE_IMAGE
            | vk::DescriptorType::INPUT_ATTACHMENT => {
                let mut vec = Vec::with_capacity(count);
                for i in 0..count {
                    let off = e.offset + i * e.stride;
                    // SAFETY: Vulkan spec guarantees `p_data + offset + i * stride` holds a `VkDescriptorImageInfo`.
                    let item = unsafe {
                        ptr::read_unaligned(base.add(off).cast::<vk::DescriptorImageInfo>())
                    };
                    vec.push(item);
                }
                w.p_image_info = vec.as_ptr();
                image_infos_storage.push(vec);
                writes.push(w);
            }
            vk::DescriptorType::UNIFORM_BUFFER
            | vk::DescriptorType::STORAGE_BUFFER
            | vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC
            | vk::DescriptorType::STORAGE_BUFFER_DYNAMIC => {
                let mut vec = Vec::with_capacity(count);
                for i in 0..count {
                    let off = e.offset + i * e.stride;
                    // SAFETY: Vulkan spec guarantees `p_data + offset + i * stride` holds a `VkDescriptorBufferInfo`.
                    let item = unsafe {
                        ptr::read_unaligned(base.add(off).cast::<vk::DescriptorBufferInfo>())
                    };
                    vec.push(item);
                }
                w.p_buffer_info = vec.as_ptr();
                buffer_infos_storage.push(vec);
                writes.push(w);
            }
            vk::DescriptorType::UNIFORM_TEXEL_BUFFER | vk::DescriptorType::STORAGE_TEXEL_BUFFER => {
                let mut vec = Vec::with_capacity(count);
                for i in 0..count {
                    let off = e.offset + i * e.stride;
                    // SAFETY: Vulkan spec guarantees `p_data + offset + i * stride` holds a `VkBufferView`.
                    let item =
                        unsafe { ptr::read_unaligned(base.add(off).cast::<vk::BufferView>()) };
                    vec.push(item);
                }
                w.p_texel_buffer_view = vec.as_ptr();
                texel_views_storage.push(vec);
                writes.push(w);
            }
            vk::DescriptorType::INLINE_UNIFORM_BLOCK => {
                let iub = vk::WriteDescriptorSetInlineUniformBlock {
                    data_size: e.descriptor_count,
                    // SAFETY: Vulkan spec guarantees `p_data + offset` holds `descriptor_count` bytes.
                    p_data: unsafe { base.add(e.offset).cast::<c_void>() },
                    ..Default::default()
                };
                let iub_idx = inline_blocks_storage.len();
                inline_blocks_storage.push(iub);
                inline_fixups.push((writes.len(), iub_idx));
                writes.push(w);
            }
            vk::DescriptorType::ACCELERATION_STRUCTURE_KHR => {
                let mut vec = Vec::with_capacity(count);
                for i in 0..count {
                    let off = e.offset + i * e.stride;
                    // SAFETY: Vulkan spec guarantees `p_data + offset + i * stride` holds a `VkAccelerationStructureKHR`.
                    let item = unsafe {
                        ptr::read_unaligned(base.add(off).cast::<vk::AccelerationStructureKHR>())
                    };
                    vec.push(item);
                }
                let as_w = vk::WriteDescriptorSetAccelerationStructureKHR {
                    acceleration_structure_count: vec.len() as u32,
                    p_acceleration_structures: vec.as_ptr(),
                    ..Default::default()
                };
                as_handles_storage.push(vec);
                let as_idx = as_structs_storage.len();
                as_structs_storage.push(as_w);
                as_fixups.push((writes.len(), as_idx));
                writes.push(w);
            }
            _ => {}
        }
    }
    // Bind `p_next` pointers only after storage Vecs have finished growing so reallocation
    // can never invalidate earlier chained struct pointers.
    for (w_idx, iub_idx) in inline_fixups {
        writes[w_idx].p_next = (&inline_blocks_storage[iub_idx]
            as *const vk::WriteDescriptorSetInlineUniformBlock<'static>)
            .cast::<c_void>();
    }
    for (w_idx, as_idx) in as_fixups {
        writes[w_idx].p_next = (&as_structs_storage[as_idx]
            as *const vk::WriteDescriptorSetAccelerationStructureKHR<'static>)
            .cast::<c_void>();
    }
    writes
}

pub(crate) unsafe extern "system" fn vk_create_descriptor_update_template(
    _device: vk::Device,
    p_create_info: *const vk::DescriptorUpdateTemplateCreateInfo<'_>,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
    p_template: *mut vk::DescriptorUpdateTemplate,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_OUT_OF_HOST_MEMORY, || {
        if p_create_info.is_null() || p_template.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        // SAFETY: `p_create_info` checked non-null above.
        let ci = unsafe { &*p_create_info };
        let entries =
            if ci.descriptor_update_entry_count > 0 && !ci.p_descriptor_update_entries.is_null() {
                // SAFETY: Caller supplies `descriptor_update_entry_count` valid entries.
                unsafe {
                    slice::from_raw_parts(
                        ci.p_descriptor_update_entries,
                        ci.descriptor_update_entry_count as usize,
                    )
                }
                .to_vec()
            } else {
                Vec::new()
            };
        let boxed = Box::new(IcdDescriptorUpdateTemplate {
            entries,
            pipeline_bind_point: ci.pipeline_bind_point,
            pipeline_layout: ci.pipeline_layout,
            set: ci.set,
        });
        let raw = Box::into_raw(boxed) as usize as u64;
        // SAFETY: `p_template` checked non-null above.
        unsafe {
            *p_template = vk::DescriptorUpdateTemplate::from_raw(raw);
        }
        vk::Result::SUCCESS
    })
}

pub(crate) unsafe extern "system" fn vk_destroy_descriptor_update_template(
    _device: vk::Device,
    template: vk::DescriptorUpdateTemplate,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
) {
    ffi_guard((), || {
        if template == vk::DescriptorUpdateTemplate::null() {
            return;
        }
        let raw = template.as_raw() as usize as *mut IcdDescriptorUpdateTemplate;
        if !raw.is_null() {
            // SAFETY: `raw` was allocated by `Box::into_raw` in `vk_create_descriptor_update_template`.
            unsafe {
                drop(Box::from_raw(raw));
            }
        }
    });
}

pub(crate) unsafe extern "system" fn vk_update_descriptor_set_with_template(
    device: vk::Device,
    descriptor_set: vk::DescriptorSet,
    template: vk::DescriptorUpdateTemplate,
    p_data: *const c_void,
) {
    ffi_guard((), || {
        if template == vk::DescriptorUpdateTemplate::null() || p_data.is_null() {
            return;
        }
        let raw = template.as_raw() as usize as *const IcdDescriptorUpdateTemplate;
        if raw.is_null() {
            return;
        }
        // SAFETY: `raw` is a live `IcdDescriptorUpdateTemplate`.
        let tmpl = unsafe { &*raw };
        let mut img_storage = Vec::new();
        let mut buf_storage = Vec::new();
        let mut view_storage = Vec::new();
        let mut inline_storage = Vec::new();
        let mut as_handles_storage = Vec::new();
        let mut as_structs_storage = Vec::new();
        // SAFETY: `p_data` conforms to `tmpl.entries` per Vulkan spec.
        let writes = unsafe {
            expand_descriptor_template(
                tmpl,
                descriptor_set,
                p_data,
                &mut img_storage,
                &mut buf_storage,
                &mut view_storage,
                &mut inline_storage,
                &mut as_handles_storage,
                &mut as_structs_storage,
            )
        };
        if !writes.is_empty() {
            // SAFETY: `writes` slices borrow from `*_storage` which live for the duration of this call.
            unsafe {
                vk_update_descriptor_sets(
                    device,
                    writes.len() as u32,
                    writes.as_ptr(),
                    0,
                    ptr::null(),
                );
            }
        }
    });
}

pub(crate) unsafe extern "system" fn vk_cmd_push_descriptor_set_with_template(
    command_buffer: vk::CommandBuffer,
    template: vk::DescriptorUpdateTemplate,
    layout: vk::PipelineLayout,
    set: u32,
    p_data: *const c_void,
) {
    ffi_guard((), || {
        if template == vk::DescriptorUpdateTemplate::null() || p_data.is_null() {
            return;
        }
        let raw = template.as_raw() as usize as *const IcdDescriptorUpdateTemplate;
        if raw.is_null() {
            return;
        }
        // SAFETY: `raw` is a live `IcdDescriptorUpdateTemplate`.
        let tmpl = unsafe { &*raw };
        let use_layout = if layout == vk::PipelineLayout::null() {
            tmpl.pipeline_layout
        } else {
            layout
        };
        let use_set = if layout == vk::PipelineLayout::null() {
            tmpl.set
        } else {
            set
        };
        let mut img_storage = Vec::new();
        let mut buf_storage = Vec::new();
        let mut view_storage = Vec::new();
        let mut inline_storage = Vec::new();
        let mut as_handles_storage = Vec::new();
        let mut as_structs_storage = Vec::new();
        // SAFETY: `p_data` conforms to `tmpl.entries` per Vulkan spec.
        let writes = unsafe {
            expand_descriptor_template(
                tmpl,
                vk::DescriptorSet::null(),
                p_data,
                &mut img_storage,
                &mut buf_storage,
                &mut view_storage,
                &mut inline_storage,
                &mut as_handles_storage,
                &mut as_structs_storage,
            )
        };
        if !writes.is_empty() {
            // SAFETY: `writes` slices borrow from `*_storage` which live for the duration of this call.
            unsafe {
                vk_cmd_push_descriptor_set_khr(
                    command_buffer,
                    tmpl.pipeline_bind_point,
                    use_layout,
                    use_set,
                    writes.len() as u32,
                    writes.as_ptr(),
                );
            }
        }
    });
}
