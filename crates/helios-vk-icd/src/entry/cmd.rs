//! Command pools and core command buffer lifecycle/recording entrypoints.

use crate::*;

// ---------------------------------------------------------------------------
// Command Pools & Local `HCMD` Command Buffer Recording (Class A Pure Local)
// ---------------------------------------------------------------------------

pub(crate) unsafe extern "system" fn vk_create_command_pool(
    device: vk::Device,
    p_create_info: *const vk::CommandPoolCreateInfo<'_>,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
    p_command_pool: *mut vk::CommandPool,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_OUT_OF_HOST_MEMORY, || {
        // SAFETY: `device` is a valid dispatchable `IcdDevice`.
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        if p_create_info.is_null() || p_command_pool.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        let mut h = dev.handles.lock();
        let Some(pool_h) = h.alloc(HandleType::CommandPool, |q| {
            dev.transport.consumed_cmd_seq(q)
        }) else {
            return vk::Result::ERROR_TOO_MANY_OBJECTS;
        };
        // SAFETY: `p_command_pool` checked non-null above.
        unsafe {
            *p_command_pool = vk::CommandPool::from_raw(pool_h.raw());
        }
        vk::Result::SUCCESS
    })
}

pub(crate) unsafe extern "system" fn vk_destroy_command_pool(
    device: vk::Device,
    command_pool: vk::CommandPool,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
) {
    ffi_guard((), || {
        if command_pool == vk::CommandPool::null() {
            return;
        }
        // SAFETY: `device` is a valid dispatchable `IcdDevice`.
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return;
        };
        let pool_h = HeliosHandle(command_pool.as_raw());
        // M2 fix: free all `IcdCommandBuffer` allocations still owned by this pool.
        let owned_cbs = {
            let mut h = dev.handles.lock();
            let cbs = h
                .pool_command_buffers
                .remove(&pool_h.raw())
                .unwrap_or_default();
            h.free_quarantined(HandleType::CommandPool, pool_h, 0, 0);
            cbs
        };
        for raw_addr in owned_cbs {
            let ptr = raw_addr as *mut IcdCommandBuffer;
            if !ptr.is_null() {
                // SAFETY: Each tracked address came from `Box::into_raw` in `vk_allocate_command_buffers`
                // and was not previously freed by `vk_free_command_buffers`.
                let _ = unsafe { Box::from_raw(ptr) };
            }
        }
    });
}

pub(crate) unsafe extern "system" fn vk_reset_command_pool(
    device: vk::Device,
    command_pool: vk::CommandPool,
    _flags: vk::CommandPoolResetFlags,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_DEVICE_LOST, || {
        // SAFETY: `device` is a valid dispatchable `IcdDevice`.
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        // M2 fix: reset every live `IcdCommandBuffer` belonging to `command_pool`.
        let tracked = dev
            .handles
            .lock()
            .pool_command_buffers
            .get(&command_pool.as_raw())
            .cloned()
            .unwrap_or_default();
        for raw_addr in tracked {
            let ptr = raw_addr as *const IcdCommandBuffer;
            if !ptr.is_null() {
                // SAFETY: Tracked live `IcdCommandBuffer` owned by `command_pool`.
                unsafe { &*ptr }.recorder.lock().reset();
            }
        }
        vk::Result::SUCCESS
    })
}

pub(crate) unsafe extern "system" fn vk_allocate_command_buffers(
    device: vk::Device,
    p_allocate_info: *const vk::CommandBufferAllocateInfo<'_>,
    p_command_buffers: *mut vk::CommandBuffer,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_OUT_OF_HOST_MEMORY, || {
        // SAFETY: `device` is a valid dispatchable `IcdDevice`.
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        if p_allocate_info.is_null() || p_command_buffers.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        // SAFETY: `p_allocate_info` checked non-null above.
        let ai = unsafe { &*p_allocate_info };
        let pool_h = HeliosHandle(ai.command_pool.as_raw());
        let mut newly_allocated = Vec::with_capacity(ai.command_buffer_count as usize);
        for i in 0..ai.command_buffer_count as usize {
            let cb = Box::new(IcdCommandBuffer {
                loader_magic: ICD_LOADER_MAGIC,
                dev: dev.clone(),
                pool_handle: pool_h,
                recorder: Mutex::new(CmdRecorder::new(ai.level)),
            });
            let addr = Box::into_raw(cb) as usize;
            newly_allocated.push(addr);
            // SAFETY: Caller supplies space for `command_buffer_count` entries.
            unsafe {
                *p_command_buffers.add(i) = vk::CommandBuffer::from_raw(addr as u64);
            }
        }
        dev.handles
            .lock()
            .pool_command_buffers
            .entry(pool_h.raw())
            .or_default()
            .extend(newly_allocated);
        vk::Result::SUCCESS
    })
}

pub(crate) unsafe extern "system" fn vk_free_command_buffers(
    device: vk::Device,
    command_pool: vk::CommandPool,
    command_buffer_count: u32,
    p_command_buffers: *const vk::CommandBuffer,
) {
    ffi_guard((), || {
        if command_buffer_count == 0 || p_command_buffers.is_null() {
            return;
        }
        // SAFETY: Caller supplies `command_buffer_count` handles allocated by `vk_allocate_command_buffers`.
        let cbs =
            unsafe { slice::from_raw_parts(p_command_buffers, command_buffer_count as usize) };
        if let Some(dev) = unsafe { device_inner_from_vk(device) } {
            let mut h = dev.handles.lock();
            if let Some(list) = h.pool_command_buffers.get_mut(&command_pool.as_raw()) {
                for &cb in cbs {
                    let addr = cb.as_raw() as usize;
                    if let Some(pos) = list.iter().position(|&p| p == addr) {
                        list.swap_remove(pos);
                    }
                }
            }
        }
        for &cb in cbs {
            let raw = cb.as_raw() as usize as *mut IcdCommandBuffer;
            if !raw.is_null() {
                let _ = unsafe { Box::from_raw(raw) };
            }
        }
    });
}

#[inline]
pub(crate) unsafe fn cb_ref<'a>(cb: vk::CommandBuffer) -> Option<&'a IcdCommandBuffer> {
    let raw = cb.as_raw() as usize as *const IcdCommandBuffer;
    if raw.is_null() {
        None
    } else {
        // SAFETY: Caller passes valid `IcdCommandBuffer`.
        Some(unsafe { &*raw })
    }
}

pub(crate) unsafe extern "system" fn vk_begin_command_buffer(
    cb: vk::CommandBuffer,
    p_begin_info: *const vk::CommandBufferBeginInfo<'_>,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_INITIALIZATION_FAILED, || {
        if p_begin_info.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        // SAFETY: `cb` is a valid dispatchable `IcdCommandBuffer`.
        let Some(cmd) = (unsafe { cb_ref(cb) }) else {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        };
        let _ = (&cmd.dev, cmd.pool_handle);
        cmd.recorder.lock().begin();
        vk::Result::SUCCESS
    })
}

pub(crate) unsafe extern "system" fn vk_end_command_buffer(cb: vk::CommandBuffer) -> vk::Result {
    ffi_guard(vk::Result::ERROR_INITIALIZATION_FAILED, || {
        // SAFETY: `cb` is a valid dispatchable `IcdCommandBuffer`.
        let Some(cmd) = (unsafe { cb_ref(cb) }) else {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        };
        cmd.recorder.lock().end()
    })
}

pub(crate) unsafe extern "system" fn vk_reset_command_buffer(
    cb: vk::CommandBuffer,
    _flags: vk::CommandBufferResetFlags,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_INITIALIZATION_FAILED, || {
        // SAFETY: `cb` is a valid dispatchable `IcdCommandBuffer`.
        let Some(cmd) = (unsafe { cb_ref(cb) }) else {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        };
        cmd.recorder.lock().reset();
        vk::Result::SUCCESS
    })
}

pub(crate) unsafe extern "system" fn vk_cmd_bind_pipeline(
    cb: vk::CommandBuffer,
    bind_point: vk::PipelineBindPoint,
    pipeline: vk::Pipeline,
) {
    ffi_guard((), || {
        // SAFETY: `cb` is a valid `IcdCommandBuffer`.
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            cmd.recorder.lock().cmd_bind_pipeline(bind_point, pipeline);
        }
    });
}

pub(crate) unsafe extern "system" fn vk_cmd_bind_descriptor_sets(
    cb: vk::CommandBuffer,
    bind_point: vk::PipelineBindPoint,
    layout: vk::PipelineLayout,
    first_set: u32,
    descriptor_set_count: u32,
    p_descriptor_sets: *const vk::DescriptorSet,
    dynamic_offset_count: u32,
    p_dynamic_offsets: *const u32,
) {
    ffi_guard((), || {
        // SAFETY: `cb` and slices validated by caller per Vulkan spec.
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            let sets = if descriptor_set_count > 0 && !p_descriptor_sets.is_null() {
                unsafe { slice::from_raw_parts(p_descriptor_sets, descriptor_set_count as usize) }
            } else {
                &[]
            };
            let offsets = if dynamic_offset_count > 0 && !p_dynamic_offsets.is_null() {
                unsafe { slice::from_raw_parts(p_dynamic_offsets, dynamic_offset_count as usize) }
            } else {
                &[]
            };
            cmd.recorder
                .lock()
                .cmd_bind_descriptor_sets(bind_point, layout, first_set, sets, offsets);
        }
    });
}

pub(crate) unsafe extern "system" fn vk_cmd_push_constants(
    cb: vk::CommandBuffer,
    layout: vk::PipelineLayout,
    stage_flags: vk::ShaderStageFlags,
    offset: u32,
    size: u32,
    p_values: *const c_void,
) {
    ffi_guard((), || {
        if size == 0 || p_values.is_null() {
            return;
        }
        // SAFETY: `cb` valid and `p_values` valid for `size` bytes.
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            let data = unsafe { slice::from_raw_parts(p_values.cast::<u8>(), size as usize) };
            cmd.recorder
                .lock()
                .cmd_push_constants(layout, stage_flags, offset, data);
        }
    });
}

pub(crate) unsafe extern "system" fn vk_cmd_bind_vertex_buffers(
    cb: vk::CommandBuffer,
    first_binding: u32,
    binding_count: u32,
    p_buffers: *const vk::Buffer,
    p_offsets: *const vk::DeviceSize,
) {
    ffi_guard((), || {
        if binding_count == 0 || p_buffers.is_null() || p_offsets.is_null() {
            return;
        }
        // SAFETY: `cb` valid and caller supplies `binding_count` elements.
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            let bufs = unsafe { slice::from_raw_parts(p_buffers, binding_count as usize) };
            let offs = unsafe { slice::from_raw_parts(p_offsets, binding_count as usize) };
            cmd.recorder
                .lock()
                .cmd_bind_vertex_buffers(first_binding, bufs, offs);
        }
    });
}

pub(crate) unsafe extern "system" fn vk_cmd_bind_index_buffer(
    cb: vk::CommandBuffer,
    buffer: vk::Buffer,
    offset: vk::DeviceSize,
    index_type: vk::IndexType,
) {
    ffi_guard((), || {
        // SAFETY: `cb` is a valid `IcdCommandBuffer`.
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            cmd.recorder
                .lock()
                .cmd_bind_index_buffer(buffer, offset, vk::WHOLE_SIZE, index_type);
        }
    });
}

pub(crate) unsafe extern "system" fn vk_cmd_draw(
    cb: vk::CommandBuffer,
    vertex_count: u32,
    instance_count: u32,
    first_vertex: u32,
    first_instance: u32,
) {
    ffi_guard((), || {
        // SAFETY: `cb` is a valid `IcdCommandBuffer`.
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            cmd.recorder.lock().cmd_draw(
                vertex_count,
                instance_count,
                first_vertex,
                first_instance,
            );
        }
    });
}

pub(crate) unsafe extern "system" fn vk_cmd_draw_indexed(
    cb: vk::CommandBuffer,
    index_count: u32,
    instance_count: u32,
    first_index: u32,
    vertex_offset: i32,
    first_instance: u32,
) {
    ffi_guard((), || {
        // SAFETY: `cb` is a valid `IcdCommandBuffer`.
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            cmd.recorder.lock().cmd_draw_indexed(
                index_count,
                instance_count,
                first_index,
                vertex_offset,
                first_instance,
            );
        }
    });
}

pub(crate) unsafe extern "system" fn vk_cmd_dispatch(
    cb: vk::CommandBuffer,
    x: u32,
    y: u32,
    z: u32,
) {
    ffi_guard((), || {
        // SAFETY: `cb` is a valid `IcdCommandBuffer`.
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            cmd.recorder.lock().cmd_dispatch(x, y, z);
        }
    });
}

pub(crate) unsafe extern "system" fn vk_cmd_copy_buffer(
    cb: vk::CommandBuffer,
    src_buffer: vk::Buffer,
    dst_buffer: vk::Buffer,
    region_count: u32,
    p_regions: *const vk::BufferCopy,
) {
    ffi_guard((), || {
        if region_count == 0 || p_regions.is_null() {
            return;
        }
        // SAFETY: `cb` valid and caller supplies `region_count` regions.
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            let regs: Vec<helios_proto::cmd_stream::CmdBufferCopyRegion> =
                unsafe { slice::from_raw_parts(p_regions, region_count as usize) }
                    .iter()
                    .map(|r| helios_proto::cmd_stream::CmdBufferCopyRegion {
                        src_offset: r.src_offset,
                        dst_offset: r.dst_offset,
                        size: r.size,
                    })
                    .collect();
            cmd.recorder
                .lock()
                .cmd_copy_buffer(src_buffer, dst_buffer, &regs);
        }
    });
}

pub(crate) unsafe extern "system" fn vk_cmd_fill_buffer(
    cb: vk::CommandBuffer,
    dst_buffer: vk::Buffer,
    dst_offset: vk::DeviceSize,
    size: vk::DeviceSize,
    data: u32,
) {
    ffi_guard((), || {
        // SAFETY: `cb` is a valid `IcdCommandBuffer`.
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            cmd.recorder
                .lock()
                .cmd_fill_buffer(dst_buffer, dst_offset, size, data);
        }
    });
}

pub(crate) unsafe extern "system" fn vk_cmd_pipeline_barrier(
    cb: vk::CommandBuffer,
    src_stage_mask: vk::PipelineStageFlags,
    dst_stage_mask: vk::PipelineStageFlags,
    dep_flags: vk::DependencyFlags,
    mem_count: u32,
    p_mem: *const vk::MemoryBarrier<'_>,
    buf_count: u32,
    p_buf: *const vk::BufferMemoryBarrier<'_>,
    img_count: u32,
    p_img: *const vk::ImageMemoryBarrier<'_>,
) {
    ffi_guard((), || {
        // SAFETY: `cb` valid and barrier slices match counts.
        let Some(cmd) = (unsafe { cb_ref(cb) }) else {
            return;
        };
        let src_s = src_stage_mask.as_raw() as u64;
        let dst_s = dst_stage_mask.as_raw() as u64;
        let mut mems: Vec<_> = if mem_count > 0 && !p_mem.is_null() {
            unsafe { slice::from_raw_parts(p_mem, mem_count as usize) }
                .iter()
                .map(|m| helios_proto::cmd_stream::CmdMemoryBarrier2Pod {
                    src_stage_mask: src_s,
                    src_access_mask: m.src_access_mask.as_raw() as u64,
                    dst_stage_mask: dst_s,
                    dst_access_mask: m.dst_access_mask.as_raw() as u64,
                })
                .collect()
        } else {
            Vec::new()
        };
        let bufs: Vec<_> = if buf_count > 0 && !p_buf.is_null() {
            unsafe { slice::from_raw_parts(p_buf, buf_count as usize) }
                .iter()
                .map(|b| helios_proto::cmd_stream::CmdBufferBarrier2Pod {
                    src_stage_mask: src_s,
                    src_access_mask: b.src_access_mask.as_raw() as u64,
                    dst_stage_mask: dst_s,
                    dst_access_mask: b.dst_access_mask.as_raw() as u64,
                    src_queue_family: b.src_queue_family_index,
                    dst_queue_family: b.dst_queue_family_index,
                    buffer: HeliosHandle(b.buffer.as_raw()),
                    offset: b.offset,
                    size: b.size,
                })
                .collect()
        } else {
            Vec::new()
        };
        let imgs: Vec<_> = if img_count > 0 && !p_img.is_null() {
            unsafe { slice::from_raw_parts(p_img, img_count as usize) }
                .iter()
                .map(|i| helios_proto::cmd_stream::CmdImageBarrier2Pod {
                    src_stage_mask: src_s,
                    src_access_mask: i.src_access_mask.as_raw() as u64,
                    dst_stage_mask: dst_s,
                    dst_access_mask: i.dst_access_mask.as_raw() as u64,
                    old_layout: i.old_layout.as_raw(),
                    new_layout: i.new_layout.as_raw(),
                    src_queue_family: i.src_queue_family_index,
                    dst_queue_family: i.dst_queue_family_index,
                    image: HeliosHandle(i.image.as_raw()),
                    aspect_mask: i.subresource_range.aspect_mask.as_raw(),
                    base_mip_level: i.subresource_range.base_mip_level,
                    level_count: i.subresource_range.level_count,
                    base_array_layer: i.subresource_range.base_array_layer,
                    layer_count: i.subresource_range.layer_count,
                    _pad: 0,
                })
                .collect()
        } else {
            Vec::new()
        };
        if mems.is_empty() && bufs.is_empty() && imgs.is_empty() {
            mems.push(helios_proto::cmd_stream::CmdMemoryBarrier2Pod {
                src_stage_mask: src_s,
                src_access_mask: 0,
                dst_stage_mask: dst_s,
                dst_access_mask: 0,
            });
        }
        cmd.recorder
            .lock()
            .cmd_pipeline_barrier2(dep_flags.as_raw() as u16, &mems, &bufs, &imgs);
    });
}

pub(crate) unsafe extern "system" fn vk_cmd_pipeline_barrier2(
    cb: vk::CommandBuffer,
    p_dep_info: *const vk::DependencyInfo<'_>,
) {
    ffi_guard((), || {
        if p_dep_info.is_null() {
            return;
        }
        // SAFETY: `cb` and `p_dep_info` validated non-null.
        let Some(cmd) = (unsafe { cb_ref(cb) }) else {
            return;
        };
        let dep = unsafe { &*p_dep_info };
        let mems: Vec<_> = if dep.memory_barrier_count > 0 && !dep.p_memory_barriers.is_null() {
            unsafe {
                slice::from_raw_parts(dep.p_memory_barriers, dep.memory_barrier_count as usize)
            }
            .iter()
            .map(|m| helios_proto::cmd_stream::CmdMemoryBarrier2Pod {
                src_stage_mask: m.src_stage_mask.as_raw(),
                src_access_mask: m.src_access_mask.as_raw(),
                dst_stage_mask: m.dst_stage_mask.as_raw(),
                dst_access_mask: m.dst_access_mask.as_raw(),
            })
            .collect()
        } else {
            Vec::new()
        };
        let bufs: Vec<_> =
            if dep.buffer_memory_barrier_count > 0 && !dep.p_buffer_memory_barriers.is_null() {
                unsafe {
                    slice::from_raw_parts(
                        dep.p_buffer_memory_barriers,
                        dep.buffer_memory_barrier_count as usize,
                    )
                }
                .iter()
                .map(|b| helios_proto::cmd_stream::CmdBufferBarrier2Pod {
                    src_stage_mask: b.src_stage_mask.as_raw(),
                    src_access_mask: b.src_access_mask.as_raw(),
                    dst_stage_mask: b.dst_stage_mask.as_raw(),
                    dst_access_mask: b.dst_access_mask.as_raw(),
                    src_queue_family: b.src_queue_family_index,
                    dst_queue_family: b.dst_queue_family_index,
                    buffer: HeliosHandle(b.buffer.as_raw()),
                    offset: b.offset,
                    size: b.size,
                })
                .collect()
            } else {
                Vec::new()
            };
        let imgs: Vec<_> =
            if dep.image_memory_barrier_count > 0 && !dep.p_image_memory_barriers.is_null() {
                unsafe {
                    slice::from_raw_parts(
                        dep.p_image_memory_barriers,
                        dep.image_memory_barrier_count as usize,
                    )
                }
                .iter()
                .map(|i| helios_proto::cmd_stream::CmdImageBarrier2Pod {
                    src_stage_mask: i.src_stage_mask.as_raw(),
                    src_access_mask: i.src_access_mask.as_raw(),
                    dst_stage_mask: i.dst_stage_mask.as_raw(),
                    dst_access_mask: i.dst_access_mask.as_raw(),
                    old_layout: i.old_layout.as_raw(),
                    new_layout: i.new_layout.as_raw(),
                    src_queue_family: i.src_queue_family_index,
                    dst_queue_family: i.dst_queue_family_index,
                    image: HeliosHandle(i.image.as_raw()),
                    aspect_mask: i.subresource_range.aspect_mask.as_raw(),
                    base_mip_level: i.subresource_range.base_mip_level,
                    level_count: i.subresource_range.level_count,
                    base_array_layer: i.subresource_range.base_array_layer,
                    layer_count: i.subresource_range.layer_count,
                    _pad: 0,
                })
                .collect()
            } else {
                Vec::new()
            };
        cmd.recorder.lock().cmd_pipeline_barrier2(
            dep.dependency_flags.as_raw() as u16,
            &mems,
            &bufs,
            &imgs,
        );
    });
}

pub(crate) unsafe extern "system" fn vk_cmd_set_viewport(
    cb: vk::CommandBuffer,
    first: u32,
    count: u32,
    p_viewports: *const vk::Viewport,
) {
    ffi_guard((), || {
        if count == 0 || p_viewports.is_null() {
            return;
        }
        // SAFETY: `cb` valid and caller supplies `count` viewports.
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            let vps = unsafe { slice::from_raw_parts(p_viewports, count as usize) };
            cmd.recorder.lock().cmd_set_viewports(first, vps);
        }
    });
}

pub(crate) unsafe extern "system" fn vk_cmd_set_scissor(
    cb: vk::CommandBuffer,
    first: u32,
    count: u32,
    p_scissors: *const vk::Rect2D,
) {
    ffi_guard((), || {
        if count == 0 || p_scissors.is_null() {
            return;
        }
        // SAFETY: `cb` valid and caller supplies `count` scissors.
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            let scs = unsafe { slice::from_raw_parts(p_scissors, count as usize) };
            cmd.recorder.lock().cmd_set_scissors(first, scs);
        }
    });
}

pub(crate) unsafe extern "system" fn vk_cmd_begin_rendering(
    cb: vk::CommandBuffer,
    p_rendering_info: *const vk::RenderingInfo<'_>,
) {
    ffi_guard((), || {
        if p_rendering_info.is_null() {
            return;
        }
        // SAFETY: `cb` and `p_rendering_info` checked non-null.
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            let ri = unsafe { &*p_rendering_info };
            let cvt_att = |a: &vk::RenderingAttachmentInfo<'_>| {
                helios_proto::cmd_stream::CmdRenderingAttachmentPod {
                    image_view: HeliosHandle(a.image_view.as_raw()),
                    resolve_image_view: HeliosHandle(a.resolve_image_view.as_raw()),
                    image_layout: a.image_layout.as_raw(),
                    resolve_mode: a.resolve_mode.as_raw(),
                    resolve_image_layout: a.resolve_image_layout.as_raw(),
                    load_op: a.load_op.as_raw(),
                    store_op: a.store_op.as_raw(),
                    _pad: 0,
                    clear_value: cmd_recorder::clear_value_to_pod(&a.clear_value),
                }
            };
            let color_atts: Vec<_> =
                if ri.color_attachment_count > 0 && !ri.p_color_attachments.is_null() {
                    unsafe {
                        slice::from_raw_parts(
                            ri.p_color_attachments,
                            ri.color_attachment_count as usize,
                        )
                    }
                    .iter()
                    .map(cvt_att)
                    .collect()
                } else {
                    Vec::new()
                };
            let depth_att = if !ri.p_depth_attachment.is_null() {
                Some(cvt_att(unsafe { &*ri.p_depth_attachment }))
            } else {
                None
            };
            let stencil_att = if !ri.p_stencil_attachment.is_null() {
                Some(cvt_att(unsafe { &*ri.p_stencil_attachment }))
            } else {
                None
            };
            let fsr_att = unsafe {
                find_pnext_const::<vk::RenderingFragmentShadingRateAttachmentInfoKHR<'_>>(
                    ri.p_next,
                    vk::StructureType::RENDERING_FRAGMENT_SHADING_RATE_ATTACHMENT_INFO_KHR,
                )
                .map(|fsr| helios_proto::cmd_stream::CmdRenderingFsrPod {
                    image_view: HeliosHandle(fsr.image_view.as_raw()),
                    image_layout: fsr.image_layout.as_raw(),
                    texel_width: fsr.shading_rate_attachment_texel_size.width,
                    texel_height: fsr.shading_rate_attachment_texel_size.height,
                    _pad: 0,
                })
            };
            cmd.recorder.lock().cmd_begin_rendering(
                ri.flags.as_raw(),
                ri.render_area,
                ri.layer_count,
                ri.view_mask,
                &color_atts,
                depth_att,
                stencil_att,
                fsr_att,
            );
        }
    });
}

pub(crate) unsafe extern "system" fn vk_cmd_end_rendering(cb: vk::CommandBuffer) {
    ffi_guard((), || {
        // SAFETY: `cb` is a valid `IcdCommandBuffer`.
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            cmd.recorder.lock().cmd_end_rendering();
        }
    });
}

pub(crate) unsafe extern "system" fn vk_cmd_write_timestamp2(
    cb: vk::CommandBuffer,
    stage: vk::PipelineStageFlags2,
    query_pool: vk::QueryPool,
    query: u32,
) {
    ffi_guard((), || {
        // SAFETY: `cb` is a valid `IcdCommandBuffer`.
        if let Some(cmd) = unsafe { cb_ref(cb) } {
            cmd.recorder
                .lock()
                .cmd_write_timestamp2(stage, query_pool, query);
        }
    });
}

pub(crate) unsafe extern "system" fn vk_cmd_execute_commands(
    cb: vk::CommandBuffer,
    count: u32,
    p_command_buffers: *const vk::CommandBuffer,
) {
    ffi_guard((), || {
        if count == 0 || p_command_buffers.is_null() {
            return;
        }
        // SAFETY: `cb` and secondary command buffers validated non-null.
        let Some(pri) = (unsafe { cb_ref(cb) }) else {
            return;
        };
        let secs = unsafe { slice::from_raw_parts(p_command_buffers, count as usize) };
        let mut pri_rec = pri.recorder.lock();
        for &sec in secs {
            if sec == cb {
                continue;
            }
            if let Some(sec_cb) = unsafe { cb_ref(sec) } {
                let sec_rec = sec_cb.recorder.lock();
                let bytes = sec_rec.finalized_bytes.clone();
                pri_rec
                    .gpu_write_ranges
                    .extend_from_slice(&sec_rec.gpu_write_ranges);
                pri_rec.has_compute_dispatch |= sec_rec.has_compute_dispatch;
                drop(sec_rec);
                let _ = pri_rec.cmd_execute_secondary(&bytes);
            }
        }
    });
}
