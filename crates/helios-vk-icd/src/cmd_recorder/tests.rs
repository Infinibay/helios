//! Unit tests for `helios-vk-icd::cmd_recorder`.

use super::*;
use helios_proto::cmd_stream::{AlignedBuf, CmdStreamReader};
use helios_proto::handle::HandleType;

#[test]
fn record_and_splice_hcmd_streams_zero_wire() {
    let mut sec = CmdRecorder::new(vk::CommandBufferLevel::SECONDARY);
    sec.begin();
    sec.cmd_draw(3, 1, 0, 0);
    assert_eq!(sec.end(), vk::Result::SUCCESS);

    let mut pri = CmdRecorder::new(vk::CommandBufferLevel::PRIMARY);
    pri.begin();
    let pipe = vk::Pipeline::from_raw(HeliosHandle::pack(HandleType::Pipeline, 1, 1, 7).raw());
    pri.cmd_bind_pipeline(vk::PipelineBindPoint::COMPUTE, pipe);
    pri.cmd_dispatch(4, 2, 1);
    assert_eq!(
        pri.cmd_execute_secondary(&sec.finalized_bytes),
        vk::Result::SUCCESS
    );
    assert_eq!(pri.end(), vk::Result::SUCCESS);

    let mut aligned = AlignedBuf::new();
    aligned.copy_from_slice(&pri.finalized_bytes);
    let mut reader = CmdStreamReader::new(aligned.as_bytes()).unwrap();
    assert_eq!(reader.header().cmd_count, 3);

    let (h1, mut r1) = reader.next_record().unwrap().unwrap();
    assert_eq!(h1.opcode, cmd_op::BIND_PIPELINE);
    let bp: CmdBindPipelineArgs = *r1.read_pod().unwrap();
    assert_eq!(bp.pipeline.raw(), pipe.as_raw());

    let (h2, mut r2) = reader.next_record().unwrap().unwrap();
    assert_eq!(h2.opcode, cmd_op::DISPATCH);
    let disp: CmdDispatchArgs = *r2.read_pod().unwrap();
    assert_eq!(
        (disp.group_count_x, disp.group_count_y, disp.group_count_z),
        (4, 2, 1)
    );

    let (h3, mut r3) = reader.next_record().unwrap().unwrap();
    assert_eq!(h3.opcode, cmd_op::DRAW);
    let draw: CmdDrawArgs = *r3.read_pod().unwrap();
    assert_eq!(draw.vertex_count, 3);
    assert!(reader.next_record().unwrap().is_none());
}

#[test]
fn record_dynamic_rendering_renderpass_and_transfers() {
    let mut rec = CmdRecorder::new(vk::CommandBufferLevel::PRIMARY);
    rec.begin();
    let view = HeliosHandle::pack(HandleType::ImageView, 1, 1, 0);
    let color_att = CmdRenderingAttachmentPod {
        image_view: view,
        image_layout: vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL.as_raw(),
        load_op: vk::AttachmentLoadOp::CLEAR.as_raw(),
        store_op: vk::AttachmentStoreOp::STORE.as_raw(),
        clear_value: CmdClearValuePod::color_f32(0.1, 0.2, 0.3, 1.0),
        ..Default::default()
    };
    rec.cmd_begin_rendering(
        0,
        vk::Rect2D {
            offset: vk::Offset2D { x: 0, y: 0 },
            extent: vk::Extent2D {
                width: 1280,
                height: 720,
            },
        },
        1,
        0,
        &[color_att],
        None,
        None,
        None,
    );
    rec.cmd_set_cull_front_topology(0, vk::CullModeFlags::BACK.as_raw());
    rec.cmd_end_rendering();

    let rp = vk::RenderPass::from_raw(HeliosHandle::pack(HandleType::RenderPass, 1, 1, 2).raw());
    let fb = vk::Framebuffer::from_raw(HeliosHandle::pack(HandleType::Framebuffer, 1, 1, 3).raw());
    rec.cmd_begin_render_pass2(
        rp,
        fb,
        vk::Rect2D {
            offset: vk::Offset2D { x: 0, y: 0 },
            extent: vk::Extent2D {
                width: 800,
                height: 600,
            },
        },
        vk::SubpassContents::INLINE,
        &[CmdClearValuePod::color_f32(0.0, 0.0, 0.0, 1.0)],
    );
    rec.cmd_end_render_pass2();
    assert_eq!(rec.end(), vk::Result::SUCCESS);

    let mut aligned = AlignedBuf::new();
    aligned.copy_from_slice(&rec.finalized_bytes);
    let mut reader = CmdStreamReader::new(aligned.as_bytes()).unwrap();
    assert_eq!(reader.header().cmd_count, 5);

    let (h1, mut r1) = reader.next_record().unwrap().unwrap();
    assert_eq!(h1.opcode, cmd_op::BEGIN_RENDERING);
    let br: CmdBeginRenderingHeader = *r1.read_pod().unwrap();
    assert_eq!((br.render_area.width, br.render_area.height), (1280, 720));
    let colors: &[CmdRenderingAttachmentPod] = r1.read_pod_slice(16).unwrap();
    assert_eq!(colors.len(), 1);
    assert_eq!(colors[0].image_view, view);

    let (h2, _) = reader.next_record().unwrap().unwrap();
    assert_eq!(h2.opcode, cmd_op::SET_CULL_FRONT_TOPOLOGY);
    let (h3, _) = reader.next_record().unwrap().unwrap();
    assert_eq!(h3.opcode, cmd_op::END_RENDERING);
    let (h4, mut r4) = reader.next_record().unwrap().unwrap();
    assert_eq!(h4.opcode, cmd_op::BEGIN_RENDER_PASS2);
    let rp_hdr: CmdBeginRenderPassHeader = *r4.read_pod().unwrap();
    assert_eq!(rp_hdr.render_pass.raw(), rp.as_raw());
    let clears: &[CmdClearValuePod] = r4.read_pod_slice(16).unwrap();
    assert_eq!(clears.len(), 1);
    let (h5, _) = reader.next_record().unwrap().unwrap();
    assert_eq!(h5.opcode, cmd_op::END_RENDER_PASS2);
    assert!(reader.next_record().unwrap().is_none());
}

#[test]
fn record_barrier_dependency_flags_and_new_dynamic_states() {
    let mut rec = CmdRecorder::new(vk::CommandBufferLevel::PRIMARY);
    rec.begin();
    let dep_flags = vk::DependencyFlags::BY_REGION.as_raw() as u16;
    let mem = CmdMemoryBarrier2Pod {
        src_stage_mask: vk::PipelineStageFlags2::ALL_COMMANDS.as_raw(),
        src_access_mask: 0,
        dst_stage_mask: vk::PipelineStageFlags2::ALL_COMMANDS.as_raw(),
        dst_access_mask: 0,
    };
    rec.cmd_pipeline_barrier2(dep_flags, &[mem], &[], &[]);
    rec.cmd_set_depth_clip_negative_one_to_one(true);
    rec.cmd_set_line_stipple(3, 0xA5A5);
    rec.cmd_set_line_stipple_enable(true);
    rec.cmd_set_tessellation_domain_origin(vk::TessellationDomainOrigin::LOWER_LEFT.as_raw());
    rec.cmd_set_rasterization_stream(2);
    assert_eq!(rec.end(), vk::Result::SUCCESS);

    let mut aligned = AlignedBuf::new();
    aligned.copy_from_slice(&rec.finalized_bytes);
    let mut reader = CmdStreamReader::new(aligned.as_bytes()).unwrap();
    assert_eq!(reader.header().cmd_count, 6);

    let (hb, mut rb) = reader.next_record().unwrap().unwrap();
    assert_eq!(hb.opcode, cmd_op::PIPELINE_BARRIER2);
    assert_eq!(hb.flags, dep_flags);
    let mems: &[CmdMemoryBarrier2Pod] = rb.read_pod_slice(16).unwrap();
    assert_eq!(mems.len(), 1);
    assert_eq!(mems[0].src_stage_mask, mem.src_stage_mask);

    let (h1, mut r1) = reader.next_record().unwrap().unwrap();
    assert_eq!(h1.opcode, cmd_op::SET_DEPTH_CLIP_NEGATIVE_ONE_TO_ONE);
    assert_eq!(r1.read_pod::<CmdSetU32Arg>().unwrap().value, 1);

    let (h2, mut r2) = reader.next_record().unwrap().unwrap();
    assert_eq!(h2.opcode, cmd_op::SET_LINE_STIPPLE);
    let stipple: &[u32; 2] = r2.read_pod().unwrap();
    assert_eq!(*stipple, [3, 0xA5A5]);

    let (h3, mut r3) = reader.next_record().unwrap().unwrap();
    assert_eq!(h3.opcode, cmd_op::SET_LINE_STIPPLE_ENABLE);
    assert_eq!(r3.read_pod::<CmdSetU32Arg>().unwrap().value, 1);

    let (h4, mut r4) = reader.next_record().unwrap().unwrap();
    assert_eq!(h4.opcode, cmd_op::SET_TESSELLATION_DOMAIN_ORIGIN);
    assert_eq!(
        r4.read_pod::<CmdSetU32Arg>().unwrap().value,
        vk::TessellationDomainOrigin::LOWER_LEFT.as_raw() as u32
    );

    let (h5, mut r5) = reader.next_record().unwrap().unwrap();
    assert_eq!(h5.opcode, cmd_op::SET_RASTERIZATION_STREAM);
    assert_eq!(r5.read_pod::<CmdSetU32Arg>().unwrap().value, 2);

    assert!(reader.next_record().unwrap().is_none());
}

#[test]
fn record_ray_tracing_hcmd_and_host_shadow_gpu_write_ranges() {
    use helios_proto::cmd_stream::rt_records::{
        CmdAsBuildRangePod, CmdAsGeometryPod, CmdBuildAsHeader, CmdBuildAsInfoPod, CmdCopyAsArgs,
        CmdSetRtPipelineStackSizeArgs, CmdStridedDeviceAddressRegionPod, CmdTraceRaysArgs,
        CmdTraceRaysIndirect2Args, CmdWriteAsPropertiesHeader,
    };

    let mut rec = CmdRecorder::new(vk::CommandBufferLevel::PRIMARY);
    rec.begin();

    let buf_h = HeliosHandle::pack(HandleType::Buffer, 1, 1, 10);
    let as_src = HeliosHandle::pack(HandleType::AccelerationStructure, 1, 1, 1);
    let as_dst = HeliosHandle::pack(HandleType::AccelerationStructure, 1, 1, 2);
    let qp_h = HeliosHandle::pack(HandleType::QueryPool, 1, 1, 3);

    let info = CmdBuildAsInfoPod {
        ty: vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL.as_raw(),
        flags: vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE.as_raw(),
        mode: vk::BuildAccelerationStructureModeKHR::BUILD.as_raw(),
        geometry_count: 1,
        src_as: HeliosHandle::NULL,
        dst_as: as_src,
        scratch_data_addr: 0x1000_0000,
        first_geometry: 0,
        _pad: 0,
    };
    let geom = CmdAsGeometryPod {
        geometry_type: vk::GeometryTypeKHR::TRIANGLES.as_raw(),
        flags: vk::GeometryFlagsKHR::OPAQUE.as_raw(),
        addr0: 0x2000_0000,
        addr1: 0,
        addr2: 0,
        stride: 12,
        format_or_aop: vk::Format::R32G32B32_SFLOAT.as_raw(),
        max_vertex: 3,
        index_type: vk::IndexType::NONE_KHR.as_raw(),
        _pad: 0,
    };
    let range = CmdAsBuildRangePod {
        primitive_count: 1,
        primitive_offset: 0,
        first_vertex: 0,
        transform_offset: 0,
    };
    rec.cmd_build_acceleration_structures(&[info], &[geom], &[range], &[(buf_h, 256, 4096)]);
    rec.cmd_copy_acceleration_structure(
        vk::AccelerationStructureKHR::from_raw(as_src.raw()),
        vk::AccelerationStructureKHR::from_raw(as_dst.raw()),
        vk::CopyAccelerationStructureModeKHR::COMPACT,
        Some((buf_h, 4352, 2048)),
    );
    rec.cmd_write_acceleration_structures_properties(
        &[as_src],
        vk::QueryType::ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR,
        vk::QueryPool::from_raw(qp_h.raw()),
        0,
    );
    rec.cmd_set_ray_tracing_pipeline_stack_size(1024);
    let rgen = CmdStridedDeviceAddressRegionPod {
        device_address: 0x5000_0000,
        stride: 64,
        size: 64,
    };
    rec.cmd_trace_rays(
        rgen,
        CmdStridedDeviceAddressRegionPod::default(),
        CmdStridedDeviceAddressRegionPod::default(),
        CmdStridedDeviceAddressRegionPod::default(),
        1920,
        1080,
        1,
    );
    rec.cmd_trace_rays_indirect2(0x6000_0000);
    assert_eq!(rec.end(), vk::Result::SUCCESS);
    assert!(rec.has_compute_dispatch);
    assert_eq!(
        rec.gpu_write_ranges,
        vec![(buf_h, 256, 4096), (buf_h, 4352, 2048)]
    );

    let mut aligned = AlignedBuf::new();
    aligned.copy_from_slice(&rec.finalized_bytes);
    let mut reader = CmdStreamReader::new(aligned.as_bytes()).unwrap();
    assert_eq!(reader.header().cmd_count, 6);

    let (h1, mut r1) = reader.next_record().unwrap().unwrap();
    assert_eq!(h1.opcode, cmd_op::BUILD_AS);
    let bh: &CmdBuildAsHeader = r1.read_pod().unwrap();
    assert_eq!((bh.info_count, bh.total_geometries), (1, 1));
    assert_eq!(r1.read_pod_slice::<CmdBuildAsInfoPod>(16).unwrap(), &[info]);
    assert_eq!(r1.read_pod_slice::<CmdAsGeometryPod>(16).unwrap(), &[geom]);
    assert_eq!(
        r1.read_pod_slice::<CmdAsBuildRangePod>(16).unwrap(),
        &[range]
    );

    let (h2, mut r2) = reader.next_record().unwrap().unwrap();
    assert_eq!(h2.opcode, cmd_op::COPY_AS);
    let ca: &CmdCopyAsArgs = r2.read_pod().unwrap();
    assert_eq!((ca.src, ca.dst), (as_src, as_dst));

    let (h3, mut r3) = reader.next_record().unwrap().unwrap();
    assert_eq!(h3.opcode, cmd_op::WRITE_AS_PROPERTIES);
    let wp: &CmdWriteAsPropertiesHeader = r3.read_pod().unwrap();
    assert_eq!(wp.query_pool, qp_h);
    assert_eq!(r3.read_pod_slice::<HeliosHandle>(16).unwrap(), &[as_src]);

    let (h4, mut r4) = reader.next_record().unwrap().unwrap();
    assert_eq!(h4.opcode, cmd_op::SET_RT_PIPELINE_STACK_SIZE);
    assert_eq!(
        r4.read_pod::<CmdSetRtPipelineStackSizeArgs>()
            .unwrap()
            .pipeline_stack_size,
        1024
    );

    let (h5, mut r5) = reader.next_record().unwrap().unwrap();
    assert_eq!(h5.opcode, cmd_op::TRACE_RAYS);
    let tr: &CmdTraceRaysArgs = r5.read_pod().unwrap();
    assert_eq!((tr.width, tr.height, tr.depth), (1920, 1080, 1));
    assert_eq!(tr.raygen, rgen);

    let (h6, mut r6) = reader.next_record().unwrap().unwrap();
    assert_eq!(h6.opcode, cmd_op::TRACE_RAYS_INDIRECT2);
    assert_eq!(
        r6.read_pod::<CmdTraceRaysIndirect2Args>()
            .unwrap()
            .indirect_device_address,
        0x6000_0000
    );

    assert!(reader.next_record().unwrap().is_none());
}

#[test]
fn record_bindings_transfers_clears_dynamic_states_and_invalid_secondary() {
    let mut rec = CmdRecorder::new(vk::CommandBufferLevel::PRIMARY);
    rec.begin();

    let pl = vk::PipelineLayout::from_raw(HeliosHandle::pack(HandleType::PipelineLayout, 1, 1, 1).raw());
    let ds = vk::DescriptorSet::from_raw(HeliosHandle::pack(HandleType::DescriptorSet, 1, 1, 2).raw());
    let buf_src = vk::Buffer::from_raw(HeliosHandle::pack(HandleType::Buffer, 1, 1, 3).raw());
    let buf_dst = vk::Buffer::from_raw(HeliosHandle::pack(HandleType::Buffer, 1, 1, 4).raw());
    let img_src = vk::Image::from_raw(HeliosHandle::pack(HandleType::Image, 1, 1, 5).raw());
    let img_dst = vk::Image::from_raw(HeliosHandle::pack(HandleType::Image, 1, 1, 6).raw());

    rec.cmd_bind_descriptor_sets(vk::PipelineBindPoint::GRAPHICS, pl, 0, &[ds], &[64]);
    rec.cmd_push_constants(pl, vk::ShaderStageFlags::VERTEX, 0, &[1, 2, 3, 4]);
    rec.cmd_bind_vertex_buffers(0, &[buf_src], &[128]);
    rec.cmd_bind_vertex_buffers2(0, &[buf_src], &[0], &[1024], &[16]);
    rec.cmd_bind_index_buffer(buf_src, 0, 256, vk::IndexType::UINT32);
    rec.cmd_bind_index_buffer2(buf_src, 0, 256, vk::IndexType::UINT16);
    rec.cmd_set_sample_mask(4, &[0xF]);
    rec.cmd_copy_buffer(
        buf_src,
        buf_dst,
        &[CmdBufferCopyRegion {
            src_offset: 0,
            dst_offset: 64,
            size: 512,
        }],
    );
    rec.cmd_fill_buffer(buf_dst, 0, 128, 0xCAFE_BABE);
    rec.cmd_copy_image_to_buffer2(
        img_src,
        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
        buf_dst,
        &[CmdBufferImageCopyRegion {
            buffer_offset: 1024,
            ..Default::default()
        }],
    );
    rec.cmd_blit_image2(
        img_src,
        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
        img_dst,
        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
        vk::Filter::LINEAR,
        &[CmdImageBlitRegion::default()],
    );
    rec.cmd_set_viewports(
        0,
        &[vk::Viewport {
            x: 0.0,
            y: 0.0,
            width: 800.0,
            height: 600.0,
            min_depth: 0.0,
            max_depth: 1.0,
        }],
    );
    rec.cmd_set_scissors(
        0,
        &[vk::Rect2D {
            offset: vk::Offset2D { x: 0, y: 0 },
            extent: vk::Extent2D {
                width: 800,
                height: 600,
            },
        }],
    );
    rec.cmd_set_blend_constants([0.1, 0.2, 0.3, 0.4]);
    rec.cmd_set_line_width(2.0);
    rec.cmd_set_depth_bias(1.0, 0.0, 1.5);
    rec.cmd_set_depth_bounds(0.0, 1.0);
    rec.cmd_set_stencil_mask_ref(3, 0xFF, 0);
    rec.cmd_set_eds2_state(0, 1);
    rec.cmd_set_color_blend_enable(0, &[1]);
    rec.cmd_set_color_write_mask(0, &[0xF]);
    rec.cmd_set_color_write_enable(&[1]);
    rec.cmd_begin_conditional_rendering(buf_src, 0, 0);
    rec.cmd_end_conditional_rendering();
    rec.cmd_set_conservative_rasterization_mode(1);
    rec.cmd_set_extra_primitive_overestimation_size(0.25);
    rec.cmd_set_fragment_shading_rate(2, 2, [0, 0]);
    rec.cmd_draw_mesh_tasks(4, 1, 1);
    rec.cmd_set_rendering_attachment_locations(Some(&[0, 1]));

    // Invalid secondary bytes must return an error cleanly
    assert_ne!(rec.cmd_execute_secondary(b"not-hcmd"), vk::Result::SUCCESS);
    assert_eq!(rec.end(), vk::Result::SUCCESS);
    assert_eq!(rec.gpu_write_ranges.len(), 3);

    let mut aligned = AlignedBuf::new();
    aligned.copy_from_slice(&rec.finalized_bytes);
    let mut reader = CmdStreamReader::new(aligned.as_bytes()).unwrap();
    assert_eq!(reader.header().cmd_count, 29);
    let mut count = 0u32;
    while let Some(_) = reader.next_record().unwrap() {
        count += 1;
    }
    assert_eq!(count, 29);
}
