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
