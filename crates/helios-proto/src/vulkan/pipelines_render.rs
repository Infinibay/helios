//! Pipeline layouts, caches, graphics/compute pipelines, render passes, and framebuffers.

use crate::codec::{BinReader, BinWriter, ProtoError};
use crate::handle::HeliosHandle;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PushConstantRangeDesc {
    pub stage_flags: u32,
    pub offset: u32,
    pub size: u32,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CreatePipelineLayoutReq {
    pub layout_handle: HeliosHandle,
    pub flags: u32,
    pub set_layouts: Vec<HeliosHandle>,
    pub push_constant_ranges: Vec<PushConstantRangeDesc>,
}

impl CreatePipelineLayoutReq {
    pub fn encode(&self, w: &mut BinWriter) -> Result<(), ProtoError> {
        w.write_handle(self.layout_handle);
        w.write_u32(self.flags);
        w.write_slice_with(&self.set_layouts, |w, h| {
            w.write_handle(*h);
            Ok(())
        })?;
        w.write_slice_with(&self.push_constant_ranges, |w, p| {
            w.write_u32(p.stage_flags);
            w.write_u32(p.offset);
            w.write_u32(p.size);
            Ok(())
        })
    }
    pub fn decode(r: &mut BinReader<'_>) -> Result<Self, ProtoError> {
        Ok(Self {
            layout_handle: r.read_handle()?,
            flags: r.read_u32()?,
            set_layouts: r.read_vec_capped(64, |r| r.read_handle())?,
            push_constant_ranges: r.read_vec_capped(64, |r| {
                Ok(PushConstantRangeDesc {
                    stage_flags: r.read_u32()?,
                    offset: r.read_u32()?,
                    size: r.read_u32()?,
                })
            })?,
        })
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CreatePipelineCacheReq {
    pub cache_handle: HeliosHandle,
    pub flags: u32,
}

impl CreatePipelineCacheReq {
    pub fn encode(&self, w: &mut BinWriter) {
        w.write_handle(self.cache_handle);
        w.write_u32(self.flags);
    }
    pub fn decode(r: &mut BinReader<'_>) -> Result<Self, ProtoError> {
        Ok(Self {
            cache_handle: r.read_handle()?,
            flags: r.read_u32()?,
        })
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GetPipelineCacheDataReq {
    pub cache_handle: HeliosHandle,
    pub max_bytes: u32,
}

impl GetPipelineCacheDataReq {
    pub fn encode(&self, w: &mut BinWriter) {
        w.write_handle(self.cache_handle);
        w.write_u32(self.max_bytes);
    }
    pub fn decode(r: &mut BinReader<'_>) -> Result<Self, ProtoError> {
        Ok(Self {
            cache_handle: r.read_handle()?,
            max_bytes: r.read_u32()?,
        })
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct GetPipelineCacheDataResp {
    pub vk_result: i32,
    pub data: Vec<u8>,
}

impl GetPipelineCacheDataResp {
    pub fn encode(&self, w: &mut BinWriter) -> Result<(), ProtoError> {
        w.write_i32(self.vk_result);
        w.write_bytes(&self.data)
    }
    pub fn decode(r: &mut BinReader<'_>) -> Result<Self, ProtoError> {
        Ok(Self {
            vk_result: r.read_i32()?,
            data: r.read_bytes()?.to_vec(),
        })
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MergePipelineCachesReq {
    pub dst_cache: HeliosHandle,
    pub src_caches: Vec<HeliosHandle>,
}

impl MergePipelineCachesReq {
    pub fn encode(&self, w: &mut BinWriter) -> Result<(), ProtoError> {
        w.write_handle(self.dst_cache);
        w.write_slice_with(&self.src_caches, |w, h| {
            w.write_handle(*h);
            Ok(())
        })
    }
    pub fn decode(r: &mut BinReader<'_>) -> Result<Self, ProtoError> {
        Ok(Self {
            dst_cache: r.read_handle()?,
            src_caches: r.read_vec_capped(64, |r| r.read_handle())?,
        })
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SpecializationMapEntryDesc {
    pub constant_id: u32,
    pub offset: u32,
    pub size: u32,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PipelineShaderStageDesc {
    pub flags: u32,
    pub stage: u32,
    pub module: HeliosHandle,
    pub entry_name: String,
    pub spec_map_entries: Vec<SpecializationMapEntryDesc>,
    pub spec_data: Vec<u8>,
}

impl PipelineShaderStageDesc {
    fn encode(&self, w: &mut BinWriter) -> Result<(), ProtoError> {
        w.write_u32(self.flags);
        w.write_u32(self.stage);
        w.write_handle(self.module);
        w.write_str(&self.entry_name)?;
        w.write_slice_with(&self.spec_map_entries, |w, e| {
            w.write_u32(e.constant_id);
            w.write_u32(e.offset);
            w.write_u32(e.size);
            Ok(())
        })?;
        w.write_bytes(&self.spec_data)
    }
    fn decode(r: &mut BinReader<'_>) -> Result<Self, ProtoError> {
        Ok(Self {
            flags: r.read_u32()?,
            stage: r.read_u32()?,
            module: r.read_handle()?,
            entry_name: r.read_str_capped(256)?.to_owned(),
            spec_map_entries: r.read_vec_capped(4096, |r| {
                Ok(SpecializationMapEntryDesc {
                    constant_id: r.read_u32()?,
                    offset: r.read_u32()?,
                    size: r.read_u32()?,
                })
            })?,
            spec_data: r.read_bytes_capped(65_536)?.to_vec(),
        })
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VertexInputBindingDesc {
    pub binding: u32,
    pub stride: u32,
    pub input_rate: i32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VertexInputAttributeDesc {
    pub location: u32,
    pub binding: u32,
    pub format: i32,
    pub offset: u32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StencilOpStateDesc {
    pub fail_op: i32,
    pub pass_op: i32,
    pub depth_fail_op: i32,
    pub compare_op: i32,
    pub compare_mask: u32,
    pub write_mask: u32,
    pub reference: u32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PipelineColorBlendAttachmentDesc {
    pub blend_enable: bool,
    pub src_color_blend_factor: i32,
    pub dst_color_blend_factor: i32,
    pub color_blend_op: i32,
    pub src_alpha_blend_factor: i32,
    pub dst_alpha_blend_factor: i32,
    pub alpha_blend_op: i32,
    pub color_write_mask: u32,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct GraphicsPipelineDesc {
    pub pipeline_handle: HeliosHandle,
    pub flags: u32,
    pub stages: Vec<PipelineShaderStageDesc>,
    pub vertex_bindings: Vec<VertexInputBindingDesc>,
    pub vertex_attributes: Vec<VertexInputAttributeDesc>,
    pub topology: i32,
    pub primitive_restart_enable: bool,
    pub patch_control_points: u32,
    pub viewports: Vec<crate::cmd_stream::CmdViewportPod>,
    pub scissors: Vec<crate::cmd_stream::CmdRect2DPod>,
    pub viewport_count: u32,
    pub scissor_count: u32,
    pub depth_clamp_enable: bool,
    pub rasterizer_discard_enable: bool,
    pub polygon_mode: i32,
    pub cull_mode: u32,
    pub front_face: i32,
    pub depth_bias_enable: bool,
    pub depth_bias_constant_factor: f32,
    pub depth_bias_clamp: f32,
    pub depth_bias_slope_factor: f32,
    pub line_width: f32,
    pub rasterization_samples: u32,
    pub sample_shading_enable: bool,
    pub min_sample_shading: f32,
    pub sample_mask: Vec<u32>,
    pub alpha_to_coverage_enable: bool,
    pub alpha_to_one_enable: bool,
    pub depth_test_enable: bool,
    pub depth_write_enable: bool,
    pub depth_compare_op: i32,
    pub depth_bounds_test_enable: bool,
    pub stencil_test_enable: bool,
    pub front_stencil: StencilOpStateDesc,
    pub back_stencil: StencilOpStateDesc,
    pub min_depth_bounds: f32,
    pub max_depth_bounds: f32,
    pub logic_op_enable: bool,
    pub logic_op: i32,
    pub color_blend_attachments: Vec<PipelineColorBlendAttachmentDesc>,
    pub blend_constants: [f32; 4],
    pub dynamic_states: Vec<i32>,
    pub layout: HeliosHandle,
    pub render_pass: HeliosHandle,
    pub subpass: u32,
    // VK_KHR_dynamic_rendering (`VkPipelineRenderingCreateInfo` when `render_pass == NULL`):
    pub rendering_view_mask: u32,
    pub rendering_color_formats: Vec<i32>,
    pub rendering_depth_format: i32,
    pub rendering_stencil_format: i32,
    // State-level `pNext` structs required by DXVK (UE4 D3D11) and Mesa Zink (Chromium/Steam):
    pub vertex_binding_divisors: Vec<(u32, u32)>,
    pub has_depth_clip_enable: bool,
    pub depth_clip_enable: bool,
    pub has_tess_domain_origin: bool,
    pub tess_domain_origin: i32,
    pub has_rasterization_stream: bool,
    pub rasterization_stream: u32,
    pub negative_one_to_one: bool,
    pub has_provoking_vertex: bool,
    pub provoking_vertex_mode: i32,
    pub has_line_state: bool,
    pub line_rasterization_mode: i32,
    pub stippled_line_enable: bool,
    pub line_stipple_factor: u32,
    pub line_stipple_pattern: u16,
    pub color_write_enables: Vec<u32>,
    pub has_tessellation_state: bool,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct CreateGraphicsPipelinesReq {
    pub pipeline_cache: HeliosHandle,
    pub pipelines: Vec<GraphicsPipelineDesc>,
}

fn encode_stencil(w: &mut BinWriter, s: &StencilOpStateDesc) {
    w.write_i32(s.fail_op);
    w.write_i32(s.pass_op);
    w.write_i32(s.depth_fail_op);
    w.write_i32(s.compare_op);
    w.write_u32(s.compare_mask);
    w.write_u32(s.write_mask);
    w.write_u32(s.reference);
}

fn decode_stencil(r: &mut BinReader<'_>) -> Result<StencilOpStateDesc, ProtoError> {
    Ok(StencilOpStateDesc {
        fail_op: r.read_i32()?,
        pass_op: r.read_i32()?,
        depth_fail_op: r.read_i32()?,
        compare_op: r.read_i32()?,
        compare_mask: r.read_u32()?,
        write_mask: r.read_u32()?,
        reference: r.read_u32()?,
    })
}

impl CreateGraphicsPipelinesReq {
    pub fn encode(&self, w: &mut BinWriter) -> Result<(), ProtoError> {
        w.write_handle(self.pipeline_cache);
        w.write_slice_with(&self.pipelines, |w, p| {
            w.write_handle(p.pipeline_handle);
            w.write_u32(p.flags);
            w.write_slice_with(&p.stages, |w, s| s.encode(w))?;
            w.write_slice_with(&p.vertex_bindings, |w, b| {
                w.write_u32(b.binding);
                w.write_u32(b.stride);
                w.write_i32(b.input_rate);
                Ok(())
            })?;
            w.write_slice_with(&p.vertex_attributes, |w, a| {
                w.write_u32(a.location);
                w.write_u32(a.binding);
                w.write_i32(a.format);
                w.write_u32(a.offset);
                Ok(())
            })?;
            w.write_i32(p.topology);
            w.write_bool(p.primitive_restart_enable);
            w.write_u32(p.patch_control_points);
            w.write_slice_with(&p.viewports, |w, vp| {
                w.write_pod(vp);
                Ok(())
            })?;
            w.write_slice_with(&p.scissors, |w, sc| {
                w.write_pod(sc);
                Ok(())
            })?;
            w.write_u32(p.viewport_count);
            w.write_u32(p.scissor_count);
            w.write_bool(p.depth_clamp_enable);
            w.write_bool(p.rasterizer_discard_enable);
            w.write_i32(p.polygon_mode);
            w.write_u32(p.cull_mode);
            w.write_i32(p.front_face);
            w.write_bool(p.depth_bias_enable);
            w.write_f32(p.depth_bias_constant_factor);
            w.write_f32(p.depth_bias_clamp);
            w.write_f32(p.depth_bias_slope_factor);
            w.write_f32(p.line_width);
            w.write_u32(p.rasterization_samples);
            w.write_bool(p.sample_shading_enable);
            w.write_f32(p.min_sample_shading);
            w.write_slice_with(&p.sample_mask, |w, m| {
                w.write_u32(*m);
                Ok(())
            })?;
            w.write_bool(p.alpha_to_coverage_enable);
            w.write_bool(p.alpha_to_one_enable);
            w.write_bool(p.depth_test_enable);
            w.write_bool(p.depth_write_enable);
            w.write_i32(p.depth_compare_op);
            w.write_bool(p.depth_bounds_test_enable);
            w.write_bool(p.stencil_test_enable);
            encode_stencil(w, &p.front_stencil);
            encode_stencil(w, &p.back_stencil);
            w.write_f32(p.min_depth_bounds);
            w.write_f32(p.max_depth_bounds);
            w.write_bool(p.logic_op_enable);
            w.write_i32(p.logic_op);
            w.write_slice_with(&p.color_blend_attachments, |w, a| {
                w.write_bool(a.blend_enable);
                w.write_i32(a.src_color_blend_factor);
                w.write_i32(a.dst_color_blend_factor);
                w.write_i32(a.color_blend_op);
                w.write_i32(a.src_alpha_blend_factor);
                w.write_i32(a.dst_alpha_blend_factor);
                w.write_i32(a.alpha_blend_op);
                w.write_u32(a.color_write_mask);
                Ok(())
            })?;
            for c in p.blend_constants {
                w.write_f32(c);
            }
            w.write_slice_with(&p.dynamic_states, |w, d| {
                w.write_i32(*d);
                Ok(())
            })?;
            w.write_handle(p.layout);
            w.write_handle(p.render_pass);
            w.write_u32(p.subpass);
            w.write_u32(p.rendering_view_mask);
            w.write_slice_with(&p.rendering_color_formats, |w, f| {
                w.write_i32(*f);
                Ok(())
            })?;
            w.write_i32(p.rendering_depth_format);
            w.write_i32(p.rendering_stencil_format);
            w.write_slice_with(&p.vertex_binding_divisors, |w, &(binding, divisor)| {
                w.write_u32(binding);
                w.write_u32(divisor);
                Ok(())
            })?;
            w.write_bool(p.has_depth_clip_enable);
            w.write_bool(p.depth_clip_enable);
            w.write_bool(p.has_tess_domain_origin);
            w.write_i32(p.tess_domain_origin);
            w.write_bool(p.has_rasterization_stream);
            w.write_u32(p.rasterization_stream);
            w.write_bool(p.negative_one_to_one);
            w.write_bool(p.has_provoking_vertex);
            w.write_i32(p.provoking_vertex_mode);
            w.write_bool(p.has_line_state);
            w.write_i32(p.line_rasterization_mode);
            w.write_bool(p.stippled_line_enable);
            w.write_u32(p.line_stipple_factor);
            w.write_u16(p.line_stipple_pattern);
            w.write_slice_with(&p.color_write_enables, |w, &e| {
                w.write_u32(e);
                Ok(())
            })?;
            w.write_bool(p.has_tessellation_state);
            Ok(())
        })
    }

    pub fn decode(r: &mut BinReader<'_>) -> Result<Self, ProtoError> {
        Ok(Self {
            pipeline_cache: r.read_handle()?,
            pipelines: r.read_vec_capped(4096, |r| {
                Ok(GraphicsPipelineDesc {
                    pipeline_handle: r.read_handle()?,
                    flags: r.read_u32()?,
                    stages: r.read_vec_capped(16, PipelineShaderStageDesc::decode)?,
                    vertex_bindings: r.read_vec_capped(64, |r| {
                        Ok(VertexInputBindingDesc {
                            binding: r.read_u32()?,
                            stride: r.read_u32()?,
                            input_rate: r.read_i32()?,
                        })
                    })?,
                    vertex_attributes: r.read_vec_capped(128, |r| {
                        Ok(VertexInputAttributeDesc {
                            location: r.read_u32()?,
                            binding: r.read_u32()?,
                            format: r.read_i32()?,
                            offset: r.read_u32()?,
                        })
                    })?,
                    topology: r.read_i32()?,
                    primitive_restart_enable: r.read_bool()?,
                    patch_control_points: r.read_u32()?,
                    viewports: r.read_vec_capped(32, |r| r.read_pod())?,
                    scissors: r.read_vec_capped(32, |r| r.read_pod())?,
                    viewport_count: r.read_u32()?,
                    scissor_count: r.read_u32()?,
                    depth_clamp_enable: r.read_bool()?,
                    rasterizer_discard_enable: r.read_bool()?,
                    polygon_mode: r.read_i32()?,
                    cull_mode: r.read_u32()?,
                    front_face: r.read_i32()?,
                    depth_bias_enable: r.read_bool()?,
                    depth_bias_constant_factor: r.read_f32()?,
                    depth_bias_clamp: r.read_f32()?,
                    depth_bias_slope_factor: r.read_f32()?,
                    line_width: r.read_f32()?,
                    rasterization_samples: r.read_u32()?,
                    sample_shading_enable: r.read_bool()?,
                    min_sample_shading: r.read_f32()?,
                    sample_mask: r.read_vec_capped(8, |r| r.read_u32())?,
                    alpha_to_coverage_enable: r.read_bool()?,
                    alpha_to_one_enable: r.read_bool()?,
                    depth_test_enable: r.read_bool()?,
                    depth_write_enable: r.read_bool()?,
                    depth_compare_op: r.read_i32()?,
                    depth_bounds_test_enable: r.read_bool()?,
                    stencil_test_enable: r.read_bool()?,
                    front_stencil: decode_stencil(r)?,
                    back_stencil: decode_stencil(r)?,
                    min_depth_bounds: r.read_f32()?,
                    max_depth_bounds: r.read_f32()?,
                    logic_op_enable: r.read_bool()?,
                    logic_op: r.read_i32()?,
                    color_blend_attachments: r.read_vec_capped(32, |r| {
                        Ok(PipelineColorBlendAttachmentDesc {
                            blend_enable: r.read_bool()?,
                            src_color_blend_factor: r.read_i32()?,
                            dst_color_blend_factor: r.read_i32()?,
                            color_blend_op: r.read_i32()?,
                            src_alpha_blend_factor: r.read_i32()?,
                            dst_alpha_blend_factor: r.read_i32()?,
                            alpha_blend_op: r.read_i32()?,
                            color_write_mask: r.read_u32()?,
                        })
                    })?,
                    blend_constants: [r.read_f32()?, r.read_f32()?, r.read_f32()?, r.read_f32()?],
                    dynamic_states: r.read_vec_capped(64, |r| r.read_i32())?,
                    layout: r.read_handle()?,
                    render_pass: r.read_handle()?,
                    subpass: r.read_u32()?,
                    rendering_view_mask: r.read_u32()?,
                    rendering_color_formats: r.read_vec_capped(32, |r| r.read_i32())?,
                    rendering_depth_format: r.read_i32()?,
                    rendering_stencil_format: r.read_i32()?,
                    vertex_binding_divisors: r
                        .read_vec_capped(64, |r| Ok((r.read_u32()?, r.read_u32()?)))?,
                    has_depth_clip_enable: r.read_bool()?,
                    depth_clip_enable: r.read_bool()?,
                    has_tess_domain_origin: r.read_bool()?,
                    tess_domain_origin: r.read_i32()?,
                    has_rasterization_stream: r.read_bool()?,
                    rasterization_stream: r.read_u32()?,
                    negative_one_to_one: r.read_bool()?,
                    has_provoking_vertex: r.read_bool()?,
                    provoking_vertex_mode: r.read_i32()?,
                    has_line_state: r.read_bool()?,
                    line_rasterization_mode: r.read_i32()?,
                    stippled_line_enable: r.read_bool()?,
                    line_stipple_factor: r.read_u32()?,
                    line_stipple_pattern: r.read_u16()?,
                    color_write_enables: r.read_vec_capped(32, |r| r.read_u32())?,
                    has_tessellation_state: r.read_bool()?,
                })
            })?,
        })
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ComputePipelineDesc {
    pub pipeline_handle: HeliosHandle,
    pub flags: u32,
    pub stage: PipelineShaderStageDesc,
    pub layout: HeliosHandle,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CreateComputePipelinesReq {
    pub pipeline_cache: HeliosHandle,
    pub pipelines: Vec<ComputePipelineDesc>,
}

impl CreateComputePipelinesReq {
    pub fn encode(&self, w: &mut BinWriter) -> Result<(), ProtoError> {
        w.write_handle(self.pipeline_cache);
        w.write_slice_with(&self.pipelines, |w, p| {
            w.write_handle(p.pipeline_handle);
            w.write_u32(p.flags);
            p.stage.encode(w)?;
            w.write_handle(p.layout);
            Ok(())
        })
    }
    pub fn decode(r: &mut BinReader<'_>) -> Result<Self, ProtoError> {
        Ok(Self {
            pipeline_cache: r.read_handle()?,
            pipelines: r.read_vec_capped(4096, |r| {
                Ok(ComputePipelineDesc {
                    pipeline_handle: r.read_handle()?,
                    flags: r.read_u32()?,
                    stage: PipelineShaderStageDesc::decode(r)?,
                    layout: r.read_handle()?,
                })
            })?,
        })
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AttachmentDescriptionDesc {
    pub flags: u32,
    pub format: i32,
    pub samples: u32,
    pub load_op: i32,
    pub store_op: i32,
    pub stencil_load_op: i32,
    pub stencil_store_op: i32,
    pub initial_layout: i32,
    pub final_layout: i32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AttachmentReferenceDesc {
    pub attachment: u32,
    pub layout: i32,
    pub aspect_mask: u32,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SubpassDescriptionDesc {
    pub flags: u32,
    pub pipeline_bind_point: i32,
    pub view_mask: u32,
    pub input_attachments: Vec<AttachmentReferenceDesc>,
    pub color_attachments: Vec<AttachmentReferenceDesc>,
    pub resolve_attachments: Vec<AttachmentReferenceDesc>,
    pub depth_stencil_attachment: Option<AttachmentReferenceDesc>,
    pub preserve_attachments: Vec<u32>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SubpassDependencyDesc {
    pub src_subpass: u32,
    pub dst_subpass: u32,
    pub src_stage_mask: u32,
    pub dst_stage_mask: u32,
    pub src_access_mask: u32,
    pub dst_access_mask: u32,
    pub dependency_flags: u32,
    pub view_offset: i32,
}

/// Covers both Vulkan 1.0 `vkCreateRenderPass` and Vulkan 1.2+ `vkCreateRenderPass2` (`0x01C0`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CreateRenderPassReq {
    pub render_pass_handle: HeliosHandle,
    pub flags: u32,
    pub attachments: Vec<AttachmentDescriptionDesc>,
    pub subpasses: Vec<SubpassDescriptionDesc>,
    pub dependencies: Vec<SubpassDependencyDesc>,
    pub correlated_view_masks: Vec<u32>,
}

fn encode_att_ref(w: &mut BinWriter, a: &AttachmentReferenceDesc) {
    w.write_u32(a.attachment);
    w.write_i32(a.layout);
    w.write_u32(a.aspect_mask);
}

fn decode_att_ref(r: &mut BinReader<'_>) -> Result<AttachmentReferenceDesc, ProtoError> {
    Ok(AttachmentReferenceDesc {
        attachment: r.read_u32()?,
        layout: r.read_i32()?,
        aspect_mask: r.read_u32()?,
    })
}

impl CreateRenderPassReq {
    pub fn encode(&self, w: &mut BinWriter) -> Result<(), ProtoError> {
        w.write_handle(self.render_pass_handle);
        w.write_u32(self.flags);
        w.write_slice_with(&self.attachments, |w, a| {
            w.write_u32(a.flags);
            w.write_i32(a.format);
            w.write_u32(a.samples);
            w.write_i32(a.load_op);
            w.write_i32(a.store_op);
            w.write_i32(a.stencil_load_op);
            w.write_i32(a.stencil_store_op);
            w.write_i32(a.initial_layout);
            w.write_i32(a.final_layout);
            Ok(())
        })?;
        w.write_slice_with(&self.subpasses, |w, s| {
            w.write_u32(s.flags);
            w.write_i32(s.pipeline_bind_point);
            w.write_u32(s.view_mask);
            w.write_slice_with(&s.input_attachments, |w, a| {
                encode_att_ref(w, a);
                Ok(())
            })?;
            w.write_slice_with(&s.color_attachments, |w, a| {
                encode_att_ref(w, a);
                Ok(())
            })?;
            w.write_slice_with(&s.resolve_attachments, |w, a| {
                encode_att_ref(w, a);
                Ok(())
            })?;
            match &s.depth_stencil_attachment {
                Some(ds) => {
                    w.write_bool(true);
                    encode_att_ref(w, ds);
                }
                None => w.write_bool(false),
            }
            w.write_slice_with(&s.preserve_attachments, |w, p| {
                w.write_u32(*p);
                Ok(())
            })
        })?;
        w.write_slice_with(&self.dependencies, |w, d| {
            w.write_u32(d.src_subpass);
            w.write_u32(d.dst_subpass);
            w.write_u32(d.src_stage_mask);
            w.write_u32(d.dst_stage_mask);
            w.write_u32(d.src_access_mask);
            w.write_u32(d.dst_access_mask);
            w.write_u32(d.dependency_flags);
            w.write_i32(d.view_offset);
            Ok(())
        })?;
        w.write_slice_with(&self.correlated_view_masks, |w, m| {
            w.write_u32(*m);
            Ok(())
        })
    }

    pub fn decode(r: &mut BinReader<'_>) -> Result<Self, ProtoError> {
        Ok(Self {
            render_pass_handle: r.read_handle()?,
            flags: r.read_u32()?,
            attachments: r.read_vec_capped(64, |r| {
                Ok(AttachmentDescriptionDesc {
                    flags: r.read_u32()?,
                    format: r.read_i32()?,
                    samples: r.read_u32()?,
                    load_op: r.read_i32()?,
                    store_op: r.read_i32()?,
                    stencil_load_op: r.read_i32()?,
                    stencil_store_op: r.read_i32()?,
                    initial_layout: r.read_i32()?,
                    final_layout: r.read_i32()?,
                })
            })?,
            subpasses: r.read_vec_capped(64, |r| {
                Ok(SubpassDescriptionDesc {
                    flags: r.read_u32()?,
                    pipeline_bind_point: r.read_i32()?,
                    view_mask: r.read_u32()?,
                    input_attachments: r.read_vec_capped(32, decode_att_ref)?,
                    color_attachments: r.read_vec_capped(32, decode_att_ref)?,
                    resolve_attachments: r.read_vec_capped(32, decode_att_ref)?,
                    depth_stencil_attachment: if r.read_bool()? {
                        Some(decode_att_ref(r)?)
                    } else {
                        None
                    },
                    preserve_attachments: r.read_vec_capped(64, |r| r.read_u32())?,
                })
            })?,
            dependencies: r.read_vec_capped(4096, |r| {
                Ok(SubpassDependencyDesc {
                    src_subpass: r.read_u32()?,
                    dst_subpass: r.read_u32()?,
                    src_stage_mask: r.read_u32()?,
                    dst_stage_mask: r.read_u32()?,
                    src_access_mask: r.read_u32()?,
                    dst_access_mask: r.read_u32()?,
                    dependency_flags: r.read_u32()?,
                    view_offset: r.read_i32()?,
                })
            })?,
            correlated_view_masks: r.read_vec_capped(64, |r| r.read_u32())?,
        })
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CreateFramebufferReq {
    pub framebuffer_handle: HeliosHandle,
    pub flags: u32,
    pub render_pass: HeliosHandle,
    pub attachments: Vec<HeliosHandle>,
    pub width: u32,
    pub height: u32,
    pub layers: u32,
}

impl CreateFramebufferReq {
    pub fn encode(&self, w: &mut BinWriter) -> Result<(), ProtoError> {
        w.write_handle(self.framebuffer_handle);
        w.write_u32(self.flags);
        w.write_handle(self.render_pass);
        w.write_slice_with(&self.attachments, |w, h| {
            w.write_handle(*h);
            Ok(())
        })?;
        w.write_u32(self.width);
        w.write_u32(self.height);
        w.write_u32(self.layers);
        Ok(())
    }
    pub fn decode(r: &mut BinReader<'_>) -> Result<Self, ProtoError> {
        Ok(Self {
            framebuffer_handle: r.read_handle()?,
            flags: r.read_u32()?,
            render_pass: r.read_handle()?,
            attachments: r.read_vec_capped(64, |r| r.read_handle())?,
            width: r.read_u32()?,
            height: r.read_u32()?,
            layers: r.read_u32()?,
        })
    }
}
