//! Render pass and framebuffer creation codecs.

use crate::codec::{BinReader, BinWriter, ProtoError};
use crate::handle::HeliosHandle;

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
    pub depth_resolve_mode: u32,
    pub stencil_resolve_mode: u32,
    pub depth_stencil_resolve_attachment: Option<AttachmentReferenceDesc>,
    pub fsr_attachment: Option<AttachmentReferenceDesc>,
    pub shading_rate_attachment_texel_size: [u32; 2],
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
            })?;
            w.write_u32(s.depth_resolve_mode);
            w.write_u32(s.stencil_resolve_mode);
            match &s.depth_stencil_resolve_attachment {
                Some(dsr) => {
                    w.write_bool(true);
                    encode_att_ref(w, dsr);
                }
                None => w.write_bool(false),
            }
            match &s.fsr_attachment {
                Some(fsr) => {
                    w.write_bool(true);
                    encode_att_ref(w, fsr);
                }
                None => w.write_bool(false),
            }
            w.write_u32(s.shading_rate_attachment_texel_size[0]);
            w.write_u32(s.shading_rate_attachment_texel_size[1]);
            Ok(())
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
                    depth_resolve_mode: r.read_u32()?,
                    stencil_resolve_mode: r.read_u32()?,
                    depth_stencil_resolve_attachment: if r.read_bool()? {
                        Some(decode_att_ref(r)?)
                    } else {
                        None
                    },
                    fsr_attachment: if r.read_bool()? {
                        Some(decode_att_ref(r)?)
                    } else {
                        None
                    },
                    shading_rate_attachment_texel_size: [r.read_u32()?, r.read_u32()?],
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
