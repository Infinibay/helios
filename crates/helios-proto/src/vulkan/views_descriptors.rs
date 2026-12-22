//! Image/buffer views, samplers, subresource layouts, and descriptor set/pool/update payloads.

use crate::codec::{BinReader, BinWriter, ProtoError, MAX_CODEC_ARRAY_LEN};
use crate::handle::HeliosHandle;

// ---------------------------------------------------------------------------
// 4. Full Vulkan 1.3 Object Creation, Descriptor, Pipeline, RenderPass,
//    Framebuffer, Query, Event, Timeline Semaphore & BDA Codecs
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CreateShaderModuleByHashReq {
    pub shader_handle: HeliosHandle,
    pub blake3_hash: [u8; 32],
}

impl CreateShaderModuleByHashReq {
    pub fn encode(&self, w: &mut BinWriter) {
        w.write_handle(self.shader_handle);
        w.write_raw_bytes(&self.blake3_hash);
    }
    pub fn decode(r: &mut BinReader<'_>) -> Result<Self, ProtoError> {
        Ok(Self {
            shader_handle: r.read_handle()?,
            blake3_hash: r.read_array::<32>()?,
        })
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CreateImageViewReq {
    pub view_handle: HeliosHandle,
    pub flags: u32,
    pub image_handle: HeliosHandle,
    pub view_type: i32,
    pub format: i32,
    pub components: [i32; 4], // r, g, b, a swizzle
    pub aspect_mask: u32,
    pub base_mip_level: u32,
    pub level_count: u32,
    pub base_array_layer: u32,
    pub layer_count: u32,
    /// Optional `VkImageViewUsageCreateInfo::usage` (`0` = inherit image usage).
    pub usage: u32,
    /// Optional `VkImageViewMinLodCreateInfoEXT::minLod` (`0.0` = default).
    pub min_lod: f32,
}

impl CreateImageViewReq {
    pub fn encode(&self, w: &mut BinWriter) {
        w.write_handle(self.view_handle);
        w.write_u32(self.flags);
        w.write_handle(self.image_handle);
        w.write_i32(self.view_type);
        w.write_i32(self.format);
        for c in self.components {
            w.write_i32(c);
        }
        w.write_u32(self.aspect_mask);
        w.write_u32(self.base_mip_level);
        w.write_u32(self.level_count);
        w.write_u32(self.base_array_layer);
        w.write_u32(self.layer_count);
        w.write_u32(self.usage);
        w.write_f32(self.min_lod);
    }
    pub fn decode(r: &mut BinReader<'_>) -> Result<Self, ProtoError> {
        let view_handle = r.read_handle()?;
        let flags = r.read_u32()?;
        let image_handle = r.read_handle()?;
        let view_type = r.read_i32()?;
        let format = r.read_i32()?;
        let components = [r.read_i32()?, r.read_i32()?, r.read_i32()?, r.read_i32()?];
        let aspect_mask = r.read_u32()?;
        let base_mip_level = r.read_u32()?;
        let level_count = r.read_u32()?;
        let base_array_layer = r.read_u32()?;
        let layer_count = r.read_u32()?;
        let usage = if r.remaining() >= 4 { r.read_u32()? } else { 0 };
        let min_lod = if r.remaining() >= 4 {
            r.read_f32()?
        } else {
            0.0
        };
        Ok(Self {
            view_handle,
            flags,
            image_handle,
            view_type,
            format,
            components,
            aspect_mask,
            base_mip_level,
            level_count,
            base_array_layer,
            layer_count,
            usage,
            min_lod,
        })
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CreateBufferViewReq {
    pub view_handle: HeliosHandle,
    pub flags: u32,
    pub buffer_handle: HeliosHandle,
    pub format: i32,
    pub offset: u64,
    pub range: u64,
}

impl CreateBufferViewReq {
    pub fn encode(&self, w: &mut BinWriter) {
        w.write_handle(self.view_handle);
        w.write_u32(self.flags);
        w.write_handle(self.buffer_handle);
        w.write_i32(self.format);
        w.write_u64(self.offset);
        w.write_u64(self.range);
    }
    pub fn decode(r: &mut BinReader<'_>) -> Result<Self, ProtoError> {
        Ok(Self {
            view_handle: r.read_handle()?,
            flags: r.read_u32()?,
            buffer_handle: r.read_handle()?,
            format: r.read_i32()?,
            offset: r.read_u64()?,
            range: r.read_u64()?,
        })
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CreateSamplerReq {
    pub sampler_handle: HeliosHandle,
    pub flags: u32,
    pub mag_filter: i32,
    pub min_filter: i32,
    pub mipmap_mode: i32,
    pub address_mode_u: i32,
    pub address_mode_v: i32,
    pub address_mode_w: i32,
    pub mip_lod_bias: f32,
    pub anisotropy_enable: bool,
    pub max_anisotropy: f32,
    pub compare_enable: bool,
    pub compare_op: i32,
    pub min_lod: f32,
    pub max_lod: f32,
    pub border_color: i32,
    pub unnormalized_coordinates: bool,
    pub has_custom_border_color: bool,
    pub custom_border_color: [u32; 4],
    pub custom_border_format: i32,
    /// `VkSamplerReductionModeCreateInfo::reductionMode` (`0` = WEIGHTED_AVERAGE).
    pub reduction_mode: i32,
    /// Optional `VkSamplerBorderColorComponentMappingCreateInfoEXT`.
    pub has_border_swizzle: bool,
    pub border_swizzle: [i32; 4],
    pub border_swizzle_srgb: bool,
}

impl CreateSamplerReq {
    pub fn encode(&self, w: &mut BinWriter) {
        w.write_handle(self.sampler_handle);
        w.write_u32(self.flags);
        w.write_i32(self.mag_filter);
        w.write_i32(self.min_filter);
        w.write_i32(self.mipmap_mode);
        w.write_i32(self.address_mode_u);
        w.write_i32(self.address_mode_v);
        w.write_i32(self.address_mode_w);
        w.write_f32(self.mip_lod_bias);
        w.write_bool(self.anisotropy_enable);
        w.write_f32(self.max_anisotropy);
        w.write_bool(self.compare_enable);
        w.write_i32(self.compare_op);
        w.write_f32(self.min_lod);
        w.write_f32(self.max_lod);
        w.write_i32(self.border_color);
        w.write_bool(self.unnormalized_coordinates);
        w.write_bool(self.has_custom_border_color);
        if self.has_custom_border_color {
            for c in self.custom_border_color {
                w.write_u32(c);
            }
            w.write_i32(self.custom_border_format);
        }
        w.write_i32(self.reduction_mode);
        w.write_bool(self.has_border_swizzle);
        if self.has_border_swizzle {
            for c in self.border_swizzle {
                w.write_i32(c);
            }
            w.write_bool(self.border_swizzle_srgb);
        }
    }
    pub fn decode(r: &mut BinReader<'_>) -> Result<Self, ProtoError> {
        let sampler_handle = r.read_handle()?;
        let flags = r.read_u32()?;
        let mag_filter = r.read_i32()?;
        let min_filter = r.read_i32()?;
        let mipmap_mode = r.read_i32()?;
        let address_mode_u = r.read_i32()?;
        let address_mode_v = r.read_i32()?;
        let address_mode_w = r.read_i32()?;
        let mip_lod_bias = r.read_f32()?;
        let anisotropy_enable = r.read_bool()?;
        let max_anisotropy = r.read_f32()?;
        let compare_enable = r.read_bool()?;
        let compare_op = r.read_i32()?;
        let min_lod = r.read_f32()?;
        let max_lod = r.read_f32()?;
        let border_color = r.read_i32()?;
        let unnormalized_coordinates = r.read_bool()?;
        let has_custom_border_color = if r.remaining() > 0 {
            r.read_bool()?
        } else {
            false
        };
        let (custom_border_color, custom_border_format) = if has_custom_border_color {
            (
                [r.read_u32()?, r.read_u32()?, r.read_u32()?, r.read_u32()?],
                r.read_i32()?,
            )
        } else {
            ([0; 4], 0)
        };
        let reduction_mode = if r.remaining() >= 4 { r.read_i32()? } else { 0 };
        let has_border_swizzle = if r.remaining() > 0 {
            r.read_bool()?
        } else {
            false
        };
        let (border_swizzle, border_swizzle_srgb) = if has_border_swizzle {
            (
                [r.read_i32()?, r.read_i32()?, r.read_i32()?, r.read_i32()?],
                r.read_bool()?,
            )
        } else {
            ([0; 4], false)
        };
        Ok(Self {
            sampler_handle,
            flags,
            mag_filter,
            min_filter,
            mipmap_mode,
            address_mode_u,
            address_mode_v,
            address_mode_w,
            mip_lod_bias,
            anisotropy_enable,
            max_anisotropy,
            compare_enable,
            compare_op,
            min_lod,
            max_lod,
            border_color,
            unnormalized_coordinates,
            has_custom_border_color,
            custom_border_color,
            custom_border_format,
            reduction_mode,
            has_border_swizzle,
            border_swizzle,
            border_swizzle_srgb,
        })
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GetImageSubresourceLayoutReq {
    pub image_handle: HeliosHandle,
    pub aspect_mask: u32,
    pub mip_level: u32,
    pub array_layer: u32,
}

impl GetImageSubresourceLayoutReq {
    pub fn encode(&self, w: &mut BinWriter) {
        w.write_handle(self.image_handle);
        w.write_u32(self.aspect_mask);
        w.write_u32(self.mip_level);
        w.write_u32(self.array_layer);
    }
    pub fn decode(r: &mut BinReader<'_>) -> Result<Self, ProtoError> {
        Ok(Self {
            image_handle: r.read_handle()?,
            aspect_mask: r.read_u32()?,
            mip_level: r.read_u32()?,
            array_layer: r.read_u32()?,
        })
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ImageSubresourceLayoutResp {
    pub vk_result: i32,
    pub offset: u64,
    pub size: u64,
    pub row_pitch: u64,
    pub array_pitch: u64,
    pub depth_pitch: u64,
}

impl ImageSubresourceLayoutResp {
    pub fn encode(&self, w: &mut BinWriter) {
        w.write_i32(self.vk_result);
        w.write_u64(self.offset);
        w.write_u64(self.size);
        w.write_u64(self.row_pitch);
        w.write_u64(self.array_pitch);
        w.write_u64(self.depth_pitch);
    }
    pub fn decode(r: &mut BinReader<'_>) -> Result<Self, ProtoError> {
        Ok(Self {
            vk_result: r.read_i32()?,
            offset: r.read_u64()?,
            size: r.read_u64()?,
            row_pitch: r.read_u64()?,
            array_pitch: r.read_u64()?,
            depth_pitch: r.read_u64()?,
        })
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DescriptorSetLayoutBindingDesc {
    pub binding: u32,
    pub descriptor_type: i32,
    pub descriptor_count: u32,
    pub stage_flags: u32,
    pub binding_flags: u32,
    pub immutable_samplers: Vec<HeliosHandle>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CreateDescriptorSetLayoutReq {
    pub layout_handle: HeliosHandle,
    pub flags: u32,
    pub bindings: Vec<DescriptorSetLayoutBindingDesc>,
    /// Optional `VkMutableDescriptorTypeCreateInfoEXT` per-binding allowed descriptor type lists.
    pub mutable_descriptor_type_lists: Vec<Vec<i32>>,
}

impl CreateDescriptorSetLayoutReq {
    pub fn encode(&self, w: &mut BinWriter) -> Result<(), ProtoError> {
        w.write_handle(self.layout_handle);
        w.write_u32(self.flags);
        w.write_slice_with(&self.bindings, |w, b| {
            w.write_u32(b.binding);
            w.write_i32(b.descriptor_type);
            w.write_u32(b.descriptor_count);
            w.write_u32(b.stage_flags);
            w.write_u32(b.binding_flags);
            w.write_slice_with(&b.immutable_samplers, |w, h| {
                w.write_handle(*h);
                Ok(())
            })
        })?;
        w.write_slice_with(&self.mutable_descriptor_type_lists, |w, list| {
            w.write_slice_with(list, |w, ty| {
                w.write_i32(*ty);
                Ok(())
            })
        })
    }
    pub fn decode(r: &mut BinReader<'_>) -> Result<Self, ProtoError> {
        Ok(Self {
            layout_handle: r.read_handle()?,
            flags: r.read_u32()?,
            bindings: r.read_vec_capped(4096, |r| {
                Ok(DescriptorSetLayoutBindingDesc {
                    binding: r.read_u32()?,
                    descriptor_type: r.read_i32()?,
                    descriptor_count: r.read_u32()?,
                    stage_flags: r.read_u32()?,
                    binding_flags: r.read_u32()?,
                    immutable_samplers: r.read_vec_capped(1024, |r| r.read_handle())?,
                })
            })?,
            mutable_descriptor_type_lists: if r.remaining() > 0 {
                r.read_vec_capped(4096, |r| r.read_vec_capped(64, |r| r.read_i32()))?
            } else {
                Vec::new()
            },
        })
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DescriptorPoolSizeDesc {
    pub descriptor_type: i32,
    pub descriptor_count: u32,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CreateDescriptorPoolReq {
    pub pool_handle: HeliosHandle,
    pub flags: u32,
    pub max_sets: u32,
    pub pool_sizes: Vec<DescriptorPoolSizeDesc>,
    /// Optional `VkMutableDescriptorTypeCreateInfoEXT` per-pool-size allowed descriptor type lists.
    pub mutable_descriptor_type_lists: Vec<Vec<i32>>,
}

impl CreateDescriptorPoolReq {
    pub fn encode(&self, w: &mut BinWriter) -> Result<(), ProtoError> {
        w.write_handle(self.pool_handle);
        w.write_u32(self.flags);
        w.write_u32(self.max_sets);
        w.write_slice_with(&self.pool_sizes, |w, s| {
            w.write_i32(s.descriptor_type);
            w.write_u32(s.descriptor_count);
            Ok(())
        })?;
        w.write_slice_with(&self.mutable_descriptor_type_lists, |w, list| {
            w.write_slice_with(list, |w, ty| {
                w.write_i32(*ty);
                Ok(())
            })
        })
    }
    pub fn decode(r: &mut BinReader<'_>) -> Result<Self, ProtoError> {
        Ok(Self {
            pool_handle: r.read_handle()?,
            flags: r.read_u32()?,
            max_sets: r.read_u32()?,
            pool_sizes: r.read_vec_capped(4096, |r| {
                Ok(DescriptorPoolSizeDesc {
                    descriptor_type: r.read_i32()?,
                    descriptor_count: r.read_u32()?,
                })
            })?,
            mutable_descriptor_type_lists: if r.remaining() > 0 {
                r.read_vec_capped(4096, |r| r.read_vec_capped(64, |r| r.read_i32()))?
            } else {
                Vec::new()
            },
        })
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ResetDescriptorPoolReq {
    pub pool_handle: HeliosHandle,
    pub flags: u32,
}

impl ResetDescriptorPoolReq {
    pub fn encode(&self, w: &mut BinWriter) {
        w.write_handle(self.pool_handle);
        w.write_u32(self.flags);
    }
    pub fn decode(r: &mut BinReader<'_>) -> Result<Self, ProtoError> {
        Ok(Self {
            pool_handle: r.read_handle()?,
            flags: r.read_u32()?,
        })
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct AllocateDescriptorSetsReq {
    pub pool_handle: HeliosHandle,
    pub set_handles: Vec<HeliosHandle>,
    pub set_layouts: Vec<HeliosHandle>,
    /// Optional per-set variable descriptor counts (`VK_EXT_descriptor_indexing`, empty if unused).
    pub variable_descriptor_counts: Vec<u32>,
}

impl AllocateDescriptorSetsReq {
    pub fn encode(&self, w: &mut BinWriter) -> Result<(), ProtoError> {
        w.write_handle(self.pool_handle);
        w.write_slice_with(&self.set_handles, |w, h| {
            w.write_handle(*h);
            Ok(())
        })?;
        w.write_slice_with(&self.set_layouts, |w, h| {
            w.write_handle(*h);
            Ok(())
        })?;
        w.write_slice_with(&self.variable_descriptor_counts, |w, c| {
            w.write_u32(*c);
            Ok(())
        })
    }
    pub fn decode(r: &mut BinReader<'_>) -> Result<Self, ProtoError> {
        Ok(Self {
            pool_handle: r.read_handle()?,
            set_handles: r.read_vec_capped(MAX_CODEC_ARRAY_LEN, |r| r.read_handle())?,
            set_layouts: r.read_vec_capped(MAX_CODEC_ARRAY_LEN, |r| r.read_handle())?,
            variable_descriptor_counts: r.read_vec_capped(MAX_CODEC_ARRAY_LEN, |r| r.read_u32())?,
        })
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct FreeDescriptorSetsReq {
    pub pool_handle: HeliosHandle,
    pub set_handles: Vec<HeliosHandle>,
}

impl FreeDescriptorSetsReq {
    pub fn encode(&self, w: &mut BinWriter) -> Result<(), ProtoError> {
        w.write_handle(self.pool_handle);
        w.write_slice_with(&self.set_handles, |w, h| {
            w.write_handle(*h);
            Ok(())
        })
    }
    pub fn decode(r: &mut BinReader<'_>) -> Result<Self, ProtoError> {
        Ok(Self {
            pool_handle: r.read_handle()?,
            set_handles: r.read_vec_capped(MAX_CODEC_ARRAY_LEN, |r| r.read_handle())?,
        })
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DescriptorBufferInfoDesc {
    pub buffer: HeliosHandle,
    pub offset: u64,
    pub range: u64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DescriptorImageInfoDesc {
    pub sampler: HeliosHandle,
    pub image_view: HeliosHandle,
    pub image_layout: i32,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct WriteDescriptorSetDesc {
    pub dst_set: HeliosHandle,
    pub dst_binding: u32,
    pub dst_array_element: u32,
    pub descriptor_count: u32,
    pub descriptor_type: i32,
    pub image_infos: Vec<DescriptorImageInfoDesc>,
    pub buffer_infos: Vec<DescriptorBufferInfoDesc>,
    pub texel_buffer_views: Vec<HeliosHandle>,
    pub inline_uniform_block: Vec<u8>,
    /// `VK_KHR_acceleration_structure`: `VkWriteDescriptorSetAccelerationStructureKHR`.
    pub acceleration_structures: Vec<HeliosHandle>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CopyDescriptorSetDesc {
    pub src_set: HeliosHandle,
    pub src_binding: u32,
    pub src_array_element: u32,
    pub dst_set: HeliosHandle,
    pub dst_binding: u32,
    pub dst_array_element: u32,
    pub descriptor_count: u32,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct UpdateDescriptorSetsReq {
    pub writes: Vec<WriteDescriptorSetDesc>,
    pub copies: Vec<CopyDescriptorSetDesc>,
}

impl UpdateDescriptorSetsReq {
    pub fn encode(&self, w: &mut BinWriter) -> Result<(), ProtoError> {
        w.write_slice_with(&self.writes, |w, wr| {
            w.write_handle(wr.dst_set);
            w.write_u32(wr.dst_binding);
            w.write_u32(wr.dst_array_element);
            w.write_u32(wr.descriptor_count);
            w.write_i32(wr.descriptor_type);
            w.write_slice_with(&wr.image_infos, |w, i| {
                w.write_handle(i.sampler);
                w.write_handle(i.image_view);
                w.write_i32(i.image_layout);
                Ok(())
            })?;
            w.write_slice_with(&wr.buffer_infos, |w, b| {
                w.write_handle(b.buffer);
                w.write_u64(b.offset);
                w.write_u64(b.range);
                Ok(())
            })?;
            w.write_slice_with(&wr.texel_buffer_views, |w, h| {
                w.write_handle(*h);
                Ok(())
            })?;
            w.write_bytes(&wr.inline_uniform_block)?;
            w.write_slice_with(&wr.acceleration_structures, |w, h| {
                w.write_handle(*h);
                Ok(())
            })
        })?;
        w.write_slice_with(&self.copies, |w, cp| {
            w.write_handle(cp.src_set);
            w.write_u32(cp.src_binding);
            w.write_u32(cp.src_array_element);
            w.write_handle(cp.dst_set);
            w.write_u32(cp.dst_binding);
            w.write_u32(cp.dst_array_element);
            w.write_u32(cp.descriptor_count);
            Ok(())
        })
    }

    pub fn decode(r: &mut BinReader<'_>) -> Result<Self, ProtoError> {
        Ok(Self {
            writes: r.read_vec_capped(MAX_CODEC_ARRAY_LEN, |r| {
                Ok(WriteDescriptorSetDesc {
                    dst_set: r.read_handle()?,
                    dst_binding: r.read_u32()?,
                    dst_array_element: r.read_u32()?,
                    descriptor_count: r.read_u32()?,
                    descriptor_type: r.read_i32()?,
                    image_infos: r.read_vec_capped(4096, |r| {
                        Ok(DescriptorImageInfoDesc {
                            sampler: r.read_handle()?,
                            image_view: r.read_handle()?,
                            image_layout: r.read_i32()?,
                        })
                    })?,
                    buffer_infos: r.read_vec_capped(4096, |r| {
                        Ok(DescriptorBufferInfoDesc {
                            buffer: r.read_handle()?,
                            offset: r.read_u64()?,
                            range: r.read_u64()?,
                        })
                    })?,
                    texel_buffer_views: r.read_vec_capped(4096, |r| r.read_handle())?,
                    inline_uniform_block: r.read_bytes_capped(65_536)?.to_vec(),
                    acceleration_structures: r.read_vec_capped(4096, |r| r.read_handle())?,
                })
            })?,
            copies: r.read_vec_capped(MAX_CODEC_ARRAY_LEN, |r| {
                Ok(CopyDescriptorSetDesc {
                    src_set: r.read_handle()?,
                    src_binding: r.read_u32()?,
                    src_array_element: r.read_u32()?,
                    dst_set: r.read_handle()?,
                    dst_binding: r.read_u32()?,
                    dst_array_element: r.read_u32()?,
                    descriptor_count: r.read_u32()?,
                })
            })?,
        })
    }
}
