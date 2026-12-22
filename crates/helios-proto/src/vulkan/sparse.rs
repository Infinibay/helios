//! Sparse/tiled resource query and `vkQueueBindSparse` RPC payloads (`0x0203..=0x0206`).

use super::core::{CreateImageReq, SemaphoreSubmitDesc};
use crate::codec::{BinReader, BinWriter, ProtoError, MAX_CODEC_ARRAY_LEN};
use crate::handle::HeliosHandle;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GetSparseImageFormatPropsReq {
    pub format: i32,
    pub image_type: i32,
    pub samples: u32,
    pub usage: u32,
    pub tiling: i32,
}

impl GetSparseImageFormatPropsReq {
    pub fn encode(&self, w: &mut BinWriter) {
        w.write_i32(self.format);
        w.write_i32(self.image_type);
        w.write_u32(self.samples);
        w.write_u32(self.usage);
        w.write_i32(self.tiling);
    }

    pub fn decode(r: &mut BinReader<'_>) -> Result<Self, ProtoError> {
        Ok(Self {
            format: r.read_i32()?,
            image_type: r.read_i32()?,
            samples: r.read_u32()?,
            usage: r.read_u32()?,
            tiling: r.read_i32()?,
        })
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SparseImageFormatPropsDesc {
    pub aspect_mask: u32,
    pub image_granularity: [u32; 3],
    pub flags: u32,
}

impl SparseImageFormatPropsDesc {
    pub fn encode(&self, w: &mut BinWriter) {
        w.write_u32(self.aspect_mask);
        for d in self.image_granularity {
            w.write_u32(d);
        }
        w.write_u32(self.flags);
    }

    pub fn decode(r: &mut BinReader<'_>) -> Result<Self, ProtoError> {
        Ok(Self {
            aspect_mask: r.read_u32()?,
            image_granularity: [r.read_u32()?, r.read_u32()?, r.read_u32()?],
            flags: r.read_u32()?,
        })
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct GetSparseImageFormatPropsResp {
    pub properties: Vec<SparseImageFormatPropsDesc>,
}

impl GetSparseImageFormatPropsResp {
    pub fn encode(&self, w: &mut BinWriter) -> Result<(), ProtoError> {
        w.write_slice_with(&self.properties, |w, p| {
            p.encode(w);
            Ok(())
        })
    }

    pub fn decode(r: &mut BinReader<'_>) -> Result<Self, ProtoError> {
        Ok(Self {
            properties: r.read_vec_capped(64, SparseImageFormatPropsDesc::decode)?,
        })
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GetImageSparseMemReqsReq {
    pub image_handle: HeliosHandle,
}

impl GetImageSparseMemReqsReq {
    pub fn encode(&self, w: &mut BinWriter) {
        w.write_handle(self.image_handle);
    }

    pub fn decode(r: &mut BinReader<'_>) -> Result<Self, ProtoError> {
        Ok(Self {
            image_handle: r.read_handle()?,
        })
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct GetDeviceImageSparseMemReqsReq {
    pub image: CreateImageReq,
}

impl GetDeviceImageSparseMemReqsReq {
    pub fn encode(&self, w: &mut BinWriter) {
        self.image.encode(w);
    }

    pub fn decode(r: &mut BinReader<'_>) -> Result<Self, ProtoError> {
        Ok(Self {
            image: CreateImageReq::decode(r)?,
        })
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SparseImageMemReqDesc {
    pub format_properties: SparseImageFormatPropsDesc,
    pub image_mip_tail_first_lod: u32,
    pub image_mip_tail_size: u64,
    pub image_mip_tail_offset: u64,
    pub image_mip_tail_stride: u64,
}

impl SparseImageMemReqDesc {
    pub fn encode(&self, w: &mut BinWriter) {
        self.format_properties.encode(w);
        w.write_u32(self.image_mip_tail_first_lod);
        w.write_u64(self.image_mip_tail_size);
        w.write_u64(self.image_mip_tail_offset);
        w.write_u64(self.image_mip_tail_stride);
    }

    pub fn decode(r: &mut BinReader<'_>) -> Result<Self, ProtoError> {
        Ok(Self {
            format_properties: SparseImageFormatPropsDesc::decode(r)?,
            image_mip_tail_first_lod: r.read_u32()?,
            image_mip_tail_size: r.read_u64()?,
            image_mip_tail_offset: r.read_u64()?,
            image_mip_tail_stride: r.read_u64()?,
        })
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct GetImageSparseMemReqsResp {
    pub requirements: Vec<SparseImageMemReqDesc>,
}

impl GetImageSparseMemReqsResp {
    pub fn encode(&self, w: &mut BinWriter) -> Result<(), ProtoError> {
        w.write_slice_with(&self.requirements, |w, req| {
            req.encode(w);
            Ok(())
        })
    }

    pub fn decode(r: &mut BinReader<'_>) -> Result<Self, ProtoError> {
        Ok(Self {
            requirements: r.read_vec_capped(64, SparseImageMemReqDesc::decode)?,
        })
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SparseMemoryBindDesc {
    pub resource_offset: u64,
    pub size: u64,
    pub memory: HeliosHandle,
    pub memory_offset: u64,
    pub flags: u32,
}

impl SparseMemoryBindDesc {
    fn encode(&self, w: &mut BinWriter) {
        w.write_u64(self.resource_offset);
        w.write_u64(self.size);
        w.write_handle(self.memory);
        w.write_u64(self.memory_offset);
        w.write_u32(self.flags);
    }

    fn decode(r: &mut BinReader<'_>) -> Result<Self, ProtoError> {
        Ok(Self {
            resource_offset: r.read_u64()?,
            size: r.read_u64()?,
            memory: r.read_handle()?,
            memory_offset: r.read_u64()?,
            flags: r.read_u32()?,
        })
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SparseBufferMemoryBindInfoDesc {
    pub buffer: HeliosHandle,
    pub binds: Vec<SparseMemoryBindDesc>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SparseImageOpaqueMemoryBindInfoDesc {
    pub image: HeliosHandle,
    pub binds: Vec<SparseMemoryBindDesc>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SparseImageMemoryBindDesc {
    pub aspect_mask: u32,
    pub mip_level: u32,
    pub array_layer: u32,
    pub offset: [i32; 3],
    pub extent: [u32; 3],
    pub memory: HeliosHandle,
    pub memory_offset: u64,
    pub flags: u32,
}

impl SparseImageMemoryBindDesc {
    fn encode(&self, w: &mut BinWriter) {
        w.write_u32(self.aspect_mask);
        w.write_u32(self.mip_level);
        w.write_u32(self.array_layer);
        for v in self.offset {
            w.write_i32(v);
        }
        for v in self.extent {
            w.write_u32(v);
        }
        w.write_handle(self.memory);
        w.write_u64(self.memory_offset);
        w.write_u32(self.flags);
    }

    fn decode(r: &mut BinReader<'_>) -> Result<Self, ProtoError> {
        Ok(Self {
            aspect_mask: r.read_u32()?,
            mip_level: r.read_u32()?,
            array_layer: r.read_u32()?,
            offset: [r.read_i32()?, r.read_i32()?, r.read_i32()?],
            extent: [r.read_u32()?, r.read_u32()?, r.read_u32()?],
            memory: r.read_handle()?,
            memory_offset: r.read_u64()?,
            flags: r.read_u32()?,
        })
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SparseImageMemoryBindInfoDesc {
    pub image: HeliosHandle,
    pub binds: Vec<SparseImageMemoryBindDesc>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct BindSparseBatchDesc {
    pub wait_semaphores: Vec<SemaphoreSubmitDesc>,
    pub signal_semaphores: Vec<SemaphoreSubmitDesc>,
    pub buffer_binds: Vec<SparseBufferMemoryBindInfoDesc>,
    pub image_opaque_binds: Vec<SparseImageOpaqueMemoryBindInfoDesc>,
    pub image_binds: Vec<SparseImageMemoryBindInfoDesc>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct QueueBindSparseReq {
    pub queue_family_index: u32,
    pub queue_index: u32,
    pub fence_handle: HeliosHandle,
    pub fence_signal_epoch: u64,
    pub batches: Vec<BindSparseBatchDesc>,
}

impl QueueBindSparseReq {
    pub fn encode(&self, w: &mut BinWriter) -> Result<(), ProtoError> {
        w.write_u32(self.queue_family_index);
        w.write_u32(self.queue_index);
        w.write_handle(self.fence_handle);
        w.write_u64(self.fence_signal_epoch);
        w.write_slice_with(&self.batches, |w, b| {
            w.write_slice_with(&b.wait_semaphores, |w, s| {
                w.write_handle(s.semaphore_handle);
                w.write_u64(s.value);
                w.write_u64(s.stage_mask);
                Ok(())
            })?;
            w.write_slice_with(&b.signal_semaphores, |w, s| {
                w.write_handle(s.semaphore_handle);
                w.write_u64(s.value);
                w.write_u64(s.stage_mask);
                Ok(())
            })?;
            w.write_slice_with(&b.buffer_binds, |w, bb| {
                w.write_handle(bb.buffer);
                w.write_slice_with(&bb.binds, |w, m| {
                    m.encode(w);
                    Ok(())
                })
            })?;
            w.write_slice_with(&b.image_opaque_binds, |w, io| {
                w.write_handle(io.image);
                w.write_slice_with(&io.binds, |w, m| {
                    m.encode(w);
                    Ok(())
                })
            })?;
            w.write_slice_with(&b.image_binds, |w, ib| {
                w.write_handle(ib.image);
                w.write_slice_with(&ib.binds, |w, m| {
                    m.encode(w);
                    Ok(())
                })
            })
        })
    }

    pub fn decode(r: &mut BinReader<'_>) -> Result<Self, ProtoError> {
        Ok(Self {
            queue_family_index: r.read_u32()?,
            queue_index: r.read_u32()?,
            fence_handle: r.read_handle()?,
            fence_signal_epoch: r.read_u64()?,
            batches: r.read_vec_capped(1024, |r| {
                Ok(BindSparseBatchDesc {
                    wait_semaphores: r.read_vec_capped(MAX_CODEC_ARRAY_LEN, |r| {
                        Ok(SemaphoreSubmitDesc {
                            semaphore_handle: r.read_handle()?,
                            value: r.read_u64()?,
                            stage_mask: r.read_u64()?,
                        })
                    })?,
                    signal_semaphores: r.read_vec_capped(MAX_CODEC_ARRAY_LEN, |r| {
                        Ok(SemaphoreSubmitDesc {
                            semaphore_handle: r.read_handle()?,
                            value: r.read_u64()?,
                            stage_mask: r.read_u64()?,
                        })
                    })?,
                    buffer_binds: r.read_vec_capped(MAX_CODEC_ARRAY_LEN, |r| {
                        Ok(SparseBufferMemoryBindInfoDesc {
                            buffer: r.read_handle()?,
                            binds: r.read_vec_capped(
                                MAX_CODEC_ARRAY_LEN,
                                SparseMemoryBindDesc::decode,
                            )?,
                        })
                    })?,
                    image_opaque_binds: r.read_vec_capped(MAX_CODEC_ARRAY_LEN, |r| {
                        Ok(SparseImageOpaqueMemoryBindInfoDesc {
                            image: r.read_handle()?,
                            binds: r.read_vec_capped(
                                MAX_CODEC_ARRAY_LEN,
                                SparseMemoryBindDesc::decode,
                            )?,
                        })
                    })?,
                    image_binds: r.read_vec_capped(MAX_CODEC_ARRAY_LEN, |r| {
                        Ok(SparseImageMemoryBindInfoDesc {
                            image: r.read_handle()?,
                            binds: r.read_vec_capped(
                                MAX_CODEC_ARRAY_LEN,
                                SparseImageMemoryBindDesc::decode,
                            )?,
                        })
                    })?,
                })
            })?,
        })
    }
}
