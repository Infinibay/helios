//! Query pools, events, timeline semaphores, buffer device address, and YCbCr sampler payloads.

use super::core::CreateImageReq;
use crate::codec::{BinReader, BinWriter, ProtoError};
use crate::handle::HeliosHandle;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CreateQueryPoolReq {
    pub query_pool_handle: HeliosHandle,
    pub flags: u32,
    pub query_type: i32,
    pub query_count: u32,
    pub pipeline_statistics: u32,
}

impl CreateQueryPoolReq {
    pub fn encode(&self, w: &mut BinWriter) {
        w.write_handle(self.query_pool_handle);
        w.write_u32(self.flags);
        w.write_i32(self.query_type);
        w.write_u32(self.query_count);
        w.write_u32(self.pipeline_statistics);
    }
    pub fn decode(r: &mut BinReader<'_>) -> Result<Self, ProtoError> {
        Ok(Self {
            query_pool_handle: r.read_handle()?,
            flags: r.read_u32()?,
            query_type: r.read_i32()?,
            query_count: r.read_u32()?,
            pipeline_statistics: r.read_u32()?,
        })
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ResetQueryPoolReq {
    pub query_pool_handle: HeliosHandle,
    pub first_query: u32,
    pub query_count: u32,
}

impl ResetQueryPoolReq {
    pub fn encode(&self, w: &mut BinWriter) {
        w.write_handle(self.query_pool_handle);
        w.write_u32(self.first_query);
        w.write_u32(self.query_count);
    }
    pub fn decode(r: &mut BinReader<'_>) -> Result<Self, ProtoError> {
        Ok(Self {
            query_pool_handle: r.read_handle()?,
            first_query: r.read_u32()?,
            query_count: r.read_u32()?,
        })
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GetQueryPoolResultsReq {
    pub query_pool_handle: HeliosHandle,
    pub first_query: u32,
    pub query_count: u32,
    pub data_size: u64,
    pub stride: u64,
    pub flags: u32,
}

impl GetQueryPoolResultsReq {
    pub fn encode(&self, w: &mut BinWriter) {
        w.write_handle(self.query_pool_handle);
        w.write_u32(self.first_query);
        w.write_u32(self.query_count);
        w.write_u64(self.data_size);
        w.write_u64(self.stride);
        w.write_u32(self.flags);
    }
    pub fn decode(r: &mut BinReader<'_>) -> Result<Self, ProtoError> {
        Ok(Self {
            query_pool_handle: r.read_handle()?,
            first_query: r.read_u32()?,
            query_count: r.read_u32()?,
            data_size: r.read_u64()?,
            stride: r.read_u64()?,
            flags: r.read_u32()?,
        })
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct GetQueryPoolResultsResp {
    pub vk_result: i32,
    pub data: Vec<u8>,
}

impl GetQueryPoolResultsResp {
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

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CreateEventReq {
    pub event_handle: HeliosHandle,
    pub flags: u32,
}

impl CreateEventReq {
    pub fn encode(&self, w: &mut BinWriter) {
        w.write_handle(self.event_handle);
        w.write_u32(self.flags);
    }
    pub fn decode(r: &mut BinReader<'_>) -> Result<Self, ProtoError> {
        Ok(Self {
            event_handle: r.read_handle()?,
            flags: r.read_u32()?,
        })
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SetEventReq {
    pub event_handle: HeliosHandle,
}
impl SetEventReq {
    pub fn encode(&self, w: &mut BinWriter) {
        w.write_handle(self.event_handle);
    }
    pub fn decode(r: &mut BinReader<'_>) -> Result<Self, ProtoError> {
        Ok(Self {
            event_handle: r.read_handle()?,
        })
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ResetEventReq {
    pub event_handle: HeliosHandle,
}
impl ResetEventReq {
    pub fn encode(&self, w: &mut BinWriter) {
        w.write_handle(self.event_handle);
    }
    pub fn decode(r: &mut BinReader<'_>) -> Result<Self, ProtoError> {
        Ok(Self {
            event_handle: r.read_handle()?,
        })
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GetEventStatusReq {
    pub event_handle: HeliosHandle,
}
impl GetEventStatusReq {
    pub fn encode(&self, w: &mut BinWriter) {
        w.write_handle(self.event_handle);
    }
    pub fn decode(r: &mut BinReader<'_>) -> Result<Self, ProtoError> {
        Ok(Self {
            event_handle: r.read_handle()?,
        })
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SignalSemaphoreReq {
    pub semaphore_handle: HeliosHandle,
    pub value: u64,
}

impl SignalSemaphoreReq {
    pub fn encode(&self, w: &mut BinWriter) {
        w.write_handle(self.semaphore_handle);
        w.write_u64(self.value);
    }
    pub fn decode(r: &mut BinReader<'_>) -> Result<Self, ProtoError> {
        Ok(Self {
            semaphore_handle: r.read_handle()?,
            value: r.read_u64()?,
        })
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct WaitSemaphoresReq {
    pub flags: u32,
    pub semaphores: Vec<HeliosHandle>,
    pub values: Vec<u64>,
    pub timeout_ns: u64,
}

impl WaitSemaphoresReq {
    pub fn encode(&self, w: &mut BinWriter) -> Result<(), ProtoError> {
        w.write_u32(self.flags);
        w.write_slice_with(&self.semaphores, |w, h| {
            w.write_handle(*h);
            Ok(())
        })?;
        w.write_slice_with(&self.values, |w, v| {
            w.write_u64(*v);
            Ok(())
        })?;
        w.write_u64(self.timeout_ns);
        Ok(())
    }
    pub fn decode(r: &mut BinReader<'_>) -> Result<Self, ProtoError> {
        Ok(Self {
            flags: r.read_u32()?,
            semaphores: r.read_vec_capped(1024, |r| r.read_handle())?,
            values: r.read_vec_capped(1024, |r| r.read_u64())?,
            timeout_ns: r.read_u64()?,
        })
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GetSemaphoreCounterReq {
    pub semaphore_handle: HeliosHandle,
}

impl GetSemaphoreCounterReq {
    pub fn encode(&self, w: &mut BinWriter) {
        w.write_handle(self.semaphore_handle);
    }
    pub fn decode(r: &mut BinReader<'_>) -> Result<Self, ProtoError> {
        Ok(Self {
            semaphore_handle: r.read_handle()?,
        })
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GetSemaphoreCounterResp {
    pub vk_result: i32,
    pub value: u64,
}

impl GetSemaphoreCounterResp {
    pub fn encode(&self, w: &mut BinWriter) {
        w.write_i32(self.vk_result);
        w.write_u64(self.value);
    }
    pub fn decode(r: &mut BinReader<'_>) -> Result<Self, ProtoError> {
        Ok(Self {
            vk_result: r.read_i32()?,
            value: r.read_u64()?,
        })
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GetBufferDeviceAddressReq {
    pub buffer_handle: HeliosHandle,
}

impl GetBufferDeviceAddressReq {
    pub fn encode(&self, w: &mut BinWriter) {
        w.write_handle(self.buffer_handle);
    }
    pub fn decode(r: &mut BinReader<'_>) -> Result<Self, ProtoError> {
        Ok(Self {
            buffer_handle: r.read_handle()?,
        })
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GetBufferDeviceAddressResp {
    pub vk_result: i32,
    pub device_address: u64,
}

impl GetBufferDeviceAddressResp {
    pub fn encode(&self, w: &mut BinWriter) {
        w.write_i32(self.vk_result);
        w.write_u64(self.device_address);
    }
    pub fn decode(r: &mut BinReader<'_>) -> Result<Self, ProtoError> {
        Ok(Self {
            vk_result: r.read_i32()?,
            device_address: r.read_u64()?,
        })
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CreateSamplerYcbcrConversionReq {
    pub conversion_handle: HeliosHandle,
    pub format: i32,
    pub ycbcr_model: i32,
    pub ycbcr_range: i32,
    pub components: [i32; 4],
    pub x_chroma_offset: i32,
    pub y_chroma_offset: i32,
    pub chroma_filter: i32,
    pub force_explicit_reconstruction: bool,
}

impl CreateSamplerYcbcrConversionReq {
    pub fn encode(&self, w: &mut BinWriter) {
        w.write_handle(self.conversion_handle);
        w.write_i32(self.format);
        w.write_i32(self.ycbcr_model);
        w.write_i32(self.ycbcr_range);
        for c in self.components {
            w.write_i32(c);
        }
        w.write_i32(self.x_chroma_offset);
        w.write_i32(self.y_chroma_offset);
        w.write_i32(self.chroma_filter);
        w.write_bool(self.force_explicit_reconstruction);
    }
    pub fn decode(r: &mut BinReader<'_>) -> Result<Self, ProtoError> {
        Ok(Self {
            conversion_handle: r.read_handle()?,
            format: r.read_i32()?,
            ycbcr_model: r.read_i32()?,
            ycbcr_range: r.read_i32()?,
            components: [r.read_i32()?, r.read_i32()?, r.read_i32()?, r.read_i32()?],
            x_chroma_offset: r.read_i32()?,
            y_chroma_offset: r.read_i32()?,
            chroma_filter: r.read_i32()?,
            force_explicit_reconstruction: r.read_bool()?,
        })
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct GetDeviceImageSubresourceLayoutReq {
    pub image: CreateImageReq,
    pub aspect_mask: u32,
    pub mip_level: u32,
    pub array_layer: u32,
}

impl GetDeviceImageSubresourceLayoutReq {
    pub fn encode(&self, w: &mut BinWriter) {
        self.image.encode(w);
        w.write_u32(self.aspect_mask);
        w.write_u32(self.mip_level);
        w.write_u32(self.array_layer);
    }
    pub fn decode(r: &mut BinReader<'_>) -> Result<Self, ProtoError> {
        Ok(Self {
            image: CreateImageReq::decode(r)?,
            aspect_mask: r.read_u32()?,
            mip_level: r.read_u32()?,
            array_layer: r.read_u32()?,
        })
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct GetCalibrateableTimeDomainsResp {
    pub vk_result: i32,
    pub time_domains: Vec<i32>,
}

impl GetCalibrateableTimeDomainsResp {
    pub fn encode(&self, w: &mut BinWriter) -> Result<(), ProtoError> {
        w.write_i32(self.vk_result);
        w.write_slice_with(&self.time_domains, |w, &d| {
            w.write_i32(d);
            Ok(())
        })
    }
    pub fn decode(r: &mut BinReader<'_>) -> Result<Self, ProtoError> {
        Ok(Self {
            vk_result: r.read_i32()?,
            time_domains: r.read_vec_capped(32, |r| r.read_i32())?,
        })
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct GetCalibratedTimestampsReq {
    pub time_domains: Vec<i32>,
}

impl GetCalibratedTimestampsReq {
    pub fn encode(&self, w: &mut BinWriter) -> Result<(), ProtoError> {
        w.write_slice_with(&self.time_domains, |w, &d| {
            w.write_i32(d);
            Ok(())
        })
    }
    pub fn decode(r: &mut BinReader<'_>) -> Result<Self, ProtoError> {
        Ok(Self {
            time_domains: r.read_vec_capped(32, |r| r.read_i32())?,
        })
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct GetCalibratedTimestampsResp {
    pub vk_result: i32,
    pub timestamps: Vec<u64>,
    pub max_deviation: u64,
}

impl GetCalibratedTimestampsResp {
    pub fn encode(&self, w: &mut BinWriter) -> Result<(), ProtoError> {
        w.write_i32(self.vk_result);
        w.write_slice_with(&self.timestamps, |w, &t| {
            w.write_u64(t);
            Ok(())
        })?;
        w.write_u64(self.max_deviation);
        Ok(())
    }
    pub fn decode(r: &mut BinReader<'_>) -> Result<Self, ProtoError> {
        Ok(Self {
            vk_result: r.read_i32()?,
            timestamps: r.read_vec_capped(32, |r| r.read_u64())?,
            max_deviation: r.read_u64()?,
        })
    }
}
