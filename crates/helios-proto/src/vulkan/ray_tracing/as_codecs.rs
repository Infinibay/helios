//! `VK_KHR_acceleration_structure` RPC request/response codecs.

use crate::codec::{BinReader, BinWriter, ProtoError, MAX_CODEC_ARRAY_LEN};
use crate::handle::HeliosHandle;

// ---------------------------------------------------------------------------
// VK_KHR_acceleration_structure RPC Codecs
// ---------------------------------------------------------------------------

/// Serializable mirror of `VkAccelerationStructureGeometryKHR`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AsGeometryDesc {
    /// `VkGeometryTypeKHR`: `0 = TRIANGLES`, `1 = AABBS`, `2 = INSTANCES`.
    pub geometry_type: i32,
    /// `VkGeometryFlagsKHR`.
    pub flags: u32,
    /// `triangles.vertexData` / `aabbs.data` / `instances.data` (device address).
    pub addr0: u64,
    /// `triangles.indexData` (device address).
    pub addr1: u64,
    /// `triangles.transformData` (device address).
    pub addr2: u64,
    /// `triangles.vertexStride` / `aabbs.stride`.
    pub stride: u64,
    /// `triangles.vertexFormat` (`VkFormat`) or `instances.arrayOfPointers` (`0`/`1`).
    pub format_or_aop: i32,
    /// `triangles.maxVertex`.
    pub max_vertex: u32,
    /// `triangles.indexType` (`VkIndexType`).
    pub index_type: i32,
}

impl AsGeometryDesc {
    pub fn encode(&self, w: &mut BinWriter) {
        w.write_i32(self.geometry_type);
        w.write_u32(self.flags);
        w.write_u64(self.addr0);
        w.write_u64(self.addr1);
        w.write_u64(self.addr2);
        w.write_u64(self.stride);
        w.write_i32(self.format_or_aop);
        w.write_u32(self.max_vertex);
        w.write_i32(self.index_type);
    }

    pub fn decode(r: &mut BinReader<'_>) -> Result<Self, ProtoError> {
        Ok(Self {
            geometry_type: r.read_i32()?,
            flags: r.read_u32()?,
            addr0: r.read_u64()?,
            addr1: r.read_u64()?,
            addr2: r.read_u64()?,
            stride: r.read_u64()?,
            format_or_aop: r.read_i32()?,
            max_vertex: r.read_u32()?,
            index_type: r.read_i32()?,
        })
    }
}

/// Request for `OP_VK_GET_AS_BUILD_SIZES` (`vkGetAccelerationStructureBuildSizesKHR`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct GetAsBuildSizesReq {
    pub build_type: i32,
    pub as_type: i32,
    pub flags: u32,
    pub mode: i32,
    pub geometries: Vec<AsGeometryDesc>,
    pub max_primitive_counts: Vec<u32>,
}

impl GetAsBuildSizesReq {
    pub fn encode(&self, w: &mut BinWriter) -> Result<(), ProtoError> {
        w.write_i32(self.build_type);
        w.write_i32(self.as_type);
        w.write_u32(self.flags);
        w.write_i32(self.mode);
        w.write_slice_with(&self.geometries, |w, g| {
            g.encode(w);
            Ok(())
        })?;
        w.write_slice_with(&self.max_primitive_counts, |w, &c| {
            w.write_u32(c);
            Ok(())
        })
    }

    pub fn decode(r: &mut BinReader<'_>) -> Result<Self, ProtoError> {
        let build_type = r.read_i32()?;
        let as_type = r.read_i32()?;
        let flags = r.read_u32()?;
        let mode = r.read_i32()?;
        let geometries = r.read_vec_capped(MAX_CODEC_ARRAY_LEN, AsGeometryDesc::decode)?;
        let max_primitive_counts = r.read_vec_capped(MAX_CODEC_ARRAY_LEN, |r| r.read_u32())?;
        Ok(Self {
            build_type,
            as_type,
            flags,
            mode,
            geometries,
            max_primitive_counts,
        })
    }
}

/// Response for `OP_VK_GET_AS_BUILD_SIZES`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GetAsBuildSizesResp {
    pub vk_result: i32,
    pub acceleration_structure_size: u64,
    pub update_scratch_size: u64,
    pub build_scratch_size: u64,
}

impl GetAsBuildSizesResp {
    pub fn encode(&self, w: &mut BinWriter) {
        w.write_i32(self.vk_result);
        w.write_u64(self.acceleration_structure_size);
        w.write_u64(self.update_scratch_size);
        w.write_u64(self.build_scratch_size);
    }

    pub fn decode(r: &mut BinReader<'_>) -> Result<Self, ProtoError> {
        Ok(Self {
            vk_result: r.read_i32()?,
            acceleration_structure_size: r.read_u64()?,
            update_scratch_size: r.read_u64()?,
            build_scratch_size: r.read_u64()?,
        })
    }
}

/// Request for `OP_VK_CREATE_AS` (`vkCreateAccelerationStructureKHR`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CreateAsReq {
    pub as_handle: HeliosHandle,
    pub create_flags: u32,
    pub buffer_handle: HeliosHandle,
    pub offset: u64,
    pub size: u64,
    pub as_type: i32,
    pub device_address: u64,
}

impl CreateAsReq {
    pub fn encode(&self, w: &mut BinWriter) {
        w.write_handle(self.as_handle);
        w.write_u32(self.create_flags);
        w.write_handle(self.buffer_handle);
        w.write_u64(self.offset);
        w.write_u64(self.size);
        w.write_i32(self.as_type);
        w.write_u64(self.device_address);
    }

    pub fn decode(r: &mut BinReader<'_>) -> Result<Self, ProtoError> {
        Ok(Self {
            as_handle: r.read_handle()?,
            create_flags: r.read_u32()?,
            buffer_handle: r.read_handle()?,
            offset: r.read_u64()?,
            size: r.read_u64()?,
            as_type: r.read_i32()?,
            device_address: r.read_u64()?,
        })
    }
}

/// Response for `OP_VK_CREATE_AS`, piggybacking the immutable GPU device address to avoid a
/// second synchronous RPC on `vkGetAccelerationStructureDeviceAddressKHR`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CreateAsResp {
    pub vk_result: i32,
    pub device_address: u64,
}

impl CreateAsResp {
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

/// Request for `OP_VK_GET_AS_DEVICE_ADDRESS` (`vkGetAccelerationStructureDeviceAddressKHR`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GetAsDeviceAddressReq {
    pub as_handle: HeliosHandle,
}

impl GetAsDeviceAddressReq {
    pub fn encode(&self, w: &mut BinWriter) {
        w.write_handle(self.as_handle);
    }

    pub fn decode(r: &mut BinReader<'_>) -> Result<Self, ProtoError> {
        Ok(Self {
            as_handle: r.read_handle()?,
        })
    }
}

/// Response for `OP_VK_GET_AS_DEVICE_ADDRESS`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GetAsDeviceAddressResp {
    pub vk_result: i32,
    pub device_address: u64,
}

impl GetAsDeviceAddressResp {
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

/// Request for `OP_VK_GET_DEVICE_AS_COMPATIBILITY` (`vkGetDeviceAccelerationStructureCompatibilityKHR`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GetDeviceAsCompatibilityReq {
    /// `2 * VK_UUID_SIZE` (32 bytes) from `VkAccelerationStructureVersionInfoKHR::pVersionData`.
    pub version_data: [u8; 32],
}

impl GetDeviceAsCompatibilityReq {
    pub fn encode(&self, w: &mut BinWriter) {
        w.write_raw_bytes(&self.version_data);
    }

    pub fn decode(r: &mut BinReader<'_>) -> Result<Self, ProtoError> {
        Ok(Self {
            version_data: r.read_array::<32>()?,
        })
    }
}

/// Response for `OP_VK_GET_DEVICE_AS_COMPATIBILITY`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GetDeviceAsCompatibilityResp {
    pub vk_result: i32,
    /// `VkAccelerationStructureCompatibilityKHR` (`0 = COMPATIBLE`, `1 = INCOMPATIBLE`).
    pub compatibility: i32,
}

impl GetDeviceAsCompatibilityResp {
    pub fn encode(&self, w: &mut BinWriter) {
        w.write_i32(self.vk_result);
        w.write_i32(self.compatibility);
    }

    pub fn decode(r: &mut BinReader<'_>) -> Result<Self, ProtoError> {
        Ok(Self {
            vk_result: r.read_i32()?,
            compatibility: r.read_i32()?,
        })
    }
}
