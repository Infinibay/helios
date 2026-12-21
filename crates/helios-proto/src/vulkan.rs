//! Typed Control, Auth, Physical Device Snapshot, Buffer Memory Requirements Table,
//! and Vulkan 1.3 RPC request/response codecs (Specs 02, 03, 05).

use crate::codec::{BinReader, BinWriter, ProtoError, MAX_CODEC_ARRAY_LEN};
use crate::handle::HeliosHandle;
use hmac::{Hmac, Mac};
use sha2::Sha256;

type HmacSha256 = Hmac<Sha256>;

// ---------------------------------------------------------------------------
// 1. Control, Auth & Single-Use HMAC-SHA256 `jti` Tickets (Spec 05 §3.2)
// ---------------------------------------------------------------------------

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ClientKind {
    GpuGuest = 1,
    Viewer = 2,
}

impl TryFrom<u8> for ClientKind {
    type Error = ProtoError;
    fn try_from(raw: u8) -> Result<Self, Self::Error> {
        match raw {
            1 => Ok(Self::GpuGuest),
            2 => Ok(Self::Viewer),
            _ => Err(ProtoError::InvalidEnumValue {
                field: "ClientKind",
                value: raw as u64,
            }),
        }
    }
}

/// Computes lowercase hex HMAC-SHA256 for `(vm_id, jti, expires_unix_s)`.
pub fn sign_auth_ticket(secret: &[u8], vm_id: &str, jti: &str, expires_unix_s: u64) -> String {
    let mut mac = HmacSha256::new_from_slice(secret).expect("HMAC accepts any key length");
    mac.update(vm_id.as_bytes());
    mac.update(b"|");
    mac.update(jti.as_bytes());
    mac.update(b"|");
    mac.update(&expires_unix_s.to_le_bytes());
    hex::encode(mac.finalize().into_bytes())
}

/// Constant-time HMAC-SHA256 verification for `(vm_id, jti, expires_unix_s, ticket_hex)`.
pub fn verify_auth_ticket(
    secret: &[u8],
    vm_id: &str,
    jti: &str,
    expires_unix_s: u64,
    ticket_hex: &str,
) -> bool {
    let Ok(provided) = hex::decode(ticket_hex) else {
        return false;
    };
    let mut mac = HmacSha256::new_from_slice(secret).expect("HMAC accepts any key length");
    mac.update(vm_id.as_bytes());
    mac.update(b"|");
    mac.update(jti.as_bytes());
    mac.update(b"|");
    mac.update(&expires_unix_s.to_le_bytes());
    mac.verify_slice(&provided).is_ok()
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AuthHelloReq {
    pub client_kind: ClientKind,
    pub protocol_version: u32,
    pub vm_id: String,
    pub jti: String,
    pub expires_unix_s: u64,
    pub ticket_hmac_hex: String,
    pub requested_features: u64,
}

impl AuthHelloReq {
    pub fn encode(&self, w: &mut BinWriter) -> Result<(), ProtoError> {
        w.write_u8(self.client_kind as u8);
        w.write_u32(self.protocol_version);
        w.write_str(&self.vm_id)?;
        w.write_str(&self.jti)?;
        w.write_u64(self.expires_unix_s);
        w.write_str(&self.ticket_hmac_hex)?;
        w.write_u64(self.requested_features);
        Ok(())
    }

    pub fn decode(r: &mut BinReader<'_>) -> Result<Self, ProtoError> {
        Ok(Self {
            client_kind: ClientKind::try_from(r.read_u8()?)?,
            protocol_version: r.read_u32()?,
            vm_id: r.read_str_capped(256)?.to_owned(),
            jti: r.read_str_capped(128)?.to_owned(),
            expires_unix_s: r.read_u64()?,
            ticket_hmac_hex: r.read_str_capped(128)?.to_owned(),
            requested_features: r.read_u64()?,
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AuthAckResp {
    pub accepted: bool,
    pub active_features: u64,
    pub error_code: u32,
    pub message: String,
}

impl AuthAckResp {
    pub fn encode(&self, w: &mut BinWriter) -> Result<(), ProtoError> {
        w.write_bool(self.accepted);
        w.write_u64(self.active_features);
        w.write_u32(self.error_code);
        w.write_str(&self.message)
    }

    pub fn decode(r: &mut BinReader<'_>) -> Result<Self, ProtoError> {
        Ok(Self {
            accepted: r.read_bool()?,
            active_features: r.read_u64()?,
            error_code: r.read_u32()?,
            message: r.read_str_capped(1024)?.to_owned(),
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CreateContextReq {
    pub app_name: String,
    pub api_version: u32,
}

impl CreateContextReq {
    pub fn encode(&self, w: &mut BinWriter) -> Result<(), ProtoError> {
        w.write_str(&self.app_name)?;
        w.write_u32(self.api_version);
        Ok(())
    }

    pub fn decode(r: &mut BinReader<'_>) -> Result<Self, ProtoError> {
        Ok(Self {
            app_name: r.read_str_capped(256)?.to_owned(),
            api_version: r.read_u32()?,
        })
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct CreateContextResp {
    pub context_id: u64,
    pub snapshot: PhysicalDeviceSnapshot,
}

impl CreateContextResp {
    pub fn encode(&self, w: &mut BinWriter) -> Result<(), ProtoError> {
        w.write_u64(self.context_id);
        self.snapshot.encode(w)
    }

    pub fn decode(r: &mut BinReader<'_>) -> Result<Self, ProtoError> {
        let context_id = r.read_u64()?;
        let snapshot = PhysicalDeviceSnapshot::decode(r)?;
        Ok(Self {
            context_id,
            snapshot,
        })
    }
}

// ---------------------------------------------------------------------------
// 2. PhysicalDeviceSnapshot & BufferMemoryReqTable (Spec 03 §1.2 & §2.1.3)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct QueueFamilySnapshot {
    pub queue_flags: u32,
    pub queue_count: u32,
    pub timestamp_valid_bits: u32,
    pub min_image_transfer_granularity: [u32; 3],
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MemoryTypeSnapshot {
    pub property_flags: u32,
    pub heap_index: u32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MemoryHeapSnapshot {
    pub size: u64,
    pub flags: u32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FormatPropertiesEntry {
    pub format: i32,
    pub linear_tiling_features: u32,
    pub optimal_tiling_features: u32,
    pub buffer_features: u32,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ExtensionSnapshot {
    pub name: String,
    pub spec_version: u32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DescriptorIndexingLimitsSnapshot {
    pub max_update_after_bind_descriptors_in_all_pools: u32,
    pub max_per_stage_descriptor_update_after_bind_samplers: u32,
    pub max_per_stage_descriptor_update_after_bind_uniform_buffers: u32,
    pub max_per_stage_descriptor_update_after_bind_storage_buffers: u32,
    pub max_per_stage_descriptor_update_after_bind_sampled_images: u32,
    pub max_per_stage_descriptor_update_after_bind_storage_images: u32,
    pub max_per_stage_descriptor_update_after_bind_input_attachments: u32,
    pub max_per_stage_update_after_bind_resources: u32,
    pub max_descriptor_set_update_after_bind_samplers: u32,
    pub max_descriptor_set_update_after_bind_uniform_buffers: u32,
    pub max_descriptor_set_update_after_bind_uniform_buffers_dynamic: u32,
    pub max_descriptor_set_update_after_bind_storage_buffers: u32,
    pub max_descriptor_set_update_after_bind_storage_buffers_dynamic: u32,
    pub max_descriptor_set_update_after_bind_sampled_images: u32,
    pub max_descriptor_set_update_after_bind_storage_images: u32,
    pub max_descriptor_set_update_after_bind_input_attachments: u32,
}

impl DescriptorIndexingLimitsSnapshot {
    pub fn encode(&self, w: &mut BinWriter) {
        w.write_u32(self.max_update_after_bind_descriptors_in_all_pools);
        w.write_u32(self.max_per_stage_descriptor_update_after_bind_samplers);
        w.write_u32(self.max_per_stage_descriptor_update_after_bind_uniform_buffers);
        w.write_u32(self.max_per_stage_descriptor_update_after_bind_storage_buffers);
        w.write_u32(self.max_per_stage_descriptor_update_after_bind_sampled_images);
        w.write_u32(self.max_per_stage_descriptor_update_after_bind_storage_images);
        w.write_u32(self.max_per_stage_descriptor_update_after_bind_input_attachments);
        w.write_u32(self.max_per_stage_update_after_bind_resources);
        w.write_u32(self.max_descriptor_set_update_after_bind_samplers);
        w.write_u32(self.max_descriptor_set_update_after_bind_uniform_buffers);
        w.write_u32(self.max_descriptor_set_update_after_bind_uniform_buffers_dynamic);
        w.write_u32(self.max_descriptor_set_update_after_bind_storage_buffers);
        w.write_u32(self.max_descriptor_set_update_after_bind_storage_buffers_dynamic);
        w.write_u32(self.max_descriptor_set_update_after_bind_sampled_images);
        w.write_u32(self.max_descriptor_set_update_after_bind_storage_images);
        w.write_u32(self.max_descriptor_set_update_after_bind_input_attachments);
    }

    pub fn decode(r: &mut BinReader<'_>) -> Result<Self, ProtoError> {
        Ok(Self {
            max_update_after_bind_descriptors_in_all_pools: r.read_u32()?,
            max_per_stage_descriptor_update_after_bind_samplers: r.read_u32()?,
            max_per_stage_descriptor_update_after_bind_uniform_buffers: r.read_u32()?,
            max_per_stage_descriptor_update_after_bind_storage_buffers: r.read_u32()?,
            max_per_stage_descriptor_update_after_bind_sampled_images: r.read_u32()?,
            max_per_stage_descriptor_update_after_bind_storage_images: r.read_u32()?,
            max_per_stage_descriptor_update_after_bind_input_attachments: r.read_u32()?,
            max_per_stage_update_after_bind_resources: r.read_u32()?,
            max_descriptor_set_update_after_bind_samplers: r.read_u32()?,
            max_descriptor_set_update_after_bind_uniform_buffers: r.read_u32()?,
            max_descriptor_set_update_after_bind_uniform_buffers_dynamic: r.read_u32()?,
            max_descriptor_set_update_after_bind_storage_buffers: r.read_u32()?,
            max_descriptor_set_update_after_bind_storage_buffers_dynamic: r.read_u32()?,
            max_descriptor_set_update_after_bind_sampled_images: r.read_u32()?,
            max_descriptor_set_update_after_bind_storage_images: r.read_u32()?,
            max_descriptor_set_update_after_bind_input_attachments: r.read_u32()?,
        })
    }
}

/// Host-probed extension feature flags mirrored 1:1 from the physical GPU into `PhysicalDeviceSnapshot`
/// so the guest ICD never advertises a feature that the host `VkDevice` did not probe and enable.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HostExtensionFeaturesSnapshot {
    // EDS2 (VK_EXT_extended_dynamic_state2)
    pub eds2: bool,
    pub eds2_logic_op: bool,
    pub eds2_patch_control_points: bool,
    // EDS3 (VK_EXT_extended_dynamic_state3) — 32-bit bitmask matching enabled EDS3 features
    pub eds3_mask: u32,
    // Maintenance5 & Maintenance6
    pub maintenance5: bool,
    pub maintenance6: bool,
    // Vertex attribute divisor (VK_KHR_vertex_attribute_divisor / EXT)
    pub vertex_attribute_instance_rate_divisor: bool,
    pub vertex_attribute_instance_rate_zero_divisor: bool,
    // Line rasterization (VK_KHR_line_rasterization / EXT)
    pub rectangular_lines: bool,
    pub bresenham_lines: bool,
    pub smooth_lines: bool,
    pub stippled_rectangular_lines: bool,
    pub stippled_bresenham_lines: bool,
    pub stippled_smooth_lines: bool,
    // Depth clip enable / depth clip control / provoking vertex / barycentric / color write / transform feedback
    pub depth_clip_enable: bool,
    pub depth_clip_control: bool,
    pub provoking_vertex_last: bool,
    pub transform_feedback_preserves_provoking_vertex: bool,
    pub fragment_shader_barycentric: bool,
    pub color_write_enable: bool,
    pub transform_feedback: bool,
    pub geometry_streams: bool,
    pub custom_border_color: bool,
    pub custom_border_color_without_format: bool,
    pub border_color_swizzle: bool,
    pub border_color_swizzle_from_image: bool,
    pub image_2d_view_of_3d: bool,
    pub sampler_2d_view_of_3d: bool,
    pub image_view_min_lod: bool,
    pub attachment_feedback_loop_layout: bool,
    pub dynamic_rendering_local_read: bool,
    pub primitive_topology_list_restart: bool,
    pub format_a4r4g4b4: bool,
    pub format_a4b4g4r4: bool,
    pub mutable_descriptor_type: bool,
    pub compute_full_subgroups: bool,
    pub multiview_geometry_shader: bool,
    pub multiview_tessellation_shader: bool,
    pub uniform_and_storage_buffer_16bit_access: bool,
    pub storage_push_constant_16: bool,
}

/// Bit positions for `HostExtensionFeaturesSnapshot::eds3_mask`.
pub mod eds3_bit {
    pub const POLYGON_MODE: u32 = 1 << 0;
    pub const RASTERIZATION_SAMPLES: u32 = 1 << 1;
    pub const SAMPLE_MASK: u32 = 1 << 2;
    pub const ALPHA_TO_COVERAGE_ENABLE: u32 = 1 << 3;
    pub const ALPHA_TO_ONE_ENABLE: u32 = 1 << 4;
    pub const LOGIC_OP_ENABLE: u32 = 1 << 5;
    pub const COLOR_BLEND_ENABLE: u32 = 1 << 6;
    pub const COLOR_BLEND_EQUATION: u32 = 1 << 7;
    pub const COLOR_WRITE_MASK: u32 = 1 << 8;
    pub const DEPTH_CLAMP_ENABLE: u32 = 1 << 9;
    pub const DEPTH_CLIP_ENABLE: u32 = 1 << 10;
    pub const PROVOKING_VERTEX_MODE: u32 = 1 << 11;
    pub const LINE_RASTERIZATION_MODE: u32 = 1 << 12;
    pub const LINE_STIPPLE_ENABLE: u32 = 1 << 13;
    pub const DEPTH_CLIP_NEGATIVE_ONE_TO_ONE: u32 = 1 << 14;
    pub const TESSELLATION_DOMAIN_ORIGIN: u32 = 1 << 15;
    pub const RASTERIZATION_STREAM: u32 = 1 << 16;
}

impl HostExtensionFeaturesSnapshot {
    pub fn pack_flags(&self) -> u64 {
        let mut f = 0u64;
        let bits = [
            self.eds2,
            self.eds2_logic_op,
            self.eds2_patch_control_points,
            self.maintenance5,
            self.maintenance6,
            self.vertex_attribute_instance_rate_divisor,
            self.vertex_attribute_instance_rate_zero_divisor,
            self.rectangular_lines,
            self.bresenham_lines,
            self.smooth_lines,
            self.stippled_rectangular_lines,
            self.stippled_bresenham_lines,
            self.stippled_smooth_lines,
            self.depth_clip_enable,
            self.depth_clip_control,
            self.provoking_vertex_last,
            self.transform_feedback_preserves_provoking_vertex,
            self.fragment_shader_barycentric,
            self.color_write_enable,
            self.transform_feedback,
            self.geometry_streams,
            self.custom_border_color,
            self.custom_border_color_without_format,
            self.border_color_swizzle,
            self.border_color_swizzle_from_image,
            self.image_2d_view_of_3d,
            self.sampler_2d_view_of_3d,
            self.image_view_min_lod,
            self.attachment_feedback_loop_layout,
            self.dynamic_rendering_local_read,
            self.primitive_topology_list_restart,
            self.format_a4r4g4b4,
            self.format_a4b4g4r4,
            self.mutable_descriptor_type,
            self.compute_full_subgroups,
            self.multiview_geometry_shader,
            self.multiview_tessellation_shader,
            self.uniform_and_storage_buffer_16bit_access,
            self.storage_push_constant_16,
        ];
        for (i, &b) in bits.iter().enumerate() {
            if b {
                f |= 1u64 << i;
            }
        }
        f
    }

    pub fn unpack(flags: u64, eds3_mask: u32) -> Self {
        let b = |i: u32| ((flags >> i) & 1) != 0;
        Self {
            eds2: b(0),
            eds2_logic_op: b(1),
            eds2_patch_control_points: b(2),
            eds3_mask,
            maintenance5: b(3),
            maintenance6: b(4),
            vertex_attribute_instance_rate_divisor: b(5),
            vertex_attribute_instance_rate_zero_divisor: b(6),
            rectangular_lines: b(7),
            bresenham_lines: b(8),
            smooth_lines: b(9),
            stippled_rectangular_lines: b(10),
            stippled_bresenham_lines: b(11),
            stippled_smooth_lines: b(12),
            depth_clip_enable: b(13),
            depth_clip_control: b(14),
            provoking_vertex_last: b(15),
            transform_feedback_preserves_provoking_vertex: b(16),
            fragment_shader_barycentric: b(17),
            color_write_enable: b(18),
            transform_feedback: b(19),
            geometry_streams: b(20),
            custom_border_color: b(21),
            custom_border_color_without_format: b(22),
            border_color_swizzle: b(23),
            border_color_swizzle_from_image: b(24),
            image_2d_view_of_3d: b(25),
            sampler_2d_view_of_3d: b(26),
            image_view_min_lod: b(27),
            attachment_feedback_loop_layout: b(28),
            dynamic_rendering_local_read: b(29),
            primitive_topology_list_restart: b(30),
            format_a4r4g4b4: b(31),
            format_a4b4g4r4: b(32),
            mutable_descriptor_type: b(33),
            compute_full_subgroups: b(34),
            multiview_geometry_shader: b(35),
            multiview_tessellation_shader: b(36),
            uniform_and_storage_buffer_16bit_access: b(37),
            storage_push_constant_16: b(38),
        }
    }

    pub fn encode(&self, w: &mut BinWriter) {
        w.write_u64(self.pack_flags());
        w.write_u32(self.eds3_mask);
    }

    pub fn decode(r: &mut BinReader<'_>) -> Result<Self, ProtoError> {
        let flags = r.read_u64()?;
        let eds3_mask = r.read_u32()?;
        Ok(Self::unpack(flags, eds3_mask))
    }
}

/// Complete physical device snapshot sent once at instance/context creation (`Class A` local cache).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PhysicalDeviceSnapshot {
    pub api_version: u32,
    pub driver_version: u32,
    pub vendor_id: u32,
    pub device_id: u32,
    pub device_type: i32,
    pub device_name: String,
    pub pipeline_cache_uuid: [u8; 16],
    pub device_uuid: [u8; 16],
    pub driver_id: i32,
    pub driver_name: String,
    pub driver_info: String,
    pub conformance_version: [u8; 4],
    pub subgroup_size: u32,
    pub timestamp_period: f32,
    pub max_memory_allocation_count: u32,
    pub min_memory_map_alignment: u64,
    pub min_uniform_buffer_offset_alignment: u64,
    pub min_storage_buffer_offset_alignment: u64,
    pub min_imported_host_pointer_alignment: u64,
    pub robust_ubo_access_size_alignment: u64,
    pub robust_ssbo_access_size_alignment: u64,
    pub coherent_shm_enabled: bool,
    pub coherent_shm_memory_type_index: u32,
    pub bda_supported: bool,
    pub robustness2_enabled: bool,
    pub queue_families: Vec<QueueFamilySnapshot>,
    pub memory_types: Vec<MemoryTypeSnapshot>,
    pub memory_heaps: Vec<MemoryHeapSnapshot>,
    pub format_properties: Vec<FormatPropertiesEntry>,
    pub supported_extensions: Vec<ExtensionSnapshot>,
    /// Optional raw `VkPhysicalDeviceLimits` byte blob for exact 1:1 guest reporting.
    pub raw_limits_bytes: Vec<u8>,
    /// Host-probed Vulkan 1.2 / `VK_EXT_descriptor_indexing` limits (multi-vendor).
    pub descriptor_indexing_limits: DescriptorIndexingLimitsSnapshot,
    /// Host-probed extension feature booleans mirrored into `vkGetPhysicalDeviceFeatures2`.
    pub ext_features: HostExtensionFeaturesSnapshot,
}

impl PhysicalDeviceSnapshot {
    pub fn encode(&self, w: &mut BinWriter) -> Result<(), ProtoError> {
        w.write_u32(self.api_version);
        w.write_u32(self.driver_version);
        w.write_u32(self.vendor_id);
        w.write_u32(self.device_id);
        w.write_i32(self.device_type);
        w.write_str(&self.device_name)?;
        w.write_raw_bytes(&self.pipeline_cache_uuid);
        w.write_raw_bytes(&self.device_uuid);
        w.write_i32(self.driver_id);
        w.write_str(&self.driver_name)?;
        w.write_str(&self.driver_info)?;
        w.write_raw_bytes(&self.conformance_version);
        w.write_u32(self.subgroup_size);
        w.write_f32(self.timestamp_period);
        w.write_u32(self.max_memory_allocation_count);
        w.write_u64(self.min_memory_map_alignment);
        w.write_u64(self.min_uniform_buffer_offset_alignment);
        w.write_u64(self.min_storage_buffer_offset_alignment);
        w.write_u64(self.min_imported_host_pointer_alignment);
        w.write_u64(self.robust_ubo_access_size_alignment);
        w.write_u64(self.robust_ssbo_access_size_alignment);
        w.write_bool(self.coherent_shm_enabled);
        w.write_u32(self.coherent_shm_memory_type_index);
        w.write_bool(self.bda_supported);
        w.write_bool(self.robustness2_enabled);

        w.write_slice_with(&self.queue_families, |w, q| {
            w.write_u32(q.queue_flags);
            w.write_u32(q.queue_count);
            w.write_u32(q.timestamp_valid_bits);
            for d in q.min_image_transfer_granularity {
                w.write_u32(d);
            }
            Ok(())
        })?;
        w.write_slice_with(&self.memory_types, |w, m| {
            w.write_u32(m.property_flags);
            w.write_u32(m.heap_index);
            Ok(())
        })?;
        w.write_slice_with(&self.memory_heaps, |w, h| {
            w.write_u64(h.size);
            w.write_u32(h.flags);
            Ok(())
        })?;
        w.write_slice_with(&self.format_properties, |w, f| {
            w.write_i32(f.format);
            w.write_u32(f.linear_tiling_features);
            w.write_u32(f.optimal_tiling_features);
            w.write_u32(f.buffer_features);
            Ok(())
        })?;
        w.write_slice_with(&self.supported_extensions, |w, e| {
            w.write_str(&e.name)?;
            w.write_u32(e.spec_version);
            Ok(())
        })?;
        w.write_bytes(&self.raw_limits_bytes)?;
        self.descriptor_indexing_limits.encode(w);
        self.ext_features.encode(w);
        Ok(())
    }

    pub fn decode(r: &mut BinReader<'_>) -> Result<Self, ProtoError> {
        Ok(Self {
            api_version: r.read_u32()?,
            driver_version: r.read_u32()?,
            vendor_id: r.read_u32()?,
            device_id: r.read_u32()?,
            device_type: r.read_i32()?,
            device_name: r.read_str_capped(256)?.to_owned(),
            pipeline_cache_uuid: r.read_array::<16>()?,
            device_uuid: r.read_array::<16>()?,
            driver_id: r.read_i32()?,
            driver_name: r.read_str_capped(256)?.to_owned(),
            driver_info: r.read_str_capped(256)?.to_owned(),
            conformance_version: r.read_array::<4>()?,
            subgroup_size: r.read_u32()?,
            timestamp_period: r.read_f32()?,
            max_memory_allocation_count: r.read_u32()?,
            min_memory_map_alignment: r.read_u64()?,
            min_uniform_buffer_offset_alignment: r.read_u64()?,
            min_storage_buffer_offset_alignment: r.read_u64()?,
            min_imported_host_pointer_alignment: r.read_u64()?,
            robust_ubo_access_size_alignment: r.read_u64()?,
            robust_ssbo_access_size_alignment: r.read_u64()?,
            coherent_shm_enabled: r.read_bool()?,
            coherent_shm_memory_type_index: r.read_u32()?,
            bda_supported: r.read_bool()?,
            robustness2_enabled: r.read_bool()?,
            queue_families: r.read_vec_capped(64, |r| {
                Ok(QueueFamilySnapshot {
                    queue_flags: r.read_u32()?,
                    queue_count: r.read_u32()?,
                    timestamp_valid_bits: r.read_u32()?,
                    min_image_transfer_granularity: [r.read_u32()?, r.read_u32()?, r.read_u32()?],
                })
            })?,
            memory_types: r.read_vec_capped(32, |r| {
                Ok(MemoryTypeSnapshot {
                    property_flags: r.read_u32()?,
                    heap_index: r.read_u32()?,
                })
            })?,
            memory_heaps: r.read_vec_capped(16, |r| {
                Ok(MemoryHeapSnapshot {
                    size: r.read_u64()?,
                    flags: r.read_u32()?,
                })
            })?,
            format_properties: r.read_vec_capped(1024, |r| {
                Ok(FormatPropertiesEntry {
                    format: r.read_i32()?,
                    linear_tiling_features: r.read_u32()?,
                    optimal_tiling_features: r.read_u32()?,
                    buffer_features: r.read_u32()?,
                })
            })?,
            supported_extensions: r.read_vec_capped(1024, |r| {
                Ok(ExtensionSnapshot {
                    name: r.read_str_capped(256)?.to_owned(),
                    spec_version: r.read_u32()?,
                })
            })?,
            raw_limits_bytes: r.read_bytes_capped(4096)?.to_vec(),
            descriptor_indexing_limits: if r.remaining() > 0 {
                DescriptorIndexingLimitsSnapshot::decode(r)?
            } else {
                DescriptorIndexingLimitsSnapshot::default()
            },
            ext_features: if r.remaining() > 0 {
                HostExtensionFeaturesSnapshot::decode(r)?
            } else {
                HostExtensionFeaturesSnapshot::default()
            },
        })
    }
}

/// Entry in `BufferMemoryReqTable` probed at `vkCreateDevice` with `size = 1` and `size = 4097`
/// (Spec 03 §2.1.3).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BufferMemoryReqEntry {
    pub usage_mask: u32,
    pub alignment: u64,
    pub size_granularity: u64,
    pub memory_type_bits: u32,
    pub sync_fallback: bool,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct BufferMemoryReqTable {
    pub entries: Vec<BufferMemoryReqEntry>,
    pub max_coherent_buffer_alignment: u64,
    pub min_memory_map_alignment: u64,
}

impl BufferMemoryReqTable {
    /// Attempts a local O(1) Class A lookup for `vkGetBufferMemoryRequirements`.
    /// Returns `Some((aligned_size, alignment, memory_type_bits))` on a verified linear entry,
    /// or `None` if `SyncFallback` or unknown usage mask (forcing Class C Sync).
    pub fn lookup_local(&self, usage_mask: u32, requested_size: u64) -> Option<(u64, u64, u32)> {
        let mut combined_align = 1u64;
        let mut combined_gran = 1u64;
        let mut combined_bits = u32::MAX;
        let mut matched_mask = 0u32;

        for e in &self.entries {
            if (usage_mask & e.usage_mask) != 0 {
                if e.sync_fallback || !e.alignment.is_power_of_two() || !e.size_granularity.is_power_of_two() {
                    return None;
                }
                combined_align = combined_align.max(e.alignment);
                combined_gran = combined_gran.max(e.size_granularity);
                combined_bits &= e.memory_type_bits;
                matched_mask |= e.usage_mask;
            }
        }
        // If any requested usage bit wasn't covered by the probed table, fall back to Class C Sync.
        if (usage_mask & !matched_mask) != 0 || combined_bits == 0 {
            return None;
        }
        let aligned_size = requested_size
            .max(1)
            .checked_add(combined_gran - 1)?
            & !(combined_gran - 1);
        Some((aligned_size, combined_align, combined_bits))
    }

    pub fn encode(&self, w: &mut BinWriter) -> Result<(), ProtoError> {
        w.write_u64(self.max_coherent_buffer_alignment);
        w.write_u64(self.min_memory_map_alignment);
        w.write_slice_with(&self.entries, |w, e| {
            w.write_u32(e.usage_mask);
            w.write_u64(e.alignment);
            w.write_u64(e.size_granularity);
            w.write_u32(e.memory_type_bits);
            w.write_bool(e.sync_fallback);
            Ok(())
        })
    }

    pub fn decode(r: &mut BinReader<'_>) -> Result<Self, ProtoError> {
        let max_coherent_buffer_alignment = r.read_u64()?;
        let min_memory_map_alignment = r.read_u64()?;
        let entries = r.read_vec_capped(128, |r| {
            Ok(BufferMemoryReqEntry {
                usage_mask: r.read_u32()?,
                alignment: r.read_u64()?,
                size_granularity: r.read_u64()?,
                memory_type_bits: r.read_u32()?,
                sync_fallback: r.read_bool()?,
            })
        })?;
        Ok(Self {
            entries,
            max_coherent_buffer_alignment,
            min_memory_map_alignment,
        })
    }
}

// ---------------------------------------------------------------------------
// 3. Device, Memory, Buffer, Image, Pipeline, Sync & QueueSubmit2 Payloads
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CreateDeviceReq {
    pub device_handle: HeliosHandle,
    pub physical_device_index: u32,
    pub enabled_extensions: Vec<String>,
    pub queue_families: Vec<(u32, u32)>, // (family_index, count)
    pub request_bda: bool,
}

impl CreateDeviceReq {
    pub fn encode(&self, w: &mut BinWriter) -> Result<(), ProtoError> {
        w.write_handle(self.device_handle);
        w.write_u32(self.physical_device_index);
        w.write_slice_with(&self.enabled_extensions, |w, s| w.write_str(s))?;
        w.write_slice_with(&self.queue_families, |w, &(fam, cnt)| {
            w.write_u32(fam);
            w.write_u32(cnt);
            Ok(())
        })?;
        w.write_bool(self.request_bda);
        Ok(())
    }

    pub fn decode(r: &mut BinReader<'_>) -> Result<Self, ProtoError> {
        Ok(Self {
            device_handle: r.read_handle()?,
            physical_device_index: r.read_u32()?,
            enabled_extensions: r.read_vec_capped(256, |r| Ok(r.read_str_capped(256)?.to_owned()))?,
            queue_families: r.read_vec_capped(64, |r| Ok((r.read_u32()?, r.read_u32()?)))?,
            request_bda: r.read_bool()?,
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CreateDeviceResp {
    pub vk_result: i32,
    pub coherent_shm_active: bool,
    pub super_slab_size: u64,
    pub super_slab_count: u32,
    pub bda_active: bool,
    pub buffer_req_table: BufferMemoryReqTable,
}

impl CreateDeviceResp {
    pub fn encode(&self, w: &mut BinWriter) -> Result<(), ProtoError> {
        w.write_i32(self.vk_result);
        w.write_bool(self.coherent_shm_active);
        w.write_u64(self.super_slab_size);
        w.write_u32(self.super_slab_count);
        w.write_bool(self.bda_active);
        self.buffer_req_table.encode(w)
    }

    pub fn decode(r: &mut BinReader<'_>) -> Result<Self, ProtoError> {
        Ok(Self {
            vk_result: r.read_i32()?,
            coherent_shm_active: r.read_bool()?,
            super_slab_size: r.read_u64()?,
            super_slab_count: r.read_u32()?,
            bda_active: r.read_bool()?,
            buffer_req_table: BufferMemoryReqTable::decode(r)?,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DestroyHandleReq {
    pub handle: HeliosHandle,
}

impl DestroyHandleReq {
    pub fn encode(&self, w: &mut BinWriter) {
        w.write_handle(self.handle);
    }
    pub fn decode(r: &mut BinReader<'_>) -> Result<Self, ProtoError> {
        Ok(Self {
            handle: r.read_handle()?,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VkResultResp {
    pub vk_result: i32,
}

impl VkResultResp {
    pub fn encode(&self, w: &mut BinWriter) {
        w.write_i32(self.vk_result);
    }
    pub fn decode(r: &mut BinReader<'_>) -> Result<Self, ProtoError> {
        Ok(Self {
            vk_result: r.read_i32()?,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AllocateMemoryReq {
    pub memory_handle: HeliosHandle,
    pub allocation_size: u64,
    pub memory_type_index: u32,
    pub allocate_flags: u32,
    pub dedicated_image: HeliosHandle,
    pub dedicated_buffer: HeliosHandle,
}

impl AllocateMemoryReq {
    pub fn encode(&self, w: &mut BinWriter) {
        w.write_handle(self.memory_handle);
        w.write_u64(self.allocation_size);
        w.write_u32(self.memory_type_index);
        w.write_u32(self.allocate_flags);
        w.write_handle(self.dedicated_image);
        w.write_handle(self.dedicated_buffer);
    }
    pub fn decode(r: &mut BinReader<'_>) -> Result<Self, ProtoError> {
        Ok(Self {
            memory_handle: r.read_handle()?,
            allocation_size: r.read_u64()?,
            memory_type_index: r.read_u32()?,
            allocate_flags: r.read_u32()?,
            dedicated_image: r.read_handle()?,
            dedicated_buffer: r.read_handle()?,
        })
    }
}

/// Registers a guest-suballocated `COHERENT_SHM` slice as a `VkDeviceMemory` handle (0 host allocs).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RegisterShmMemoryReq {
    pub memory_handle: HeliosHandle,
    pub super_slab_id: u16,
    pub slab_offset: u64,
    pub size: u64,
}

impl RegisterShmMemoryReq {
    pub fn encode(&self, w: &mut BinWriter) {
        w.write_handle(self.memory_handle);
        w.write_u16(self.super_slab_id);
        w.write_u64(self.slab_offset);
        w.write_u64(self.size);
    }
    pub fn decode(r: &mut BinReader<'_>) -> Result<Self, ProtoError> {
        Ok(Self {
            memory_handle: r.read_handle()?,
            super_slab_id: r.read_u16()?,
            slab_offset: r.read_u64()?,
            size: r.read_u64()?,
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WriteMemoryRangeReq {
    pub memory_handle: HeliosHandle,
    pub offset: u64,
    pub data: Vec<u8>,
}

impl WriteMemoryRangeReq {
    pub fn encode(&self, w: &mut BinWriter) -> Result<(), ProtoError> {
        w.write_handle(self.memory_handle);
        w.write_u64(self.offset);
        w.write_bytes(&self.data)
    }
    pub fn decode(r: &mut BinReader<'_>) -> Result<Self, ProtoError> {
        Ok(Self {
            memory_handle: r.read_handle()?,
            offset: r.read_u64()?,
            data: r.read_bytes()?.to_vec(),
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReadMemoryRangeReq {
    pub memory_handle: HeliosHandle,
    pub offset: u64,
    pub size: u64,
}

impl ReadMemoryRangeReq {
    pub fn encode(&self, w: &mut BinWriter) {
        w.write_handle(self.memory_handle);
        w.write_u64(self.offset);
        w.write_u64(self.size);
    }
    pub fn decode(r: &mut BinReader<'_>) -> Result<Self, ProtoError> {
        Ok(Self {
            memory_handle: r.read_handle()?,
            offset: r.read_u64()?,
            size: r.read_u64()?,
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReadMemoryRangeResp {
    pub vk_result: i32,
    pub data: Vec<u8>,
}

impl ReadMemoryRangeResp {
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
pub struct CreateBufferReq {
    pub buffer_handle: HeliosHandle,
    pub flags: u32,
    pub size: u64,
    pub usage: u32,
    pub sharing_mode: u32,
    pub queue_family_indices: Vec<u32>,
}

impl CreateBufferReq {
    pub fn encode(&self, w: &mut BinWriter) {
        w.write_handle(self.buffer_handle);
        w.write_u32(self.flags);
        w.write_u64(self.size);
        w.write_u32(self.usage);
        w.write_u32(self.sharing_mode);
        let qf_len = self.queue_family_indices.len().min(16);
        w.write_u32(qf_len as u32);
        for &q in &self.queue_family_indices[..qf_len] {
            w.write_u32(q);
        }
    }
    pub fn decode(r: &mut BinReader<'_>) -> Result<Self, ProtoError> {
        let buffer_handle = r.read_handle()?;
        let flags = r.read_u32()?;
        let size = r.read_u64()?;
        let usage = r.read_u32()?;
        let sharing_mode = r.read_u32()?;
        let queue_family_indices = if r.remaining() >= 4 {
            r.read_vec_capped(16, |r| r.read_u32())?
        } else {
            Vec::new()
        };
        Ok(Self {
            buffer_handle,
            flags,
            size,
            usage,
            sharing_mode,
            queue_family_indices,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MemoryRequirementsResp {
    pub vk_result: i32,
    pub size: u64,
    pub alignment: u64,
    pub memory_type_bits: u32,
}

impl MemoryRequirementsResp {
    pub fn encode(&self, w: &mut BinWriter) {
        w.write_i32(self.vk_result);
        w.write_u64(self.size);
        w.write_u64(self.alignment);
        w.write_u32(self.memory_type_bits);
    }
    pub fn decode(r: &mut BinReader<'_>) -> Result<Self, ProtoError> {
        Ok(Self {
            vk_result: r.read_i32()?,
            size: r.read_u64()?,
            alignment: r.read_u64()?,
            memory_type_bits: r.read_u32()?,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BindMemoryEntry {
    pub resource_handle: HeliosHandle,
    pub memory_handle: HeliosHandle,
    pub memory_offset: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BindMemoryBatchReq {
    pub binds: Vec<BindMemoryEntry>,
}

impl BindMemoryBatchReq {
    pub fn encode(&self, w: &mut BinWriter) -> Result<(), ProtoError> {
        w.write_slice_with(&self.binds, |w, b| {
            w.write_handle(b.resource_handle);
            w.write_handle(b.memory_handle);
            w.write_u64(b.memory_offset);
            Ok(())
        })
    }
    pub fn decode(r: &mut BinReader<'_>) -> Result<Self, ProtoError> {
        Ok(Self {
            binds: r.read_vec_capped(4096, |r| {
                Ok(BindMemoryEntry {
                    resource_handle: r.read_handle()?,
                    memory_handle: r.read_handle()?,
                    memory_offset: r.read_u64()?,
                })
            })?,
        })
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CreateImageReq {
    pub image_handle: HeliosHandle,
    pub flags: u32,
    pub image_type: i32,
    pub format: i32,
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    pub mip_levels: u32,
    pub array_layers: u32,
    pub samples: u32,
    pub tiling: i32,
    pub usage: u32,
    pub initial_layout: i32,
    pub sharing_mode: u32,
    pub queue_family_indices: Vec<u32>,
    pub view_formats: Vec<i32>,
    pub stencil_usage: u32,
}

impl CreateImageReq {
    pub fn encode(&self, w: &mut BinWriter) {
        w.write_handle(self.image_handle);
        w.write_u32(self.flags);
        w.write_i32(self.image_type);
        w.write_i32(self.format);
        w.write_u32(self.width);
        w.write_u32(self.height);
        w.write_u32(self.depth);
        w.write_u32(self.mip_levels);
        w.write_u32(self.array_layers);
        w.write_u32(self.samples);
        w.write_i32(self.tiling);
        w.write_u32(self.usage);
        w.write_i32(self.initial_layout);
        w.write_u32(self.sharing_mode);
        let qf_len = self.queue_family_indices.len().min(16);
        w.write_u32(qf_len as u32);
        for &q in &self.queue_family_indices[..qf_len] {
            w.write_u32(q);
        }
        let vf_len = self.view_formats.len().min(64);
        w.write_u32(vf_len as u32);
        for &f in &self.view_formats[..vf_len] {
            w.write_i32(f);
        }
        w.write_u32(self.stencil_usage);
    }

    pub fn decode(r: &mut BinReader<'_>) -> Result<Self, ProtoError> {
        let image_handle = r.read_handle()?;
        let flags = r.read_u32()?;
        let image_type = r.read_i32()?;
        let format = r.read_i32()?;
        let width = r.read_u32()?;
        let height = r.read_u32()?;
        let depth = r.read_u32()?;
        let mip_levels = r.read_u32()?;
        let array_layers = r.read_u32()?;
        let samples = r.read_u32()?;
        let tiling = r.read_i32()?;
        let usage = r.read_u32()?;
        let initial_layout = r.read_i32()?;
        let (sharing_mode, queue_family_indices, view_formats, stencil_usage) =
            if r.remaining() >= 4 {
                let sm = r.read_u32()?;
                let qfi = r.read_vec_capped(16, |r| r.read_u32())?;
                let vf = r.read_vec_capped(64, |r| r.read_i32())?;
                let su = if r.remaining() >= 4 { r.read_u32()? } else { 0 };
                (sm, qfi, vf, su)
            } else {
                (0, Vec::new(), Vec::new(), 0)
            };
        Ok(Self {
            image_handle,
            flags,
            image_type,
            format,
            width,
            height,
            depth,
            mip_levels,
            array_layers,
            samples,
            tiling,
            usage,
            initial_layout,
            sharing_mode,
            queue_family_indices,
            view_formats,
            stencil_usage,
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CreateShaderModuleReq {
    pub shader_handle: HeliosHandle,
    pub blake3_hash: [u8; 32],
    /// Inline SPIR-V bytes (empty when `FLAG_BULK_REF` is set and bytecode lives in Bulk Arena).
    pub spirv_bytes: Vec<u8>,
}

impl CreateShaderModuleReq {
    pub fn encode(&self, w: &mut BinWriter) -> Result<(), ProtoError> {
        w.write_handle(self.shader_handle);
        w.write_raw_bytes(&self.blake3_hash);
        w.write_bytes(&self.spirv_bytes)
    }

    pub fn decode(r: &mut BinReader<'_>) -> Result<Self, ProtoError> {
        Ok(Self {
            shader_handle: r.read_handle()?,
            blake3_hash: r.read_array::<32>()?,
            spirv_bytes: r.read_bytes()?.to_vec(),
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CreateFenceReq {
    pub fence_handle: HeliosHandle,
    pub signaled: bool,
    pub sync_slot_idx: u16,
}

impl CreateFenceReq {
    pub fn encode(&self, w: &mut BinWriter) {
        w.write_handle(self.fence_handle);
        w.write_bool(self.signaled);
        w.write_u16(self.sync_slot_idx);
    }
    pub fn decode(r: &mut BinReader<'_>) -> Result<Self, ProtoError> {
        Ok(Self {
            fence_handle: r.read_handle()?,
            signaled: r.read_bool()?,
            sync_slot_idx: r.read_u16()?,
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResetFencesReq {
    pub fences: Vec<HeliosHandle>,
}

impl ResetFencesReq {
    pub fn encode(&self, w: &mut BinWriter) -> Result<(), ProtoError> {
        w.write_slice_with(&self.fences, |w, h| {
            w.write_handle(*h);
            Ok(())
        })
    }
    pub fn decode(r: &mut BinReader<'_>) -> Result<Self, ProtoError> {
        Ok(Self {
            fences: r.read_vec_capped(1024, |r| r.read_handle())?,
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WaitForFencesReq {
    pub fences: Vec<HeliosHandle>,
    pub wait_all: bool,
    pub timeout_ns: u64,
}

impl WaitForFencesReq {
    pub fn encode(&self, w: &mut BinWriter) -> Result<(), ProtoError> {
        w.write_slice_with(&self.fences, |w, h| {
            w.write_handle(*h);
            Ok(())
        })?;
        w.write_bool(self.wait_all);
        w.write_u64(self.timeout_ns);
        Ok(())
    }
    pub fn decode(r: &mut BinReader<'_>) -> Result<Self, ProtoError> {
        Ok(Self {
            fences: r.read_vec_capped(1024, |r| r.read_handle())?,
            wait_all: r.read_bool()?,
            timeout_ns: r.read_u64()?,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CreateSemaphoreReq {
    pub semaphore_handle: HeliosHandle,
    pub is_timeline: bool,
    pub initial_value: u64,
    pub sync_slot_idx: u16,
}

impl CreateSemaphoreReq {
    pub fn encode(&self, w: &mut BinWriter) {
        w.write_handle(self.semaphore_handle);
        w.write_bool(self.is_timeline);
        w.write_u64(self.initial_value);
        w.write_u16(self.sync_slot_idx);
    }
    pub fn decode(r: &mut BinReader<'_>) -> Result<Self, ProtoError> {
        Ok(Self {
            semaphore_handle: r.read_handle()?,
            is_timeline: r.read_bool()?,
            initial_value: r.read_u64()?,
            sync_slot_idx: r.read_u16()?,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SemaphoreSubmitDesc {
    pub semaphore_handle: HeliosHandle,
    pub value: u64,
    pub stage_mask: u64,
}

/// `OP_VK_QUEUE_SUBMIT2` (`0x0200`, Async Fire-and-Forget).
/// Carries monotonic `fence_signal_epoch` so `HostStatusBlock.sync_slots` never hits ABA on `vkResetFences`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QueueSubmit2Req {
    pub queue_family_index: u32,
    pub queue_index: u32,
    pub fence_handle: HeliosHandle,
    pub fence_signal_epoch: u64,
    pub wait_semaphores: Vec<SemaphoreSubmitDesc>,
    pub signal_semaphores: Vec<SemaphoreSubmitDesc>,
    /// Finalized 8-byte-aligned `HCMD` command streams.
    pub cmd_streams: Vec<Vec<u8>>,
}

impl QueueSubmit2Req {
    pub fn encode(&self, w: &mut BinWriter) -> Result<(), ProtoError> {
        w.write_u32(self.queue_family_index);
        w.write_u32(self.queue_index);
        w.write_handle(self.fence_handle);
        w.write_u64(self.fence_signal_epoch);
        w.write_slice_with(&self.wait_semaphores, |w, s| {
            w.write_handle(s.semaphore_handle);
            w.write_u64(s.value);
            w.write_u64(s.stage_mask);
            Ok(())
        })?;
        w.write_slice_with(&self.signal_semaphores, |w, s| {
            w.write_handle(s.semaphore_handle);
            w.write_u64(s.value);
            w.write_u64(s.stage_mask);
            Ok(())
        })?;
        w.write_slice_with(&self.cmd_streams, |w, s| w.write_bytes(s))
    }

    pub fn decode(r: &mut BinReader<'_>) -> Result<Self, ProtoError> {
        Ok(Self {
            queue_family_index: r.read_u32()?,
            queue_index: r.read_u32()?,
            fence_handle: r.read_handle()?,
            fence_signal_epoch: r.read_u64()?,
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
            cmd_streams: r.read_vec_capped(4096, |r| Ok(r.read_bytes()?.to_vec()))?,
        })
    }
}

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
        let min_lod = if r.remaining() >= 4 { r.read_f32()? } else { 0.0 };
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
            w.write_bytes(&wr.inline_uniform_block)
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
                    vertex_binding_divisors: r.read_vec_capped(64, |r| {
                        Ok((r.read_u32()?, r.read_u32()?))
                    })?,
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
