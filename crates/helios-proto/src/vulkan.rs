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
        w.write_bytes(&self.raw_limits_bytes)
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CreateBufferReq {
    pub buffer_handle: HeliosHandle,
    pub flags: u32,
    pub size: u64,
    pub usage: u32,
    pub sharing_mode: u32,
}

impl CreateBufferReq {
    pub fn encode(&self, w: &mut BinWriter) {
        w.write_handle(self.buffer_handle);
        w.write_u32(self.flags);
        w.write_u64(self.size);
        w.write_u32(self.usage);
        w.write_u32(self.sharing_mode);
    }
    pub fn decode(r: &mut BinReader<'_>) -> Result<Self, ProtoError> {
        Ok(Self {
            buffer_handle: r.read_handle()?,
            flags: r.read_u32()?,
            size: r.read_u64()?,
            usage: r.read_u32()?,
            sharing_mode: r.read_u32()?,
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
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
    }

    pub fn decode(r: &mut BinReader<'_>) -> Result<Self, ProtoError> {
        Ok(Self {
            image_handle: r.read_handle()?,
            flags: r.read_u32()?,
            image_type: r.read_i32()?,
            format: r.read_i32()?,
            width: r.read_u32()?,
            height: r.read_u32()?,
            depth: r.read_u32()?,
            mip_levels: r.read_u32()?,
            array_layers: r.read_u32()?,
            samples: r.read_u32()?,
            tiling: r.read_i32()?,
            usage: r.read_u32()?,
            initial_layout: r.read_i32()?,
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
            cmd_streams: r.read_vec_capped(256, |r| Ok(r.read_bytes()?.to_vec()))?,
        })
    }
}
