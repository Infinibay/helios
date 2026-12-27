//! Dynamic `16..=64 MiB` `COHERENT_SHM` super-slab importer via `VK_EXT_external_memory_host`
//! (Spec 03 §2.1.1 & `00-SPEC-REVIEW-SIGN-OFF.md` F5).
//!
//! Pre-imports the VM's `COHERENT_SHM` heap ONCE at `vkCreateDevice` into 1..N host
//! `VkDeviceMemory` super-slabs (consuming only 1..N host allocations instead of exhausting
//! `maxMemoryAllocationCount = 4096`). Includes a live startup probe so AMD RADV / Intel
//! `i915`/`xe` kernels that decline `MAP_SHARED` userptr fall back cleanly to §2.3 delta sync.

use crate::capabilities::HostGpuCapabilities;
use ash::vk;
use helios_shm::{
    compute_super_slab_geometry_aligned, ShmRegion, COHERENT_MAX_SUPER_SLAB_SIZE,
    COHERENT_MIN_SUPER_SLAB_SIZE,
};

pub const MIN_SUPER_SLAB_SIZE: u64 = COHERENT_MIN_SUPER_SLAB_SIZE;
pub const MAX_SUPER_SLAB_SIZE: u64 = COHERENT_MAX_SUPER_SLAB_SIZE;

/// Computes canonical adaptive `(super_slab_size, super_slab_count)` via `helios-shm`
/// (`32 MiB` for `< 512 MiB` heap, `128 MiB` for `>= 512 MiB` heap),
/// aligned to `max(2 MiB, min_host_align)`. Returns `None` if `< 16 MiB`.
pub fn compute_super_slab_geometry(
    coherent_heap_size: u64,
    min_host_align: u64,
) -> Option<(u64, u32)> {
    let (slab_size, count) =
        compute_super_slab_geometry_aligned(coherent_heap_size, min_host_align);
    if slab_size == 0 || count == 0 {
        None
    } else {
        Some((slab_size, count))
    }
}

pub struct ImportedSuperSlab {
    pub super_slab_id: u16,
    pub host_ptr: *mut u8,
    pub shm_offset: u64,
    pub size: u64,
    pub vk_memory: vk::DeviceMemory,
}

// SAFETY: `host_ptr` points into the pinned `ShmRegion` mapping owned by `CoherentShmImporter`,
// and `vk::DeviceMemory` is an opaque Vulkan handle synchronized by `VmVkDevice`.
unsafe impl Send for ImportedSuperSlab {}
// SAFETY: Shared read-only inspection of slab metadata and `vk::DeviceMemory` handle is thread-safe.
unsafe impl Sync for ImportedSuperSlab {}

/// Owns on-demand `VK_EXT_external_memory_host` super-slabs for one `VmVkDevice`.
///
/// Super-slabs are imported lazily on first `OP_VK_REGISTER_SHM_MEMORY` for each `super_slab_id`
/// so short-lived probe processes (e.g. `DXR_info.exe`) do not pin/unpin the entire SHM BAR
/// during `vkCreateDevice`/`vkDestroyDevice`, while active workloads still consume at most 1
/// host `VkDeviceMemory` allocation per 32 MiB super-slab.
///
/// **Lifetime Invariant (`VUID-vkFreeMemory-memory-00677`):**
/// `destroy_all(device)` MUST be called at Stage 19 of teardown **before** dropping the
/// held `ShmRegion` keepalive at Stage 22!
pub struct CoherentShmImporter {
    _shm_keepalive: ShmRegion,
    coherent_heap_offset: u64,
    pub super_slab_size: u64,
    pub host_memory_type_index: u32,
    pub is_host_cached: bool,
    pub bda_compatible: bool,
    slabs: Vec<Option<ImportedSuperSlab>>,
    destroyed: bool,
}

impl CoherentShmImporter {
    /// Probes `VK_EXT_external_memory_host` and pre-imports `COHERENT_SHM` super-slabs.
    /// Returns `Ok(Some(importer))` on success, or `Ok(None)` when hardware/kernel declines
    /// (activating transparent §2.3 fallback without error).
    pub fn try_probe_and_import(
        instance: &ash::Instance,
        device: &ash::Device,
        caps: &HostGpuCapabilities,
        shm_region: ShmRegion,
        coherent_heap_offset: u64,
        coherent_heap_size: u64,
        allow_bda_flag: bool,
    ) -> Option<Self> {
        if !caps.supports_external_memory_host {
            log::info!("COHERENT_SHM disabled: host GPU lacks VK_EXT_external_memory_host");
            return None;
        }
        // ARM64 KVM requires verified hardware PCIe/DMA IO-coherency (Spec 03 §2.1.1).
        #[cfg(target_arch = "aarch64")]
        {
            if std::env::var("HELIOS_ARM64_IO_COHERENT").ok().as_deref() != Some("1") {
                log::info!(
                    "COHERENT_SHM disabled on aarch64: set HELIOS_ARM64_IO_COHERENT=1 on verified IO-coherent platforms"
                );
                return None;
            }
        }

        let (super_slab_size, slab_count) = compute_super_slab_geometry(
            coherent_heap_size,
            caps.min_imported_host_pointer_alignment,
        )?;

        let heap_end = coherent_heap_offset.checked_add(coherent_heap_size)?;
        if heap_end as usize > shm_region.len() {
            return None;
        }

        // SAFETY: Bounds verified above (`coherent_heap_offset + coherent_heap_size <= shm_region.len()`).
        let base_ptr = unsafe { shm_region.base_ptr().add(coherent_heap_offset as usize) };
        let req_align = caps.min_imported_host_pointer_alignment.max(4096) as usize;
        if !(base_ptr as usize).is_multiple_of(req_align) {
            log::warn!(
                "COHERENT_SHM base pointer {:p} not aligned to {req_align}; falling back",
                base_ptr
            );
            return None;
        }

        // Probe external buffer properties for HOST_ALLOCATION_EXT.
        let ext_buf_info = vk::PhysicalDeviceExternalBufferInfo::default()
            .usage(
                vk::BufferUsageFlags::TRANSFER_SRC
                    | vk::BufferUsageFlags::TRANSFER_DST
                    | vk::BufferUsageFlags::UNIFORM_BUFFER
                    | vk::BufferUsageFlags::STORAGE_BUFFER
                    | vk::BufferUsageFlags::VERTEX_BUFFER
                    | vk::BufferUsageFlags::INDEX_BUFFER,
            )
            .handle_type(vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT);
        let mut ext_buf_props = vk::ExternalBufferProperties::default();
        // SAFETY: `caps.physical_device` belongs to `instance`.
        unsafe {
            instance.get_physical_device_external_buffer_properties(
                caps.physical_device,
                &ext_buf_info,
                &mut ext_buf_props,
            );
        }
        let ext_feats = ext_buf_props
            .external_memory_properties
            .external_memory_features;
        if !ext_feats.contains(vk::ExternalMemoryFeatureFlags::IMPORTABLE)
            || ext_feats.contains(vk::ExternalMemoryFeatureFlags::DEDICATED_ONLY)
        {
            log::info!("COHERENT_SHM declined by external buffer properties: {ext_feats:?}");
            return None;
        }

        // Query vkGetMemoryHostPointerPropertiesEXT on the mapped SHM pointer.
        let ext_host = ash::ext::external_memory_host::Device::new(instance, device);
        let mut host_ptr_props = vk::MemoryHostPointerPropertiesEXT::default();
        // SAFETY: `base_ptr` is a valid, page-aligned mapped host pointer within `shm_region`,
        // and `ext_host` was loaded against `device` which enabled `VK_EXT_external_memory_host`.
        let prop_res = unsafe {
            (ext_host.fp().get_memory_host_pointer_properties_ext)(
                device.handle(),
                vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT,
                base_ptr.cast(),
                &mut host_ptr_props,
            )
            .result()
        };
        if let Err(e) = prop_res {
            log::info!("vkGetMemoryHostPointerPropertiesEXT declined SHM mapping ({e:?}); enabling fallback");
            return None;
        }

        // Select a HOST_VISIBLE | HOST_COHERENT memory type (preferring HOST_CACHED).
        let (t_shm, is_host_cached) = select_host_import_memory_type(
            &caps.memory_properties,
            host_ptr_props.memory_type_bits,
        )?;

        // Lightweight 1-page live import smoke test to verify kernel userptr acceptance and BDA
        // compatibility without pinning the full multi-GiB SHM BAR upfront. Individual super-slabs
        // are imported lazily via `ensure_slab()` when actually registered by the guest.
        let probe_size = caps
            .min_imported_host_pointer_alignment
            .max(4096)
            .min(super_slab_size);
        let mut bda_compatible = allow_bda_flag;
        let probe_mem = try_import_one_slab(device, base_ptr, probe_size, t_shm, bda_compatible)
            .or_else(|e| {
                if bda_compatible {
                    // Retry without DEVICE_ADDRESS_BIT in case driver forbids BDA on imported host RAM.
                    bda_compatible = false;
                    try_import_one_slab(device, base_ptr, probe_size, t_shm, false)
                } else {
                    Err(e)
                }
            });
        match probe_mem {
            Ok(vk_memory) => {
                // SAFETY: `vk_memory` was just allocated on `device` for the smoke probe and is unused.
                unsafe {
                    device.free_memory(vk_memory, None);
                }
            }
            Err(e) => {
                log::info!(
                    "VK_EXT_external_memory_host smoke probe ({probe_size} B) declined ({e:?}); activating fallback"
                );
                return None;
            }
        }

        let slabs: Vec<Option<ImportedSuperSlab>> = (0..slab_count).map(|_| None).collect();

        log::info!(
            "COHERENT_SHM active (on-demand): {} × {} MiB super-slabs capacity (host mem_type={}, cached={}, bda={})",
            slab_count,
            super_slab_size / (1024 * 1024),
            t_shm,
            is_host_cached,
            bda_compatible
        );

        Some(Self {
            _shm_keepalive: shm_region,
            coherent_heap_offset,
            super_slab_size,
            host_memory_type_index: t_shm,
            is_host_cached,
            bda_compatible,
            slabs,
            destroyed: false,
        })
    }

    #[inline]
    pub fn super_slab_count(&self) -> u32 {
        self.slabs.len() as u32
    }

    pub fn imported_slab_ids(&self) -> Vec<u16> {
        self.slabs
            .iter()
            .enumerate()
            .filter_map(|(i, s)| s.as_ref().map(|_| i as u16))
            .collect()
    }

    #[inline]
    pub fn get_slab(&self, super_slab_id: u16) -> Option<&ImportedSuperSlab> {
        self.slabs.get(super_slab_id as usize)?.as_ref()
    }

    /// Lazily imports `super_slab_id` on first guest registration (`OP_VK_REGISTER_SHM_MEMORY`).
    pub fn ensure_slab(
        &mut self,
        device: &ash::Device,
        super_slab_id: u16,
    ) -> Option<&ImportedSuperSlab> {
        if self.destroyed {
            return None;
        }
        let idx = super_slab_id as usize;
        if idx >= self.slabs.len() {
            return None;
        }
        if self.slabs[idx].is_none() {
            let rel_off = (idx as u64).checked_mul(self.super_slab_size)?;
            let shm_offset = self.coherent_heap_offset.checked_add(rel_off)?;
            let end = shm_offset.checked_add(self.super_slab_size)?;
            if end as usize > self._shm_keepalive.len() {
                return None;
            }
            // SAFETY: Bounds verified above against `_shm_keepalive.len()`.
            let slab_ptr = unsafe { self._shm_keepalive.base_ptr().add(shm_offset as usize) };
            let vk_memory = match try_import_one_slab(
                device,
                slab_ptr,
                self.super_slab_size,
                self.host_memory_type_index,
                self.bda_compatible,
            ) {
                Ok(m) => m,
                Err(e) => {
                    log::warn!(
                        "COHERENT_SHM lazy import failed for slab {super_slab_id} ({} MiB): {e:?}",
                        self.super_slab_size / (1024 * 1024)
                    );
                    return None;
                }
            };
            self.slabs[idx] = Some(ImportedSuperSlab {
                super_slab_id,
                host_ptr: slab_ptr,
                shm_offset,
                size: self.super_slab_size,
                vk_memory,
            });
        }
        self.slabs[idx].as_ref()
    }

    /// Stage 19 of 22-stage teardown: frees all imported `VkDeviceMemory` handles
    /// **before** `_shm_keepalive` is dropped/unmapped at Stage 22 (`VUID-vkFreeMemory-memory-00677`).
    pub fn destroy_all(&mut self, device: &ash::Device) {
        if self.destroyed {
            return;
        }
        self.destroyed = true;
        for slot in &mut self.slabs {
            if let Some(slab) = slot.take() {
                // SAFETY: Caller has completed Stage 1 (device idle / GPU done) and Stages 3..18
                // (all buffers unbound/destroyed), while `_shm_keepalive` is still mapped.
                unsafe {
                    device.free_memory(slab.vk_memory, None);
                }
            }
        }
    }
}

fn try_import_one_slab(
    device: &ash::Device,
    slab_ptr: *mut u8,
    size: u64,
    mem_type_index: u32,
    with_bda: bool,
) -> Result<vk::DeviceMemory, vk::Result> {
    let mut import_info = vk::ImportMemoryHostPointerInfoEXT::default()
        .handle_type(vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT)
        .host_pointer(slab_ptr.cast());
    let mut alloc_flags =
        vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
    let mut alloc_info = vk::MemoryAllocateInfo::default()
        .allocation_size(size)
        .memory_type_index(mem_type_index)
        .push_next(&mut import_info);
    if with_bda {
        alloc_info = alloc_info.push_next(&mut alloc_flags);
    }
    // SAFETY: `slab_ptr` is aligned to `minImportedHostPointerAlignment` and stays mapped
    // until after `destroy_all()` frees the returned `VkDeviceMemory`.
    unsafe { device.allocate_memory(&alloc_info, None) }
}

fn select_host_import_memory_type(
    mem_props: &vk::PhysicalDeviceMemoryProperties,
    type_bits: u32,
) -> Option<(u32, bool)> {
    let required = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
    let mut fallback: Option<u32> = None;
    for idx in 0..mem_props.memory_type_count {
        if (type_bits & (1u32 << idx)) == 0 {
            continue;
        }
        let flags = mem_props.memory_types[idx as usize].property_flags;
        if flags.contains(required) {
            if flags.contains(vk::MemoryPropertyFlags::HOST_CACHED) {
                return Some((idx, true));
            }
            if fallback.is_none() {
                fallback = Some(idx);
            }
        }
    }
    fallback.map(|i| (i, false))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn super_slab_geometry_handles_64mib_min_and_256mib_default_shm() {
        // 64 MiB SHM leaves ~36 MiB coherent heap -> must produce 1x32 MiB (NOT 0!).
        assert_eq!(
            compute_super_slab_geometry(36 * 1024 * 1024, 4096),
            Some((32 * 1024 * 1024, 1))
        );
        // 256 MiB SHM leaves ~228 MiB coherent heap -> 7x32 MiB.
        assert_eq!(
            compute_super_slab_geometry(228 * 1024 * 1024, 4096),
            Some((32 * 1024 * 1024, 7))
        );
        // 1024 MiB SHM (12 queues -> 946 MiB heap) -> 7x128 MiB.
        assert_eq!(
            compute_super_slab_geometry(946 * 1024 * 1024, 4096),
            Some((128 * 1024 * 1024, 7))
        );
        // 2048 MiB SHM (12 queues -> 1970 MiB heap) -> 15x128 MiB.
        assert_eq!(
            compute_super_slab_geometry(1970 * 1024 * 1024, 4096),
            Some((128 * 1024 * 1024, 15))
        );
        // 16 MiB heap -> 1x16 MiB.
        assert_eq!(
            compute_super_slab_geometry(16 * 1024 * 1024, 4096),
            Some((16 * 1024 * 1024, 1))
        );
        // < 16 MiB heap -> None (activates fallback cleanly).
        assert_eq!(compute_super_slab_geometry(12 * 1024 * 1024, 4096), None);
    }
}
