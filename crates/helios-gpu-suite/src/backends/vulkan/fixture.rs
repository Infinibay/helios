//! Shared Vulkan 1.2+ fixture, context, RAII helpers, pipeline builders, and format decoders.

use crate::backends::vulkan::spirv;
use crate::report::TestMetrics;
use crate::watchdog::WatchdogHandle;
use ash::vk;
use std::ffi::{c_char, CStr, CString};
use std::slice;

pub const API_NAME: &str = "vk";
pub const FENCE_TIMEOUT_NS: u64 = 4_000_000_000; // 4 s (< default 5 s watchdog so stalls fail crisply)
pub const ONE_MIB: usize = 1024 * 1024;

// ---------------------------------------------------------------------------
// Deterministic PRNG helpers (xorshift64*)
// ---------------------------------------------------------------------------

#[inline]
pub fn fill_prng_u32(out: &mut [u32], seed: u64) {
    let mut s = if seed == 0 {
        0x9E37_79B9_7F4A_7C15
    } else {
        seed
    };
    for slot in out.iter_mut() {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        let v = s.wrapping_mul(0x2545_F491_4F6C_DD1D);
        *slot = (v >> 32) as u32;
    }
}

#[inline]
pub fn fill_prng_bytes(out: &mut [u8], seed: u64) {
    let mut s = if seed == 0 {
        0xD1B5_4A32_D192_ED03
    } else {
        seed
    };
    let (chunks, rem) = out.as_chunks_mut::<8>();
    for c in chunks {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        let v = s.wrapping_mul(0x2545_F491_4F6C_DD1D);
        *c = v.to_le_bytes();
    }
    if !rem.is_empty() {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        let v = s.wrapping_mul(0x2545_F491_4F6C_DD1D).to_le_bytes();
        rem.copy_from_slice(&v[..rem.len()]);
    }
}

// ---------------------------------------------------------------------------
// Format decoding helpers
// ---------------------------------------------------------------------------

/// Decode an IEEE 754 binary16 (half-float) into `f32`.
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = u32::from((h >> 15) & 1) << 31;
    let exp = u32::from((h >> 10) & 0x1F);
    let mant = u32::from(h & 0x03FF);
    let bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e = 127u32 - 14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            sign | (e << 23) | (m << 13)
        }
    } else if exp == 0x1F {
        sign | (0xFF << 23) | (mant << 13)
    } else {
        sign | ((exp + (127 - 15)) << 23) | (mant << 13)
    };
    f32::from_bits(bits)
}

/// Decode `VK_FORMAT_A2B10G10R10_UNORM_PACK32` to `[r, g, b, a]` in `[0.0, 1.0]`.
pub fn unpack_a2b10g10r10(v: u32) -> [f32; 4] {
    let r = (v & 0x3FF) as f32 / 1023.0;
    let g = ((v >> 10) & 0x3FF) as f32 / 1023.0;
    let b = ((v >> 20) & 0x3FF) as f32 / 1023.0;
    let a = ((v >> 30) & 0x3) as f32 / 3.0;
    [r, g, b, a]
}

fn ufloat_to_f32(val: u32, mant_bits: u32) -> f32 {
    let exp = val >> mant_bits;
    let mant = val & ((1u32 << mant_bits) - 1);
    if exp == 0 {
        (mant as f32) * (2.0f32).powi(-14 - mant_bits as i32)
    } else if exp == 31 {
        if mant == 0 {
            f32::INFINITY
        } else {
            f32::NAN
        }
    } else {
        (1.0 + (mant as f32) / (1u32 << mant_bits) as f32) * (2.0f32).powi(exp as i32 - 15)
    }
}

/// Decode `VK_FORMAT_B10G11R11_UFLOAT_PACK32` to `[r, g, b]`.
pub fn unpack_b10g11r11(v: u32) -> [f32; 3] {
    let r = ufloat_to_f32(v & 0x7FF, 6);
    let g = ufloat_to_f32((v >> 11) & 0x7FF, 6);
    let b = ufloat_to_f32((v >> 22) & 0x3FF, 5);
    [r, g, b]
}

pub fn align_up(val: u64, align: u64) -> u64 {
    if align <= 1 {
        val
    } else {
        (val + align - 1) & !(align - 1)
    }
}

// ---------------------------------------------------------------------------
// Loader & PhysicalDevice discovery
// ---------------------------------------------------------------------------

pub struct PhysicalDeviceInfo {
    pub phys: vk::PhysicalDevice,
    pub name: String,
    pub device_type: vk::PhysicalDeviceType,
    pub api_version: u32,
    pub vram_mb: f64,
    pub queue_family_index: u32,
    pub queue_family_queue_count: u32,
    pub queue_family_count: usize,
    pub memory_heap_count: usize,
    pub timeline_semaphore: bool,
    pub buffer_device_address: bool,
    pub multi_draw_indirect: bool,
    pub geometry_shader: bool,
    pub tessellation_shader: bool,
    pub multi_viewport: bool,
    pub pipeline_statistics_query: bool,
    pub texture_compression_bc: bool,
    pub image_cube_array: bool,
    pub shader_sampled_image_array_dynamic_indexing: bool,
    pub shader_storage_buffer_array_dynamic_indexing: bool,
    pub draw_indirect_count: bool,
    pub descriptor_indexing: bool,
    pub desc_partially_bound: bool,
    pub desc_ssbo_update_after_bind: bool,
    pub desc_sampled_img_update_after_bind: bool,
    pub desc_update_unused_while_pending: bool,
    pub runtime_descriptor_array: bool,
    pub shader_sampled_img_nonuniform: bool,
    pub shader_ssbo_nonuniform: bool,
    pub subgroup_size: u32,
    pub subgroup_ops: vk::SubgroupFeatureFlags,
    pub subgroup_stages: vk::ShaderStageFlags,
    pub timestamp_valid_bits: u32,
    pub limits: vk::PhysicalDeviceLimits,
}

fn cstr_from_fixed(raw: &[c_char]) -> String {
    let bytes: Vec<u8> = raw
        .iter()
        .take_while(|&&c| c != 0)
        .map(|&c| c as u8)
        .collect();
    String::from_utf8_lossy(&bytes).into_owned()
}

pub fn has_extension(exts: &[vk::ExtensionProperties], target: &CStr) -> bool {
    exts.iter().any(|e| {
        // SAFETY: Vulkan guarantees `extension_name` is a null-terminated C string.
        let name = unsafe { CStr::from_ptr(e.extension_name.as_ptr()) };
        name == target
    })
}

pub fn shared_vulkan_entry() -> Result<&'static ash::Entry, String> {
    static ENTRY: std::sync::OnceLock<Result<ash::Entry, String>> = std::sync::OnceLock::new();
    match ENTRY.get_or_init(|| {
        // SAFETY: Dynamically loads system `vulkan-1.dll` / `libvulkan.so.1` once for the
        // process lifetime so `FreeLibrary(vulkan-1.dll)` never unloads the loader before
        // DXVK/VKD3D/Zink initialize in `--api all` mode.
        unsafe { ash::Entry::load() }
            .map_err(|e| format!("failed to load Vulkan loader (ash::Entry::load): {e}"))
    }) {
        Ok(entry) => Ok(entry),
        Err(e) => Err(e.clone()),
    }
}

pub fn load_entry_and_instance(
    extra_instance_exts: &[&CStr],
    wd: &WatchdogHandle,
) -> Result<(&'static ash::Entry, ash::Instance, Vec<String>), String> {
    wd.beat("load_vulkan_loader", 0);
    let entry = shared_vulkan_entry()?;

    wd.beat("enumerate_instance_exts", 0);
    // SAFETY: Valid `ash::Entry` loaded above.
    let avail_exts = unsafe { entry.enumerate_instance_extension_properties(None) }
        .map_err(|e| format!("vkEnumerateInstanceExtensionProperties failed: {e}"))?;

    let mut enabled_ptrs: Vec<*const c_char> = Vec::with_capacity(extra_instance_exts.len());
    let mut enabled_names: Vec<String> = Vec::with_capacity(extra_instance_exts.len());
    for ext in extra_instance_exts {
        if has_extension(&avail_exts, ext) {
            enabled_ptrs.push(ext.as_ptr());
            enabled_names.push(ext.to_string_lossy().into_owned());
        }
    }

    // Prefer Vulkan 1.3 when loader exposes >= 1.3 so core 1.3 features (sync2, dynamic rendering,
    // extended dynamic state) work seamlessly; fall back cleanly to 1.2 otherwise.
    // SAFETY: Valid `ash::Entry`.
    let loader_ver = unsafe { entry.try_enumerate_instance_version() }
        .ok()
        .flatten()
        .unwrap_or(vk::API_VERSION_1_2);
    let req_api_version = if loader_ver >= vk::API_VERSION_1_3 {
        vk::API_VERSION_1_3
    } else {
        vk::API_VERSION_1_2
    };

    let app_name = CString::new("helios-gpu-suite").map_err(|e| e.to_string())?;
    let engine_name = CString::new("InfinibayHelios").map_err(|e| e.to_string())?;
    let app_info = vk::ApplicationInfo::default()
        .application_name(&app_name)
        .application_version(vk::make_api_version(0, 1, 0, 0))
        .engine_name(&engine_name)
        .engine_version(vk::make_api_version(0, 1, 0, 0))
        .api_version(req_api_version);

    let create_info = vk::InstanceCreateInfo::default()
        .application_info(&app_info)
        .enabled_extension_names(&enabled_ptrs);

    wd.beat("create_instance", 0);
    // SAFETY: `create_info` and all referenced pointers stay valid for this call.
    let instance = unsafe { entry.create_instance(&create_info, None) }
        .map_err(|e| format!("vkCreateInstance failed: {e}"))?;

    Ok((entry, instance, enabled_names))
}

pub fn pick_physical_device(
    instance: &ash::Instance,
    wd: &WatchdogHandle,
) -> Result<PhysicalDeviceInfo, String> {
    wd.beat("enumerate_physical_devices", 0);
    // SAFETY: Valid `instance`.
    let phys_devs = unsafe { instance.enumerate_physical_devices() }
        .map_err(|e| format!("vkEnumeratePhysicalDevices failed: {e}"))?;
    if phys_devs.is_empty() {
        return Err("no Vulkan physical devices found".to_string());
    }

    let mut best: Option<(i32, PhysicalDeviceInfo)> = None;
    for phys in phys_devs {
        // SAFETY: `phys` was returned by `enumerate_physical_devices`.
        let props = unsafe { instance.get_physical_device_properties(phys) };
        let mem_props = unsafe { instance.get_physical_device_memory_properties(phys) };
        let qf_props = unsafe { instance.get_physical_device_queue_family_properties(phys) };

        let mut f12 = vk::PhysicalDeviceVulkan12Features::default();
        let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut f12);
        // SAFETY: `f2` and chained `f12` are properly initialized structs.
        unsafe { instance.get_physical_device_features2(phys, &mut f2) };
        let multi_draw_indirect = f2.features.multi_draw_indirect == vk::TRUE;
        let geometry_shader = f2.features.geometry_shader == vk::TRUE;
        let tessellation_shader = f2.features.tessellation_shader == vk::TRUE;
        let multi_viewport = f2.features.multi_viewport == vk::TRUE;
        let pipeline_statistics_query = f2.features.pipeline_statistics_query == vk::TRUE;
        let texture_compression_bc = f2.features.texture_compression_bc == vk::TRUE;
        let image_cube_array = f2.features.image_cube_array == vk::TRUE;
        let shader_sampled_image_array_dynamic_indexing =
            f2.features.shader_sampled_image_array_dynamic_indexing == vk::TRUE;
        let shader_storage_buffer_array_dynamic_indexing =
            f2.features.shader_storage_buffer_array_dynamic_indexing == vk::TRUE;
        let _ = f2;
        let timeline_semaphore = f12.timeline_semaphore == vk::TRUE;
        let buffer_device_address = f12.buffer_device_address == vk::TRUE;
        let draw_indirect_count = f12.draw_indirect_count == vk::TRUE;
        let descriptor_indexing = f12.descriptor_indexing == vk::TRUE;
        let desc_partially_bound = f12.descriptor_binding_partially_bound == vk::TRUE;
        let desc_ssbo_update_after_bind =
            f12.descriptor_binding_storage_buffer_update_after_bind == vk::TRUE;
        let desc_sampled_img_update_after_bind =
            f12.descriptor_binding_sampled_image_update_after_bind == vk::TRUE;
        let desc_update_unused_while_pending =
            f12.descriptor_binding_update_unused_while_pending == vk::TRUE;
        let runtime_descriptor_array = f12.runtime_descriptor_array == vk::TRUE;
        let shader_sampled_img_nonuniform =
            f12.shader_sampled_image_array_non_uniform_indexing == vk::TRUE;
        let shader_ssbo_nonuniform =
            f12.shader_storage_buffer_array_non_uniform_indexing == vk::TRUE;

        let mut subgroup_props = vk::PhysicalDeviceSubgroupProperties::default();
        let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut subgroup_props);
        // SAFETY: `p2` and chained `subgroup_props` are properly initialized structs.
        unsafe { instance.get_physical_device_properties2(phys, &mut p2) };
        let _ = p2;

        let Some(qfi) = qf_props.iter().position(|qf| {
            qf.queue_count > 0
                && qf.queue_flags.contains(
                    vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE | vk::QueueFlags::TRANSFER,
                )
        }) else {
            continue;
        };

        let name = cstr_from_fixed(&props.device_name);
        let vram_bytes: u64 = mem_props.memory_heaps[..mem_props.memory_heap_count as usize]
            .iter()
            .filter(|h| h.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL))
            .map(|h| h.size)
            .sum();
        let vram_mb = (vram_bytes as f64) / (ONE_MIB as f64);

        let name_lower = name.to_ascii_lowercase();
        let mut score = 0i32;
        if name_lower.contains("helios") || name_lower.contains("infinibay") {
            score += 1000;
        }
        if name_lower.contains("rtx") || name_lower.contains("nvidia") {
            score += 500;
        }
        if props.device_type == vk::PhysicalDeviceType::DISCRETE_GPU {
            score += 200;
        } else if props.device_type == vk::PhysicalDeviceType::INTEGRATED_GPU {
            score += 50;
        } else if props.device_type == vk::PhysicalDeviceType::CPU {
            score -= 500;
        }

        let info = PhysicalDeviceInfo {
            phys,
            name,
            device_type: props.device_type,
            api_version: props.api_version,
            vram_mb,
            queue_family_index: qfi as u32,
            queue_family_queue_count: qf_props[qfi].queue_count,
            queue_family_count: qf_props.len(),
            memory_heap_count: mem_props.memory_heap_count as usize,
            timeline_semaphore,
            buffer_device_address,
            multi_draw_indirect,
            geometry_shader,
            tessellation_shader,
            multi_viewport,
            pipeline_statistics_query,
            texture_compression_bc,
            image_cube_array,
            shader_sampled_image_array_dynamic_indexing,
            shader_storage_buffer_array_dynamic_indexing,
            draw_indirect_count,
            descriptor_indexing,
            desc_partially_bound,
            desc_ssbo_update_after_bind,
            desc_sampled_img_update_after_bind,
            desc_update_unused_while_pending,
            runtime_descriptor_array,
            shader_sampled_img_nonuniform,
            shader_ssbo_nonuniform,
            subgroup_size: subgroup_props.subgroup_size,
            subgroup_ops: subgroup_props.supported_operations,
            subgroup_stages: subgroup_props.supported_stages,
            timestamp_valid_bits: qf_props[qfi].timestamp_valid_bits,
            limits: props.limits,
        };

        if best.as_ref().is_none_or(|(s, _)| score > *s) {
            best = Some((score, info));
        }
    }

    best.map(|(_, info)| info)
        .ok_or_else(|| "no physical device exposes a GRAPHICS|COMPUTE|TRANSFER queue".to_string())
}

// ---------------------------------------------------------------------------
// Core Vulkan context & resource handles
// ---------------------------------------------------------------------------

pub struct OwnedBuffer {
    pub buffer: vk::Buffer,
    pub memory: vk::DeviceMemory,
    pub size: u64,
    pub alloc_size: u64,
}

pub struct OwnedImage {
    pub image: vk::Image,
    pub memory: vk::DeviceMemory,
    pub view: vk::ImageView,
    pub format: vk::Format,
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    pub mip_levels: u32,
    pub array_layers: u32,
    pub samples: vk::SampleCountFlags,
}

pub struct ComputePipe {
    pub desc_layout: vk::DescriptorSetLayout,
    pub pipe_layout: vk::PipelineLayout,
    pub pipeline: vk::Pipeline,
}

impl ComputePipe {
    pub fn destroy(self, device: &ash::Device) {
        // SAFETY: Caller ensures GPU work referencing pipeline is idle.
        unsafe {
            device.destroy_pipeline(self.pipeline, None);
            device.destroy_pipeline_layout(self.pipe_layout, None);
            if self.desc_layout != vk::DescriptorSetLayout::null() {
                device.destroy_descriptor_set_layout(self.desc_layout, None);
            }
        }
    }
}

pub struct VkContext {
    pub entry: &'static ash::Entry,
    pub instance: ash::Instance,
    pub info: PhysicalDeviceInfo,
    pub device: ash::Device,
    pub queue: vk::Queue,
    pub queue2: Option<vk::Queue>,
    pub cmd_pool: vk::CommandPool,
    pub mem_props: vk::PhysicalDeviceMemoryProperties,
    pub enabled_device_exts: Vec<String>,
    pub present_wait_enabled: bool,
    pub conditional_rendering_enabled: bool,
    pub api_version_1_3: bool,
    pub sync2_enabled: bool,
    pub dynamic_rendering_enabled: bool,
    pub extended_dynamic_state_enabled: bool,
    pub push_descriptor_enabled: bool,
    pub transform_feedback_enabled: bool,
    pub robustness2_null_descriptor_enabled: bool,
    pub push_descriptor_fn: Option<ash::khr::push_descriptor::Device>,
    pub transform_feedback_fn: Option<ash::ext::transform_feedback::Device>,
}

impl VkContext {
    pub fn new(
        instance_exts: &[&CStr],
        required_device_exts: &[&CStr],
        optional_device_exts: &[&CStr],
        enable_present_wait: bool,
        wd: &WatchdogHandle,
    ) -> Result<(Self, Vec<String>), String> {
        let (entry, instance, enabled_inst_exts) = load_entry_and_instance(instance_exts, wd)?;
        let info = match pick_physical_device(&instance, wd) {
            Ok(i) => i,
            Err(e) => {
                // SAFETY: No child handles exist yet.
                unsafe { instance.destroy_instance(None) };
                return Err(e);
            }
        };

        wd.beat("enumerate_device_exts", 0);
        // SAFETY: Valid instance & physical device.
        let avail_dev_exts =
            match unsafe { instance.enumerate_device_extension_properties(info.phys) } {
                Ok(v) => v,
                Err(e) => {
                    unsafe { instance.destroy_instance(None) };
                    return Err(format!("vkEnumerateDeviceExtensionProperties failed: {e}"));
                }
            };

        let mut ext_ptrs: Vec<*const c_char> = Vec::new();
        let mut enabled_device_exts: Vec<String> = Vec::new();
        for ext in required_device_exts {
            if !has_extension(&avail_dev_exts, ext) {
                let ext_s = ext.to_string_lossy().into_owned();
                unsafe { instance.destroy_instance(None) };
                return Err(format!("required device extension '{ext_s}' not supported"));
            }
            ext_ptrs.push(ext.as_ptr());
            enabled_device_exts.push(ext.to_string_lossy().into_owned());
        }
        for ext in optional_device_exts {
            if has_extension(&avail_dev_exts, ext) {
                ext_ptrs.push(ext.as_ptr());
                enabled_device_exts.push(ext.to_string_lossy().into_owned());
            }
        }

        let has_present_id = enabled_device_exts
            .iter()
            .any(|s| s == "VK_KHR_present_id");
        let has_present_wait = enabled_device_exts
            .iter()
            .any(|s| s == "VK_KHR_present_wait");
        let mut present_wait_enabled = false;

        let enabled_core_features = vk::PhysicalDeviceFeatures::default()
            .multi_draw_indirect(info.multi_draw_indirect)
            .geometry_shader(info.geometry_shader)
            .tessellation_shader(info.tessellation_shader)
            .multi_viewport(info.multi_viewport)
            .pipeline_statistics_query(info.pipeline_statistics_query)
            .texture_compression_bc(info.texture_compression_bc)
            .image_cube_array(info.image_cube_array)
            .shader_sampled_image_array_dynamic_indexing(
                info.shader_sampled_image_array_dynamic_indexing,
            )
            .shader_storage_buffer_array_dynamic_indexing(
                info.shader_storage_buffer_array_dynamic_indexing,
            );

        let mut f12 = vk::PhysicalDeviceVulkan12Features::default()
            .timeline_semaphore(info.timeline_semaphore)
            .buffer_device_address(info.buffer_device_address)
            .draw_indirect_count(info.draw_indirect_count)
            .descriptor_indexing(info.descriptor_indexing)
            .descriptor_binding_partially_bound(info.desc_partially_bound)
            .descriptor_binding_storage_buffer_update_after_bind(info.desc_ssbo_update_after_bind)
            .descriptor_binding_sampled_image_update_after_bind(
                info.desc_sampled_img_update_after_bind,
            )
            .descriptor_binding_update_unused_while_pending(info.desc_update_unused_while_pending)
            .runtime_descriptor_array(info.runtime_descriptor_array)
            .shader_sampled_image_array_non_uniform_indexing(info.shader_sampled_img_nonuniform)
            .shader_storage_buffer_array_non_uniform_indexing(info.shader_ssbo_nonuniform);

        // SAFETY: Valid `ash::Entry`.
        let loader_ver = unsafe { entry.try_enumerate_instance_version() }
            .ok()
            .flatten()
            .unwrap_or(vk::API_VERSION_1_2);
        let api_version_1_3 =
            loader_ver >= vk::API_VERSION_1_3 && info.api_version >= vk::API_VERSION_1_3;

        let mut f13 = vk::PhysicalDeviceVulkan13Features::default();
        let mut sync2_enabled = false;
        let mut dynamic_rendering_enabled = false;
        if api_version_1_3 {
            let mut q_f13 = vk::PhysicalDeviceVulkan13Features::default();
            let mut q_f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut q_f13);
            // SAFETY: Properly initialized feature query chain.
            unsafe { instance.get_physical_device_features2(info.phys, &mut q_f2) };
            let _ = q_f2;
            sync2_enabled = q_f13.synchronization2 == vk::TRUE;
            dynamic_rendering_enabled = q_f13.dynamic_rendering == vk::TRUE;
            f13 = f13
                .synchronization2(sync2_enabled)
                .dynamic_rendering(dynamic_rendering_enabled);
        }
        let extended_dynamic_state_enabled = api_version_1_3;

        let has_push_desc = enabled_device_exts
            .iter()
            .any(|s| s == "VK_KHR_push_descriptor");

        let has_xfb = enabled_device_exts
            .iter()
            .any(|s| s == "VK_EXT_transform_feedback");
        let mut transform_feedback_enabled = false;
        let mut xfb_feat = vk::PhysicalDeviceTransformFeedbackFeaturesEXT::default();
        if has_xfb {
            let mut q_xfb = vk::PhysicalDeviceTransformFeedbackFeaturesEXT::default();
            let mut q_f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut q_xfb);
            // SAFETY: Properly initialized feature query chain.
            unsafe { instance.get_physical_device_features2(info.phys, &mut q_f2) };
            let _ = q_f2;
            if q_xfb.transform_feedback == vk::TRUE {
                xfb_feat = xfb_feat.transform_feedback(true);
                transform_feedback_enabled = true;
            }
        }

        let has_robust2 = enabled_device_exts
            .iter()
            .any(|s| s == "VK_EXT_robustness2");
        let mut robustness2_null_descriptor_enabled = false;
        let mut robust2_feat = vk::PhysicalDeviceRobustness2FeaturesEXT::default();
        if has_robust2 {
            let mut q_r2 = vk::PhysicalDeviceRobustness2FeaturesEXT::default();
            let mut q_f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut q_r2);
            // SAFETY: Properly initialized feature query chain.
            unsafe { instance.get_physical_device_features2(info.phys, &mut q_f2) };
            let _ = q_f2;
            if q_r2.null_descriptor == vk::TRUE {
                robust2_feat = robust2_feat.null_descriptor(true);
                robustness2_null_descriptor_enabled = true;
            }
        }

        let mut pid_feat = vk::PhysicalDevicePresentIdFeaturesKHR::default();
        let mut pwait_feat = vk::PhysicalDevicePresentWaitFeaturesKHR::default();
        if enable_present_wait && has_present_id && has_present_wait {
            let mut q_pid = vk::PhysicalDevicePresentIdFeaturesKHR::default();
            let mut q_pwait = vk::PhysicalDevicePresentWaitFeaturesKHR::default();
            let mut q_f2 = vk::PhysicalDeviceFeatures2::default()
                .push_next(&mut q_pid)
                .push_next(&mut q_pwait);
            // SAFETY: Properly initialized feature query chain.
            unsafe { instance.get_physical_device_features2(info.phys, &mut q_f2) };
            if q_pid.present_id == vk::TRUE && q_pwait.present_wait == vk::TRUE {
                pid_feat = pid_feat.present_id(true);
                pwait_feat = pwait_feat.present_wait(true);
                present_wait_enabled = true;
            }
        }

        let has_cond_render = enabled_device_exts
            .iter()
            .any(|s| s == "VK_EXT_conditional_rendering");
        let mut conditional_rendering_enabled = false;
        let mut cond_render_feat = vk::PhysicalDeviceConditionalRenderingFeaturesEXT::default();
        if has_cond_render {
            let mut q_cr = vk::PhysicalDeviceConditionalRenderingFeaturesEXT::default();
            let mut q_f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut q_cr);
            // SAFETY: Properly initialized feature query chain.
            unsafe { instance.get_physical_device_features2(info.phys, &mut q_f2) };
            let _ = q_f2;
            if q_cr.conditional_rendering == vk::TRUE {
                cond_render_feat = cond_render_feat.conditional_rendering(true);
                conditional_rendering_enabled = true;
            }
        }

        let req_queue_count = if info.queue_family_queue_count >= 2 { 2 } else { 1 };
        let queue_priorities = [1.0f32, 1.0f32];
        let queue_ci = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(info.queue_family_index)
            .queue_priorities(&queue_priorities[..req_queue_count])];

        let mut dev_ci = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queue_ci)
            .enabled_extension_names(&ext_ptrs)
            .enabled_features(&enabled_core_features)
            .push_next(&mut f12);
        if api_version_1_3 {
            dev_ci = dev_ci.push_next(&mut f13);
        }
        if present_wait_enabled {
            dev_ci = dev_ci.push_next(&mut pid_feat).push_next(&mut pwait_feat);
        }
        if conditional_rendering_enabled {
            dev_ci = dev_ci.push_next(&mut cond_render_feat);
        }
        if transform_feedback_enabled {
            dev_ci = dev_ci.push_next(&mut xfb_feat);
        }
        if robustness2_null_descriptor_enabled {
            dev_ci = dev_ci.push_next(&mut robust2_feat);
        }

        wd.beat("create_device", 0);
        // SAFETY: `dev_ci` and chained feature structs remain alive through `create_device`.
        let device = match unsafe { instance.create_device(info.phys, &dev_ci, None) } {
            Ok(d) => d,
            Err(e) => {
                unsafe { instance.destroy_instance(None) };
                return Err(format!("vkCreateDevice failed: {e}"));
            }
        };

        // SAFETY: Queue index 0 (and 1 if `req_queue_count == 2`) was requested for `info.queue_family_index`.
        let queue = unsafe { device.get_device_queue(info.queue_family_index, 0) };
        let queue2 = if req_queue_count >= 2 {
            Some(unsafe { device.get_device_queue(info.queue_family_index, 1) })
        } else {
            None
        };
        // SAFETY: Valid physical device.
        let mem_props = unsafe { instance.get_physical_device_memory_properties(info.phys) };

        let pool_ci = vk::CommandPoolCreateInfo::default()
            .queue_family_index(info.queue_family_index)
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        // SAFETY: Valid device & create info.
        let cmd_pool = match unsafe { device.create_command_pool(&pool_ci, None) } {
            Ok(p) => p,
            Err(e) => {
                unsafe {
                    device.destroy_device(None);
                    instance.destroy_instance(None);
                }
                return Err(format!("vkCreateCommandPool failed: {e}"));
            }
        };

        let push_descriptor_fn = if has_push_desc {
            Some(ash::khr::push_descriptor::Device::new(&instance, &device))
        } else {
            None
        };
        let transform_feedback_fn = if transform_feedback_enabled {
            Some(ash::ext::transform_feedback::Device::new(
                &instance, &device,
            ))
        } else {
            None
        };

        Ok((
            Self {
                entry,
                instance,
                info,
                device,
                queue,
                queue2,
                cmd_pool,
                mem_props,
                enabled_device_exts,
                present_wait_enabled,
                conditional_rendering_enabled,
                api_version_1_3,
                sync2_enabled,
                dynamic_rendering_enabled,
                extended_dynamic_state_enabled,
                push_descriptor_enabled: has_push_desc,
                transform_feedback_enabled,
                robustness2_null_descriptor_enabled,
                push_descriptor_fn,
                transform_feedback_fn,
            },
            enabled_inst_exts,
        ))
    }

    pub fn find_memory_type(
        &self,
        type_bits: u32,
        required: vk::MemoryPropertyFlags,
    ) -> Result<u32, String> {
        for i in 0..self.mem_props.memory_type_count {
            let bit = 1u32 << i;
            if (type_bits & bit) != 0
                && self.mem_props.memory_types[i as usize]
                    .property_flags
                    .contains(required)
            {
                return Ok(i);
            }
        }
        Err(format!(
            "no memory type matching bits=0x{type_bits:X} flags=0x{:X}",
            required.as_raw()
        ))
    }

    pub fn find_memory_type_exact_excluding(
        &self,
        type_bits: u32,
        required: vk::MemoryPropertyFlags,
        excluded: vk::MemoryPropertyFlags,
    ) -> Option<u32> {
        for i in 0..self.mem_props.memory_type_count {
            let bit = 1u32 << i;
            let flags = self.mem_props.memory_types[i as usize].property_flags;
            if (type_bits & bit) != 0 && flags.contains(required) && !flags.intersects(excluded) {
                return Some(i);
            }
        }
        None
    }

    pub fn alloc_cmd_buffers(&self, count: u32) -> Result<Vec<vk::CommandBuffer>, String> {
        let ai = vk::CommandBufferAllocateInfo::default()
            .command_pool(self.cmd_pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(count);
        // SAFETY: Valid device and command pool.
        unsafe { self.device.allocate_command_buffers(&ai) }
            .map_err(|e| format!("vkAllocateCommandBuffers failed: {e}"))
    }

    pub fn create_fence(&self, signaled: bool) -> Result<vk::Fence, String> {
        let mut ci = vk::FenceCreateInfo::default();
        if signaled {
            ci = ci.flags(vk::FenceCreateFlags::SIGNALED);
        }
        // SAFETY: Valid device.
        unsafe { self.device.create_fence(&ci, None) }
            .map_err(|e| format!("vkCreateFence failed: {e}"))
    }

    pub fn create_binary_semaphore(&self) -> Result<vk::Semaphore, String> {
        let ci = vk::SemaphoreCreateInfo::default();
        // SAFETY: Valid device.
        unsafe { self.device.create_semaphore(&ci, None) }
            .map_err(|e| format!("vkCreateSemaphore(binary) failed: {e}"))
    }

    pub fn create_timeline_semaphore(&self, initial_value: u64) -> Result<vk::Semaphore, String> {
        let mut type_ci = vk::SemaphoreTypeCreateInfo::default()
            .semaphore_type(vk::SemaphoreType::TIMELINE)
            .initial_value(initial_value);
        let ci = vk::SemaphoreCreateInfo::default().push_next(&mut type_ci);
        // SAFETY: Valid device and chained timeline create info.
        unsafe { self.device.create_semaphore(&ci, None) }
            .map_err(|e| format!("vkCreateSemaphore(timeline) failed: {e}"))
    }

    /// Create a host-visible coherent buffer preferring `HOST_CACHED` for fast CPU readback
    /// (avoiding uncached Write-Combining byte-by-byte read stalls on PCIe/BAR memory).
    /// Returns `(buffer, is_cached)`.
    pub fn create_readback_buffer(
        &self,
        size: u64,
        usage: vk::BufferUsageFlags,
    ) -> Result<(OwnedBuffer, bool), String> {
        let cached_flags = vk::MemoryPropertyFlags::HOST_VISIBLE
            | vk::MemoryPropertyFlags::HOST_COHERENT
            | vk::MemoryPropertyFlags::HOST_CACHED;
        match self.create_buffer_ext(size, usage, cached_flags, false) {
            Ok(b) => Ok((b, true)),
            Err(_) => {
                let fallback = vk::MemoryPropertyFlags::HOST_VISIBLE
                    | vk::MemoryPropertyFlags::HOST_COHERENT;
                self.create_buffer_ext(size, usage, fallback, false)
                    .map(|b| (b, false))
            }
        }
    }

    pub fn create_buffer(
        &self,
        size: u64,
        usage: vk::BufferUsageFlags,
        mem_flags: vk::MemoryPropertyFlags,
    ) -> Result<OwnedBuffer, String> {
        self.create_buffer_ext(size, usage, mem_flags, false)
    }

    pub fn create_buffer_ext(
        &self,
        size: u64,
        usage: vk::BufferUsageFlags,
        mem_flags: vk::MemoryPropertyFlags,
        device_address: bool,
    ) -> Result<OwnedBuffer, String> {
        let bci = vk::BufferCreateInfo::default()
            .size(size.max(4))
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        // SAFETY: Valid device and create info.
        let buffer = unsafe { self.device.create_buffer(&bci, None) }
            .map_err(|e| format!("vkCreateBuffer({size} B) failed: {e}"))?;
        // SAFETY: Valid buffer handle.
        let req = unsafe { self.device.get_buffer_memory_requirements(buffer) };
        let mem_type = match self.find_memory_type(req.memory_type_bits, mem_flags) {
            Ok(idx) => idx,
            Err(e) => {
                unsafe { self.device.destroy_buffer(buffer, None) };
                return Err(e);
            }
        };
        let mut alloc_flags = vk::MemoryAllocateFlagsInfo::default()
            .flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let mut mai = vk::MemoryAllocateInfo::default()
            .allocation_size(req.size)
            .memory_type_index(mem_type);
        if device_address {
            mai = mai.push_next(&mut alloc_flags);
        }
        // SAFETY: Valid device and allocation info.
        let memory = match unsafe { self.device.allocate_memory(&mai, None) } {
            Ok(m) => m,
            Err(e) => {
                unsafe { self.device.destroy_buffer(buffer, None) };
                return Err(format!("vkAllocateMemory({} B) failed: {e}", req.size));
            }
        };
        // SAFETY: Memory matches buffer requirements and offset 0 is aligned.
        if let Err(e) = unsafe { self.device.bind_buffer_memory(buffer, memory, 0) } {
            unsafe {
                self.device.destroy_buffer(buffer, None);
                self.device.free_memory(memory, None);
            }
            return Err(format!("vkBindBufferMemory failed: {e}"));
        }
        Ok(OwnedBuffer {
            buffer,
            memory,
            size,
            alloc_size: req.size,
        })
    }

    pub fn destroy_buffer(&self, b: OwnedBuffer) {
        // SAFETY: Caller guarantees GPU work referencing `b` has completed.
        unsafe {
            self.device.destroy_buffer(b.buffer, None);
            self.device.free_memory(b.memory, None);
        }
    }

    pub fn create_shader_module(&self, spv: &[u32]) -> Result<vk::ShaderModule, String> {
        let ci = vk::ShaderModuleCreateInfo::default().code(spv);
        // SAFETY: `spv` is valid Vulkan 1.2 SPIR-V aligned to 4 bytes.
        unsafe { self.device.create_shader_module(&ci, None) }
            .map_err(|e| format!("vkCreateShaderModule failed: {e}"))
    }

    pub fn write_buffer(&self, buf: &OwnedBuffer, data: &[u8]) -> Result<(), String> {
        if data.len() as u64 > buf.size {
            return Err(format!(
                "write_buffer overflow: {} > {}",
                data.len(),
                buf.size
            ));
        }
        // SAFETY: Buffer is HOST_VISIBLE.
        let ptr = unsafe {
            self.device
                .map_memory(buf.memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())
        }
        .map_err(|e| format!("vkMapMemory(write) failed: {e}"))?;
        // SAFETY: Mapped memory covers `buf.size >= data.len()`.
        unsafe {
            std::ptr::copy_nonoverlapping(data.as_ptr(), ptr.cast::<u8>(), data.len());
            self.device.unmap_memory(buf.memory);
        }
        Ok(())
    }

    pub fn read_buffer(&self, buf: &OwnedBuffer, byte_len: usize) -> Result<Vec<u8>, String> {
        if byte_len as u64 > buf.size {
            return Err(format!(
                "read_buffer overflow: {byte_len} > {}",
                buf.size
            ));
        }
        let mut out = vec![0u8; byte_len];
        // SAFETY: Buffer is HOST_VISIBLE.
        let ptr = unsafe {
            self.device
                .map_memory(buf.memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())
        }
        .map_err(|e| format!("vkMapMemory(read) failed: {e}"))?;
        // SAFETY: Mapped memory covers `byte_len`.
        unsafe {
            std::ptr::copy_nonoverlapping(ptr.cast::<u8>(), out.as_mut_ptr(), byte_len);
            self.device.unmap_memory(buf.memory);
        }
        Ok(out)
    }

    pub fn read_buffer_u32(&self, buf: &OwnedBuffer, count: usize) -> Result<Vec<u32>, String> {
        let bytes = self.read_buffer(buf, count * 4)?;
        let mut out = vec![0u32; count];
        for (dst, chunk) in out.iter_mut().zip(bytes.as_chunks::<4>().0) {
            *dst = u32::from_le_bytes(*chunk);
        }
        Ok(out)
    }

    pub fn write_buffer_u32(&self, buf: &OwnedBuffer, data: &[u32]) -> Result<(), String> {
        self.write_buffer(buf, bytemuck::cast_slice(data))
    }
}

impl Drop for VkContext {
    fn drop(&mut self) {
        // SAFETY: All child resources created by tests are destroyed before `VkContext` drops.
        unsafe {
            let _ = self.device.device_wait_idle();
            self.device.destroy_command_pool(self.cmd_pool, None);
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}

// ---------------------------------------------------------------------------
// Image & Pipeline Specifications
// ---------------------------------------------------------------------------

pub struct ImageSpec {
    pub image_type: vk::ImageType,
    pub view_type: vk::ImageViewType,
    pub format: vk::Format,
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    pub mip_levels: u32,
    pub array_layers: u32,
    pub samples: vk::SampleCountFlags,
    pub usage: vk::ImageUsageFlags,
    pub aspect: vk::ImageAspectFlags,
    pub flags: vk::ImageCreateFlags,
    pub swizzle: vk::ComponentMapping,
}

impl ImageSpec {
    pub fn color_2d(format: vk::Format, width: u32, height: u32, usage: vk::ImageUsageFlags) -> Self {
        Self {
            image_type: vk::ImageType::TYPE_2D,
            view_type: vk::ImageViewType::TYPE_2D,
            format,
            width,
            height,
            depth: 1,
            mip_levels: 1,
            array_layers: 1,
            samples: vk::SampleCountFlags::TYPE_1,
            usage,
            aspect: vk::ImageAspectFlags::COLOR,
            flags: vk::ImageCreateFlags::empty(),
            swizzle: vk::ComponentMapping::default(),
        }
    }

    pub fn depth_2d(format: vk::Format, width: u32, height: u32, usage: vk::ImageUsageFlags) -> Self {
        Self {
            image_type: vk::ImageType::TYPE_2D,
            view_type: vk::ImageViewType::TYPE_2D,
            format,
            width,
            height,
            depth: 1,
            mip_levels: 1,
            array_layers: 1,
            samples: vk::SampleCountFlags::TYPE_1,
            usage,
            aspect: vk::ImageAspectFlags::DEPTH,
            flags: vk::ImageCreateFlags::empty(),
            swizzle: vk::ComponentMapping::default(),
        }
    }
}

// ---------------------------------------------------------------------------
// Shared VkFixture (created once per `run_tests` call!)
// ---------------------------------------------------------------------------

pub struct VkFixture {
    pub ctx: VkContext,
    pub desc_pool: vk::DescriptorPool,
    pub oneshot_cb: vk::CommandBuffer,
    pub oneshot_fence: vk::Fence,
    pub affine_pipe: ComputePipe,
    pub inplace_pipe: ComputePipe,
    pub xor_fill_pipe: ComputePipe,
}

impl VkFixture {
    pub fn new(wd: &WatchdogHandle) -> Result<Self, String> {
        let (ctx, _) = VkContext::new(
            &[],
            &[],
            &[
                ash::ext::conditional_rendering::NAME,
                ash::khr::push_descriptor::NAME,
                ash::ext::transform_feedback::NAME,
                ash::ext::robustness2::NAME,
            ],
            false,
            wd,
        )?;

        let pool_sizes = [
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(2048),
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::UNIFORM_BUFFER)
                .descriptor_count(512),
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC)
                .descriptor_count(256),
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(512),
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::STORAGE_IMAGE)
                .descriptor_count(512),
        ];
        let dp_ci = vk::DescriptorPoolCreateInfo::default()
            .flags(vk::DescriptorPoolCreateFlags::FREE_DESCRIPTOR_SET)
            .max_sets(1024)
            .pool_sizes(&pool_sizes);
        // SAFETY: Valid device & pool create info.
        let desc_pool = unsafe { ctx.device.create_descriptor_pool(&dp_ci, None) }
            .map_err(|e| format!("vkCreateDescriptorPool(shared) failed: {e}"))?;

        let cbs = match ctx.alloc_cmd_buffers(1) {
            Ok(v) => v,
            Err(e) => {
                unsafe { ctx.device.destroy_descriptor_pool(desc_pool, None) };
                return Err(e);
            }
        };
        let oneshot_cb = cbs[0];
        let oneshot_fence = match ctx.create_fence(false) {
            Ok(f) => f,
            Err(e) => {
                unsafe {
                    ctx.device.free_command_buffers(ctx.cmd_pool, &[oneshot_cb]);
                    ctx.device.destroy_descriptor_pool(desc_pool, None);
                }
                return Err(e);
            }
        };

        let affine_pipe = match build_compute_pipeline(
            &ctx,
            spirv::COMPUTE_AFFINE_SPV,
            &[
                (0, vk::DescriptorType::STORAGE_BUFFER),
                (1, vk::DescriptorType::STORAGE_BUFFER),
            ],
            16,
            None,
            vk::PipelineCache::null(),
        ) {
            Ok(p) => p,
            Err(e) => {
                unsafe {
                    ctx.device.destroy_fence(oneshot_fence, None);
                    ctx.device.free_command_buffers(ctx.cmd_pool, &[oneshot_cb]);
                    ctx.device.destroy_descriptor_pool(desc_pool, None);
                }
                return Err(e);
            }
        };

        let inplace_pipe = match build_compute_pipeline(
            &ctx,
            spirv::COMPUTE_INPLACE_AFFINE_SPV,
            &[
                (0, vk::DescriptorType::STORAGE_BUFFER),
                (1, vk::DescriptorType::STORAGE_BUFFER),
            ],
            24,
            None,
            vk::PipelineCache::null(),
        ) {
            Ok(p) => p,
            Err(e) => {
                affine_pipe.destroy(&ctx.device);
                unsafe {
                    ctx.device.destroy_fence(oneshot_fence, None);
                    ctx.device.free_command_buffers(ctx.cmd_pool, &[oneshot_cb]);
                    ctx.device.destroy_descriptor_pool(desc_pool, None);
                }
                return Err(e);
            }
        };

        let xor_fill_pipe = match build_compute_pipeline(
            &ctx,
            spirv::COMPUTE_XOR_FILL_SPV,
            &[(0, vk::DescriptorType::STORAGE_BUFFER)],
            8,
            None,
            vk::PipelineCache::null(),
        ) {
            Ok(p) => p,
            Err(e) => {
                inplace_pipe.destroy(&ctx.device);
                affine_pipe.destroy(&ctx.device);
                unsafe {
                    ctx.device.destroy_fence(oneshot_fence, None);
                    ctx.device.free_command_buffers(ctx.cmd_pool, &[oneshot_cb]);
                    ctx.device.destroy_descriptor_pool(desc_pool, None);
                }
                return Err(e);
            }
        };

        Ok(Self {
            ctx,
            desc_pool,
            oneshot_cb,
            oneshot_fence,
            affine_pipe,
            inplace_pipe,
            xor_fill_pipe,
        })
    }

    pub fn host_coherent_flags(&self) -> vk::MemoryPropertyFlags {
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT
    }

    pub fn metrics(&self, notes: impl Into<String>) -> TestMetrics {
        TestMetrics {
            vram_mb: Some(self.ctx.info.vram_mb),
            notes: notes.into(),
            ..Default::default()
        }
    }

    pub fn metrics_crc(&self, crc: u32, notes: impl Into<String>) -> TestMetrics {
        TestMetrics {
            crc32: Some(crc),
            vram_mb: Some(self.ctx.info.vram_mb),
            notes: notes.into(),
            ..Default::default()
        }
    }

    pub fn create_image(&self, spec: &ImageSpec) -> Result<OwnedImage, String> {
        let ici = vk::ImageCreateInfo::default()
            .flags(spec.flags)
            .image_type(spec.image_type)
            .format(spec.format)
            .extent(vk::Extent3D {
                width: spec.width,
                height: spec.height,
                depth: spec.depth,
            })
            .mip_levels(spec.mip_levels)
            .array_layers(spec.array_layers)
            .samples(spec.samples)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(spec.usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        // SAFETY: Valid device and image create info.
        let image = unsafe { self.ctx.device.create_image(&ici, None) }
            .map_err(|e| format!("vkCreateImage(fmt={} {}x{}x{}) failed: {e}", spec.format.as_raw(), spec.width, spec.height, spec.depth))?;
        // SAFETY: Valid image handle.
        let req = unsafe { self.ctx.device.get_image_memory_requirements(image) };
        let mem_type = match self
            .ctx
            .find_memory_type(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)
        {
            Ok(idx) => idx,
            Err(e) => {
                unsafe { self.ctx.device.destroy_image(image, None) };
                return Err(e);
            }
        };
        let mai = vk::MemoryAllocateInfo::default()
            .allocation_size(req.size)
            .memory_type_index(mem_type);
        // SAFETY: Valid memory allocation info.
        let memory = match unsafe { self.ctx.device.allocate_memory(&mai, None) } {
            Ok(m) => m,
            Err(e) => {
                unsafe { self.ctx.device.destroy_image(image, None) };
                return Err(format!("vkAllocateMemory(image {} B) failed: {e}", req.size));
            }
        };
        if let Err(e) = unsafe { self.ctx.device.bind_image_memory(image, memory, 0) } {
            unsafe {
                self.ctx.device.destroy_image(image, None);
                self.ctx.device.free_memory(memory, None);
            }
            return Err(format!("vkBindImageMemory failed: {e}"));
        }
        let view_ci = vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(spec.view_type)
            .format(spec.format)
            .components(spec.swizzle)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: spec.aspect,
                base_mip_level: 0,
                level_count: spec.mip_levels,
                base_array_layer: 0,
                layer_count: spec.array_layers,
            });
        // SAFETY: Valid image & view create info.
        let view = match unsafe { self.ctx.device.create_image_view(&view_ci, None) } {
            Ok(v) => v,
            Err(e) => {
                unsafe {
                    self.ctx.device.destroy_image(image, None);
                    self.ctx.device.free_memory(memory, None);
                }
                return Err(format!("vkCreateImageView failed: {e}"));
            }
        };

        Ok(OwnedImage {
            image,
            memory,
            view,
            format: spec.format,
            width: spec.width,
            height: spec.height,
            depth: spec.depth,
            mip_levels: spec.mip_levels,
            array_layers: spec.array_layers,
            samples: spec.samples,
        })
    }

    pub fn destroy_image(&self, img: OwnedImage) {
        // SAFETY: Caller guarantees GPU work referencing `img` has completed.
        unsafe {
            self.ctx.device.destroy_image_view(img.view, None);
            self.ctx.device.destroy_image(img.image, None);
            self.ctx.device.free_memory(img.memory, None);
        }
    }

    pub fn alloc_desc_set(&self, layout: vk::DescriptorSetLayout) -> Result<vk::DescriptorSet, String> {
        let layouts = [layout];
        let ai = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(self.desc_pool)
            .set_layouts(&layouts);
        // SAFETY: Valid pool and layout.
        let sets = unsafe { self.ctx.device.allocate_descriptor_sets(&ai) }
            .map_err(|e| format!("vkAllocateDescriptorSets failed: {e}"))?;
        Ok(sets[0])
    }

    pub fn free_desc_set(&self, set: vk::DescriptorSet) {
        // SAFETY: `self.desc_pool` was created with `FREE_DESCRIPTOR_SET`.
        unsafe {
            let _ = self.ctx.device.free_descriptor_sets(self.desc_pool, &[set]);
        }
    }

    pub fn update_desc_ssbos(&self, set: vk::DescriptorSet, bufs: &[(u32, vk::Buffer, u64)]) {
        let infos: Vec<vk::DescriptorBufferInfo> = bufs
            .iter()
            .map(|&(_, buffer, range)| {
                vk::DescriptorBufferInfo::default()
                    .buffer(buffer)
                    .offset(0)
                    .range(range)
            })
            .collect();
        let writes: Vec<vk::WriteDescriptorSet> = bufs
            .iter()
            .enumerate()
            .map(|(i, &(binding, _, _))| {
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(binding)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(slice::from_ref(&infos[i]))
            })
            .collect();
        // SAFETY: Valid descriptor set and buffer handles.
        unsafe { self.ctx.device.update_descriptor_sets(&writes, &[]) };
    }

    /// Record a one-shot command buffer using the shared `oneshot_cb` + `oneshot_fence`, submit, and wait.
    pub fn run_oneshot<F>(&self, record: F) -> Result<(), String>
    where
        F: FnOnce(&ash::Device, vk::CommandBuffer),
    {
        let dev = &self.ctx.device;
        let cb = self.oneshot_cb;
        let fence = self.oneshot_fence;
        // SAFETY: `oneshot_cb` and `oneshot_fence` are not in flight between `run_oneshot` calls.
        unsafe {
            dev.reset_fences(&[fence])
                .map_err(|e| format!("vkResetFences(oneshot) failed: {e}"))?;
            dev.reset_command_buffer(cb, vk::CommandBufferResetFlags::empty())
                .map_err(|e| format!("vkResetCommandBuffer(oneshot) failed: {e}"))?;
            let begin = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            dev.begin_command_buffer(cb, &begin)
                .map_err(|e| format!("vkBeginCommandBuffer(oneshot) failed: {e}"))?;
            record(dev, cb);
            dev.end_command_buffer(cb)
                .map_err(|e| format!("vkEndCommandBuffer(oneshot) failed: {e}"))?;
            let cbs = [cb];
            let submits = [vk::SubmitInfo::default().command_buffers(&cbs)];
            dev.queue_submit(self.ctx.queue, &submits, fence)
                .map_err(|e| format!("vkQueueSubmit(oneshot) failed: {e}"))?;
            dev.wait_for_fences(&[fence], true, FENCE_TIMEOUT_NS)
                .map_err(|e| format!("vkWaitForFences(oneshot) failed: {e}"))?;
        }
        Ok(())
    }

    pub fn create_compute_pipeline(
        &self,
        spv: &[u32],
        bindings: &[(u32, vk::DescriptorType)],
        push_const_size: u32,
        spec_info: Option<&vk::SpecializationInfo>,
        cache: vk::PipelineCache,
    ) -> Result<ComputePipe, String> {
        build_compute_pipeline(&self.ctx, spv, bindings, push_const_size, spec_info, cache)
    }

    pub fn create_render_pass_color(
        &self,
        format: vk::Format,
        load_op: vk::AttachmentLoadOp,
        final_layout: vk::ImageLayout,
    ) -> Result<vk::RenderPass, String> {
        let initial_layout = if load_op == vk::AttachmentLoadOp::LOAD {
            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL
        } else {
            vk::ImageLayout::UNDEFINED
        };
        let atts = [vk::AttachmentDescription::default()
            .format(format)
            .samples(vk::SampleCountFlags::TYPE_1)
            .load_op(load_op)
            .store_op(vk::AttachmentStoreOp::STORE)
            .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
            .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
            .initial_layout(initial_layout)
            .final_layout(final_layout)];
        let refs = [vk::AttachmentReference::default()
            .attachment(0)
            .layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)];
        let subpasses = [vk::SubpassDescription::default()
            .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
            .color_attachments(&refs)];
        let deps = [vk::SubpassDependency::default()
            .src_subpass(vk::SUBPASS_EXTERNAL)
            .dst_subpass(0)
            .src_stage_mask(vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT)
            .dst_stage_mask(vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT)
            .dst_access_mask(
                vk::AccessFlags::COLOR_ATTACHMENT_READ | vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
            )];
        let ci = vk::RenderPassCreateInfo::default()
            .attachments(&atts)
            .subpasses(&subpasses)
            .dependencies(&deps);
        // SAFETY: Valid device & render pass info.
        unsafe { self.ctx.device.create_render_pass(&ci, None) }
            .map_err(|e| format!("vkCreateRenderPass(color) failed: {e}"))
    }

    pub fn create_render_pass_color_depth(
        &self,
        color_fmt: vk::Format,
        depth_fmt: vk::Format,
        stencil_load: vk::AttachmentLoadOp,
    ) -> Result<vk::RenderPass, String> {
        let atts = [
            vk::AttachmentDescription::default()
                .format(color_fmt)
                .samples(vk::SampleCountFlags::TYPE_1)
                .load_op(vk::AttachmentLoadOp::CLEAR)
                .store_op(vk::AttachmentStoreOp::STORE)
                .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
                .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
                .initial_layout(vk::ImageLayout::UNDEFINED)
                .final_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL),
            vk::AttachmentDescription::default()
                .format(depth_fmt)
                .samples(vk::SampleCountFlags::TYPE_1)
                .load_op(vk::AttachmentLoadOp::CLEAR)
                .store_op(vk::AttachmentStoreOp::STORE)
                .stencil_load_op(stencil_load)
                .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
                .initial_layout(vk::ImageLayout::UNDEFINED)
                .final_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL),
        ];
        let color_refs = [vk::AttachmentReference::default()
            .attachment(0)
            .layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)];
        let depth_ref = vk::AttachmentReference::default()
            .attachment(1)
            .layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
        let subpasses = [vk::SubpassDescription::default()
            .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
            .color_attachments(&color_refs)
            .depth_stencil_attachment(&depth_ref)];
        let deps = [vk::SubpassDependency::default()
            .src_subpass(vk::SUBPASS_EXTERNAL)
            .dst_subpass(0)
            .src_stage_mask(
                vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT
                    | vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS,
            )
            .dst_stage_mask(
                vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT
                    | vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS,
            )
            .dst_access_mask(
                vk::AccessFlags::COLOR_ATTACHMENT_WRITE
                    | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE,
            )];
        let ci = vk::RenderPassCreateInfo::default()
            .attachments(&atts)
            .subpasses(&subpasses)
            .dependencies(&deps);
        // SAFETY: Valid device & render pass info.
        unsafe { self.ctx.device.create_render_pass(&ci, None) }
            .map_err(|e| format!("vkCreateRenderPass(color+depth) failed: {e}"))
    }

    pub fn create_framebuffer(
        &self,
        render_pass: vk::RenderPass,
        views: &[vk::ImageView],
        width: u32,
        height: u32,
    ) -> Result<vk::Framebuffer, String> {
        let ci = vk::FramebufferCreateInfo::default()
            .render_pass(render_pass)
            .attachments(views)
            .width(width)
            .height(height)
            .layers(1);
        // SAFETY: Valid render pass & views.
        unsafe { self.ctx.device.create_framebuffer(&ci, None) }
            .map_err(|e| format!("vkCreateFramebuffer failed: {e}"))
    }

    pub fn format_supports(
        &self,
        format: vk::Format,
        features: vk::FormatFeatureFlags,
    ) -> bool {
        // SAFETY: Valid physical device.
        let props = unsafe {
            self.ctx
                .instance
                .get_physical_device_format_properties(self.ctx.info.phys, format)
        };
        props.optimal_tiling_features.contains(features)
    }

    /// Read back a 2D image (mip 0, layer 0) into a newly allocated host `Vec<u8>`.
    /// Assumes the image is currently in `current_layout` (typically `TRANSFER_SRC_OPTIMAL` or `COLOR_ATTACHMENT_OPTIMAL`).
    pub fn readback_image_2d(
        &self,
        img: &OwnedImage,
        aspect: vk::ImageAspectFlags,
        bytes_per_pixel: usize,
        current_layout: vk::ImageLayout,
    ) -> Result<Vec<u8>, String> {
        let total_bytes = (img.width as usize) * (img.height as usize) * bytes_per_pixel;
        let staging = self.ctx.create_buffer(
            total_bytes as u64,
            vk::BufferUsageFlags::TRANSFER_DST,
            self.host_coherent_flags(),
        )?;
        let res = self.run_oneshot(|dev, cb| {
            if current_layout != vk::ImageLayout::TRANSFER_SRC_OPTIMAL {
                cmd_img_barrier(
                    dev,
                    cb,
                    img.image,
                    aspect,
                    current_layout,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    vk::PipelineStageFlags::ALL_COMMANDS,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::AccessFlags::MEMORY_WRITE,
                    vk::AccessFlags::TRANSFER_READ,
                    0,
                    1,
                    0,
                    1,
                );
            }
            let region = [vk::BufferImageCopy::default()
                .buffer_offset(0)
                .buffer_row_length(0)
                .buffer_image_height(0)
                .image_subresource(vk::ImageSubresourceLayers {
                    aspect_mask: aspect,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                })
                .image_offset(vk::Offset3D { x: 0, y: 0, z: 0 })
                .image_extent(vk::Extent3D {
                    width: img.width,
                    height: img.height,
                    depth: 1,
                })];
            // SAFETY: Image is in `TRANSFER_SRC_OPTIMAL` and staging buffer is sized properly.
            unsafe {
                dev.cmd_copy_image_to_buffer(
                    cb,
                    img.image,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    staging.buffer,
                    &region,
                );
            }
            cmd_mem_barrier(
                dev,
                cb,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::HOST,
                vk::AccessFlags::TRANSFER_WRITE,
                vk::AccessFlags::HOST_READ,
            );
        });
        let out = match res {
            Ok(()) => self.ctx.read_buffer(&staging, total_bytes),
            Err(e) => Err(e),
        };
        self.ctx.destroy_buffer(staging);
        out
    }

    /// Upload tight 2D pixels into mip 0, layer 0 of `img`, transitioning `UNDEFINED -> dst_layout`.
    pub fn upload_image_2d(
        &self,
        img: &OwnedImage,
        data: &[u8],
        dst_layout: vk::ImageLayout,
        dst_stage: vk::PipelineStageFlags,
        dst_access: vk::AccessFlags,
    ) -> Result<(), String> {
        let staging = self.ctx.create_buffer(
            data.len() as u64,
            vk::BufferUsageFlags::TRANSFER_SRC,
            self.host_coherent_flags(),
        )?;
        let res = (|| -> Result<(), String> {
            self.ctx.write_buffer(&staging, data)?;
            self.run_oneshot(|dev, cb| {
                cmd_img_barrier(
                    dev,
                    cb,
                    img.image,
                    vk::ImageAspectFlags::COLOR,
                    vk::ImageLayout::UNDEFINED,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    vk::PipelineStageFlags::TOP_OF_PIPE,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::AccessFlags::empty(),
                    vk::AccessFlags::TRANSFER_WRITE,
                    0,
                    1,
                    0,
                    1,
                );
                let region = [vk::BufferImageCopy::default()
                    .image_subresource(vk::ImageSubresourceLayers {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        mip_level: 0,
                        base_array_layer: 0,
                        layer_count: 1,
                    })
                    .image_extent(vk::Extent3D {
                        width: img.width,
                        height: img.height,
                        depth: 1,
                    })];
                // SAFETY: Valid staging buffer and image in `TRANSFER_DST_OPTIMAL`.
                unsafe {
                    dev.cmd_copy_buffer_to_image(
                        cb,
                        staging.buffer,
                        img.image,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        &region,
                    );
                }
                if dst_layout != vk::ImageLayout::TRANSFER_DST_OPTIMAL {
                    cmd_img_barrier(
                        dev,
                        cb,
                        img.image,
                        vk::ImageAspectFlags::COLOR,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        dst_layout,
                        vk::PipelineStageFlags::TRANSFER,
                        dst_stage,
                        vk::AccessFlags::TRANSFER_WRITE,
                        dst_access,
                        0,
                        1,
                        0,
                        1,
                    );
                }
            })
        })();
        self.ctx.destroy_buffer(staging);
        res
    }
}

impl Drop for VkFixture {
    fn drop(&mut self) {
        // SAFETY: Wait idle before tearing down shared resources.
        unsafe {
            let _ = self.ctx.device.device_wait_idle();
        }
        // Take pipelines out via dummy null replacement so we can destroy cleanly.
        let affine = std::mem::replace(
            &mut self.affine_pipe,
            ComputePipe {
                desc_layout: vk::DescriptorSetLayout::null(),
                pipe_layout: vk::PipelineLayout::null(),
                pipeline: vk::Pipeline::null(),
            },
        );
        let inplace = std::mem::replace(
            &mut self.inplace_pipe,
            ComputePipe {
                desc_layout: vk::DescriptorSetLayout::null(),
                pipe_layout: vk::PipelineLayout::null(),
                pipeline: vk::Pipeline::null(),
            },
        );
        let xor_fill = std::mem::replace(
            &mut self.xor_fill_pipe,
            ComputePipe {
                desc_layout: vk::DescriptorSetLayout::null(),
                pipe_layout: vk::PipelineLayout::null(),
                pipeline: vk::Pipeline::null(),
            },
        );
        affine.destroy(&self.ctx.device);
        inplace.destroy(&self.ctx.device);
        xor_fill.destroy(&self.ctx.device);
        unsafe {
            self.ctx.device.destroy_fence(self.oneshot_fence, None);
            self.ctx
                .device
                .free_command_buffers(self.ctx.cmd_pool, &[self.oneshot_cb]);
            self.ctx.device.destroy_descriptor_pool(self.desc_pool, None);
        }
    }
}

// ---------------------------------------------------------------------------
// Standalone barrier & pipeline builders
// ---------------------------------------------------------------------------

pub fn cmd_mem_barrier(
    dev: &ash::Device,
    cb: vk::CommandBuffer,
    src_stage: vk::PipelineStageFlags,
    dst_stage: vk::PipelineStageFlags,
    src_access: vk::AccessFlags,
    dst_access: vk::AccessFlags,
) {
    let mb = [vk::MemoryBarrier::default()
        .src_access_mask(src_access)
        .dst_access_mask(dst_access)];
    // SAFETY: Caller is inside an active command buffer recording.
    unsafe {
        dev.cmd_pipeline_barrier(
            cb,
            src_stage,
            dst_stage,
            vk::DependencyFlags::empty(),
            &mb,
            &[],
            &[],
        );
    }
}

#[allow(clippy::too_many_arguments)]
pub fn cmd_img_barrier(
    dev: &ash::Device,
    cb: vk::CommandBuffer,
    image: vk::Image,
    aspect: vk::ImageAspectFlags,
    old_layout: vk::ImageLayout,
    new_layout: vk::ImageLayout,
    src_stage: vk::PipelineStageFlags,
    dst_stage: vk::PipelineStageFlags,
    src_access: vk::AccessFlags,
    dst_access: vk::AccessFlags,
    base_mip: u32,
    mip_count: u32,
    base_layer: u32,
    layer_count: u32,
) {
    let ib = [vk::ImageMemoryBarrier::default()
        .old_layout(old_layout)
        .new_layout(new_layout)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .image(image)
        .subresource_range(vk::ImageSubresourceRange {
            aspect_mask: aspect,
            base_mip_level: base_mip,
            level_count: mip_count,
            base_array_layer: base_layer,
            layer_count,
        })
        .src_access_mask(src_access)
        .dst_access_mask(dst_access)];
    // SAFETY: Caller is inside an active command buffer recording.
    unsafe {
        dev.cmd_pipeline_barrier(
            cb,
            src_stage,
            dst_stage,
            vk::DependencyFlags::empty(),
            &[],
            &[],
            &ib,
        );
    }
}

pub fn build_compute_pipeline(
    ctx: &VkContext,
    spv: &[u32],
    bindings: &[(u32, vk::DescriptorType)],
    push_const_size: u32,
    spec_info: Option<&vk::SpecializationInfo>,
    cache: vk::PipelineCache,
) -> Result<ComputePipe, String> {
    let shader = ctx.create_shader_module(spv)?;
    let desc_layout = if bindings.is_empty() {
        vk::DescriptorSetLayout::null()
    } else {
        let dsl_bindings: Vec<vk::DescriptorSetLayoutBinding> = bindings
            .iter()
            .map(|&(binding, ty)| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(binding)
                    .descriptor_type(ty)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE)
            })
            .collect();
        let dsl_ci = vk::DescriptorSetLayoutCreateInfo::default().bindings(&dsl_bindings);
        match unsafe { ctx.device.create_descriptor_set_layout(&dsl_ci, None) } {
            Ok(l) => l,
            Err(e) => {
                unsafe { ctx.device.destroy_shader_module(shader, None) };
                return Err(format!("vkCreateDescriptorSetLayout failed: {e}"));
            }
        }
    };

    let set_layouts = if desc_layout == vk::DescriptorSetLayout::null() {
        Vec::new()
    } else {
        vec![desc_layout]
    };
    let push_ranges = if push_const_size > 0 {
        vec![vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .offset(0)
            .size(push_const_size)]
    } else {
        Vec::new()
    };
    let pl_ci = vk::PipelineLayoutCreateInfo::default()
        .set_layouts(&set_layouts)
        .push_constant_ranges(&push_ranges);
    let pipe_layout = match unsafe { ctx.device.create_pipeline_layout(&pl_ci, None) } {
        Ok(l) => l,
        Err(e) => {
            unsafe {
                if desc_layout != vk::DescriptorSetLayout::null() {
                    ctx.device.destroy_descriptor_set_layout(desc_layout, None);
                }
                ctx.device.destroy_shader_module(shader, None);
            }
            return Err(format!("vkCreatePipelineLayout(compute) failed: {e}"));
        }
    };

    let entry_name = CString::new("main").expect("valid cstr");
    let mut stage = vk::PipelineShaderStageCreateInfo::default()
        .stage(vk::ShaderStageFlags::COMPUTE)
        .module(shader)
        .name(&entry_name);
    if let Some(si) = spec_info {
        stage = stage.specialization_info(si);
    }
    let cp_ci = [vk::ComputePipelineCreateInfo::default()
        .stage(stage)
        .layout(pipe_layout)];
    // SAFETY: Valid shader, layout, and create info.
    let pipe_res = unsafe { ctx.device.create_compute_pipelines(cache, &cp_ci, None) };
    unsafe { ctx.device.destroy_shader_module(shader, None) };
    let pipeline = match pipe_res {
        Ok(pipes) => pipes[0],
        Err((_, e)) => {
            unsafe {
                ctx.device.destroy_pipeline_layout(pipe_layout, None);
                if desc_layout != vk::DescriptorSetLayout::null() {
                    ctx.device.destroy_descriptor_set_layout(desc_layout, None);
                }
            }
            return Err(format!("vkCreateComputePipelines failed: {e}"));
        }
    };

    Ok(ComputePipe {
        desc_layout,
        pipe_layout,
        pipeline,
    })
}

/// Flexible graphics pipeline builder configuration for format, blend, rasterizer, depth/stencil,
/// MSAA, vertex input, and MRT tests.
pub struct GfxPipeCfg<'a> {
    pub vert_spv: &'a [u32],
    pub frag_spv: &'a [u32],
    pub render_pass: vk::RenderPass,
    pub set_layouts: &'a [vk::DescriptorSetLayout],
    pub push_const_size: u32,
    pub vertex_bindings: &'a [vk::VertexInputBindingDescription],
    pub vertex_attrs: &'a [vk::VertexInputAttributeDescription],
    pub topology: vk::PrimitiveTopology,
    pub cull_mode: vk::CullModeFlags,
    pub front_face: vk::FrontFace,
    pub depth_bias: Option<(f32, f32)>,
    pub samples: vk::SampleCountFlags,
    pub depth_stencil: vk::PipelineDepthStencilStateCreateInfo<'a>,
    pub blend_attachments: Vec<vk::PipelineColorBlendAttachmentState>,
}

impl<'a> GfxPipeCfg<'a> {
    pub fn simple(
        vert_spv: &'a [u32],
        frag_spv: &'a [u32],
        render_pass: vk::RenderPass,
    ) -> Self {
        Self {
            vert_spv,
            frag_spv,
            render_pass,
            set_layouts: &[],
            push_const_size: 48,
            vertex_bindings: &[],
            vertex_attrs: &[],
            topology: vk::PrimitiveTopology::TRIANGLE_LIST,
            cull_mode: vk::CullModeFlags::NONE,
            front_face: vk::FrontFace::COUNTER_CLOCKWISE,
            depth_bias: None,
            samples: vk::SampleCountFlags::TYPE_1,
            depth_stencil: vk::PipelineDepthStencilStateCreateInfo::default(),
            blend_attachments: vec![vk::PipelineColorBlendAttachmentState::default()
                .color_write_mask(vk::ColorComponentFlags::RGBA)
                .blend_enable(false)],
        }
    }
}

pub fn build_graphics_pipeline(
    ctx: &VkContext,
    cfg: &GfxPipeCfg<'_>,
) -> Result<(vk::PipelineLayout, vk::Pipeline), String> {
    let vert_mod = ctx.create_shader_module(cfg.vert_spv)?;
    let frag_mod = match ctx.create_shader_module(cfg.frag_spv) {
        Ok(m) => m,
        Err(e) => {
            unsafe { ctx.device.destroy_shader_module(vert_mod, None) };
            return Err(e);
        }
    };

    let push_ranges = if cfg.push_const_size > 0 {
        vec![vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT)
            .offset(0)
            .size(cfg.push_const_size)]
    } else {
        Vec::new()
    };
    let pl_ci = vk::PipelineLayoutCreateInfo::default()
        .set_layouts(cfg.set_layouts)
        .push_constant_ranges(&push_ranges);
    let layout = match unsafe { ctx.device.create_pipeline_layout(&pl_ci, None) } {
        Ok(l) => l,
        Err(e) => {
            unsafe {
                ctx.device.destroy_shader_module(frag_mod, None);
                ctx.device.destroy_shader_module(vert_mod, None);
            }
            return Err(format!("vkCreatePipelineLayout(gfx) failed: {e}"));
        }
    };

    let entry_name = CString::new("main").expect("valid cstr");
    let stages = [
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::VERTEX)
            .module(vert_mod)
            .name(&entry_name),
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::FRAGMENT)
            .module(frag_mod)
            .name(&entry_name),
    ];
    let vertex_input = vk::PipelineVertexInputStateCreateInfo::default()
        .vertex_binding_descriptions(cfg.vertex_bindings)
        .vertex_attribute_descriptions(cfg.vertex_attrs);
    let input_assembly =
        vk::PipelineInputAssemblyStateCreateInfo::default().topology(cfg.topology);
    let viewport_state = vk::PipelineViewportStateCreateInfo::default()
        .viewport_count(1)
        .scissor_count(1);
    let mut rasterizer = vk::PipelineRasterizationStateCreateInfo::default()
        .polygon_mode(vk::PolygonMode::FILL)
        .cull_mode(cfg.cull_mode)
        .front_face(cfg.front_face)
        .line_width(1.0);
    if let Some((constant, slope)) = cfg.depth_bias {
        rasterizer = rasterizer
            .depth_bias_enable(true)
            .depth_bias_constant_factor(constant)
            .depth_bias_slope_factor(slope);
    }
    let multisampling =
        vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(cfg.samples);
    let color_blending =
        vk::PipelineColorBlendStateCreateInfo::default().attachments(&cfg.blend_attachments);
    let dyn_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
    let dynamic_state =
        vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyn_states);

    let gp_ci = [vk::GraphicsPipelineCreateInfo::default()
        .stages(&stages)
        .vertex_input_state(&vertex_input)
        .input_assembly_state(&input_assembly)
        .viewport_state(&viewport_state)
        .rasterization_state(&rasterizer)
        .multisample_state(&multisampling)
        .depth_stencil_state(&cfg.depth_stencil)
        .color_blend_state(&color_blending)
        .dynamic_state(&dynamic_state)
        .layout(layout)
        .render_pass(cfg.render_pass)
        .subpass(0)];

    // SAFETY: All pipeline state structs and shader modules are valid.
    let res =
        unsafe { ctx.device.create_graphics_pipelines(vk::PipelineCache::null(), &gp_ci, None) };
    unsafe {
        ctx.device.destroy_shader_module(frag_mod, None);
        ctx.device.destroy_shader_module(vert_mod, None);
    }
    match res {
        Ok(pipes) => Ok((layout, pipes[0])),
        Err((_, e)) => {
            unsafe { ctx.device.destroy_pipeline_layout(layout, None) };
            Err(format!("vkCreateGraphicsPipelines failed: {e}"))
        }
    }
}

/// Helper to push viewport+scissor covering `(0, 0, w, h)` cleanly.
pub fn cmd_set_full_vp_scissor(dev: &ash::Device, cb: vk::CommandBuffer, w: u32, h: u32) {
    let vp = [vk::Viewport {
        x: 0.0,
        y: 0.0,
        width: w as f32,
        height: h as f32,
        min_depth: 0.0,
        max_depth: 1.0,
    }];
    let sc = [vk::Rect2D {
        offset: vk::Offset2D { x: 0, y: 0 },
        extent: vk::Extent2D {
            width: w,
            height: h,
        },
    }];
    // SAFETY: Inside active command buffer recording.
    unsafe {
        dev.cmd_set_viewport(cb, 0, &vp);
        dev.cmd_set_scissor(cb, 0, &sc);
    }
}
