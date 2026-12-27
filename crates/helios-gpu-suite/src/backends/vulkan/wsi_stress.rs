//! Vulkan Device Info, WSI Swapchain & Stress tests (16 tests: `vk_device_info`, `vk_wsi_*`, `vk_stress_*`).

use crate::backends::vulkan::fixture::{
    build_compute_pipeline, build_graphics_pipeline, cmd_img_barrier, cmd_mem_barrier,
    cmd_set_full_vp_scissor, load_entry_and_instance, pick_physical_device, GfxPipeCfg, ImageSpec,
    VkContext, VkFixture, FENCE_TIMEOUT_NS, ONE_MIB,
};
use crate::backends::vulkan::spirv;
use crate::backends::vulkan::sync_ordering::FixtureCaseFn;
use crate::backends::CaseOutcome;
use crate::crc::{crc32, crc32_u32, inspect_packed_frame, verify_frame_change, verify_non_blank};
use crate::report::{compute_frame_stats, SuiteConfig, TestMetrics};
use crate::watchdog::WatchdogHandle;
use ash::vk;
use parking_lot::Mutex;
use std::ffi::{CStr, CString};
use std::slice;
use std::time::Instant;

pub type StandaloneCaseFn = fn(&SuiteConfig, &WatchdogHandle) -> CaseOutcome;

/// Standalone tests that manage their own `VkInstance`/`VkDevice` (device info, WSI, device lifecycle).
pub const STANDALONE_CASES: &[(&str, StandaloneCaseFn)] = &[
    ("vk_device_info", test_vk_device_info),
    ("vk_wsi_surface_capabilities", test_wsi_surface_capabilities),
    ("vk_wsi_swapchain_present", test_wsi_swapchain_present),
    ("vk_wsi_swapchain_resize_matrix", test_wsi_swapchain_resize_matrix),
    ("vk_wsi_present_mode_fifo", test_wsi_present_mode_fifo),
    ("vk_wsi_present_mode_mailbox", test_wsi_present_mode_mailbox),
    ("vk_wsi_present_mode_immediate", test_wsi_present_mode_immediate),
    ("vk_wsi_old_swapchain_recreate_10x", test_wsi_old_swapchain_recreate_10x),
    ("vk_wsi_sequential_swapchain_5x", test_wsi_sequential_swapchain_5x),
    ("vk_wsi_present_id_wait_pacing", test_wsi_present_id_wait_pacing),
    ("vk_wsi_direct_cursor_forwarding", test_wsi_direct_cursor_forwarding),
    ("vk_stress_device_lifecycle_5x", test_stress_device_lifecycle_5x),
];

/// Stress tests that run on the shared `VkFixture`.
pub const FIXTURE_STRESS_CASES: &[(&str, FixtureCaseFn)] = &[
    ("vk_stress_rapid_submit_burst_200", test_stress_rapid_submit_burst_200),
    ("vk_stress_4thread_desc_and_alloc", test_stress_4thread_desc_and_alloc),
    ("vk_stress_vram_pressure_cycles", test_stress_vram_pressure_cycles),
    ("vk_stress_pipeline_recreate_50x", test_stress_pipeline_recreate_50x),
    ("vk_stress_mixed_gfx_compute_transfer_50", test_stress_mixed_gfx_compute_transfer_50),
];

fn finish_fix(fix: &VkFixture, res: Result<TestMetrics, String>) -> CaseOutcome {
    match res {
        Ok(m) => CaseOutcome::Pass(m),
        Err(error) => CaseOutcome::Fail {
            error,
            metrics: fix.metrics(""),
        },
    }
}

// ---------------------------------------------------------------------------
// 1. vk_device_info
// ---------------------------------------------------------------------------

fn test_vk_device_info(_cfg: &SuiteConfig, wd: &WatchdogHandle) -> CaseOutcome {
    let (_entry, instance, _exts) = match load_entry_and_instance(&[], wd) {
        Ok(v) => v,
        Err(e) => {
            return CaseOutcome::Fail {
                error: e,
                metrics: TestMetrics::default(),
            };
        }
    };

    let res = pick_physical_device(&instance, wd);
    // SAFETY: No child handles created in `vk_device_info`.
    unsafe { instance.destroy_instance(None) };

    let info = match res {
        Ok(i) => i,
        Err(e) => {
            return CaseOutcome::Fail {
                error: e,
                metrics: TestMetrics::default(),
            };
        }
    };

    let api_maj = vk::api_version_major(info.api_version);
    let api_min = vk::api_version_minor(info.api_version);
    let api_pat = vk::api_version_patch(info.api_version);
    let notes = format!(
        "{} | vk {}.{}.{} | VRAM {:.0} MiB | qf={} heaps={} | timeline={} bda={}",
        info.name,
        api_maj,
        api_min,
        api_pat,
        info.vram_mb,
        info.queue_family_count,
        info.memory_heap_count,
        info.timeline_semaphore,
        info.buffer_device_address,
    );
    let metrics = TestMetrics {
        vram_mb: Some(info.vram_mb),
        notes,
        ..Default::default()
    };

    if info.device_type == vk::PhysicalDeviceType::CPU {
        return CaseOutcome::Fail {
            error: format!(
                "software/CPU Vulkan device selected ('{}'); expected Helios / hardware GPU",
                info.name
            ),
            metrics,
        };
    }
    if info.vram_mb <= 0.0 {
        return CaseOutcome::Fail {
            error: format!("device '{}' reported 0 MiB DEVICE_LOCAL VRAM", info.name),
            metrics,
        };
    }
    if !info.timeline_semaphore {
        return CaseOutcome::Fail {
            error: format!("device '{}' missing Vulkan 1.2 timelineSemaphore", info.name),
            metrics,
        };
    }
    if !info.buffer_device_address {
        return CaseOutcome::Fail {
            error: format!("device '{}' missing Vulkan 1.2 bufferDeviceAddress", info.name),
            metrics,
        };
    }

    wd.beat("done", 0);
    CaseOutcome::Pass(metrics)
}

// ---------------------------------------------------------------------------
// Shared WSI Harness
// ---------------------------------------------------------------------------

struct SwapchainState {
    swapchain: vk::SwapchainKHR,
    extent: vk::Extent2D,
    _format: vk::Format,
    present_mode: vk::PresentModeKHR,
    supports_transfer_src: bool,
    images: Vec<vk::Image>,
    views: Vec<vk::ImageView>,
    framebuffers: Vec<vk::Framebuffer>,
    present_id_seq: u64,
}

impl SwapchainState {
    #[allow(clippy::too_many_arguments)]
    fn create(
        ctx: &VkContext,
        surface_loader: &ash::khr::surface::Instance,
        swapchain_loader: &ash::khr::swapchain::Device,
        surface: vk::SurfaceKHR,
        render_pass: vk::RenderPass,
        req_w: u32,
        req_h: u32,
        forced_present_mode: Option<vk::PresentModeKHR>,
        old_swapchain: vk::SwapchainKHR,
    ) -> Result<Self, String> {
        let caps = unsafe {
            surface_loader.get_physical_device_surface_capabilities(ctx.info.phys, surface)
        }
        .map_err(|e| format!("vkGetPhysicalDeviceSurfaceCapabilitiesKHR: {e}"))?;
        let formats =
            unsafe { surface_loader.get_physical_device_surface_formats(ctx.info.phys, surface) }
                .map_err(|e| format!("vkGetPhysicalDeviceSurfaceFormatsKHR: {e}"))?;
        let modes = unsafe {
            surface_loader.get_physical_device_surface_present_modes(ctx.info.phys, surface)
        }
        .map_err(|e| format!("vkGetPhysicalDeviceSurfacePresentModesKHR: {e}"))?;

        let chosen_fmt = pick_surface_format(&formats)?;
        let present_mode = if let Some(forced) = forced_present_mode {
            if !modes.contains(&forced) {
                return Err(format!("present mode {} not supported", vk_present_mode_name(forced)));
            }
            forced
        } else {
            [
                vk::PresentModeKHR::MAILBOX,
                vk::PresentModeKHR::IMMEDIATE,
                vk::PresentModeKHR::FIFO,
            ]
            .into_iter()
            .find(|m| modes.contains(m))
            .unwrap_or(vk::PresentModeKHR::FIFO)
        };

        let extent = if caps.current_extent.width != u32::MAX
            && caps.current_extent.width > 0
            && caps.current_extent.height > 0
        {
            caps.current_extent
        } else {
            vk::Extent2D {
                width: req_w.clamp(caps.min_image_extent.width, caps.max_image_extent.width),
                height: req_h.clamp(caps.min_image_extent.height, caps.max_image_extent.height),
            }
        };

        let max_img = if caps.max_image_count == 0 {
            8
        } else {
            caps.max_image_count
        };
        let min_image_count = 3u32.clamp(caps.min_image_count, max_img);

        let supports_transfer_src = caps
            .supported_usage_flags
            .contains(vk::ImageUsageFlags::TRANSFER_SRC);
        let mut usage = vk::ImageUsageFlags::COLOR_ATTACHMENT;
        if supports_transfer_src {
            usage |= vk::ImageUsageFlags::TRANSFER_SRC;
        }
        let composite_alpha = if caps
            .supported_composite_alpha
            .contains(vk::CompositeAlphaFlagsKHR::OPAQUE)
        {
            vk::CompositeAlphaFlagsKHR::OPAQUE
        } else {
            vk::CompositeAlphaFlagsKHR::INHERIT
        };

        let sci = vk::SwapchainCreateInfoKHR::default()
            .surface(surface)
            .min_image_count(min_image_count)
            .image_format(chosen_fmt.format)
            .image_color_space(chosen_fmt.color_space)
            .image_extent(extent)
            .image_array_layers(1)
            .image_usage(usage)
            .image_sharing_mode(vk::SharingMode::EXCLUSIVE)
            .pre_transform(caps.current_transform)
            .composite_alpha(composite_alpha)
            .present_mode(present_mode)
            .clipped(true)
            .old_swapchain(old_swapchain);

        let swapchain = unsafe { swapchain_loader.create_swapchain(&sci, None) }
            .map_err(|e| format!("vkCreateSwapchainKHR({}x{}): {e}", extent.width, extent.height))?;
        let images = match unsafe { swapchain_loader.get_swapchain_images(swapchain) } {
            Ok(v) if !v.is_empty() => v,
            Ok(_) => {
                unsafe { swapchain_loader.destroy_swapchain(swapchain, None) };
                return Err("vkGetSwapchainImagesKHR returned 0 images".into());
            }
            Err(e) => {
                unsafe { swapchain_loader.destroy_swapchain(swapchain, None) };
                return Err(format!("vkGetSwapchainImagesKHR: {e}"));
            }
        };

        let mut views = Vec::with_capacity(images.len());
        let mut framebuffers = Vec::with_capacity(images.len());
        for &img in &images {
            let iv_ci = vk::ImageViewCreateInfo::default()
                .image(img)
                .view_type(vk::ImageViewType::TYPE_2D)
                .format(chosen_fmt.format)
                .subresource_range(vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
                });
            let view = match unsafe { ctx.device.create_image_view(&iv_ci, None) } {
                Ok(v) => v,
                Err(e) => {
                    for fb in framebuffers {
                        unsafe { ctx.device.destroy_framebuffer(fb, None) };
                    }
                    for v in views {
                        unsafe { ctx.device.destroy_image_view(v, None) };
                    }
                    unsafe { swapchain_loader.destroy_swapchain(swapchain, None) };
                    return Err(format!("create_image_view: {e}"));
                }
            };
            views.push(view);
            let att = [view];
            let fb_ci = vk::FramebufferCreateInfo::default()
                .render_pass(render_pass)
                .attachments(&att)
                .width(extent.width)
                .height(extent.height)
                .layers(1);
            let fb = match unsafe { ctx.device.create_framebuffer(&fb_ci, None) } {
                Ok(f) => f,
                Err(e) => {
                    for f in framebuffers {
                        unsafe { ctx.device.destroy_framebuffer(f, None) };
                    }
                    for v in views {
                        unsafe { ctx.device.destroy_image_view(v, None) };
                    }
                    unsafe { swapchain_loader.destroy_swapchain(swapchain, None) };
                    return Err(format!("create_framebuffer: {e}"));
                }
            };
            framebuffers.push(fb);
        }

        Ok(Self {
            swapchain,
            extent,
            _format: chosen_fmt.format,
            present_mode,
            supports_transfer_src,
            images,
            views,
            framebuffers,
            present_id_seq: 0,
        })
    }

    fn destroy(self, ctx: &VkContext, swapchain_loader: &ash::khr::swapchain::Device) {
        unsafe {
            for fb in self.framebuffers {
                ctx.device.destroy_framebuffer(fb, None);
            }
            for v in self.views {
                ctx.device.destroy_image_view(v, None);
            }
            swapchain_loader.destroy_swapchain(self.swapchain, None);
        }
    }
}

fn pick_surface_format(formats: &[vk::SurfaceFormatKHR]) -> Result<vk::SurfaceFormatKHR, String> {
    formats
        .iter()
        .copied()
        .find(|f| {
            f.format == vk::Format::B8G8R8A8_UNORM
                && f.color_space == vk::ColorSpaceKHR::SRGB_NONLINEAR
        })
        .or_else(|| formats.iter().copied().find(|f| f.format == vk::Format::B8G8R8A8_UNORM))
        .or_else(|| formats.iter().copied().find(|f| f.format == vk::Format::B8G8R8A8_SRGB))
        .or_else(|| formats.first().copied())
        .ok_or_else(|| "surface reported zero supported formats".to_string())
}

fn vk_present_mode_name(mode: vk::PresentModeKHR) -> &'static str {
    match mode {
        vk::PresentModeKHR::IMMEDIATE => "IMMEDIATE",
        vk::PresentModeKHR::MAILBOX => "MAILBOX",
        vk::PresentModeKHR::FIFO => "FIFO",
        vk::PresentModeKHR::FIFO_RELAXED => "FIFO_RELAXED",
        _ => "OTHER",
    }
}

fn create_wsi_context(
    enable_present_wait: bool,
    wd: &WatchdogHandle,
) -> Result<(VkContext, Vec<String>), CaseOutcome> {
    #[cfg(windows)]
    let inst_exts: &[&CStr] = &[ash::khr::surface::NAME, ash::khr::win32_surface::NAME];
    #[cfg(target_os = "linux")]
    let inst_exts: &[&CStr] = &[
        ash::khr::surface::NAME,
        ash::khr::xlib_surface::NAME,
        ash::ext::headless_surface::NAME,
    ];
    #[cfg(not(any(windows, target_os = "linux")))]
    let inst_exts: &[&CStr] = &[ash::khr::surface::NAME, ash::ext::headless_surface::NAME];

    let req_dev_exts: &[&CStr] = &[ash::khr::swapchain::NAME];
    let opt_dev_exts: &[&CStr] = &[ash::khr::present_id::NAME, ash::khr::present_wait::NAME];

    let (ctx, enabled_inst_exts) =
        match VkContext::new(inst_exts, req_dev_exts, opt_dev_exts, enable_present_wait, wd) {
            Ok(c) => c,
            Err(e) => {
                return Err(CaseOutcome::Fail {
                    error: e,
                    metrics: TestMetrics::default(),
                });
            }
        };

    #[cfg(windows)]
    let surface_ext_ok = enabled_inst_exts.iter().any(|e| e == "VK_KHR_win32_surface");
    #[cfg(target_os = "linux")]
    let surface_ext_ok = enabled_inst_exts.iter().any(|e| e == "VK_KHR_surface")
        && enabled_inst_exts
            .iter()
            .any(|e| e == "VK_KHR_xlib_surface" || e == "VK_EXT_headless_surface");
    #[cfg(not(any(windows, target_os = "linux")))]
    let surface_ext_ok = enabled_inst_exts
        .iter()
        .any(|e| e == "VK_EXT_headless_surface");

    if !surface_ext_ok {
        #[cfg(not(windows))]
        {
            return Err(CaseOutcome::Skip(
                "neither VK_KHR_xlib_surface nor VK_EXT_headless_surface advertised on this Vulkan driver"
                    .to_string(),
            ));
        }
        #[cfg(windows)]
        {
            return Err(CaseOutcome::Fail {
                error: "VK_KHR_win32_surface instance extension not advertised".to_string(),
                metrics: TestMetrics {
                    vram_mb: Some(ctx.info.vram_mb),
                    ..Default::default()
                },
            });
        }
    }
    Ok((ctx, enabled_inst_exts))
}

fn create_wsi_render_pass(ctx: &VkContext, format: vk::Format) -> Result<vk::RenderPass, String> {
    let attachments = [vk::AttachmentDescription::default()
        .format(format)
        .samples(vk::SampleCountFlags::TYPE_1)
        .load_op(vk::AttachmentLoadOp::CLEAR)
        .store_op(vk::AttachmentStoreOp::STORE)
        .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
        .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
        .initial_layout(vk::ImageLayout::UNDEFINED)
        .final_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)];
    let color_refs = [vk::AttachmentReference::default()
        .attachment(0)
        .layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)];
    let subpasses = [vk::SubpassDescription::default()
        .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
        .color_attachments(&color_refs)];
    let deps = [vk::SubpassDependency::default()
        .src_subpass(vk::SUBPASS_EXTERNAL)
        .dst_subpass(0)
        .src_stage_mask(vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT)
        .dst_stage_mask(vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT)
        .dst_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE)];
    let rp_ci = vk::RenderPassCreateInfo::default()
        .attachments(&attachments)
        .subpasses(&subpasses)
        .dependencies(&deps);
    unsafe { ctx.device.create_render_pass(&rp_ci, None) }
        .map_err(|e| format!("vkCreateRenderPass(WSI): {e}"))
}

fn create_wsi_pipeline(
    ctx: &VkContext,
    render_pass: vk::RenderPass,
) -> Result<(vk::PipelineLayout, vk::Pipeline), String> {
    let vert_mod = ctx.create_shader_module(spirv::FULLSCREEN_VERT_SPV)?;
    let frag_mod = match ctx.create_shader_module(spirv::ANIMATED_FRAG_SPV) {
        Ok(m) => m,
        Err(e) => {
            unsafe { ctx.device.destroy_shader_module(vert_mod, None) };
            return Err(e);
        }
    };
    let push_ranges = [vk::PushConstantRange::default()
        .stage_flags(vk::ShaderStageFlags::FRAGMENT)
        .offset(0)
        .size(16)];
    let layout = match unsafe {
        ctx.device
            .create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&push_ranges), None)
    } {
        Ok(l) => l,
        Err(e) => {
            unsafe {
                ctx.device.destroy_shader_module(frag_mod, None);
                ctx.device.destroy_shader_module(vert_mod, None);
            }
            return Err(format!("create_pipeline_layout(WSI): {e}"));
        }
    };
    let entry_name = CString::new("main").expect("valid cstr");
    let stages = [
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::VERTEX).module(vert_mod).name(&entry_name),
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::FRAGMENT).module(frag_mod).name(&entry_name),
    ];
    let vi = vk::PipelineVertexInputStateCreateInfo::default();
    let ia = vk::PipelineInputAssemblyStateCreateInfo::default()
        .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
    let vp = vk::PipelineViewportStateCreateInfo::default().viewport_count(1).scissor_count(1);
    let rs = vk::PipelineRasterizationStateCreateInfo::default()
        .polygon_mode(vk::PolygonMode::FILL)
        .cull_mode(vk::CullModeFlags::NONE)
        .front_face(vk::FrontFace::CLOCKWISE)
        .line_width(1.0);
    let ms = vk::PipelineMultisampleStateCreateInfo::default()
        .rasterization_samples(vk::SampleCountFlags::TYPE_1);
    let cba = [vk::PipelineColorBlendAttachmentState::default()
        .color_write_mask(vk::ColorComponentFlags::RGBA)
        .blend_enable(false)];
    let cb = vk::PipelineColorBlendStateCreateInfo::default().attachments(&cba);
    let ds = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
    let dyn_s = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&ds);
    let gp_ci = [vk::GraphicsPipelineCreateInfo::default()
        .stages(&stages)
        .vertex_input_state(&vi)
        .input_assembly_state(&ia)
        .viewport_state(&vp)
        .rasterization_state(&rs)
        .multisample_state(&ms)
        .color_blend_state(&cb)
        .dynamic_state(&dyn_s)
        .layout(layout)
        .render_pass(render_pass)
        .subpass(0)];
    let res = unsafe { ctx.device.create_graphics_pipelines(vk::PipelineCache::null(), &gp_ci, None) };
    unsafe {
        ctx.device.destroy_shader_module(frag_mod, None);
        ctx.device.destroy_shader_module(vert_mod, None);
    }
    match res {
        Ok(pipes) => Ok((layout, pipes[0])),
        Err((_, e)) => {
            unsafe { ctx.device.destroy_pipeline_layout(layout, None) };
            Err(format!("create_graphics_pipelines(WSI): {e}"))
        }
    }
}

#[cfg(target_os = "linux")]
mod linux_x11 {
    use std::ffi::{c_char, c_int, c_long, c_uint, c_ulong, c_void, CString};
    use std::ptr;
    use std::sync::OnceLock;

    const CW_OVERRIDE_REDIRECT: c_ulong = 1 << 9;

    #[repr(C)]
    struct XSetWindowAttributes {
        background_pixmap: c_ulong,
        background_pixel: c_ulong,
        border_pixmap: c_ulong,
        border_pixel: c_ulong,
        bit_gravity: c_int,
        win_gravity: c_int,
        backing_store: c_int,
        backing_planes: c_ulong,
        backing_pixel: c_ulong,
        save_under: c_int,
        event_mask: c_long,
        do_not_propagate_mask: c_long,
        override_redirect: c_int,
        colormap: c_ulong,
        cursor: c_ulong,
    }

    type FnXInitThreads = unsafe extern "C" fn() -> c_int;
    type FnXOpenDisplay = unsafe extern "C" fn(*const c_char) -> *mut c_void;
    type FnXCloseDisplay = unsafe extern "C" fn(*mut c_void) -> c_int;
    type FnXDefaultScreen = unsafe extern "C" fn(*mut c_void) -> c_int;
    type FnXRootWindow = unsafe extern "C" fn(*mut c_void, c_int) -> c_ulong;
    type FnXCreateSimpleWindow = unsafe extern "C" fn(
        *mut c_void,
        c_ulong,
        c_int,
        c_int,
        c_uint,
        c_uint,
        c_uint,
        c_ulong,
        c_ulong,
    ) -> c_ulong;
    type FnXChangeWindowAttributes =
        unsafe extern "C" fn(*mut c_void, c_ulong, c_ulong, *mut XSetWindowAttributes) -> c_int;
    type FnXStoreName = unsafe extern "C" fn(*mut c_void, c_ulong, *const c_char) -> c_int;
    type FnXMapWindow = unsafe extern "C" fn(*mut c_void, c_ulong) -> c_int;
    type FnXResizeWindow = unsafe extern "C" fn(*mut c_void, c_ulong, c_uint, c_uint) -> c_int;
    type FnXFlush = unsafe extern "C" fn(*mut c_void) -> c_int;
    type FnXSync = unsafe extern "C" fn(*mut c_void, c_int) -> c_int;
    type FnXPending = unsafe extern "C" fn(*mut c_void) -> c_int;
    type FnXNextEvent = unsafe extern "C" fn(*mut c_void, *mut c_void) -> c_int;
    type FnXDestroyWindow = unsafe extern "C" fn(*mut c_void, c_ulong) -> c_int;

    struct X11Lib {
        _lib: libloading::Library,
        x_open_display: FnXOpenDisplay,
        x_close_display: FnXCloseDisplay,
        x_default_screen: FnXDefaultScreen,
        x_root_window: FnXRootWindow,
        x_create_simple_window: FnXCreateSimpleWindow,
        x_change_window_attributes: Option<FnXChangeWindowAttributes>,
        x_store_name: Option<FnXStoreName>,
        x_map_window: FnXMapWindow,
        x_resize_window: FnXResizeWindow,
        x_flush: FnXFlush,
        x_sync: Option<FnXSync>,
        x_pending: Option<FnXPending>,
        x_next_event: Option<FnXNextEvent>,
        x_destroy_window: FnXDestroyWindow,
    }

    // SAFETY: Process-wide loaded shared object and immutable C function pointers.
    unsafe impl Send for X11Lib {}
    unsafe impl Sync for X11Lib {}

    static X11: OnceLock<Result<X11Lib, String>> = OnceLock::new();

    unsafe fn sym<T: Copy>(lib: &libloading::Library, name: &[u8]) -> Result<T, String> {
        let s: libloading::Symbol<'_, T> = unsafe { lib.get(name) }
            .map_err(|e| format!("missing X11 symbol {}: {e}", String::from_utf8_lossy(name)))?;
        Ok(*s)
    }

    unsafe fn try_sym<T: Copy>(lib: &libloading::Library, name: &[u8]) -> Option<T> {
        let s: libloading::Symbol<'_, T> = unsafe { lib.get(name) }.ok()?;
        Some(*s)
    }

    impl X11Lib {
        fn get() -> Result<&'static Self, String> {
            match X11.get_or_init(|| {
                let lib = unsafe {
                    libloading::Library::new("libX11.so.6")
                        .or_else(|_| libloading::Library::new("libX11.so"))
                }
                .map_err(|e| format!("failed to load libX11.so.6: {e}"))?;
                if let Some(init_threads) = unsafe { try_sym::<FnXInitThreads>(&lib, b"XInitThreads\0") } {
                    unsafe { init_threads(); }
                }
                Ok(Self {
                    x_open_display: unsafe { sym(&lib, b"XOpenDisplay\0")? },
                    x_close_display: unsafe { sym(&lib, b"XCloseDisplay\0")? },
                    x_default_screen: unsafe { sym(&lib, b"XDefaultScreen\0")? },
                    x_root_window: unsafe { sym(&lib, b"XRootWindow\0")? },
                    x_create_simple_window: unsafe { sym(&lib, b"XCreateSimpleWindow\0")? },
                    x_change_window_attributes: unsafe {
                        try_sym(&lib, b"XChangeWindowAttributes\0")
                    },
                    x_store_name: unsafe { try_sym(&lib, b"XStoreName\0") },
                    x_map_window: unsafe { sym(&lib, b"XMapWindow\0")? },
                    x_resize_window: unsafe { sym(&lib, b"XResizeWindow\0")? },
                    x_flush: unsafe { sym(&lib, b"XFlush\0")? },
                    x_sync: unsafe { try_sym(&lib, b"XSync\0") },
                    x_pending: unsafe { try_sym(&lib, b"XPending\0") },
                    x_next_event: unsafe { try_sym(&lib, b"XNextEvent\0") },
                    x_destroy_window: unsafe { sym(&lib, b"XDestroyWindow\0")? },
                    _lib: lib,
                })
            }) {
                Ok(l) => Ok(l),
                Err(e) => Err(e.clone()),
            }
        }
    }

    pub struct LinuxX11Window {
        x11: &'static X11Lib,
        dpy: *mut c_void,
        win: c_ulong,
    }

    impl LinuxX11Window {
        pub fn try_create(title: &str, w: u32, h: u32) -> Result<Self, String> {
            if std::env::var_os("DISPLAY").is_none_or(|v| v.is_empty()) {
                return Err("DISPLAY is unset".to_string());
            }
            let x11 = X11Lib::get()?;
            let dpy = unsafe { (x11.x_open_display)(ptr::null()) };
            if dpy.is_null() {
                return Err("XOpenDisplay(NULL) failed".to_string());
            }
            let screen = unsafe { (x11.x_default_screen)(dpy) };
            let root = unsafe { (x11.x_root_window)(dpy, screen) };
            let win = unsafe {
                (x11.x_create_simple_window)(
                    dpy,
                    root,
                    0,
                    0,
                    w.max(1) as c_uint,
                    h.max(1) as c_uint,
                    0,
                    0,
                    0,
                )
            };
            if win == 0 {
                unsafe { (x11.x_close_display)(dpy); }
                return Err("XCreateSimpleWindow failed".to_string());
            }
            if let Some(change_attrs) = x11.x_change_window_attributes {
                let mut attrs = XSetWindowAttributes {
                    background_pixmap: 0,
                    background_pixel: 0,
                    border_pixmap: 0,
                    border_pixel: 0,
                    bit_gravity: 0,
                    win_gravity: 0,
                    backing_store: 0,
                    backing_planes: 0,
                    backing_pixel: 0,
                    save_under: 0,
                    event_mask: 0,
                    do_not_propagate_mask: 0,
                    override_redirect: 1,
                    colormap: 0,
                    cursor: 0,
                };
                unsafe { change_attrs(dpy, win, CW_OVERRIDE_REDIRECT, &mut attrs); }
            }
            if let (Some(store_name), Ok(ctitle)) = (x11.x_store_name, CString::new(title)) {
                unsafe { store_name(dpy, win, ctitle.as_ptr()); }
            }
            unsafe {
                (x11.x_map_window)(dpy, win);
                if let Some(sync) = x11.x_sync {
                    sync(dpy, 0);
                } else {
                    (x11.x_flush)(dpy);
                }
            }
            Ok(Self { x11, dpy, win })
        }

        pub fn dpy(&self) -> *mut c_void {
            self.dpy
        }

        pub fn win(&self) -> c_ulong {
            self.win
        }

        pub fn pump(&mut self) {
            if let (Some(pending), Some(next_ev)) = (self.x11.x_pending, self.x11.x_next_event) {
                let mut ev = [0 as c_long; 24];
                let mut drained = 0u32;
                while drained < 256 && unsafe { pending(self.dpy) } > 0 {
                    unsafe { next_ev(self.dpy, ev.as_mut_ptr() as *mut c_void); }
                    drained += 1;
                }
            }
        }

        pub fn resize(&mut self, w: u32, h: u32) {
            unsafe {
                (self.x11.x_resize_window)(self.dpy, self.win, w.max(1) as c_uint, h.max(1) as c_uint);
                if let Some(sync) = self.x11.x_sync {
                    sync(self.dpy, 0);
                } else {
                    (self.x11.x_flush)(self.dpy);
                }
            }
        }
    }

    impl Drop for LinuxX11Window {
        fn drop(&mut self) {
            unsafe {
                if !self.dpy.is_null() {
                    if self.win != 0 {
                        (self.x11.x_destroy_window)(self.dpy, self.win);
                        self.win = 0;
                    }
                    (self.x11.x_flush)(self.dpy);
                    (self.x11.x_close_display)(self.dpy);
                    self.dpy = ptr::null_mut();
                }
            }
        }
    }
}

struct WsiSurfaceGuard {
    #[cfg(windows)]
    window: crate::win32_window::TestWindow,
    #[cfg(target_os = "linux")]
    x11_window: Option<linux_x11::LinuxX11Window>,
    surface: vk::SurfaceKHR,
    surface_loader: ash::khr::surface::Instance,
}

impl WsiSurfaceGuard {
    fn new(
        ctx: &VkContext,
        enabled_inst_exts: &[String],
        title: &str,
        w: u32,
        h: u32,
        fullscreen: bool,
    ) -> Result<Self, CaseOutcome> {
        let surface_loader = ash::khr::surface::Instance::new(ctx.entry, &ctx.instance);
        #[cfg(windows)]
        {
            let _ = enabled_inst_exts;
            let window = match crate::win32_window::TestWindow::new(title, w, h, fullscreen) {
                Ok(win) => win,
                Err(error) => {
                    return Err(CaseOutcome::Fail {
                        error,
                        metrics: TestMetrics {
                            vram_mb: Some(ctx.info.vram_mb),
                            ..Default::default()
                        },
                    });
                }
            };
            let win32_loader = ash::khr::win32_surface::Instance::new(ctx.entry, &ctx.instance);
            let ci = vk::Win32SurfaceCreateInfoKHR::default()
                .hinstance(window.hinstance() as vk::HINSTANCE)
                .hwnd(window.hwnd() as vk::HWND);
            let surface = match unsafe { win32_loader.create_win32_surface(&ci, None) } {
                Ok(s) => s,
                Err(e) => {
                    return Err(CaseOutcome::Fail {
                        error: format!("vkCreateWin32SurfaceKHR: {e}"),
                        metrics: TestMetrics {
                            vram_mb: Some(ctx.info.vram_mb),
                            ..Default::default()
                        },
                    });
                }
            };
            Ok(Self {
                window,
                surface,
                surface_loader,
            })
        }

        #[cfg(target_os = "linux")]
        {
            let _ = fullscreen;
            let has_xlib = enabled_inst_exts.iter().any(|e| e == "VK_KHR_xlib_surface");
            let has_headless = enabled_inst_exts.iter().any(|e| e == "VK_EXT_headless_surface");

            if has_xlib {
                if let Ok(xwin) = linux_x11::LinuxX11Window::try_create(title, w, h) {
                    let xlib_loader = ash::khr::xlib_surface::Instance::new(ctx.entry, &ctx.instance);
                    let ci = vk::XlibSurfaceCreateInfoKHR::default()
                        .dpy(xwin.dpy() as *mut vk::Display)
                        .window(xwin.win() as vk::Window);
                    match unsafe { xlib_loader.create_xlib_surface(&ci, None) } {
                        Ok(surface) => {
                            return Ok(Self {
                                x11_window: Some(xwin),
                                surface,
                                surface_loader,
                            });
                        }
                        Err(e) if !has_headless => {
                            return Err(CaseOutcome::Fail {
                                error: format!("vkCreateXlibSurfaceKHR: {e}"),
                                metrics: TestMetrics {
                                    vram_mb: Some(ctx.info.vram_mb),
                                    ..Default::default()
                                },
                            });
                        }
                        Err(_) => {
                            // Fall through to VK_EXT_headless_surface if available.
                        }
                    }
                }
            }

            if has_headless {
                let headless = ash::ext::headless_surface::Instance::new(ctx.entry, &ctx.instance);
                let ci = vk::HeadlessSurfaceCreateInfoEXT::default();
                let surface = match unsafe { headless.create_headless_surface(&ci, None) } {
                    Ok(s) => s,
                    Err(e) => {
                        return Err(CaseOutcome::Fail {
                            error: format!("vkCreateHeadlessSurfaceEXT: {e}"),
                            metrics: TestMetrics {
                                vram_mb: Some(ctx.info.vram_mb),
                                ..Default::default()
                            },
                        });
                    }
                };
                return Ok(Self {
                    x11_window: None,
                    surface,
                    surface_loader,
                });
            }

            Err(CaseOutcome::Skip(
                "Vulkan WSI on Linux requires DISPLAY+libX11 (VK_KHR_xlib_surface) or VK_EXT_headless_surface"
                    .to_string(),
            ))
        }

        #[cfg(not(any(windows, target_os = "linux")))]
        {
            let _ = (enabled_inst_exts, title, w, h, fullscreen);
            let headless = ash::ext::headless_surface::Instance::new(ctx.entry, &ctx.instance);
            let ci = vk::HeadlessSurfaceCreateInfoEXT::default();
            let surface = match unsafe { headless.create_headless_surface(&ci, None) } {
                Ok(s) => s,
                Err(e) => {
                    return Err(CaseOutcome::Fail {
                        error: format!("vkCreateHeadlessSurfaceEXT: {e}"),
                        metrics: TestMetrics {
                            vram_mb: Some(ctx.info.vram_mb),
                            ..Default::default()
                        },
                    });
                }
            };
            Ok(Self {
                surface,
                surface_loader,
            })
        }
    }

    fn pump(&mut self) -> Result<(), String> {
        #[cfg(windows)]
        {
            if !self.window.pump_messages() {
                return Err("Win32 window received WM_QUIT".into());
            }
        }
        #[cfg(target_os = "linux")]
        {
            if let Some(ref mut xwin) = self.x11_window {
                xwin.pump();
            }
        }
        Ok(())
    }

    fn resize_window(&mut self, w: u32, h: u32) -> Result<(), String> {
        #[cfg(windows)]
        {
            if !self.window.is_fullscreen() {
                self.window.resize(w, h)?;
            }
        }
        #[cfg(target_os = "linux")]
        {
            if let Some(ref mut xwin) = self.x11_window {
                xwin.resize(w, h);
            }
        }
        #[cfg(not(any(windows, target_os = "linux")))]
        let _ = (w, h);
        Ok(())
    }
}

impl Drop for WsiSurfaceGuard {
    fn drop(&mut self) {
        // SAFETY: `Drop::drop` runs before struct fields (`window` / `x11_window`) are dropped,
        // so `vkDestroySurfaceKHR` always executes before native window/display teardown.
        unsafe { self.surface_loader.destroy_surface(self.surface, None) };
    }
}

/// Render and present a single animated frame on `sc`, optionally returning a readback `FrameCheck`.
#[allow(clippy::too_many_arguments)]
fn render_and_present_frame(
    ctx: &VkContext,
    swapchain_loader: &ash::khr::swapchain::Device,
    present_wait_loader: Option<&ash::khr::present_wait::Device>,
    render_pass: vk::RenderPass,
    pipe_layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    sc: &mut SwapchainState,
    cb: vk::CommandBuffer,
    img_avail: vk::Semaphore,
    render_done: vk::Semaphore,
    in_flight: vk::Fence,
    frame_idx: u64,
    readback_buf: Option<&crate::backends::vulkan::fixture::OwnedBuffer>,
    wd: &WatchdogHandle,
) -> Result<Option<crate::crc::FrameCheck>, String> {
    let dev = &ctx.device;
    wd.beat("wsi_wait_fence", frame_idx);
    unsafe { dev.wait_for_fences(&[in_flight], true, FENCE_TIMEOUT_NS) }
        .map_err(|e| format!("wait_for_fences(frame={frame_idx}): {e}"))?;

    wd.beat("wsi_acquire", frame_idx);
    let image_index = match unsafe {
        swapchain_loader.acquire_next_image(sc.swapchain, FENCE_TIMEOUT_NS, img_avail, vk::Fence::null())
    } {
        Ok((idx, _)) => idx,
        Err(e) => return Err(format!("acquire_next_image(frame={frame_idx}): {e}")),
    };

    let do_rb = readback_buf.is_some_and(|rb| {
        sc.supports_transfer_src
            && rb.size >= u64::from(sc.extent.width) * u64::from(sc.extent.height) * 4
    });

    unsafe {
        dev.reset_fences(&[in_flight])
            .map_err(|e| format!("reset_fences: {e}"))?;
        dev.reset_command_buffer(cb, vk::CommandBufferResetFlags::empty())
            .map_err(|e| format!("reset_cb: {e}"))?;
        let begin = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        dev.begin_command_buffer(cb, &begin)
            .map_err(|e| format!("begin_cb: {e}"))?;

        let clear = [vk::ClearValue {
            color: vk::ClearColorValue { float32: [0.05, 0.08, 0.14, 1.0] },
        }];
        let rpb = vk::RenderPassBeginInfo::default()
            .render_pass(render_pass)
            .framebuffer(sc.framebuffers[image_index as usize])
            .render_area(vk::Rect2D {
                offset: vk::Offset2D { x: 0, y: 0 },
                extent: sc.extent,
            })
            .clear_values(&clear);
        dev.cmd_begin_render_pass(cb, &rpb, vk::SubpassContents::INLINE);
        dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, pipeline);
        cmd_set_full_vp_scissor(dev, cb, sc.extent.width, sc.extent.height);
        let pc: [u32; 4] = [frame_idx as u32, sc.extent.width, sc.extent.height, 0];
        dev.cmd_push_constants(
            cb, pipe_layout, vk::ShaderStageFlags::FRAGMENT, 0, bytemuck::cast_slice(&pc),
        );
        dev.cmd_draw(cb, 3, 1, 0, 0);
        dev.cmd_end_render_pass(cb);

        let img = sc.images[image_index as usize];
        if do_rb {
            if let Some(rb) = readback_buf {
                cmd_img_barrier(
                    dev, cb, img, vk::ImageAspectFlags::COLOR,
                    vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL, vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT, vk::PipelineStageFlags::TRANSFER,
                    vk::AccessFlags::COLOR_ATTACHMENT_WRITE, vk::AccessFlags::TRANSFER_READ,
                    0, 1, 0, 1,
                );
                let cp = [vk::BufferImageCopy::default()
                    .image_subresource(vk::ImageSubresourceLayers {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        mip_level: 0, base_array_layer: 0, layer_count: 1,
                    })
                    .image_extent(vk::Extent3D {
                        width: sc.extent.width, height: sc.extent.height, depth: 1,
                    })];
                dev.cmd_copy_image_to_buffer(
                    cb, img, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, rb.buffer, &cp,
                );
                cmd_img_barrier(
                    dev, cb, img, vk::ImageAspectFlags::COLOR,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL, vk::ImageLayout::PRESENT_SRC_KHR,
                    vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                    vk::AccessFlags::TRANSFER_READ, vk::AccessFlags::empty(),
                    0, 1, 0, 1,
                );
                cmd_mem_barrier(
                    dev, cb, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::HOST,
                    vk::AccessFlags::TRANSFER_WRITE, vk::AccessFlags::HOST_READ,
                );
            }
        } else {
            cmd_img_barrier(
                dev, cb, img, vk::ImageAspectFlags::COLOR,
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL, vk::ImageLayout::PRESENT_SRC_KHR,
                vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT, vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                vk::AccessFlags::COLOR_ATTACHMENT_WRITE, vk::AccessFlags::empty(),
                0, 1, 0, 1,
            );
        }
        dev.end_command_buffer(cb).map_err(|e| format!("end_cb: {e}"))?;

        wd.beat("wsi_submit", frame_idx);
        let ws = [vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT];
        let wsem = [img_avail];
        let ssem = [render_done];
        let cbs = [cb];
        let sub = [vk::SubmitInfo::default()
            .wait_semaphores(&wsem)
            .wait_dst_stage_mask(&ws)
            .command_buffers(&cbs)
            .signal_semaphores(&ssem)];
        dev.queue_submit(ctx.queue, &sub, in_flight)
            .map_err(|e| format!("queue_submit(frame={frame_idx}): {e}"))?;
    }

    let mut frame_check = None;
    if do_rb {
        if let Some(rb) = readback_buf {
            wd.beat("wsi_readback_wait", frame_idx);
            unsafe { dev.wait_for_fences(&[in_flight], true, FENCE_TIMEOUT_NS) }
                .map_err(|e| format!("wait_for_fences(rb frame={frame_idx}): {e}"))?;
            let byte_len = (sc.extent.width as usize) * (sc.extent.height as usize) * 4;
            let p = unsafe { dev.map_memory(rb.memory, 0, rb.size, vk::MemoryMapFlags::empty()) }
                .map_err(|e| format!("map_memory(rb): {e}"))?;
            let chk = {
                let px = unsafe { slice::from_raw_parts(p.cast::<u8>(), byte_len) };
                inspect_packed_frame(px, sc.extent.width, sc.extent.height)
            };
            unsafe { dev.unmap_memory(rb.memory) };
            verify_non_blank(&chk).map_err(|e| format!("frame {frame_idx} readback: {e}"))?;
            frame_check = Some(chk);
        }
    }

    wd.beat("wsi_present", frame_idx);
    sc.present_id_seq += 1;
    let cur_pid = sc.present_id_seq;
    let pids = [cur_pid];
    let mut pid_info = vk::PresentIdKHR::default().present_ids(&pids);
    let wsem = [render_done];
    let scs = [sc.swapchain];
    let idxs = [image_index];
    let mut pi = vk::PresentInfoKHR::default()
        .wait_semaphores(&wsem)
        .swapchains(&scs)
        .image_indices(&idxs);
    if present_wait_loader.is_some() {
        pi = pi.push_next(&mut pid_info);
    }
    match unsafe { swapchain_loader.queue_present(ctx.queue, &pi) } {
        Ok(_) | Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => {}
        Err(e) => return Err(format!("vkQueuePresentKHR(frame={frame_idx}): {e}")),
    }

    if let Some(pw) = present_wait_loader {
        if cur_pid > 1 {
            wd.beat("wsi_wait_present", frame_idx);
            if let Err(e) = unsafe { pw.wait_for_present(sc.swapchain, cur_pid - 1, FENCE_TIMEOUT_NS) } {
                if e != vk::Result::ERROR_OUT_OF_DATE_KHR {
                    return Err(format!("vkWaitForPresentKHR(id={}): {e}", cur_pid - 1));
                }
            }
        }
    }

    Ok(frame_check)
}

// ---------------------------------------------------------------------------
// 2. vk_wsi_surface_capabilities
// ---------------------------------------------------------------------------

fn test_wsi_surface_capabilities(cfg: &SuiteConfig, wd: &WatchdogHandle) -> CaseOutcome {
    let (ctx, enabled_exts) = match create_wsi_context(false, wd) {
        Ok(c) => c,
        Err(out) => return out,
    };
    let sg = match WsiSurfaceGuard::new(
        &ctx, &enabled_exts, "Helios WSI Caps", cfg.width.min(640), cfg.height.min(480), false,
    ) {
        Ok(s) => s,
        Err(out) => return out,
    };
    let res = (|| -> Result<CaseOutcome, String> {
        let supported = unsafe {
            sg.surface_loader.get_physical_device_surface_support(
                ctx.info.phys, ctx.info.queue_family_index, sg.surface,
            )
        }
        .map_err(|e| format!("surface_support: {e}"))?;
        if !supported {
            #[cfg(not(windows))]
            return Ok(CaseOutcome::Skip("headless surface presentation unsupported".into()));
            #[cfg(windows)]
            return Err("queue family does not support presentation to Win32 surface".into());
        }
        let caps = unsafe {
            sg.surface_loader.get_physical_device_surface_capabilities(ctx.info.phys, sg.surface)
        }
        .map_err(|e| format!("surface_caps: {e}"))?;
        let fmts = unsafe {
            sg.surface_loader.get_physical_device_surface_formats(ctx.info.phys, sg.surface)
        }
        .map_err(|e| format!("surface_formats: {e}"))?;
        let modes = unsafe {
            sg.surface_loader.get_physical_device_surface_present_modes(ctx.info.phys, sg.surface)
        }
        .map_err(|e| format!("surface_modes: {e}"))?;
        if fmts.is_empty() || !modes.contains(&vk::PresentModeKHR::FIFO) {
            return Err(format!("invalid surface query: {} formats, {} modes", fmts.len(), modes.len()));
        }
        Ok(CaseOutcome::Pass(TestMetrics {
            vram_mb: Some(ctx.info.vram_mb),
            notes: format!(
                "{} formats, {} modes, minImg={} maxExt={}x{}",
                fmts.len(), modes.len(), caps.min_image_count,
                caps.max_image_extent.width, caps.max_image_extent.height
            ),
            ..Default::default()
        }))
    })();
    drop(sg);
    match res {
        Ok(o) => o,
        Err(error) => CaseOutcome::Fail {
            error,
            metrics: TestMetrics { vram_mb: Some(ctx.info.vram_mb), ..Default::default() },
        },
    }
}

// ---------------------------------------------------------------------------
// 3. vk_wsi_swapchain_present
// ---------------------------------------------------------------------------

fn test_wsi_swapchain_present(cfg: &SuiteConfig, wd: &WatchdogHandle) -> CaseOutcome {
    let (ctx, enabled_exts) = match create_wsi_context(true, wd) {
        Ok(c) => c,
        Err(out) => return out,
    };
    let mut sg = match WsiSurfaceGuard::new(
        &ctx, &enabled_exts, "Helios GPU Suite - Vulkan WSI", cfg.width, cfg.height, cfg.fullscreen,
    ) {
        Ok(s) => s,
        Err(out) => return out,
    };
    let swapchain_loader = ash::khr::swapchain::Device::new(&ctx.instance, &ctx.device);
    let present_wait_loader = if ctx.present_wait_enabled {
        Some(ash::khr::present_wait::Device::new(&ctx.instance, &ctx.device))
    } else {
        None
    };

    let res = (|| -> Result<CaseOutcome, String> {
        let supported = unsafe {
            sg.surface_loader.get_physical_device_surface_support(
                ctx.info.phys, ctx.info.queue_family_index, sg.surface,
            )
        }
        .map_err(|e| format!("surface_support: {e}"))?;
        if !supported {
            #[cfg(not(windows))]
            return Ok(CaseOutcome::Skip("headless surface presentation unsupported".into()));
            #[cfg(windows)]
            return Err("Win32 surface presentation unsupported".into());
        }
        let fmts = unsafe {
            sg.surface_loader.get_physical_device_surface_formats(ctx.info.phys, sg.surface)
        }
        .map_err(|e| format!("surface_formats: {e}"))?;
        let chosen = pick_surface_format(&fmts)?;
        let rp = create_wsi_render_pass(&ctx, chosen.format)?;
        let (pipe_layout, pipe) = match create_wsi_pipeline(&ctx, rp) {
            Ok(p) => p,
            Err(e) => {
                unsafe { ctx.device.destroy_render_pass(rp, None) };
                return Err(e);
            }
        };
        let mut sc = match SwapchainState::create(
            &ctx, &sg.surface_loader, &swapchain_loader, sg.surface, rp,
            cfg.width, cfg.height, None, vk::SwapchainKHR::null(),
        ) {
            Ok(s) => s,
            Err(e) => {
                unsafe {
                    ctx.device.destroy_pipeline(pipe, None);
                    ctx.device.destroy_pipeline_layout(pipe_layout, None);
                    ctx.device.destroy_render_pass(rp, None);
                }
                return Err(e);
            }
        };

        const MAX_IN_FLIGHT: usize = 2;
        let cbs = ctx.alloc_cmd_buffers(MAX_IN_FLIGHT as u32)?;
        let mut img_avail = Vec::with_capacity(MAX_IN_FLIGHT);
        let mut render_done = Vec::with_capacity(MAX_IN_FLIGHT);
        let mut in_flight = Vec::with_capacity(MAX_IN_FLIGHT);
        for _ in 0..MAX_IN_FLIGHT {
            img_avail.push(ctx.create_binary_semaphore()?);
            render_done.push(ctx.create_binary_semaphore()?);
            in_flight.push(ctx.create_fence(true)?);
        }
        let rb_bytes = u64::from(sc.extent.width) * u64::from(sc.extent.height) * 4;
        let rb = if sc.supports_transfer_src {
            Some(ctx.create_buffer(
                rb_bytes.max(4),
                vk::BufferUsageFlags::TRANSFER_DST,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            )?)
        } else {
            None
        };

        let total_frames = u64::from(cfg.effective_frames(1000).max(2));
        let cap1 = 1u64;
        let cap10 = 10u64.min(total_frames - 1);
        let shrink_f = if cfg.stream_stress && total_frames >= 60 { Some(total_frames / 3) } else { None };
        let restore_f = if cfg.stream_stress && total_frames >= 60 { Some((total_frames * 2) / 3) } else { None };

        let loop_res = (|| -> Result<TestMetrics, String> {
            let mut times = Vec::with_capacity(total_frames as usize);
            let mut fc1 = None;
            let mut fc10 = None;
            let mut resizes = 0u32;

            for frame in 0..total_frames {
                let t0 = Instant::now();
                sg.pump()?;
                if Some(frame) == shrink_f {
                    sg.resize_window(1280, 720)?;
                    unsafe { ctx.device.device_wait_idle() }.map_err(|e| format!("wait_idle: {e}"))?;
                    let old = sc.swapchain;
                    let next = SwapchainState::create(
                        &ctx, &sg.surface_loader, &swapchain_loader, sg.surface, rp,
                        1280, 720, None, old,
                    )?;
                    let prev = std::mem::replace(&mut sc, next);
                    prev.destroy(&ctx, &swapchain_loader);
                    resizes += 1;
                } else if Some(frame) == restore_f {
                    sg.resize_window(cfg.width, cfg.height)?;
                    unsafe { ctx.device.device_wait_idle() }.map_err(|e| format!("wait_idle: {e}"))?;
                    let old = sc.swapchain;
                    let next = SwapchainState::create(
                        &ctx, &sg.surface_loader, &swapchain_loader, sg.surface, rp,
                        cfg.width, cfg.height, None, old,
                    )?;
                    let prev = std::mem::replace(&mut sc, next);
                    prev.destroy(&ctx, &swapchain_loader);
                    resizes += 1;
                }

                let slot = (frame as usize) % MAX_IN_FLIGHT;
                let want_rb = if frame == cap1 || frame == cap10 { rb.as_ref() } else { None };
                let chk = render_and_present_frame(
                    &ctx, &swapchain_loader, present_wait_loader.as_ref(),
                    rp, pipe_layout, pipe, &mut sc,
                    cbs[slot], img_avail[slot], render_done[slot], in_flight[slot],
                    frame, want_rb, wd,
                )?;
                if frame == cap1 {
                    fc1 = chk;
                } else if frame == cap10 {
                    fc10 = chk;
                }
                times.push(t0.elapsed().as_secs_f64() * 1000.0);
            }

            let (unique_frames, crc_opt, rb_note) = match (fc1, fc10) {
                (Some(a), Some(b)) => {
                    verify_frame_change(&a, &b, true)?;
                    (2, Some(b.crc32), format!("f1=0x{:08X} f10=0x{:08X}", a.crc32, b.crc32))
                }
                (Some(a), None) => (1, Some(a.crc32), format!("f1=0x{:08X}", a.crc32)),
                _ => (0, None, "no_transfer_src".into()),
            };
            let (fps, p50_ms, p99_ms) = compute_frame_stats(&times);
            Ok(TestMetrics {
                frames: total_frames,
                fps,
                p50_ms,
                p99_ms,
                crc32: crc_opt,
                unique_frames,
                vram_mb: Some(ctx.info.vram_mb),
                notes: format!(
                    "{}x{} {} | {rb_note} | resizes={resizes} pwait={}",
                    sc.extent.width, sc.extent.height, vk_present_mode_name(sc.present_mode),
                    ctx.present_wait_enabled
                ),
            })
        })();

        unsafe { let _ = ctx.device.device_wait_idle(); }
        if let Some(b) = rb {
            ctx.destroy_buffer(b);
        }
        for f in in_flight {
            unsafe { ctx.device.destroy_fence(f, None) };
        }
        for s in render_done {
            unsafe { ctx.device.destroy_semaphore(s, None) };
        }
        for s in img_avail {
            unsafe { ctx.device.destroy_semaphore(s, None) };
        }
        unsafe { ctx.device.free_command_buffers(ctx.cmd_pool, &cbs) };
        sc.destroy(&ctx, &swapchain_loader);
        unsafe {
            ctx.device.destroy_pipeline(pipe, None);
            ctx.device.destroy_pipeline_layout(pipe_layout, None);
            ctx.device.destroy_render_pass(rp, None);
        }
        loop_res.map(CaseOutcome::Pass)
    })();

    drop(sg);
    match res {
        Ok(o) => o,
        Err(error) => CaseOutcome::Fail {
            error,
            metrics: TestMetrics { vram_mb: Some(ctx.info.vram_mb), ..Default::default() },
        },
    }
}

// ---------------------------------------------------------------------------
// 4. vk_wsi_swapchain_resize_matrix
// ---------------------------------------------------------------------------

fn test_wsi_swapchain_resize_matrix(_cfg: &SuiteConfig, wd: &WatchdogHandle) -> CaseOutcome {
    let (ctx, enabled_exts) = match create_wsi_context(false, wd) {
        Ok(c) => c,
        Err(out) => return out,
    };
    let mut sg = match WsiSurfaceGuard::new(
        &ctx, &enabled_exts, "Helios WSI Resize Matrix", 640, 480, false,
    ) {
        Ok(s) => s,
        Err(out) => return out,
    };
    let swapchain_loader = ash::khr::swapchain::Device::new(&ctx.instance, &ctx.device);

    let res = (|| -> Result<CaseOutcome, String> {
        let supported = unsafe {
            sg.surface_loader.get_physical_device_surface_support(
                ctx.info.phys, ctx.info.queue_family_index, sg.surface,
            )
        }
        .map_err(|e| format!("surface_support: {e}"))?;
        if !supported {
            #[cfg(not(windows))]
            return Ok(CaseOutcome::Skip("headless surface presentation unsupported".into()));
            #[cfg(windows)]
            return Err("Win32 surface presentation unsupported".into());
        }
        let fmts = unsafe {
            sg.surface_loader.get_physical_device_surface_formats(ctx.info.phys, sg.surface)
        }
        .map_err(|e| format!("surface_formats: {e}"))?;
        let chosen = pick_surface_format(&fmts)?;
        let rp = create_wsi_render_pass(&ctx, chosen.format)?;
        let (pipe_layout, pipe) = create_wsi_pipeline(&ctx, rp)?;
        let cbs = ctx.alloc_cmd_buffers(1)?;
        let img_avail = ctx.create_binary_semaphore()?;
        let render_done = ctx.create_binary_semaphore()?;
        let fence = ctx.create_fence(true)?;

        let sizes: &[(u32, u32)] = &[
            (640, 480),
            (1280, 720),
            (1920, 1080),
            (2560, 1440),
            (1920, 1080),
        ];
        let mut sc_opt: Option<SwapchainState> = None;
        let mut actual_extents = Vec::new();
        let mut frame_seq = 0u64;
        let mut last_crc = None;

        let run = (|| -> Result<(), String> {
            for (step, &(tw, th)) in sizes.iter().enumerate() {
                wd.beat("wsi_resize_step", step as u64);
                sg.pump()?;
                sg.resize_window(tw, th)?;
                unsafe { ctx.device.device_wait_idle() }.map_err(|e| format!("wait_idle: {e}"))?;
                let old_handle = sc_opt.as_ref().map_or(vk::SwapchainKHR::null(), |s| s.swapchain);
                let next = SwapchainState::create(
                    &ctx, &sg.surface_loader, &swapchain_loader, sg.surface, rp,
                    tw, th, None, old_handle,
                )?;
                if let Some(prev) = sc_opt.replace(next) {
                    prev.destroy(&ctx, &swapchain_loader);
                }
                let sc = sc_opt.as_mut().unwrap();
                actual_extents.push(format!("{}x{}", sc.extent.width, sc.extent.height));
                // Render 3 frames at this resolution; readback verify on final resolution!
                let rb = if step + 1 == sizes.len() && sc.supports_transfer_src {
                    Some(ctx.create_buffer(
                        u64::from(sc.extent.width) * u64::from(sc.extent.height) * 4,
                        vk::BufferUsageFlags::TRANSFER_DST,
                        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
                    )?)
                } else {
                    None
                };
                for f in 0..3u64 {
                    sg.pump()?;
                    let use_rb = if f == 2 { rb.as_ref() } else { None };
                    let chk = render_and_present_frame(
                        &ctx, &swapchain_loader, None, rp, pipe_layout, pipe, sc,
                        cbs[0], img_avail, render_done, fence, frame_seq, use_rb, wd,
                    )?;
                    if let Some(c) = chk {
                        last_crc = Some(c.crc32);
                    }
                    frame_seq += 1;
                }
                if let Some(b) = rb {
                    ctx.destroy_buffer(b);
                }
            }
            Ok(())
        })();

        unsafe { let _ = ctx.device.device_wait_idle(); }
        if let Some(sc) = sc_opt {
            sc.destroy(&ctx, &swapchain_loader);
        }
        unsafe {
            ctx.device.destroy_fence(fence, None);
            ctx.device.destroy_semaphore(render_done, None);
            ctx.device.destroy_semaphore(img_avail, None);
            ctx.device.free_command_buffers(ctx.cmd_pool, &cbs);
            ctx.device.destroy_pipeline(pipe, None);
            ctx.device.destroy_pipeline_layout(pipe_layout, None);
            ctx.device.destroy_render_pass(rp, None);
        }
        run?;
        Ok(CaseOutcome::Pass(TestMetrics {
            frames: frame_seq,
            crc32: last_crc,
            vram_mb: Some(ctx.info.vram_mb),
            notes: format!("5-step resize matrix: {}", actual_extents.join("->")),
            ..Default::default()
        }))
    })();

    drop(sg);
    match res {
        Ok(o) => o,
        Err(error) => CaseOutcome::Fail {
            error,
            metrics: TestMetrics { vram_mb: Some(ctx.info.vram_mb), ..Default::default() },
        },
    }
}

// ---------------------------------------------------------------------------
// 5..7: Explicit Present Modes (FIFO, MAILBOX, IMMEDIATE)
// ---------------------------------------------------------------------------

fn run_present_mode_test(
    wd: &WatchdogHandle,
    mode: vk::PresentModeKHR,
) -> CaseOutcome {
    let (ctx, enabled_exts) = match create_wsi_context(false, wd) {
        Ok(c) => c,
        Err(out) => return out,
    };
    let mut sg = match WsiSurfaceGuard::new(
        &ctx, &enabled_exts, "Helios WSI PresentMode", 640, 480, false,
    ) {
        Ok(s) => s,
        Err(out) => return out,
    };
    let swapchain_loader = ash::khr::swapchain::Device::new(&ctx.instance, &ctx.device);

    let res = (|| -> Result<CaseOutcome, String> {
        let supported = unsafe {
            sg.surface_loader.get_physical_device_surface_support(
                ctx.info.phys, ctx.info.queue_family_index, sg.surface,
            )
        }
        .map_err(|e| format!("surface_support: {e}"))?;
        if !supported {
            #[cfg(not(windows))]
            return Ok(CaseOutcome::Skip("headless surface presentation unsupported".into()));
            #[cfg(windows)]
            return Err("Win32 surface presentation unsupported".into());
        }
        let modes = unsafe {
            sg.surface_loader.get_physical_device_surface_present_modes(ctx.info.phys, sg.surface)
        }
        .map_err(|e| format!("present_modes: {e}"))?;
        if !modes.contains(&mode) {
            let avail: Vec<&str> = modes.iter().map(|&m| vk_present_mode_name(m)).collect();
            return Ok(CaseOutcome::Skip(format!(
                "PresentMode::{} not advertised (available: {avail:?})",
                vk_present_mode_name(mode)
            )));
        }
        let fmts = unsafe {
            sg.surface_loader.get_physical_device_surface_formats(ctx.info.phys, sg.surface)
        }
        .map_err(|e| format!("surface_formats: {e}"))?;
        let chosen = pick_surface_format(&fmts)?;
        let rp = create_wsi_render_pass(&ctx, chosen.format)?;
        let (pipe_layout, pipe) = create_wsi_pipeline(&ctx, rp)?;
        let mut sc = SwapchainState::create(
            &ctx, &sg.surface_loader, &swapchain_loader, sg.surface, rp,
            640, 480, Some(mode), vk::SwapchainKHR::null(),
        )?;
        let cbs = ctx.alloc_cmd_buffers(1)?;
        let img_avail = ctx.create_binary_semaphore()?;
        let render_done = ctx.create_binary_semaphore()?;
        let fence = ctx.create_fence(true)?;
        let rb = if sc.supports_transfer_src {
            Some(ctx.create_buffer(
                u64::from(sc.extent.width) * u64::from(sc.extent.height) * 4,
                vk::BufferUsageFlags::TRANSFER_DST,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            )?)
        } else {
            None
        };

        let mut f1 = None;
        let mut f9 = None;
        let run = (|| -> Result<(), String> {
            for frame in 0..10u64 {
                sg.pump()?;
                let want_rb = if frame == 1 || frame == 9 { rb.as_ref() } else { None };
                let chk = render_and_present_frame(
                    &ctx, &swapchain_loader, None, rp, pipe_layout, pipe, &mut sc,
                    cbs[0], img_avail, render_done, fence, frame, want_rb, wd,
                )?;
                if frame == 1 {
                    f1 = chk;
                } else if frame == 9 {
                    f9 = chk;
                }
            }
            if let (Some(a), Some(b)) = (f1, f9) {
                verify_frame_change(&a, &b, true)?;
            }
            Ok(())
        })();

        unsafe { let _ = ctx.device.device_wait_idle(); }
        if let Some(b) = rb {
            ctx.destroy_buffer(b);
        }
        sc.destroy(&ctx, &swapchain_loader);
        unsafe {
            ctx.device.destroy_fence(fence, None);
            ctx.device.destroy_semaphore(render_done, None);
            ctx.device.destroy_semaphore(img_avail, None);
            ctx.device.free_command_buffers(ctx.cmd_pool, &cbs);
            ctx.device.destroy_pipeline(pipe, None);
            ctx.device.destroy_pipeline_layout(pipe_layout, None);
            ctx.device.destroy_render_pass(rp, None);
        }
        run?;
        Ok(CaseOutcome::Pass(TestMetrics {
            frames: 10,
            crc32: f9.map(|c| c.crc32),
            vram_mb: Some(ctx.info.vram_mb),
            notes: format!("{} 10 frames presented & verified", vk_present_mode_name(mode)),
            ..Default::default()
        }))
    })();

    drop(sg);
    match res {
        Ok(o) => o,
        Err(error) => CaseOutcome::Fail {
            error,
            metrics: TestMetrics { vram_mb: Some(ctx.info.vram_mb), ..Default::default() },
        },
    }
}

fn test_wsi_present_mode_fifo(_cfg: &SuiteConfig, wd: &WatchdogHandle) -> CaseOutcome {
    run_present_mode_test(wd, vk::PresentModeKHR::FIFO)
}
fn test_wsi_present_mode_mailbox(_cfg: &SuiteConfig, wd: &WatchdogHandle) -> CaseOutcome {
    run_present_mode_test(wd, vk::PresentModeKHR::MAILBOX)
}
fn test_wsi_present_mode_immediate(_cfg: &SuiteConfig, wd: &WatchdogHandle) -> CaseOutcome {
    run_present_mode_test(wd, vk::PresentModeKHR::IMMEDIATE)
}

// ---------------------------------------------------------------------------
// 8..9: Swapchain Recreation (oldSwapchain 10x & sequential 5x)
// ---------------------------------------------------------------------------

fn run_swapchain_recreate_test(
    wd: &WatchdogHandle,
    generations: u32,
    pass_old_swapchain: bool,
) -> CaseOutcome {
    let (ctx, enabled_exts) = match create_wsi_context(false, wd) {
        Ok(c) => c,
        Err(out) => return out,
    };
    let mut sg = match WsiSurfaceGuard::new(
        &ctx, &enabled_exts, "Helios WSI Recreate", 640, 480, false,
    ) {
        Ok(s) => s,
        Err(out) => return out,
    };
    let swapchain_loader = ash::khr::swapchain::Device::new(&ctx.instance, &ctx.device);

    let res = (|| -> Result<CaseOutcome, String> {
        let supported = unsafe {
            sg.surface_loader.get_physical_device_surface_support(
                ctx.info.phys, ctx.info.queue_family_index, sg.surface,
            )
        }
        .map_err(|e| format!("surface_support: {e}"))?;
        if !supported {
            #[cfg(not(windows))]
            return Ok(CaseOutcome::Skip("headless surface presentation unsupported".into()));
            #[cfg(windows)]
            return Err("Win32 surface presentation unsupported".into());
        }
        let fmts = unsafe {
            sg.surface_loader.get_physical_device_surface_formats(ctx.info.phys, sg.surface)
        }
        .map_err(|e| format!("surface_formats: {e}"))?;
        let chosen = pick_surface_format(&fmts)?;
        let rp = create_wsi_render_pass(&ctx, chosen.format)?;
        let (pipe_layout, pipe) = create_wsi_pipeline(&ctx, rp)?;
        let cbs = ctx.alloc_cmd_buffers(1)?;
        let img_avail = ctx.create_binary_semaphore()?;
        let render_done = ctx.create_binary_semaphore()?;
        let fence = ctx.create_fence(true)?;

        let mut sc_opt: Option<SwapchainState> = None;
        let mut total_frames = 0u64;
        let run = (|| -> Result<(), String> {
            for gen in 0..generations {
                wd.beat("wsi_recreate_gen", u64::from(gen));
                sg.pump()?;
                unsafe { ctx.device.device_wait_idle() }.map_err(|e| format!("wait_idle: {e}"))?;
                if pass_old_swapchain {
                    let old_h = sc_opt.as_ref().map_or(vk::SwapchainKHR::null(), |s| s.swapchain);
                    let next = SwapchainState::create(
                        &ctx, &sg.surface_loader, &swapchain_loader, sg.surface, rp,
                        640, 480, None, old_h,
                    )?;
                    if let Some(prev) = sc_opt.replace(next) {
                        prev.destroy(&ctx, &swapchain_loader);
                    }
                } else {
                    if let Some(prev) = sc_opt.take() {
                        prev.destroy(&ctx, &swapchain_loader);
                    }
                    sc_opt = Some(SwapchainState::create(
                        &ctx, &sg.surface_loader, &swapchain_loader, sg.surface, rp,
                        640, 480, None, vk::SwapchainKHR::null(),
                    )?);
                }
                let sc = sc_opt.as_mut().unwrap();
                for _ in 0..2 {
                    sg.pump()?;
                    let _ = render_and_present_frame(
                        &ctx, &swapchain_loader, None, rp, pipe_layout, pipe, sc,
                        cbs[0], img_avail, render_done, fence, total_frames, None, wd,
                    )?;
                    total_frames += 1;
                }
            }
            Ok(())
        })();

        unsafe { let _ = ctx.device.device_wait_idle(); }
        if let Some(sc) = sc_opt {
            sc.destroy(&ctx, &swapchain_loader);
        }
        unsafe {
            ctx.device.destroy_fence(fence, None);
            ctx.device.destroy_semaphore(render_done, None);
            ctx.device.destroy_semaphore(img_avail, None);
            ctx.device.free_command_buffers(ctx.cmd_pool, &cbs);
            ctx.device.destroy_pipeline(pipe, None);
            ctx.device.destroy_pipeline_layout(pipe_layout, None);
            ctx.device.destroy_render_pass(rp, None);
        }
        run?;
        Ok(CaseOutcome::Pass(TestMetrics {
            frames: total_frames,
            vram_mb: Some(ctx.info.vram_mb),
            notes: format!(
                "{generations}x swapchain {} ({total_frames} frames)",
                if pass_old_swapchain { "oldSwapchain recreate" } else { "destroy+recreate" }
            ),
            ..Default::default()
        }))
    })();

    drop(sg);
    match res {
        Ok(o) => o,
        Err(error) => CaseOutcome::Fail {
            error,
            metrics: TestMetrics { vram_mb: Some(ctx.info.vram_mb), ..Default::default() },
        },
    }
}

fn test_wsi_old_swapchain_recreate_10x(_cfg: &SuiteConfig, wd: &WatchdogHandle) -> CaseOutcome {
    run_swapchain_recreate_test(wd, 10, true)
}

fn test_wsi_sequential_swapchain_5x(_cfg: &SuiteConfig, wd: &WatchdogHandle) -> CaseOutcome {
    run_swapchain_recreate_test(wd, 5, false)
}

// ---------------------------------------------------------------------------
// 10. vk_wsi_present_id_wait_pacing
// ---------------------------------------------------------------------------

fn test_wsi_present_id_wait_pacing(_cfg: &SuiteConfig, wd: &WatchdogHandle) -> CaseOutcome {
    let (ctx, enabled_exts) = match create_wsi_context(true, wd) {
        Ok(c) => c,
        Err(out) => return out,
    };
    if !ctx.present_wait_enabled {
        return CaseOutcome::Skip("VK_KHR_present_id / VK_KHR_present_wait not supported".into());
    }
    let mut sg = match WsiSurfaceGuard::new(
        &ctx, &enabled_exts, "Helios WSI PresentWait", 640, 480, false,
    ) {
        Ok(s) => s,
        Err(out) => return out,
    };
    let swapchain_loader = ash::khr::swapchain::Device::new(&ctx.instance, &ctx.device);
    let present_wait_loader = ash::khr::present_wait::Device::new(&ctx.instance, &ctx.device);

    let res = (|| -> Result<CaseOutcome, String> {
        let supported = unsafe {
            sg.surface_loader.get_physical_device_surface_support(
                ctx.info.phys, ctx.info.queue_family_index, sg.surface,
            )
        }
        .map_err(|e| format!("surface_support: {e}"))?;
        if !supported {
            #[cfg(not(windows))]
            return Ok(CaseOutcome::Skip("headless surface presentation unsupported".into()));
            #[cfg(windows)]
            return Err("Win32 surface presentation unsupported".into());
        }
        let fmts = unsafe {
            sg.surface_loader.get_physical_device_surface_formats(ctx.info.phys, sg.surface)
        }
        .map_err(|e| format!("surface_formats: {e}"))?;
        let chosen = pick_surface_format(&fmts)?;
        let rp = create_wsi_render_pass(&ctx, chosen.format)?;
        let (pipe_layout, pipe) = create_wsi_pipeline(&ctx, rp)?;
        let mut sc = SwapchainState::create(
            &ctx, &sg.surface_loader, &swapchain_loader, sg.surface, rp,
            640, 480, None, vk::SwapchainKHR::null(),
        )?;
        let cbs = ctx.alloc_cmd_buffers(1)?;
        let img_avail = ctx.create_binary_semaphore()?;
        let render_done = ctx.create_binary_semaphore()?;
        let fence = ctx.create_fence(true)?;

        let run = (|| -> Result<(), String> {
            for frame in 0..15u64 {
                sg.pump()?;
                let _ = render_and_present_frame(
                    &ctx, &swapchain_loader, Some(&present_wait_loader),
                    rp, pipe_layout, pipe, &mut sc,
                    cbs[0], img_avail, render_done, fence, frame, None, wd,
                )?;
            }
            // Final explicit wait for the last submitted present_id!
            unsafe { present_wait_loader.wait_for_present(sc.swapchain, sc.present_id_seq, FENCE_TIMEOUT_NS) }
                .map_err(|e| format!("final vkWaitForPresentKHR({}): {e}", sc.present_id_seq))?;
            Ok(())
        })();

        unsafe { let _ = ctx.device.device_wait_idle(); }
        sc.destroy(&ctx, &swapchain_loader);
        unsafe {
            ctx.device.destroy_fence(fence, None);
            ctx.device.destroy_semaphore(render_done, None);
            ctx.device.destroy_semaphore(img_avail, None);
            ctx.device.free_command_buffers(ctx.cmd_pool, &cbs);
            ctx.device.destroy_pipeline(pipe, None);
            ctx.device.destroy_pipeline_layout(pipe_layout, None);
            ctx.device.destroy_render_pass(rp, None);
        }
        run?;
        Ok(CaseOutcome::Pass(TestMetrics {
            frames: 15,
            vram_mb: Some(ctx.info.vram_mb),
            notes: "15 frames with VK_KHR_present_id + vkWaitForPresentKHR verified".into(),
            ..Default::default()
        }))
    })();

    drop(sg);
    match res {
        Ok(o) => o,
        Err(error) => CaseOutcome::Fail {
            error,
            metrics: TestMetrics { vram_mb: Some(ctx.info.vram_mb), ..Default::default() },
        },
    }
}

// ---------------------------------------------------------------------------
// 10b. vk_wsi_direct_cursor_forwarding (DirectZeroCopy HPRS cursor regression)
// ---------------------------------------------------------------------------

#[cfg(windows)]
fn poll_infinigpu_cursor(url: &str) -> Result<(u64, bool, u32, u32), String> {
    let val = crate::fetch_http_json(url, std::time::Duration::from_millis(800))?;
    let hp = val
        .get("helios_present")
        .ok_or_else(|| "missing helios_present in /telemetry".to_string())?;
    let updates = hp
        .get("cursor_updates")
        .and_then(|v| v.as_u64())
        .ok_or_else(|| "missing helios_present.cursor_updates (upgrade infinigpu-host)".to_string())?;
    let visible = hp
        .get("cursor_visible")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let width = hp.get("cursor_width").and_then(|v| v.as_u64()).unwrap_or(0) as u32;
    let height = hp.get("cursor_height").and_then(|v| v.as_u64()).unwrap_or(0) as u32;
    Ok((updates, visible, width, height))
}

#[cfg(windows)]
fn test_wsi_direct_cursor_forwarding(cfg: &SuiteConfig, wd: &WatchdogHandle) -> CaseOutcome {
    use std::ffi::c_void;
    use std::ptr;

    #[link(name = "user32")]
    extern "system" {
        fn LoadCursorW(h_instance: *mut c_void, lp_cursor_name: *const u16) -> *mut c_void;
        fn SetCursor(h_cursor: *mut c_void) -> *mut c_void;
        fn ShowCursor(b_show: i32) -> i32;
        fn SetCursorPos(x: i32, y: i32) -> i32;
        fn SetForegroundWindow(h_wnd: *mut c_void) -> i32;
    }

    const IDC_ARROW: *const u16 = 32512usize as *const u16;

    struct CursorRestoreGuard {
        arrow: *mut c_void,
    }
    impl Drop for CursorRestoreGuard {
        fn drop(&mut self) {
            unsafe {
                let mut guard = 0;
                while ShowCursor(1) < 0 && guard < 16 {
                    guard += 1;
                }
                if !self.arrow.is_null() {
                    SetCursor(self.arrow);
                }
            }
        }
    }

    let explicit_telemetry = cfg.infinigpu_diag_url.as_deref();
    let probe_url = explicit_telemetry.unwrap_or("http://10.10.1.1:9444/telemetry");
    let telemetry_baseline = match poll_infinigpu_cursor(probe_url) {
        Ok(t) => Some((probe_url, t.0)),
        Err(reason) => {
            if explicit_telemetry.is_some() {
                return CaseOutcome::Fail {
                    error: format!("InfiniGPU telemetry unreachable at {probe_url}: {reason}"),
                    metrics: TestMetrics::default(),
                };
            }
            None
        }
    };

    let (ctx, enabled_exts) = match create_wsi_context(true, wd) {
        Ok(c) => c,
        Err(out) => return out,
    };
    let mut sg = match WsiSurfaceGuard::new(
        &ctx,
        &enabled_exts,
        "Helios DirectZeroCopy Cursor Regression",
        cfg.width,
        cfg.height,
        true, // fullscreen triggers DirectZeroCopy promotion
    ) {
        Ok(s) => s,
        Err(out) => return out,
    };
    let swapchain_loader = ash::khr::swapchain::Device::new(&ctx.instance, &ctx.device);
    let arrow = unsafe { LoadCursorW(ptr::null_mut(), IDC_ARROW) };
    let _restore = CursorRestoreGuard { arrow };

    let res = (|| -> Result<CaseOutcome, String> {
        let supported = unsafe {
            sg.surface_loader.get_physical_device_surface_support(
                ctx.info.phys,
                ctx.info.queue_family_index,
                sg.surface,
            )
        }
        .map_err(|e| format!("surface_support: {e}"))?;
        if !supported {
            return Err("Win32 surface presentation unsupported".into());
        }
        let fmts = unsafe {
            sg.surface_loader
                .get_physical_device_surface_formats(ctx.info.phys, sg.surface)
        }
        .map_err(|e| format!("surface_formats: {e}"))?;
        let chosen = pick_surface_format(&fmts)?;
        let rp = create_wsi_render_pass(&ctx, chosen.format)?;
        let (pipe_layout, pipe) = create_wsi_pipeline(&ctx, rp)?;
        let mut sc = SwapchainState::create(
            &ctx,
            &sg.surface_loader,
            &swapchain_loader,
            sg.surface,
            rp,
            cfg.width,
            cfg.height,
            None,
            vk::SwapchainKHR::null(),
        )?;
        let cbs = ctx.alloc_cmd_buffers(1)?;
        let img_avail = ctx.create_binary_semaphore()?;
        let render_done = ctx.create_binary_semaphore()?;
        let fence = ctx.create_fence(true)?;

        // Phase 1: visible cursor on fullscreen DirectZeroCopy swapchain.
        unsafe {
            SetForegroundWindow(sg.window.hwnd());
            SetCursorPos((cfg.width / 2) as i32, (cfg.height / 2) as i32);
            let mut g = 0;
            while ShowCursor(1) < 0 && g < 16 {
                g += 1;
            }
            SetCursor(arrow);
        }

        let mut visible_snapshot = (0u64, false, 0u32, 0u32);
        let mut hidden_snapshot = (0u64, true, 0u32, 0u32);

        let run = (|| -> Result<(), String> {
            for frame in 0..10u64 {
                sg.pump()?;
                unsafe {
                    SetCursor(arrow);
                }
                let _ = render_and_present_frame(
                    &ctx,
                    &swapchain_loader,
                    None,
                    rp,
                    pipe_layout,
                    pipe,
                    &mut sc,
                    cbs[0],
                    img_avail,
                    render_done,
                    fence,
                    frame,
                    None,
                    wd,
                )?;
                std::thread::sleep(std::time::Duration::from_millis(16));
            }
            if let Some((t_url, base_updates)) = telemetry_baseline {
                for _ in 0..10 {
                    visible_snapshot = poll_infinigpu_cursor(t_url)?;
                    if visible_snapshot.0 > base_updates
                        && visible_snapshot.1
                        && visible_snapshot.2 > 0
                    {
                        break;
                    }
                    std::thread::sleep(std::time::Duration::from_millis(30));
                }
                if visible_snapshot.0 <= base_updates
                    || !visible_snapshot.1
                    || visible_snapshot.2 == 0
                    || visible_snapshot.3 == 0
                {
                    return Err(format!(
                        "DirectZeroCopy cursor NOT forwarded while visible (base_updates={base_updates}, got updates={} visible={} {}x{})",
                        visible_snapshot.0, visible_snapshot.1, visible_snapshot.2, visible_snapshot.3
                    ));
                }
            }

            // Phase 2: hide cursor (FPS / mouse-look mode) and confirm hide propagates.
            unsafe {
                let mut g = 0;
                while ShowCursor(0) >= 0 && g < 16 {
                    g += 1;
                }
                SetCursor(ptr::null_mut());
            }
            let after_vis_updates = visible_snapshot.0;
            for frame in 10..16u64 {
                sg.pump()?;
                let _ = render_and_present_frame(
                    &ctx,
                    &swapchain_loader,
                    None,
                    rp,
                    pipe_layout,
                    pipe,
                    &mut sc,
                    cbs[0],
                    img_avail,
                    render_done,
                    fence,
                    frame,
                    None,
                    wd,
                )?;
                std::thread::sleep(std::time::Duration::from_millis(16));
            }
            if let Some((t_url, _)) = telemetry_baseline {
                for _ in 0..10 {
                    hidden_snapshot = poll_infinigpu_cursor(t_url)?;
                    if hidden_snapshot.0 > after_vis_updates && !hidden_snapshot.1 {
                        break;
                    }
                    std::thread::sleep(std::time::Duration::from_millis(30));
                }
                if hidden_snapshot.0 <= after_vis_updates || hidden_snapshot.1 {
                    return Err(format!(
                        "DirectZeroCopy cursor hide NOT forwarded (after_vis_updates={after_vis_updates}, got updates={} visible={})",
                        hidden_snapshot.0, hidden_snapshot.1
                    ));
                }
            }
            Ok(())
        })();

        unsafe {
            let _ = ctx.device.device_wait_idle();
        }
        sc.destroy(&ctx, &swapchain_loader);
        unsafe {
            ctx.device.destroy_fence(fence, None);
            ctx.device.destroy_semaphore(render_done, None);
            ctx.device.destroy_semaphore(img_avail, None);
            ctx.device.free_command_buffers(ctx.cmd_pool, &cbs);
            ctx.device.destroy_pipeline(pipe, None);
            ctx.device.destroy_pipeline_layout(pipe_layout, None);
            ctx.device.destroy_render_pass(rp, None);
        }
        run?;

        let notes = if let Some((t_url, _)) = telemetry_baseline {
            // Phase 3: after swapchain teardown/demote, cursor slot must be cleared (visible=false).
            std::thread::sleep(std::time::Duration::from_millis(80));
            let post_destroy = poll_infinigpu_cursor(t_url)?;
            if post_destroy.1 {
                return Err(format!(
                    "cursor remained visible after swapchain destroy (updates={} visible={})",
                    post_destroy.0, post_destroy.1
                ));
            }
            format!(
                "DirectZeroCopy cursor verified: visible {}x{} (upd {}), hidden (upd {}), cleared on destroy",
                visible_snapshot.2, visible_snapshot.3, visible_snapshot.0, hidden_snapshot.0
            )
        } else {
            "Win32 DirectZeroCopy cursor show/hide/destroy cycle OK (pass --infinigpu-diag <url> for host telemetry assert)".into()
        };

        Ok(CaseOutcome::Pass(TestMetrics {
            frames: 16,
            vram_mb: Some(ctx.info.vram_mb),
            notes,
            ..Default::default()
        }))
    })();

    drop(sg);
    match res {
        Ok(o) => o,
        Err(error) => CaseOutcome::Fail {
            error,
            metrics: TestMetrics {
                vram_mb: Some(ctx.info.vram_mb),
                ..Default::default()
            },
        },
    }
}

#[cfg(not(windows))]
fn test_wsi_direct_cursor_forwarding(_cfg: &SuiteConfig, _wd: &WatchdogHandle) -> CaseOutcome {
    CaseOutcome::Skip(
        "Win32 DirectZeroCopy cursor capture is Windows-only (X11/Wayland compositor owns cursor)"
            .into(),
    )
}

// ---------------------------------------------------------------------------
// 11. vk_stress_device_lifecycle_5x
// ---------------------------------------------------------------------------

fn test_stress_device_lifecycle_5x(_cfg: &SuiteConfig, wd: &WatchdogHandle) -> CaseOutcome {
    for gen in 0u32..5 {
        wd.beat("device_lifecycle", u64::from(gen));
        let fix = match VkFixture::new(wd) {
            Ok(f) => f,
            Err(error) => {
                return CaseOutcome::Fail {
                    error: format!("gen {gen} VkFixture::new failed: {error}"),
                    metrics: TestMetrics::default(),
                };
            }
        };
        let r = (|| -> Result<(), String> {
            let buf = fix.ctx.create_buffer(
                1024, vk::BufferUsageFlags::TRANSFER_DST, fix.host_coherent_flags(),
            )?;
            let pat = 0x11FE_0000 | gen;
            let run = fix.run_oneshot(|dev, cb| {
                unsafe { dev.cmd_fill_buffer(cb, buf.buffer, 0, 1024, pat) };
                cmd_mem_barrier(
                    dev, cb, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::HOST,
                    vk::AccessFlags::TRANSFER_WRITE, vk::AccessFlags::HOST_READ,
                );
            });
            let got = run.and_then(|()| fix.ctx.read_buffer_u32(&buf, 256));
            fix.ctx.destroy_buffer(buf);
            let vals = got?;
            if vals[0] != pat || vals[255] != pat {
                return Err(format!("gen {gen} fill mismatch"));
            }
            Ok(())
        })();
        drop(fix);
        if let Err(error) = r {
            return CaseOutcome::Fail {
                error,
                metrics: TestMetrics::default(),
            };
        }
    }
    CaseOutcome::Pass(TestMetrics {
        notes: "5x full Instance+Device+Pool create/exec/destroy clean".into(),
        ..Default::default()
    })
}

// ---------------------------------------------------------------------------
// 12..16: Shared-Fixture Stress Tests
// ---------------------------------------------------------------------------

fn test_stress_rapid_submit_burst_200(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    finish_fix(fix, (|| {
        let dev = &fix.ctx.device;
        let buf = fix.ctx.create_buffer(256, vk::BufferUsageFlags::STORAGE_BUFFER, fix.host_coherent_flags())?;
        let trace = fix.ctx.create_buffer(64, vk::BufferUsageFlags::STORAGE_BUFFER, fix.host_coherent_flags())?;
        let set = fix.alloc_desc_set(fix.inplace_pipe.desc_layout)?;
        let cbs = fix.ctx.alloc_cmd_buffers(200)?;
        let fence = fix.ctx.create_fence(false)?;

        let res = (|| {
            fix.ctx.write_buffer_u32(&buf, &[0u32; 64])?;
            fix.update_desc_ssbos(set, &[(0, buf.buffer, 256), (1, trace.buffer, 64)]);
            let begin = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            for (i, &cb) in cbs.iter().enumerate().take(200) {
                if (i % 25) == 0 {
                    wd.beat("rapid_200_record", i as u64);
                }
                unsafe {
                    dev.begin_command_buffer(cb, &begin)
                        .map_err(|e| format!("begin {i}: {e}"))?;
                    if i > 0 {
                        cmd_mem_barrier(
                            dev, cb, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::COMPUTE_SHADER,
                            vk::AccessFlags::SHADER_WRITE, vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE,
                        );
                    }
                    let pc: [u32; 6] = [64, 1, 1, 0, u32::MAX, 0];
                    dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, fix.inplace_pipe.pipeline);
                    dev.cmd_bind_descriptor_sets(
                        cb, vk::PipelineBindPoint::COMPUTE, fix.inplace_pipe.pipe_layout,
                        0, &[set], &[],
                    );
                    dev.cmd_push_constants(
                        cb, fix.inplace_pipe.pipe_layout, vk::ShaderStageFlags::COMPUTE,
                        0, bytemuck::cast_slice(&pc),
                    );
                    dev.cmd_dispatch(cb, 1, 1, 1);
                    if i == 199 {
                        cmd_mem_barrier(
                            dev, cb, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::HOST,
                            vk::AccessFlags::SHADER_WRITE, vk::AccessFlags::HOST_READ,
                        );
                    }
                    dev.end_command_buffer(cb)
                        .map_err(|e| format!("end {i}: {e}"))?;
                }
            }
            // Submit in 20 rapid batches of 10 command buffers each!
            for batch in 0..20usize {
                wd.beat("rapid_200_submit", batch as u64);
                let sl = &cbs[batch * 10..(batch + 1) * 10];
                let sub = [vk::SubmitInfo::default().command_buffers(sl)];
                let f = if batch == 19 { fence } else { vk::Fence::null() };
                unsafe { dev.queue_submit(fix.ctx.queue, &sub, f) }
                    .map_err(|e| format!("submit batch {batch}: {e}"))?;
            }
            unsafe { dev.wait_for_fences(&[fence], true, FENCE_TIMEOUT_NS) }
                .map_err(|e| format!("wait rapid 200: {e}"))?;
            let got = fix.ctx.read_buffer_u32(&buf, 64)?;
            if got.iter().any(|&v| v != 200) {
                return Err(format!("200-cmdbuf burst mismatch: got {}, exp 200", got[0]));
            }
            Ok(fix.metrics_crc(crc32_u32(&got), "200 rapid cmdbufs (20 submits) == 200 exact"))
        })();

        unsafe {
            let _ = dev.device_wait_idle();
            dev.destroy_fence(fence, None);
            dev.free_command_buffers(fix.ctx.cmd_pool, &cbs);
        }
        fix.free_desc_set(set);
        fix.ctx.destroy_buffer(trace);
        fix.ctx.destroy_buffer(buf);
        res
    })())
}

fn test_stress_4thread_desc_and_alloc(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    wd.beat("stress_4t_desc_alloc", 0);
    finish_fix(fix, (|| {
        let dev = &fix.ctx.device;
        let q_lock = Mutex::new(());
        let res: Result<(), String> = std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(4);
            for tid in 0u32..4 {
                let ql = &q_lock;
                handles.push(s.spawn(move || -> Result<(), String> {
                    let cpool = unsafe {
                        dev.create_command_pool(
                            &vk::CommandPoolCreateInfo::default()
                                .queue_family_index(fix.ctx.info.queue_family_index)
                                .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                            None,
                        )
                    }
                    .map_err(|e| format!("t{tid} cpool: {e}"))?;
                    let ps = [vk::DescriptorPoolSize::default()
                        .ty(vk::DescriptorType::STORAGE_BUFFER)
                        .descriptor_count(40)];
                    let dpool = unsafe {
                        dev.create_descriptor_pool(
                            &vk::DescriptorPoolCreateInfo::default()
                                .max_sets(40)
                                .pool_sizes(&ps),
                            None,
                        )
                    }
                    .map_err(|e| format!("t{tid} dpool: {e}"))?;
                    let cb = unsafe {
                        dev.allocate_command_buffers(
                            &vk::CommandBufferAllocateInfo::default()
                                .command_pool(cpool)
                                .level(vk::CommandBufferLevel::PRIMARY)
                                .command_buffer_count(1),
                        )
                    }
                    .map_err(|e| format!("t{tid} cb: {e}"))?[0];
                    let fence = fix.ctx.create_fence(false)?;

                    let run = (|| -> Result<(), String> {
                        for iter in 0u32..10 {
                            let buf = fix.ctx.create_buffer(
                                1024, vk::BufferUsageFlags::STORAGE_BUFFER, fix.host_coherent_flags(),
                            )?;
                            let layouts = [fix.xor_fill_pipe.desc_layout];
                            let set = unsafe {
                                dev.allocate_descriptor_sets(
                                    &vk::DescriptorSetAllocateInfo::default()
                                        .descriptor_pool(dpool)
                                        .set_layouts(&layouts),
                                )
                            }
                            .map_err(|e| format!("t{tid} set {iter}: {e}"))?[0];
                            fix.update_desc_ssbos(set, &[(0, buf.buffer, 1024)]);
                            let pat = (tid << 20) | (iter << 8) | 0x42;
                            let step_res = (|| -> Result<(), String> {
                                unsafe {
                                    dev.reset_command_buffer(cb, vk::CommandBufferResetFlags::empty())
                                        .map_err(|e| format!("reset cb: {e}"))?;
                                    dev.begin_command_buffer(
                                        cb,
                                        &vk::CommandBufferBeginInfo::default()
                                            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                                    )
                                    .map_err(|e| format!("begin: {e}"))?;
                                    let pc = [256u32, pat];
                                    dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, fix.xor_fill_pipe.pipeline);
                                    dev.cmd_bind_descriptor_sets(
                                        cb, vk::PipelineBindPoint::COMPUTE, fix.xor_fill_pipe.pipe_layout,
                                        0, &[set], &[],
                                    );
                                    dev.cmd_push_constants(
                                        cb, fix.xor_fill_pipe.pipe_layout, vk::ShaderStageFlags::COMPUTE,
                                        0, bytemuck::cast_slice(&pc),
                                    );
                                    dev.cmd_dispatch(cb, 1, 1, 1);
                                    cmd_mem_barrier(
                                        dev, cb, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::HOST,
                                        vk::AccessFlags::SHADER_WRITE, vk::AccessFlags::HOST_READ,
                                    );
                                    dev.end_command_buffer(cb).map_err(|e| format!("end: {e}"))?;
                                    {
                                        let _g = ql.lock();
                                        let cb_arr = [cb];
                                        let sub = [vk::SubmitInfo::default().command_buffers(&cb_arr)];
                                        dev.queue_submit(fix.ctx.queue, &sub, fence)
                                            .map_err(|e| format!("submit: {e}"))?;
                                    }
                                    dev.wait_for_fences(&[fence], true, FENCE_TIMEOUT_NS)
                                        .map_err(|e| format!("wait: {e}"))?;
                                    dev.reset_fences(&[fence]).map_err(|e| format!("reset fence: {e}"))?;
                                }
                                let got = fix.ctx.read_buffer_u32(&buf, 256)?;
                                if got[17] != (17 ^ pat) {
                                    return Err(format!("t{tid} iter {iter} verify mismatch"));
                                }
                                Ok(())
                            })();
                            fix.ctx.destroy_buffer(buf);
                            step_res?;
                        }
                        Ok(())
                    })();

                    unsafe {
                        dev.destroy_fence(fence, None);
                        dev.destroy_descriptor_pool(dpool, None);
                        dev.destroy_command_pool(cpool, None);
                    }
                    run
                }));
            }
            for h in handles {
                h.join().map_err(|_| "thread panicked".to_string())??;
            }
            Ok(())
        });
        res?;
        Ok(fix.metrics("4 threads x 10 alloc+desc+compute+verify = 40 clean"))
    })())
}

fn test_stress_vram_pressure_cycles(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    finish_fix(fix, (|| {
        // 8 cycles x (4 x 32 MiB = 128 MiB DEVICE_LOCAL peak, well under 512 MiB cap!)
        let chunk_bytes = 32 * ONE_MIB as u64;
        let rb = fix.ctx.create_buffer(
            4096, vk::BufferUsageFlags::TRANSFER_DST, fix.host_coherent_flags(),
        )?;
        let res = (|| {
            let mut last_crc = 0u32;
            for cycle in 0u32..8 {
                wd.beat("vram_pressure_cycle", u64::from(cycle));
                let mut chunks = Vec::with_capacity(4);
                for k in 0u32..4 {
                    match fix.ctx.create_buffer(
                        chunk_bytes,
                        vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::TRANSFER_SRC,
                        vk::MemoryPropertyFlags::DEVICE_LOCAL,
                    ) {
                        Ok(b) => chunks.push(b),
                        Err(e) => {
                            for c in chunks {
                                fix.ctx.destroy_buffer(c);
                            }
                            return Err(format!("cycle {cycle} chunk {k} alloc failed: {e}"));
                        }
                    }
                }
                let run = (|| -> Result<(), String> {
                    fix.run_oneshot(|dev, cb| {
                        for (k, c) in chunks.iter().enumerate() {
                            let pat = 0x7A00_0000 | (cycle << 8) | k as u32;
                            unsafe { dev.cmd_fill_buffer(cb, c.buffer, 0, chunk_bytes, pat) };
                        }
                        cmd_mem_barrier(
                            dev, cb, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::TRANSFER,
                            vk::AccessFlags::TRANSFER_WRITE, vk::AccessFlags::TRANSFER_READ,
                        );
                        // Copy tail 1KB of each of the 4 32MiB chunks into rb
                        for (k, c) in chunks.iter().enumerate() {
                            let reg = [vk::BufferCopy::default()
                                .src_offset(chunk_bytes - 1024)
                                .dst_offset((k * 1024) as u64)
                                .size(1024)];
                            unsafe { dev.cmd_copy_buffer(cb, c.buffer, rb.buffer, &reg) };
                        }
                        cmd_mem_barrier(
                            dev, cb, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::HOST,
                            vk::AccessFlags::TRANSFER_WRITE, vk::AccessFlags::HOST_READ,
                        );
                    })?;
                    let got = fix.ctx.read_buffer_u32(&rb, 1024)?;
                    for k in 0..4usize {
                        let pat = 0x7A00_0000 | (cycle << 8) | k as u32;
                        if got[k * 256] != pat || got[k * 256 + 255] != pat {
                            return Err(format!("cycle {cycle} chunk {k} tail mismatch"));
                        }
                    }
                    last_crc = crc32_u32(&got);
                    Ok(())
                })();
                for c in chunks {
                    fix.ctx.destroy_buffer(c);
                }
                run?;
            }
            Ok(fix.metrics_crc(last_crc, "8 cycles x 128 MiB DEVICE_LOCAL alloc/fill/verify/free clean"))
        })();
        fix.ctx.destroy_buffer(rb);
        res
    })())
}

fn test_stress_pipeline_recreate_50x(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    finish_fix(fix, (|| {
        let dev = &fix.ctx.device;
        let rp = fix.create_render_pass_color(
            vk::Format::R8G8B8A8_UNORM, vk::AttachmentLoadOp::CLEAR, vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
        )?;
        let buf = fix.ctx.create_buffer(256, vk::BufferUsageFlags::STORAGE_BUFFER, fix.host_coherent_flags())?;
        let res = (|| {
            for i in 0u32..50 {
                if (i % 10) == 0 {
                    wd.beat("pipe_recreate_50x", u64::from(i));
                }
                let gcfg = GfxPipeCfg::simple(spirv::FULLSCREEN_VERT_SPV, spirv::FRAG_SOLID_PC_SPV, rp);
                let (gl, gp) = build_graphics_pipeline(&fix.ctx, &gcfg)?;
                let cp = build_compute_pipeline(
                    &fix.ctx,
                    spirv::COMPUTE_XOR_FILL_SPV,
                    &[(0, vk::DescriptorType::STORAGE_BUFFER)],
                    8,
                    None,
                    vk::PipelineCache::null(),
                )?;
                if i % 10 == 9 {
                    let set = fix.alloc_desc_set(cp.desc_layout)?;
                    fix.update_desc_ssbos(set, &[(0, buf.buffer, 256)]);
                    let pat = 0x919E_0000 | i;
                    let r = fix.run_oneshot(|dev, cb| {
                        let pc = [64u32, pat];
                        unsafe {
                            dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, cp.pipeline);
                            dev.cmd_bind_descriptor_sets(
                                cb, vk::PipelineBindPoint::COMPUTE, cp.pipe_layout, 0, &[set], &[],
                            );
                            dev.cmd_push_constants(
                                cb, cp.pipe_layout, vk::ShaderStageFlags::COMPUTE,
                                0, bytemuck::cast_slice(&pc),
                            );
                            dev.cmd_dispatch(cb, 1, 1, 1);
                        }
                        cmd_mem_barrier(
                            dev, cb, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::HOST,
                            vk::AccessFlags::SHADER_WRITE, vk::AccessFlags::HOST_READ,
                        );
                    });
                    fix.free_desc_set(set);
                    r?;
                    let got = fix.ctx.read_buffer_u32(&buf, 64)?;
                    if got[5] != (5 ^ pat) {
                        cp.destroy(dev);
                        unsafe {
                            dev.destroy_pipeline(gp, None);
                            dev.destroy_pipeline_layout(gl, None);
                        }
                        return Err(format!("recreate iter {i} dispatch mismatch"));
                    }
                }
                cp.destroy(dev);
                unsafe {
                    dev.destroy_pipeline(gp, None);
                    dev.destroy_pipeline_layout(gl, None);
                }
            }
            Ok(fix.metrics("50x graphics+compute pipeline create/destroy clean"))
        })();
        fix.ctx.destroy_buffer(buf);
        unsafe { dev.destroy_render_pass(rp, None) };
        res
    })())
}

fn test_stress_mixed_gfx_compute_transfer_50(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    finish_fix(fix, (|| {
        let dev = &fix.ctx.device;
        let (w, h) = (32u32, 32u32);
        let rt = fix.create_image(&ImageSpec::color_2d(
            vk::Format::R8G8B8A8_UNORM, w, h,
            vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::SAMPLED,
        ))?;
        let out_b = fix.ctx.create_buffer(
            u64::from(w * h * 4), vk::BufferUsageFlags::STORAGE_BUFFER, fix.host_coherent_flags(),
        )?;
        let sampler = unsafe { dev.create_sampler(&vk::SamplerCreateInfo::default(), None) }
            .map_err(|e| format!("sampler: {e}"))?;
        let rp = fix.create_render_pass_color(
            vk::Format::R8G8B8A8_UNORM, vk::AttachmentLoadOp::CLEAR, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        )?;
        let fb = fix.create_framebuffer(rp, &[rt.view], w, h)?;
        let gcfg = GfxPipeCfg::simple(spirv::FULLSCREEN_VERT_SPV, spirv::FRAG_SOLID_PC_SPV, rp);
        let (gl, gp) = build_graphics_pipeline(&fix.ctx, &gcfg)?;
        let cp = build_compute_pipeline(
            &fix.ctx,
            spirv::COMPUTE_READ_SAMPLED_IMG_SPV,
            &[
                (0, vk::DescriptorType::COMBINED_IMAGE_SAMPLER),
                (1, vk::DescriptorType::STORAGE_BUFFER),
            ],
            16,
            None,
            vk::PipelineCache::null(),
        )?;
        let set = fix.alloc_desc_set(cp.desc_layout)?;

        let res = (|| {
            let ii = [vk::DescriptorImageInfo::default()
                .sampler(sampler).image_view(rt.view)
                .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
            let bi = [vk::DescriptorBufferInfo::default()
                .buffer(out_b.buffer).offset(0).range(u64::from(w * h * 4))];
            let wr = [
                vk::WriteDescriptorSet::default().dst_set(set).dst_binding(0)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER).image_info(&ii),
                vk::WriteDescriptorSet::default().dst_set(set).dst_binding(1)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&bi),
            ];
            unsafe { dev.update_descriptor_sets(&wr, &[]) };

            let mut last_crc = 0u32;
            for iter in 0u32..50 {
                if (iter % 10) == 0 {
                    wd.beat("mixed_gct_50", u64::from(iter));
                }
                let r_u8 = ((iter * 5 + 10) & 255) as u8;
                let g_u8 = ((iter * 3 + 20) & 255) as u8;
                let pc_g: [f32; 12] = [
                    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                    f32::from(r_u8) / 255.0, f32::from(g_u8) / 255.0, 0.5, 1.0,
                ];
                let pc_c: [u32; 4] = [w, h, 0, 0];
                fix.run_oneshot(|dev, cb| {
                    let clr = [vk::ClearValue { color: vk::ClearColorValue { float32: [0.0, 0.0, 0.0, 1.0] } }];
                    let rpb = vk::RenderPassBeginInfo::default()
                        .render_pass(rp).framebuffer(fb)
                        .render_area(vk::Rect2D {
                            offset: vk::Offset2D { x: 0, y: 0 },
                            extent: vk::Extent2D { width: w, height: h },
                        })
                        .clear_values(&clr);
                    unsafe {
                        dev.cmd_begin_render_pass(cb, &rpb, vk::SubpassContents::INLINE);
                        dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, gp);
                        cmd_set_full_vp_scissor(dev, cb, w, h);
                        dev.cmd_push_constants(
                            cb, gl,
                            vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                            0, bytemuck::cast_slice(&pc_g),
                        );
                        dev.cmd_draw(cb, 3, 1, 0, 0);
                        dev.cmd_end_render_pass(cb);
                    }
                    cmd_mem_barrier(
                        dev, cb, vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT, vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::AccessFlags::COLOR_ATTACHMENT_WRITE, vk::AccessFlags::SHADER_READ,
                    );
                    unsafe {
                        dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, cp.pipeline);
                        dev.cmd_bind_descriptor_sets(
                            cb, vk::PipelineBindPoint::COMPUTE, cp.pipe_layout, 0, &[set], &[],
                        );
                        dev.cmd_push_constants(
                            cb, cp.pipe_layout, vk::ShaderStageFlags::COMPUTE,
                            0, bytemuck::cast_slice(&pc_c),
                        );
                        dev.cmd_dispatch(cb, w.div_ceil(8), h.div_ceil(8), 1);
                    }
                    cmd_mem_barrier(
                        dev, cb, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::HOST,
                        vk::AccessFlags::SHADER_WRITE, vk::AccessFlags::HOST_READ,
                    );
                })?;
                let got = fix.ctx.read_buffer_u32(&out_b, (w * h) as usize)?;
                let p = got[0].to_le_bytes();
                if (i32::from(p[0]) - i32::from(r_u8)).abs() > 2
                    || (i32::from(p[1]) - i32::from(g_u8)).abs() > 2
                {
                    return Err(format!("mixed iter {iter}: got {p:?}, exp [{r_u8},{g_u8},128,255]"));
                }
                last_crc = crc32(bytemuck::cast_slice(&got));
            }
            Ok(fix.metrics_crc(last_crc, "50x mixed graphics->compute->readback verified"))
        })();

        unsafe {
            let _ = dev.device_wait_idle();
            dev.destroy_pipeline(gp, None);
            dev.destroy_pipeline_layout(gl, None);
            dev.destroy_framebuffer(fb, None);
            dev.destroy_render_pass(rp, None);
            dev.destroy_sampler(sampler, None);
        }
        fix.free_desc_set(set);
        cp.destroy(dev);
        fix.ctx.destroy_buffer(out_b);
        fix.destroy_image(rt);
        res
    })())
}
