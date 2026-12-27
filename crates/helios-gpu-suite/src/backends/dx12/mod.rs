//! DirectX 12 deep GPU test backend (manual minimal COM vtable FFI via `d3d12.dll` +
//! `dxgi.dll` + `d3dcompiler_47.dll`).
//!
//! Designed to cross-compile cleanly for `x86_64-pc-windows-gnu` with zero heavy Win32 crates,
//! and return `Skip` on non-Windows hosts. Exercises VKD3D-Proton (or native D3D12) across
//! 211 deterministic GPU tests sharing a single `Dx12Fixture` (device, `DIRECT` + `COMPUTE` +
//! `COPY` queues, descriptor heaps, and HLSL SM5/5.1 shader cache):
//! - `sync_queues`: Fences, CPU-signal->GPU-wait, multi-cmdlist ordering, transition/UAV/aliasing/subresource barriers, cross-queue sync, 3-queue ping-pong, and 4-thread parallel recording (38 tests).
//! - `heaps_formats`: Buffer size matrix (256B..32MB), offset copies, placed resources, 12 DXGI color formats, D32F/D24S8 depth/stencil, MRT 2/4, mipchains, Texture2DArray, Texture3D, and MSAA 2x/4x resolve (40 tests).
//! - `pso_compute`: Root constants/CBV/SRV/UAV/tables/samplers, `CopyDescriptorsSimple`, blend/rasterizer/depth/indexed/instanced/strip/multi-VBO PSOs, compute/atomics/groupshared/UAV-tex/`ExecuteIndirect`, and occlusion/timestamp queries (40 tests).
//! - `wsi_stress`: Device/queue verification, `FLIP_DISCARD` BufferCount 2/3, 6-resolution `ResizeBuffers`, frame latency waitable object, swapchain recreate 5x, sustained present stress, and resource/PSO/cmdlist/queue churn (20 tests).
//! - `advanced_game`: BC1..BC7 compressed textures + mipchains + sub-rect copies, typeless depth-as-SRV shadow maps + read-only DSV+SRV + Reverse-Z, HS+DS tessellation + GS layered/multi-viewport, Bundles, Split Barriers, Predication, ExecuteIndirect w/ GPU CountBuffer, 512-entry SM5.1 bindless tables, Root Signature v1.1, Pipeline Statistics queries, CopyDescriptors scatter/gather, multi-rect ClearRTV, ClearUAVFloat, extra SNORM/UNORM16/UINT16/SINT32/B5G6R5 + Cube/CubeArray formats, RWTexture3D, Interlocked Max/Min/Xor/CAS, typed RWBuffer, UAV counter, ddx/ddy/SampleGrad/GatherRed, MSAA4x AlphaToCoverage, SV_IsFrontFace, 4x VP+Scissor, DepthClip, Dual-Source Blend, BlendFactor, 3-pass Deferred Rendering & 20x multi-queue split-barrier bundle soak (73 tests).

#[cfg(windows)]
mod advanced_game;
#[cfg(windows)]
mod ffi;
#[cfg(windows)]
mod fixture;
#[cfg(windows)]
mod heaps_formats;
#[cfg(windows)]
mod pso_compute;
#[cfg(windows)]
mod sync_queues;
#[cfg(windows)]
mod wsi_stress;

use crate::backends::run_case;
#[cfg(not(windows))]
use crate::backends::CaseOutcome;
use crate::report::{SuiteConfig, TestResult};
use crate::watchdog::WatchdogHandle;

const API: &str = "dx12";

/// Complete ordered catalog of all 211 DirectX 12 test cases.
pub const ALL_TEST_NAMES: &[&str] = &[
    // --- Sync, Barriers, Multi-Queue & Multi-Threaded Recording (38) ---
    "dx12_sync_fence_single_signal_wait",
    "dx12_sync_fence_monotonic_50x",
    "dx12_sync_fence_event_immediate_already_signaled",
    "dx12_sync_fence_event_delayed_wake",
    "dx12_sync_cpu_fence_signal_unblocks_gpu_wait",
    "dx12_sync_multi_fence_wait_ordering",
    "dx12_sync_fence_completed_value_progression",
    "dx12_sync_fence_nonzero_initial_value",
    "dx12_sync_allocator_ring_3x60_frames",
    "dx12_order_exec_2_cmdlists_raw_waw",
    "dx12_order_exec_8_cmdlists_waw_chain",
    "dx12_order_exec_16_cmdlists_compute_accum",
    "dx12_order_exec_mixed_copy_compute_cmdlists",
    "dx12_order_single_cmdlist_16_waw_overwrites",
    "dx12_order_barrier_copy_12_hop_chain",
    "dx12_order_barrier_rtv_to_ps_srv",
    "dx12_order_barrier_rtv_srv_pingpong_6",
    "dx12_order_barrier_uav_to_nonpixel_srv",
    "dx12_order_barrier_uav_16_dispatches",
    "dx12_order_barrier_uav_noncommutative_chain",
    "dx12_order_barrier_aliasing_placed_buffers",
    "dx12_order_barrier_aliasing_placed_textures",
    "dx12_order_barrier_subresource_mips",
    "dx12_order_barrier_uav_to_copy_source_readback",
    "dx12_sync_queue_copy_to_direct",
    "dx12_sync_queue_direct_to_compute",
    "dx12_sync_queue_compute_to_direct",
    "dx12_sync_queue_direct_to_copy_readback",
    "dx12_sync_queue_copy_to_compute",
    "dx12_sync_queue_compute_to_copy",
    "dx12_sync_queue_3queue_pingpong_8x",
    "dx12_sync_queue_parallel_direct_and_compute",
    "dx12_order_mt_4threads_copy_slices",
    "dx12_order_mt_4threads_compute_slices",
    "dx12_order_mt_4threads_graphics_rts",
    "dx12_order_mt_4threads_shared_rt_quadrants",
    "dx12_order_mt_4threads_dependent_chain",
    "dx12_order_mt_4threads_copy_queue",
    // --- Heaps, Placed Resources & Format Matrices (40) ---
    "dx12_mem_upload_default_readback_256b",
    "dx12_mem_upload_default_readback_4kb",
    "dx12_mem_upload_default_readback_64kb",
    "dx12_mem_upload_default_readback_1mb",
    "dx12_mem_upload_default_readback_4mb",
    "dx12_mem_upload_default_readback_16mb",
    "dx12_mem_upload_default_readback_32mb",
    "dx12_mem_copy_buffer_region_8_offsets",
    "dx12_mem_copy_resource_full_buffer",
    "dx12_mem_placed_4_buffers_nonoverlap",
    "dx12_mem_placed_aliased_2_buffers",
    "dx12_mem_placed_texture2d_rtv",
    "dx12_mem_copy_tex_pitched_300x200",
    "dx12_mem_copy_tex_subrect_box",
    "dx12_fmt_color_r8_unorm",
    "dx12_fmt_color_r8g8_unorm",
    "dx12_fmt_color_r8g8b8a8_unorm",
    "dx12_fmt_color_r8g8b8a8_unorm_srgb",
    "dx12_fmt_color_b8g8r8a8_unorm",
    "dx12_fmt_color_r16_float",
    "dx12_fmt_color_r16g16b16a16_float",
    "dx12_fmt_color_r32_float",
    "dx12_fmt_color_r32g32b32a32_float",
    "dx12_fmt_color_r32_uint",
    "dx12_fmt_color_r10g10b10a2_unorm",
    "dx12_fmt_color_r11g11b10_float",
    "dx12_fmt_depth_d32_float_less",
    "dx12_fmt_depth_d32_float_greater",
    "dx12_fmt_depth_d24_s8_stencil_replace",
    "dx12_fmt_depth_d24_s8_stencil_invert",
    "dx12_fmt_mrt_2_rtvs",
    "dx12_fmt_mrt_4_rtvs",
    "dx12_fmt_mipchain_4_levels",
    "dx12_fmt_tex2d_copy_mip_to_mip",
    "dx12_fmt_tex2d_array_4_slices",
    "dx12_fmt_tex2d_array_srv_sample",
    "dx12_fmt_tex3d_16x16x8",
    "dx12_fmt_tex3d_rtv_slices",
    "dx12_fmt_msaa_2x_resolve",
    "dx12_fmt_msaa_4x_resolve",
    // --- Root Signatures, Descriptors, PSOs, Compute & Queries (40) ---
    "dx12_pipe_root_32bit_constants_16",
    "dx12_pipe_root_inline_cbv",
    "dx12_pipe_root_inline_srv",
    "dx12_pipe_root_inline_uav",
    "dx12_pipe_desc_table_64_entries",
    "dx12_pipe_sampler_heap_point_vs_linear",
    "dx12_pipe_static_samplers_address_modes",
    "dx12_pipe_copy_descriptors_simple",
    "dx12_pipe_cbv_descriptor_table",
    "dx12_pipe_blend_alpha",
    "dx12_pipe_blend_additive",
    "dx12_pipe_blend_subtract",
    "dx12_pipe_blend_min",
    "dx12_pipe_blend_max",
    "dx12_pipe_blend_write_mask",
    "dx12_pipe_raster_cull_none",
    "dx12_pipe_raster_cull_back",
    "dx12_pipe_raster_cull_front",
    "dx12_pipe_raster_scissor_clip",
    "dx12_pipe_raster_depth_bias",
    "dx12_pipe_depth_write_disabled",
    "dx12_pipe_indexed_r16_uint",
    "dx12_pipe_indexed_r32_uint",
    "dx12_pipe_instanced_64_quads",
    "dx12_pipe_primitive_triangle_strip",
    "dx12_pipe_multi_vbo_per_instance",
    "dx12_compute_uav",
    "dx12_compute_structured_float_fma",
    "dx12_compute_byte_address_buffer",
    "dx12_compute_interlocked_add_65536",
    "dx12_compute_groupshared_reduction",
    "dx12_compute_uav_tex2d_to_ps_srv",
    "dx12_compute_clear_uav_uint",
    "dx12_compute_execute_indirect_draw",
    "dx12_compute_execute_indirect_dispatch",
    "dx12_pipe_query_occlusion_visible",
    "dx12_pipe_query_occlusion_depth_culled",
    "dx12_pipe_query_occlusion_multi_index",
    "dx12_pipe_query_timestamp_frequency_and_delta",
    "dx12_pipe_query_timestamp_compute_queue",
    // --- Core, Swapchain WSI & Stress (20) ---
    "dx12_device_and_queues",
    "dx12_upload_readback_and_fence",
    "dx12_graphics_rtt_crc",
    "dx12_swapchain_present",
    "dx12_swapchain_resize",
    "dx12_wsi_flip_discard_bufcount_2",
    "dx12_wsi_flip_discard_bufcount_3",
    "dx12_wsi_resize_6_resolutions",
    "dx12_wsi_frame_latency_waitable_object",
    "dx12_wsi_swapchain_recreate_5x",
    "dx12_wsi_swapchain_draw_triangle_present",
    "dx12_swapchain_present_stress",
    "dx12_stress_buffer_churn_250x",
    "dx12_stress_heap_placed_churn_100x",
    "dx12_stress_pso_create_destroy_100x",
    "dx12_stress_200_cmdlist_burst",
    "dx12_stress_descriptor_heap_churn_100x",
    "dx12_stress_multi_queue_sustained_40x",
    "dx12_stress_texture_churn_100x",
    "dx12_stress_fence_storm_200x",
    // --- Wave 2: AAA Game-Engine & Modern D3D12 Coverage (73) ---
    "dx12_fmt_bc1_unorm",
    "dx12_fmt_bc1_unorm_srgb",
    "dx12_fmt_bc2_unorm",
    "dx12_fmt_bc3_unorm",
    "dx12_fmt_bc3_unorm_srgb",
    "dx12_fmt_bc4_unorm",
    "dx12_fmt_bc5_unorm",
    "dx12_fmt_bc6h_uf16",
    "dx12_fmt_bc7_unorm",
    "dx12_fmt_bc7_unorm_srgb",
    "dx12_fmt_bc3_mipchain_4_levels",
    "dx12_fmt_bc7_subrect_copy",
    "dx12_pipe_shadow_r32_typeless_pcf",
    "dx12_pipe_shadow_r24g8_typeless_srv",
    "dx12_pipe_shadow_readonly_dsv_plus_srv",
    "dx12_pipe_shadow_reverse_z_greater_equal",
    "dx12_pipe_tess_triangle_patch",
    "dx12_pipe_tess_quad_patch",
    "dx12_pipe_gs_point_to_quad",
    "dx12_pipe_gs_layered_rt_array",
    "dx12_pipe_gs_multi_viewport",
    "dx12_pipe_tess_with_gs_pipeline",
    "dx12_order_bundle_execute_4_quadrants",
    "dx12_order_bundle_two_psos",
    "dx12_order_split_barrier_copy_dest_to_src",
    "dx12_order_split_barrier_rtv_to_srv",
    "dx12_pipe_predication_equal_zero_skip",
    "dx12_pipe_predication_equal_zero_exec",
    "dx12_pipe_predication_not_equal_zero_exec",
    "dx12_pipe_predication_not_equal_zero_skip",
    "dx12_pipe_predication_compute_dispatch",
    "dx12_compute_execute_indirect_draw_count_buf",
    "dx12_compute_execute_indirect_dispatch_count_buf",
    "dx12_pipe_execute_indirect_draw_indexed_count_buf",
    "dx12_pipe_bindless_512_srv_buffers",
    "dx12_pipe_bindless_512_textures",
    "dx12_pipe_root_sig_v1_1_data_volatile",
    "dx12_pipe_root_sig_v1_1_data_static_at_exec",
    "dx12_pipe_query_pipeline_statistics_graphics",
    "dx12_pipe_query_pipeline_statistics_compute",
    "dx12_pipe_copy_descriptors_scatter_gather_16",
    "dx12_pipe_clear_rtv_4_partial_rects",
    "dx12_compute_clear_uav_float",
    "dx12_fmt_color_r8_snorm",
    "dx12_fmt_color_r8g8b8a8_snorm",
    "dx12_fmt_color_r16_unorm",
    "dx12_fmt_color_r16g16_unorm",
    "dx12_fmt_color_r16g16b16a16_unorm",
    "dx12_fmt_color_r16_uint",
    "dx12_fmt_color_r16g16b16a16_uint",
    "dx12_fmt_color_r32_sint",
    "dx12_fmt_color_r32g32b32a32_sint",
    "dx12_fmt_color_b5g6r5_unorm",
    "dx12_fmt_texture_cube_6_faces",
    "dx12_fmt_texture_cube_array_12_faces",
    "dx12_compute_rwtexture3d_write_readback",
    "dx12_compute_interlocked_max",
    "dx12_compute_interlocked_min",
    "dx12_compute_interlocked_xor",
    "dx12_compute_interlocked_compare_exchange",
    "dx12_compute_typed_rwbuffer_float4",
    "dx12_compute_uav_counter_increment",
    "dx12_pipe_ps_ddx_ddy_derivatives",
    "dx12_pipe_ps_sample_grad_mips",
    "dx12_pipe_ps_gather_red",
    "dx12_pipe_msaa_4x_alpha_to_coverage",
    "dx12_pipe_ps_sv_is_front_face",
    "dx12_pipe_4_viewports_4_scissors",
    "dx12_pipe_depth_clip_disabled",
    "dx12_pipe_dual_source_blend",
    "dx12_pipe_blend_factor_constant",
    "dx12_pipe_deferred_gbuffer_lighting_tonemap",
    "dx12_stress_multiqueue_split_barrier_bundle_soak_20x",
];

/// Generate deterministic non-trivial `u32` payload bytes for upload/readback verification.
#[allow(dead_code)]
pub(crate) fn fill_deterministic_pattern(buf: &mut [u8], seed: u32) {
    let mut state = seed ^ 0x9E37_79B9;
    let (chunks, rem) = buf.as_chunks_mut::<4>();
    for (idx, chunk) in chunks.iter_mut().enumerate() {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        let word = state.wrapping_add((idx as u32).wrapping_mul(0x0100_0193));
        *chunk = word.to_le_bytes();
    }
    for (i, b) in rem.iter_mut().enumerate() {
        *b = ((state >> ((i & 3) * 8)) & 0xFF) as u8;
    }
}

/// Compute distinct animated background & moving bar colors for frame `frame_idx`.
#[allow(dead_code)]
pub(crate) fn animated_frame_colors(frame_idx: u64) -> ([f32; 4], [f32; 4]) {
    let t = (frame_idx % 240) as f32 / 240.0;
    let phase = t * std::f32::consts::TAU;
    let bg = [
        0.15 + 0.35 * (phase.sin() * 0.5 + 0.5),
        0.15 + 0.35 * ((phase + 2.094).sin() * 0.5 + 0.5),
        0.20 + 0.40 * ((phase + 4.188).sin() * 0.5 + 0.5),
        1.0,
    ];
    let bar = [
        0.95 - 0.35 * (phase.cos() * 0.5 + 0.5),
        0.85,
        0.20 + 0.65 * (phase.sin() * 0.5 + 0.5),
        1.0,
    ];
    (bg, bar)
}

/// Compute a moving sub-rectangle within `[0..width, 0..height]` for `ClearRenderTargetView`.
#[allow(dead_code)]
pub(crate) fn animated_bar_rect(frame_idx: u64, width: u32, height: u32) -> (i32, i32, i32, i32) {
    let w = width.max(16) as i32;
    let h = height.max(16) as i32;
    let bar_w = (w / 5).max(8);
    let travel = (w - bar_w).max(1) as u64;
    let step = (frame_idx.wrapping_mul(17)) % travel;
    let left = step as i32;
    let right = (left + bar_w).min(w);
    let top = (h / 6).max(2);
    let bottom = (h - top).max(top + 4).min(h);
    (left, top, right, bottom)
}

/// Format an `HRESULT` as `0xXXXXXXXX` with known DXGI/D3D12/Win32 names when recognized.
#[allow(dead_code)]
pub(crate) fn format_hresult(hr: i32) -> String {
    let u = hr as u32;
    let label = match u {
        0x0000_0000 => Some("S_OK"),
        0x8000_4002 => Some("E_NOINTERFACE"),
        0x8000_4005 => Some("E_FAIL"),
        0x8007_000E => Some("E_OUTOFMEMORY"),
        0x8007_0057 => Some("E_INVALIDARG"),
        0x887A_0001 => Some("DXGI_ERROR_INVALID_CALL"),
        0x887A_0002 => Some("DXGI_ERROR_NOT_FOUND"),
        0x887A_0004 => Some("DXGI_ERROR_UNSUPPORTED"),
        0x887A_0005 => Some("DXGI_ERROR_DEVICE_REMOVED"),
        0x887A_0006 => Some("DXGI_ERROR_DEVICE_HUNG"),
        0x887A_0007 => Some("DXGI_ERROR_DEVICE_RESET"),
        0x887A_0020 => Some("DXGI_ERROR_DRIVER_INTERNAL_ERROR"),
        _ => None,
    };
    match label {
        Some(name) => format!("0x{u:08X} ({name})"),
        None => format!("0x{u:08X}"),
    }
}

/// Entry point called by `crate::backends::run_selected_backends`.
pub fn run_tests(cfg: &SuiteConfig, wd: &WatchdogHandle) -> Vec<TestResult> {
    let mut results = Vec::new();

    if !ALL_TEST_NAMES.iter().any(|name| cfg.matches_test(name)) {
        return results;
    }

    #[cfg(not(windows))]
    {
        for &name in ALL_TEST_NAMES {
            if let Some(res) = run_case(API, name, cfg, wd, |_, _| {
                CaseOutcome::Skip("DirectX 12 tests are only supported on Windows".to_string())
            }) {
                results.push(res);
            }
        }
    }

    #[cfg(windows)]
    {
        let fx = match fixture::Dx12Fixture::create(wd) {
            Ok(f) => f,
            Err(err) => {
                // Report bootstrap skip/failure cleanly for all matching tests without repeating init.
                let is_skip = matches!(err, fixture::BootstrapError::Skip(_));
                let msg = match err {
                    fixture::BootstrapError::Skip(s) | fixture::BootstrapError::Fail(s) => s,
                };
                for &name in ALL_TEST_NAMES {
                    if let Some(res) = run_case(API, name, cfg, wd, |_, _| {
                        if is_skip {
                            fixture::map_bootstrap_err(fixture::BootstrapError::Skip(msg.clone()))
                        } else {
                            fixture::map_bootstrap_err(fixture::BootstrapError::Fail(msg.clone()))
                        }
                    }) {
                        results.push(res);
                    }
                }
                return results;
            }
        };

        sync_queues::run_all(&fx, cfg, wd, &mut results);
        heaps_formats::run_all(&fx, cfg, wd, &mut results);
        pso_compute::run_all(&fx, cfg, wd, &mut results);
        wsi_stress::run_all(&fx, cfg, wd, &mut results);
        advanced_game::run_all(&fx, cfg, wd, &mut results);

        // Compile-time / runtime sanity check that ALL_TEST_NAMES matches submodules.
        debug_assert_eq!(
            ALL_TEST_NAMES.len(),
            sync_queues::TEST_NAMES.len()
                + heaps_formats::TEST_NAMES.len()
                + pso_compute::TEST_NAMES.len()
                + wsi_stress::TEST_NAMES.len()
                + advanced_game::TEST_NAMES.len()
        );
    }

    results
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::crc::crc32;
    use std::collections::HashSet;

    #[test]
    fn deterministic_pattern_is_reproducible_and_non_zero() {
        let mut a = vec![0u8; 4096];
        let mut b = vec![0u8; 4096];
        fill_deterministic_pattern(&mut a, 0xD312_2026);
        fill_deterministic_pattern(&mut b, 0xD312_2026);
        assert_eq!(a, b);
        assert_ne!(crc32(&a), 0);
        assert_ne!(crc32(&a), crc32(&vec![0u8; 4096]));
    }

    #[test]
    fn animated_colors_and_bars_change_across_frames() {
        let (bg1, bar1) = animated_frame_colors(1);
        let (bg2, bar2) = animated_frame_colors(40);
        assert_ne!(bg1, bg2);
        assert_ne!(bar1, bar2);

        let r1 = animated_bar_rect(0, 1920, 1080);
        let r2 = animated_bar_rect(10, 1920, 1080);
        assert_ne!(r1, r2);
        assert!(r1.0 >= 0 && r1.2 <= 1920 && r1.0 < r1.2);
        assert!(r1.1 >= 0 && r1.3 <= 1080 && r1.1 < r1.3);
    }

    #[test]
    fn hresult_formatting_labels_known_codes() {
        assert!(format_hresult(0).contains("S_OK"));
        assert!(format_hresult(0x887A_0005u32 as i32).contains("DXGI_ERROR_DEVICE_REMOVED"));
        assert_eq!(format_hresult(0x1234_5678), "0x12345678");
    }

    #[test]
    fn dx12_catalog_has_211_unique_tests_and_required_categories() {
        assert_eq!(ALL_TEST_NAMES.len(), 211);
        let set: HashSet<&str> = ALL_TEST_NAMES.iter().copied().collect();
        assert_eq!(set.len(), ALL_TEST_NAMES.len(), "duplicate DX12 test name detected");

        for required in [
            "dx12_device_and_queues",
            "dx12_compute_uav",
            "dx12_swapchain_present",
            "dx12_swapchain_resize",
            "dx12_upload_readback_and_fence",
            "dx12_graphics_rtt_crc",
            "dx12_swapchain_present_stress",
        ] {
            assert!(set.contains(required), "missing required test {required}");
        }

        for prefix in [
            "dx12_sync_",
            "dx12_order_",
            "dx12_mem_",
            "dx12_fmt_",
            "dx12_pipe_",
            "dx12_compute_",
            "dx12_wsi_",
            "dx12_stress_",
        ] {
            assert!(
                ALL_TEST_NAMES.iter().any(|n| n.starts_with(prefix)),
                "missing category prefix {prefix}"
            );
        }
    }
}
