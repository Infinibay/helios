//! DX12 Root Signatures, Descriptor Heaps, Graphics PSO Variants, Compute Shaders,
//! ExecuteIndirect & Occlusion/Timestamp Queries (40 tests).

use super::ffi::*;
use super::fixture::*;
use super::format_hresult;
use crate::backends::run_case;
use crate::report::{SuiteConfig, TestResult};
use crate::watchdog::WatchdogHandle;
use std::mem::size_of;

const API: &str = "dx12";

pub const TEST_NAMES: &[&str] = &[
    // Root Signatures & Descriptors (9)
    "dx12_pipe_root_32bit_constants_16",
    "dx12_pipe_root_inline_cbv",
    "dx12_pipe_root_inline_srv",
    "dx12_pipe_root_inline_uav",
    "dx12_pipe_desc_table_64_entries",
    "dx12_pipe_sampler_heap_point_vs_linear",
    "dx12_pipe_static_samplers_address_modes",
    "dx12_pipe_copy_descriptors_simple",
    "dx12_pipe_cbv_descriptor_table",
    // Graphics PSO Variants & Draw Modes (17)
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
    // Compute PSOs & ExecuteIndirect (9)
    "dx12_compute_uav",
    "dx12_compute_structured_float_fma",
    "dx12_compute_byte_address_buffer",
    "dx12_compute_interlocked_add_65536",
    "dx12_compute_groupshared_reduction",
    "dx12_compute_uav_tex2d_to_ps_srv",
    "dx12_compute_clear_uav_uint",
    "dx12_compute_execute_indirect_draw",
    "dx12_compute_execute_indirect_dispatch",
    // Queries (5)
    "dx12_pipe_query_occlusion_visible",
    "dx12_pipe_query_occlusion_depth_culled",
    "dx12_pipe_query_occlusion_multi_index",
    "dx12_pipe_query_timestamp_frequency_and_delta",
    "dx12_pipe_query_timestamp_compute_queue",
];

pub fn run_all(fx: &Dx12Fixture, cfg: &SuiteConfig, wd: &WatchdogHandle, out: &mut Vec<TestResult>) {
    macro_rules! case {
        ($name:expr, $f:expr) => {
            if let Some(res) = run_case(API, $name, cfg, wd, |_, w| match $f(fx, w) {
                Ok(notes) => fx.pass(notes),
                Err(err) => fx.fail(err),
            }) {
                out.push(res);
            }
        };
    }

    case!("dx12_pipe_root_32bit_constants_16", test_root_32bit_constants_16);
    case!("dx12_pipe_root_inline_cbv", test_root_inline_cbv);
    case!("dx12_pipe_root_inline_srv", test_root_inline_srv);
    case!("dx12_pipe_root_inline_uav", test_root_inline_uav);
    case!("dx12_pipe_desc_table_64_entries", test_desc_table_64_entries);
    case!("dx12_pipe_sampler_heap_point_vs_linear", test_sampler_heap_point_vs_linear);
    case!("dx12_pipe_static_samplers_address_modes", test_static_samplers_address_modes);
    case!("dx12_pipe_copy_descriptors_simple", test_copy_descriptors_simple);
    case!("dx12_pipe_cbv_descriptor_table", test_cbv_descriptor_table);

    case!("dx12_pipe_blend_alpha", test_blend_alpha);
    case!("dx12_pipe_blend_additive", test_blend_additive);
    case!("dx12_pipe_blend_subtract", test_blend_subtract);
    case!("dx12_pipe_blend_min", test_blend_min);
    case!("dx12_pipe_blend_max", test_blend_max);
    case!("dx12_pipe_blend_write_mask", test_blend_write_mask);
    case!("dx12_pipe_raster_cull_none", test_raster_cull_none);
    case!("dx12_pipe_raster_cull_back", test_raster_cull_back);
    case!("dx12_pipe_raster_cull_front", test_raster_cull_front);
    case!("dx12_pipe_raster_scissor_clip", test_raster_scissor_clip);
    case!("dx12_pipe_raster_depth_bias", test_raster_depth_bias);
    case!("dx12_pipe_depth_write_disabled", test_depth_write_disabled);
    case!("dx12_pipe_indexed_r16_uint", test_indexed_r16_uint);
    case!("dx12_pipe_indexed_r32_uint", test_indexed_r32_uint);
    case!("dx12_pipe_instanced_64_quads", test_instanced_64_quads);
    case!("dx12_pipe_primitive_triangle_strip", test_primitive_triangle_strip);
    case!("dx12_pipe_multi_vbo_per_instance", test_multi_vbo_per_instance);

    case!("dx12_compute_uav", test_compute_uav);
    case!("dx12_compute_structured_float_fma", test_compute_structured_float_fma);
    case!("dx12_compute_byte_address_buffer", test_compute_byte_address_buffer);
    case!("dx12_compute_interlocked_add_65536", test_compute_interlocked_add_65536);
    case!("dx12_compute_groupshared_reduction", test_compute_groupshared_reduction);
    case!("dx12_compute_uav_tex2d_to_ps_srv", test_compute_uav_tex2d_to_ps_srv);
    case!("dx12_compute_clear_uav_uint", test_compute_clear_uav_uint);
    case!("dx12_compute_execute_indirect_draw", test_execute_indirect_draw);
    case!("dx12_compute_execute_indirect_dispatch", test_execute_indirect_dispatch);

    case!("dx12_pipe_query_occlusion_visible", test_query_occlusion_visible);
    case!("dx12_pipe_query_occlusion_depth_culled", test_query_occlusion_depth_culled);
    case!("dx12_pipe_query_occlusion_multi_index", test_query_occlusion_multi_index);
    case!("dx12_pipe_query_timestamp_frequency_and_delta", test_query_timestamp_direct);
    case!("dx12_pipe_query_timestamp_compute_queue", test_query_timestamp_compute);
}

// ============================================================================
// 1. Root Signatures & Descriptors (9 tests)
// ============================================================================

fn test_root_32bit_constants_16(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    const HLSL: &str = r#"
    cbuffer C16 : register(b0) {
        uint4 v0;
        uint4 v1;
        uint4 v2;
        uint4 v3;
    };
    RWStructuredBuffer<uint> gOut : register(u0);
    [numthreads(1, 1, 1)]
    void main() {
        gOut[0] = v0.x + v0.y + v0.z + v0.w
                + v1.x + v1.y + v1.z + v1.w
                + v2.x + v2.y + v2.z + v2.w
                + v3.x + v3.y + v3.z + v3.w;
        gOut[1] = v3.w ^ v0.x;
    }
    "#;
    let params = [
        root_param_constants(0, 16, D3D12_SHADER_VISIBILITY_ALL),
        root_param_inline(D3D12_ROOT_PARAMETER_TYPE_UAV, 0, D3D12_SHADER_VISIBILITY_ALL),
    ];
    let rs = fx.create_root_signature(&params, &[], D3D12_ROOT_SIGNATURE_FLAG_NONE)?;
    let cs = fx.compile_hlsl("cs_root_const16", HLSL, "main", "cs_5_0")?;
    let pso = fx.create_compute_pso(&rs, &cs)?;

    let uav = fx.create_buffer(D3D12_HEAP_TYPE_DEFAULT, 256, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)?;
    let rb = fx.create_buffer(D3D12_HEAP_TYPE_READBACK, 256, 0, D3D12_RESOURCE_STATE_COPY_DEST)?;
    let vals: [u32; 16] = core::array::from_fn(|i| (i as u32 + 1) * 10);
    let expected_sum: u32 = vals.iter().sum();

    fx.reset_direct()?;
    fx.direct_list.set_compute_root_signature(&rs);
    fx.direct_list.set_pipeline_state(&pso);
    fx.direct_list.set_compute_root_32bit_constants(0, &vals, 0);
    fx.direct_list.set_compute_root_uav(1, uav.get_gpu_virtual_address());
    fx.direct_list.dispatch(1, 1, 1);
    fx.direct_list.resource_barrier_transition(&uav, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
    fx.direct_list.copy_buffer_region(&rb, 0, &uav, 0, 16);
    fx.close_and_exec_direct(wd, "root_const16")?;

    let out = fx.read_readback_buffer(&rb, 16)?;
    let words: &[u32] = bytemuck::cast_slice(&out);
    if words[0] != expected_sum || words[1] != (vals[15] ^ vals[0]) {
        return Err(format!("16 root constants mismatch: got=({}, {}), exp=({expected_sum}, {})", words[0], words[1], vals[15] ^ vals[0]));
    }
    Ok(format!("16 DWORD 32-bit root constants exact match (sum={expected_sum})"))
}

fn test_root_inline_cbv(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    let params = [root_param_inline(D3D12_ROOT_PARAMETER_TYPE_CBV, 0, D3D12_SHADER_VISIBILITY_PIXEL)];
    let rs = fx.create_root_signature(&params, &[], D3D12_ROOT_SIGNATURE_FLAG_NONE)?;
    let vs = fx.compile_hlsl("vs_fullscreen", HLSL_VS_FULLSCREEN, "main", "vs_5_0")?;
    let ps = fx.compile_hlsl("ps_solid_const", HLSL_PS_SOLID_CONST, "main", "ps_5_0")?;
    let pdesc = D3d12GraphicsPipelineStateDesc::for_shaders(&rs, &vs, &ps, DXGI_FORMAT_R8G8B8A8_UNORM);
    let pso = fx.create_graphics_pso(&pdesc)?;

    // Place color at 256-byte offset inside a 512B upload buffer to test non-zero GPU VA offset!
    let mut cb_bytes = vec![0u8; 512];
    let col: [f32; 4] = [0.6, 0.2, 0.8, 1.0];
    cb_bytes[256..272].copy_from_slice(bytemuck::cast_slice(&col));
    let cb = fx.create_upload_buffer_with_bytes(&cb_bytes)?;

    let tdesc = tex2d_desc(32, 32, DXGI_FORMAT_R8G8B8A8_UNORM, 1, 1, 1, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
    let rt = fx.create_tex2d(&tdesc, D3D12_RESOURCE_STATE_RENDER_TARGET, None)?;
    fx.device.create_render_target_view(&rt, None, fx.rtv_cpu(0));

    fx.reset_direct()?;
    fx.direct_list.set_graphics_root_signature(&rs);
    fx.direct_list.set_pipeline_state(&pso);
    fx.direct_list.set_graphics_root_cbv(0, cb.get_gpu_virtual_address() + 256);
    fx.direct_list.rs_set_viewports(&[viewport(32, 32)]);
    fx.direct_list.rs_set_scissor_rects(&[scissor_rect(32, 32)]);
    fx.direct_list.om_set_render_targets(&[fx.rtv_cpu(0)], None);
    fx.direct_list.ia_set_primitive_topology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    fx.direct_list.draw_instanced(3, 1, 0, 0);
    fx.close_and_exec_direct(wd, "root_inline_cbv")?;

    let (pix, lay) = fx.readback_texture_subresource(&rt, &tdesc, 0, D3D12_RESOURCE_STATE_RENDER_TARGET, wd)?;
    let px = &pix[16 * lay.footprint.row_pitch as usize + 16 * 4..][..4];
    if (px[0] as i32 - 153).abs() > 3 || (px[1] as i32 - 51).abs() > 3 || (px[2] as i32 - 204).abs() > 3 {
        return Err(format!("inline Root CBV color mismatch: got={px:?}"));
    }
    Ok(format!("inline Root CBV (+256B GPU VA offset) verified (RGBA={px:?})"))
}

fn test_root_inline_srv(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    const N: u32 = 256;
    let bytes = (N * 4) as u64;
    let params = [
        root_param_constants(0, 4, D3D12_SHADER_VISIBILITY_ALL),
        root_param_inline(D3D12_ROOT_PARAMETER_TYPE_SRV, 0, D3D12_SHADER_VISIBILITY_ALL),
        root_param_inline(D3D12_ROOT_PARAMETER_TYPE_UAV, 0, D3D12_SHADER_VISIBILITY_ALL),
    ];
    let rs = fx.create_root_signature(&params, &[], D3D12_ROOT_SIGNATURE_FLAG_NONE)?;
    let cs = fx.compile_hlsl("cs_srv_to_uav", HLSL_CS_SRV_TO_UAV, "main", "cs_5_0")?;
    let pso = fx.create_compute_pso(&rs, &cs)?;

    let input: Vec<u32> = (0..N).map(|i| i * 11 + 3).collect();
    let srv_buf = fx.create_upload_buffer_with_bytes(bytemuck::cast_slice(&input))?;
    let uav = fx.create_buffer(D3D12_HEAP_TYPE_DEFAULT, bytes, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)?;
    let rb = fx.create_buffer(D3D12_HEAP_TYPE_READBACK, bytes, 0, D3D12_RESOURCE_STATE_COPY_DEST)?;

    fx.reset_direct()?;
    fx.direct_list.set_compute_root_signature(&rs);
    fx.direct_list.set_pipeline_state(&pso);
    fx.direct_list.set_compute_root_32bit_constants(0, &[0x55AA_33CC, 7, N, 0], 0);
    fx.direct_list.set_compute_root_srv(1, srv_buf.get_gpu_virtual_address());
    fx.direct_list.set_compute_root_uav(2, uav.get_gpu_virtual_address());
    fx.direct_list.dispatch(N / 64, 1, 1);
    fx.direct_list.resource_barrier_transition(&uav, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
    fx.direct_list.copy_buffer_region(&rb, 0, &uav, 0, bytes);
    fx.close_and_exec_direct(wd, "root_inline_srv")?;

    let out = fx.read_readback_buffer(&rb, bytes as usize)?;
    let words: &[u32] = bytemuck::cast_slice(&out);
    for (i, &w) in words.iter().enumerate() {
        let exp = (input[i] ^ 0x55AA_33CC).wrapping_add(7);
        if w != exp {
            return Err(format!("inline Root SRV mismatch at [{i}]: expected=0x{exp:08X} got=0x{w:08X}"));
        }
    }
    Ok("inline Root SRV reading 256 structured elements verified".to_string())
}

fn test_root_inline_uav(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    const N: u32 = 256;
    let bytes = (N * 4) as u64;
    let params = [
        root_param_constants(0, 4, D3D12_SHADER_VISIBILITY_ALL),
        root_param_inline(D3D12_ROOT_PARAMETER_TYPE_UAV, 0, D3D12_SHADER_VISIBILITY_ALL),
    ];
    let rs = fx.create_root_signature(&params, &[], D3D12_ROOT_SIGNATURE_FLAG_NONE)?;
    let cs = fx.compile_hlsl("cs_uav_affine", HLSL_CS_UAV_AFFINE, "main", "cs_5_0")?;
    let pso = fx.create_compute_pso(&rs, &cs)?;

    let init: Vec<u32> = (0..N).map(|i| i + 100).collect();
    let up = fx.create_upload_buffer_with_bytes(bytemuck::cast_slice(&init))?;
    let uav = fx.create_buffer(D3D12_HEAP_TYPE_DEFAULT, bytes, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_DEST)?;
    let rb = fx.create_buffer(D3D12_HEAP_TYPE_READBACK, bytes, 0, D3D12_RESOURCE_STATE_COPY_DEST)?;

    fx.reset_direct()?;
    fx.direct_list.copy_buffer_region(&uav, 0, &up, 0, bytes);
    fx.direct_list.resource_barrier_transition(&uav, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    fx.direct_list.set_compute_root_signature(&rs);
    fx.direct_list.set_pipeline_state(&pso);
    fx.direct_list.set_compute_root_32bit_constants(0, &[13, 29, 0, N], 0);
    fx.direct_list.set_compute_root_uav(1, uav.get_gpu_virtual_address());
    fx.direct_list.dispatch(N / 64, 1, 1);
    fx.direct_list.resource_barrier_transition(&uav, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
    fx.direct_list.copy_buffer_region(&rb, 0, &uav, 0, bytes);
    fx.close_and_exec_direct(wd, "root_inline_uav")?;

    let out = fx.read_readback_buffer(&rb, bytes as usize)?;
    let words: &[u32] = bytemuck::cast_slice(&out);
    for (i, &w) in words.iter().enumerate() {
        let exp = (i as u32 + 100) * 13 + 29;
        if w != exp {
            return Err(format!("inline Root UAV mismatch at [{i}]"));
        }
    }
    Ok("inline Root UAV writing 256 elements verified".to_string())
}

fn test_desc_table_64_entries(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    // Populate 64 distinct SRV descriptors in the shader-visible CBV_SRV_UAV heap (slots 64..128),
    // each pointing to a distinct element in a 64-element structured buffer; bind table at each
    // of the 64 descriptor handles and verify all 64 slots!
    const SLOTS: usize = 64;
    const HLSL: &str = r#"
    cbuffer SlotCB : register(b0) { uint gSlot; uint3 gPad; };
    StructuredBuffer<uint> gIn : register(t0);
    RWStructuredBuffer<uint> gOut : register(u0);
    [numthreads(1, 1, 1)]
    void main() {
        gOut[gSlot] = gIn[0];
    }
    "#;
    let range = [desc_range(D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 0)];
    let params = [
        root_param_constants(0, 4, D3D12_SHADER_VISIBILITY_ALL),
        root_param_table(&range, D3D12_SHADER_VISIBILITY_ALL),
        root_param_inline(D3D12_ROOT_PARAMETER_TYPE_UAV, 0, D3D12_SHADER_VISIBILITY_ALL),
    ];
    let rs = fx.create_root_signature(&params, &[], D3D12_ROOT_SIGNATURE_FLAG_NONE)?;
    let cs = fx.compile_hlsl("cs_desc_table_slot", HLSL, "main", "cs_5_0")?;
    let pso = fx.create_compute_pso(&rs, &cs)?;

    let src_data: Vec<u32> = (0..SLOTS as u32).map(|i| 0x7000_0000 + i * 37 + 5).collect();
    let src_buf = fx.create_upload_buffer_with_bytes(bytemuck::cast_slice(&src_data))?;
    let uav = fx.create_buffer(D3D12_HEAP_TYPE_DEFAULT, (SLOTS * 4) as u64, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)?;
    let rb = fx.create_buffer(D3D12_HEAP_TYPE_READBACK, (SLOTS * 4) as u64, 0, D3D12_RESOURCE_STATE_COPY_DEST)?;

    let base_slot = 64usize;
    for i in 0..SLOTS {
        let srv = D3d12ShaderResourceViewDesc {
            format: DXGI_FORMAT_UNKNOWN,
            view_dimension: D3D12_SRV_DIMENSION_BUFFER,
            shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            u: D3d12SrvUnion {
                buffer: D3d12BufferSrv {
                    first_element: i as u64,
                    num_elements: 1,
                    structure_byte_stride: 4,
                    flags: D3D12_BUFFER_SRV_FLAG_NONE,
                },
            },
        };
        fx.device.create_shader_resource_view(&src_buf, Some(&srv), fx.csu_gpu_cpu(base_slot + i));
    }

    fx.reset_direct()?;
    fx.direct_list.set_descriptor_heaps(&[&fx.csu_gpu_heap]);
    fx.direct_list.set_compute_root_signature(&rs);
    fx.direct_list.set_pipeline_state(&pso);
    fx.direct_list.set_compute_root_uav(2, uav.get_gpu_virtual_address());
    for i in 0..SLOTS {
        fx.direct_list.set_compute_root_32bit_constants(0, &[i as u32, 0, 0, 0], 0);
        fx.direct_list.set_compute_root_descriptor_table(1, fx.csu_gpu_gpu(base_slot + i));
        fx.direct_list.dispatch(1, 1, 1);
    }
    fx.direct_list.resource_barrier_transition(&uav, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
    fx.direct_list.copy_buffer_region(&rb, 0, &uav, 0, (SLOTS * 4) as u64);
    fx.close_and_exec_direct(wd, "desc_table_64")?;

    let out = fx.read_readback_buffer(&rb, SLOTS * 4)?;
    let words: &[u32] = bytemuck::cast_slice(&out);
    if words != src_data.as_slice() {
        return Err("64-entry CBV_SRV_UAV descriptor table mismatch".to_string());
    }
    Ok("64-entry shader-visible CBV_SRV_UAV descriptor table verified across all 64 slots".to_string())
}

fn test_sampler_heap_point_vs_linear(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    // Create a 2x1 texture: texel 0 = black (0,0,0,1), texel 1 = white (1,1,1,1).
    // Sample at UV = (0.5, 0.5) (exact boundary between texels):
    //   POINT -> ~0 or ~255 (hard step); LINEAR -> ~128 (50% blend)!
    const HLSL_PS: &str = r#"
    Texture2D<float4> gTex : register(t0);
    SamplerState gSamp : register(s0);
    float4 main() : SV_Target0 {
        return gTex.Sample(gSamp, float2(0.5, 0.5));
    }
    "#;
    let r_srv = [desc_range(D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 0)];
    let r_smp = [desc_range(D3D12_DESCRIPTOR_RANGE_TYPE_SAMPLER, 1, 0)];
    let params = [
        root_param_table(&r_srv, D3D12_SHADER_VISIBILITY_PIXEL),
        root_param_table(&r_smp, D3D12_SHADER_VISIBILITY_PIXEL),
    ];
    let rs = fx.create_root_signature(&params, &[], D3D12_ROOT_SIGNATURE_FLAG_NONE)?;
    let vs = fx.compile_hlsl("vs_fullscreen", HLSL_VS_FULLSCREEN, "main", "vs_5_0")?;
    let ps = fx.compile_hlsl("ps_samp_mid", HLSL_PS, "main", "ps_5_0")?;
    let pdesc = D3d12GraphicsPipelineStateDesc::for_shaders(&rs, &vs, &ps, DXGI_FORMAT_R8G8B8A8_UNORM);
    let pso = fx.create_graphics_pso(&pdesc)?;

    // Upload 2x1 texture
    let sdesc = tex2d_desc(2, 1, DXGI_FORMAT_R8G8B8A8_UNORM, 1, 1, 1, D3D12_RESOURCE_FLAG_NONE);
    let (lay, _, _, tot) = fx.device.get_copyable_footprints(&sdesc);
    let mut src_bytes = vec![0u8; tot.max(256) as usize];
    src_bytes[0..4].copy_from_slice(&[0, 0, 0, 255]);
    src_bytes[4..8].copy_from_slice(&[255, 255, 255, 255]);
    let up = fx.create_upload_buffer_with_bytes(&src_bytes)?;
    let src_tex = fx.create_tex2d(&sdesc, D3D12_RESOURCE_STATE_COPY_DEST, None)?;
    fx.device.create_shader_resource_view(&src_tex, None, fx.csu_gpu_cpu(30));

    // Create POINT sampler at slot 0 and LINEAR sampler at slot 1 in sampler_gpu_heap
    let mk_samp = |filter: u32| D3d12SamplerDesc {
        filter,
        address_u: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        address_v: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        address_w: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        mip_lod_bias: 0.0,
        max_anisotropy: 1,
        comparison_func: D3D12_COMPARISON_FUNC_NEVER,
        border_color: [0.0; 4],
        min_lod: 0.0,
        max_lod: f32::MAX,
    };
    fx.device.create_sampler(&mk_samp(D3D12_FILTER_MIN_MAG_MIP_POINT), fx.sampler_gpu_cpu(0));
    fx.device.create_sampler(&mk_samp(D3D12_FILTER_MIN_MAG_MIP_LINEAR), fx.sampler_gpu_cpu(1));

    let rt_desc = tex2d_desc(16, 16, DXGI_FORMAT_R8G8B8A8_UNORM, 1, 1, 1, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
    let rt_pt = fx.create_tex2d(&rt_desc, D3D12_RESOURCE_STATE_RENDER_TARGET, None)?;
    let rt_lin = fx.create_tex2d(&rt_desc, D3D12_RESOURCE_STATE_RENDER_TARGET, None)?;
    fx.device.create_render_target_view(&rt_pt, None, fx.rtv_cpu(0));
    fx.device.create_render_target_view(&rt_lin, None, fx.rtv_cpu(1));

    fx.reset_direct()?;
    let dst_loc = D3d12TextureCopyLocation {
        resource: src_tex.as_ptr(),
        copy_type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        u: D3d12TextureCopyLocationUnion { subresource_index: 0 },
    };
    let src_loc = D3d12TextureCopyLocation {
        resource: up.as_ptr(),
        copy_type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        u: D3d12TextureCopyLocationUnion { placed_footprint: lay },
    };
    fx.direct_list.copy_texture_region(&dst_loc, 0, 0, 0, &src_loc, None);
    fx.direct_list.resource_barrier_transition(&src_tex, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);

    fx.direct_list.set_descriptor_heaps(&[&fx.csu_gpu_heap, &fx.sampler_gpu_heap]);
    fx.direct_list.set_graphics_root_signature(&rs);
    fx.direct_list.set_pipeline_state(&pso);
    fx.direct_list.set_graphics_root_descriptor_table(0, fx.csu_gpu_gpu(30));
    fx.direct_list.rs_set_viewports(&[viewport(16, 16)]);
    fx.direct_list.rs_set_scissor_rects(&[scissor_rect(16, 16)]);
    fx.direct_list.ia_set_primitive_topology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);

    // Draw POINT
    fx.direct_list.set_graphics_root_descriptor_table(1, fx.sampler_gpu_gpu(0));
    fx.direct_list.om_set_render_targets(&[fx.rtv_cpu(0)], None);
    fx.direct_list.draw_instanced(3, 1, 0, 0);

    // Draw LINEAR
    fx.direct_list.set_graphics_root_descriptor_table(1, fx.sampler_gpu_gpu(1));
    fx.direct_list.om_set_render_targets(&[fx.rtv_cpu(1)], None);
    fx.direct_list.draw_instanced(3, 1, 0, 0);
    fx.close_and_exec_direct(wd, "sampler_heap")?;

    let (p_pt, _) = fx.readback_texture_subresource(&rt_pt, &rt_desc, 0, D3D12_RESOURCE_STATE_RENDER_TARGET, wd)?;
    let (p_lin, _) = fx.readback_texture_subresource(&rt_lin, &rt_desc, 0, D3D12_RESOURCE_STATE_RENDER_TARGET, wd)?;
    let pt_r = p_pt[0];
    let lin_r = p_lin[0];
    if (pt_r != 0 && pt_r != 255) || (lin_r as i32 - 128).abs() > 6 {
        return Err(format!("SAMPLER heap point vs linear mismatch: point.r={pt_r} linear.r={lin_r}"));
    }
    Ok(format!("SAMPLER descriptor heap verified (point.r={pt_r}, linear.r={lin_r})"))
}

fn test_static_samplers_address_modes(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    // 2x1 tex: [Red, Blue]. Sample at u = 1.25 with 4 static samplers:
    //   s0 WRAP   -> u=0.25 -> Red
    //   s1 CLAMP  -> u=1.0  -> Blue
    //   s2 MIRROR -> u=0.75 -> Blue
    //   s3 BORDER(opaque white) -> White
    const HLSL_PS: &str = r#"
    Texture2D<float4> gTex : register(t0);
    SamplerState sWrap   : register(s0);
    SamplerState sClamp  : register(s1);
    SamplerState sMirror : register(s2);
    SamplerState sBorder : register(s3);
    struct PSIn { float4 pos : SV_Position; float2 uv : TEXCOORD0; };
    float4 main(PSIn i) : SV_Target0 {
        if (i.uv.x < 0.25) return gTex.Sample(sWrap,   float2(1.25, 0.5));
        if (i.uv.x < 0.50) return gTex.Sample(sClamp,  float2(1.25, 0.5));
        if (i.uv.x < 0.75) return gTex.Sample(sMirror, float2(1.25, 0.5));
        return gTex.Sample(sBorder, float2(1.25, 0.5));
    }
    "#;
    let mk_static = |reg: u32, mode: u32, border: u32| D3d12StaticSamplerDesc {
        filter: D3D12_FILTER_MIN_MAG_MIP_POINT,
        address_u: mode,
        address_v: mode,
        address_w: mode,
        mip_lod_bias: 0.0,
        max_anisotropy: 1,
        comparison_func: D3D12_COMPARISON_FUNC_NEVER,
        border_color: border,
        min_lod: 0.0,
        max_lod: f32::MAX,
        shader_register: reg,
        register_space: 0,
        shader_visibility: D3D12_SHADER_VISIBILITY_PIXEL,
    };
    let statics = [
        mk_static(0, D3D12_TEXTURE_ADDRESS_MODE_WRAP, D3D12_STATIC_BORDER_COLOR_OPAQUE_BLACK),
        mk_static(1, D3D12_TEXTURE_ADDRESS_MODE_CLAMP, D3D12_STATIC_BORDER_COLOR_OPAQUE_BLACK),
        mk_static(2, D3D12_TEXTURE_ADDRESS_MODE_MIRROR, D3D12_STATIC_BORDER_COLOR_OPAQUE_BLACK),
        mk_static(3, D3D12_TEXTURE_ADDRESS_MODE_BORDER, D3D12_STATIC_BORDER_COLOR_OPAQUE_WHITE),
    ];
    let r_srv = [desc_range(D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 0)];
    let params = [root_param_table(&r_srv, D3D12_SHADER_VISIBILITY_PIXEL)];
    let rs = fx.create_root_signature(&params, &statics, D3D12_ROOT_SIGNATURE_FLAG_NONE)?;
    let vs = fx.compile_hlsl("vs_fullscreen", HLSL_VS_FULLSCREEN, "main", "vs_5_0")?;
    let ps = fx.compile_hlsl("ps_static_samplers", HLSL_PS, "main", "ps_5_0")?;
    let pdesc = D3d12GraphicsPipelineStateDesc::for_shaders(&rs, &vs, &ps, DXGI_FORMAT_R8G8B8A8_UNORM);
    let pso = fx.create_graphics_pso(&pdesc)?;

    let sdesc = tex2d_desc(2, 1, DXGI_FORMAT_R8G8B8A8_UNORM, 1, 1, 1, D3D12_RESOURCE_FLAG_NONE);
    let (lay, _, _, tot) = fx.device.get_copyable_footprints(&sdesc);
    let mut src_bytes = vec![0u8; tot.max(256) as usize];
    src_bytes[0..4].copy_from_slice(&[255, 0, 0, 255]);
    src_bytes[4..8].copy_from_slice(&[0, 0, 255, 255]);
    let up = fx.create_upload_buffer_with_bytes(&src_bytes)?;
    let src_tex = fx.create_tex2d(&sdesc, D3D12_RESOURCE_STATE_COPY_DEST, None)?;
    fx.device.create_shader_resource_view(&src_tex, None, fx.csu_gpu_cpu(31));

    let rt_desc = tex2d_desc(64, 16, DXGI_FORMAT_R8G8B8A8_UNORM, 1, 1, 1, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
    let rt = fx.create_tex2d(&rt_desc, D3D12_RESOURCE_STATE_RENDER_TARGET, None)?;
    fx.device.create_render_target_view(&rt, None, fx.rtv_cpu(0));

    fx.reset_direct()?;
    let dst_loc = D3d12TextureCopyLocation {
        resource: src_tex.as_ptr(),
        copy_type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        u: D3d12TextureCopyLocationUnion { subresource_index: 0 },
    };
    let src_loc = D3d12TextureCopyLocation {
        resource: up.as_ptr(),
        copy_type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        u: D3d12TextureCopyLocationUnion { placed_footprint: lay },
    };
    fx.direct_list.copy_texture_region(&dst_loc, 0, 0, 0, &src_loc, None);
    fx.direct_list.resource_barrier_transition(&src_tex, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
    fx.direct_list.set_descriptor_heaps(&[&fx.csu_gpu_heap]);
    fx.direct_list.set_graphics_root_signature(&rs);
    fx.direct_list.set_pipeline_state(&pso);
    fx.direct_list.set_graphics_root_descriptor_table(0, fx.csu_gpu_gpu(31));
    fx.direct_list.rs_set_viewports(&[viewport(64, 16)]);
    fx.direct_list.rs_set_scissor_rects(&[scissor_rect(64, 16)]);
    fx.direct_list.om_set_render_targets(&[fx.rtv_cpu(0)], None);
    fx.direct_list.ia_set_primitive_topology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    fx.direct_list.draw_instanced(3, 1, 0, 0);
    fx.close_and_exec_direct(wd, "static_samplers")?;

    let (pix, lay_out) = fx.readback_texture_subresource(&rt, &rt_desc, 0, D3D12_RESOURCE_STATE_RENDER_TARGET, wd)?;
    let row = 8 * lay_out.footprint.row_pitch as usize;
    let p_wrap = &pix[row + 8 * 4..][..4];
    let p_clamp = &pix[row + 24 * 4..][..4];
    let p_mirror = &pix[row + 40 * 4..][..4];
    let p_border = &pix[row + 56 * 4..][..4];
    if p_wrap != [255, 0, 0, 255]
        || p_clamp != [0, 0, 255, 255]
        || p_mirror != [0, 0, 255, 255]
        || p_border != [255, 255, 255, 255]
    {
        return Err(format!("static samplers mismatch: wrap={p_wrap:?} clamp={p_clamp:?} mirror={p_mirror:?} border={p_border:?}"));
    }
    Ok("4 static samplers (WRAP, CLAMP, MIRROR, BORDER_WHITE) verified".to_string())
}

fn test_copy_descriptors_simple(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    // Stage 16 SRV descriptors in CPU-only heap `csu_cpu_heap`, copy to shader-visible `csu_gpu_heap`
    // via `CopyDescriptorsSimple`, then execute GPU compute reading all 16!
    const N: usize = 16;
    const HLSL: &str = r#"
    cbuffer SlotCB : register(b0) { uint gSlot; uint3 gPad; };
    StructuredBuffer<uint> gIn : register(t0);
    RWStructuredBuffer<uint> gOut : register(u0);
    [numthreads(1, 1, 1)]
    void main() { gOut[gSlot] = gIn[0]; }
    "#;
    let range = [desc_range(D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 0)];
    let params = [
        root_param_constants(0, 4, D3D12_SHADER_VISIBILITY_ALL),
        root_param_table(&range, D3D12_SHADER_VISIBILITY_ALL),
        root_param_inline(D3D12_ROOT_PARAMETER_TYPE_UAV, 0, D3D12_SHADER_VISIBILITY_ALL),
    ];
    let rs = fx.create_root_signature(&params, &[], D3D12_ROOT_SIGNATURE_FLAG_NONE)?;
    let cs = fx.compile_hlsl("cs_desc_table_slot", HLSL, "main", "cs_5_0")?;
    let pso = fx.create_compute_pso(&rs, &cs)?;

    let src_data: Vec<u32> = (0..N as u32).map(|i| 0xC091_0000 + i * 13).collect();
    let src_buf = fx.create_upload_buffer_with_bytes(bytemuck::cast_slice(&src_data))?;
    let uav = fx.create_buffer(D3D12_HEAP_TYPE_DEFAULT, (N * 4) as u64, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)?;
    let rb = fx.create_buffer(D3D12_HEAP_TYPE_READBACK, (N * 4) as u64, 0, D3D12_RESOURCE_STATE_COPY_DEST)?;

    for i in 0..N {
        let srv = D3d12ShaderResourceViewDesc {
            format: DXGI_FORMAT_UNKNOWN,
            view_dimension: D3D12_SRV_DIMENSION_BUFFER,
            shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            u: D3d12SrvUnion {
                buffer: D3d12BufferSrv {
                    first_element: i as u64,
                    num_elements: 1,
                    structure_byte_stride: 4,
                    flags: D3D12_BUFFER_SRV_FLAG_NONE,
                },
            },
        };
        fx.device.create_shader_resource_view(&src_buf, Some(&srv), fx.csu_cpu_cpu(10 + i));
    }
    fx.device.copy_descriptors_simple(
        N as u32,
        fx.csu_gpu_cpu(150),
        fx.csu_cpu_cpu(10),
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
    );

    fx.reset_direct()?;
    fx.direct_list.set_descriptor_heaps(&[&fx.csu_gpu_heap]);
    fx.direct_list.set_compute_root_signature(&rs);
    fx.direct_list.set_pipeline_state(&pso);
    fx.direct_list.set_compute_root_uav(2, uav.get_gpu_virtual_address());
    for i in 0..N {
        fx.direct_list.set_compute_root_32bit_constants(0, &[i as u32, 0, 0, 0], 0);
        fx.direct_list.set_compute_root_descriptor_table(1, fx.csu_gpu_gpu(150 + i));
        fx.direct_list.dispatch(1, 1, 1);
    }
    fx.direct_list.resource_barrier_transition(&uav, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
    fx.direct_list.copy_buffer_region(&rb, 0, &uav, 0, (N * 4) as u64);
    fx.close_and_exec_direct(wd, "copy_desc_simple")?;

    let out = fx.read_readback_buffer(&rb, N * 4)?;
    let words: &[u32] = bytemuck::cast_slice(&out);
    if words != src_data.as_slice() {
        return Err("CopyDescriptorsSimple GPU readback mismatch".to_string());
    }
    Ok("CopyDescriptorsSimple (16 CPU->GPU CBV_SRV_UAV descriptors) verified".to_string())
}

fn test_cbv_descriptor_table(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    let range = [desc_range(D3D12_DESCRIPTOR_RANGE_TYPE_CBV, 1, 0)];
    let params = [root_param_table(&range, D3D12_SHADER_VISIBILITY_PIXEL)];
    let rs = fx.create_root_signature(&params, &[], D3D12_ROOT_SIGNATURE_FLAG_NONE)?;
    let vs = fx.compile_hlsl("vs_fullscreen", HLSL_VS_FULLSCREEN, "main", "vs_5_0")?;
    let ps = fx.compile_hlsl("ps_solid_const", HLSL_PS_SOLID_CONST, "main", "ps_5_0")?;
    let pdesc = D3d12GraphicsPipelineStateDesc::for_shaders(&rs, &vs, &ps, DXGI_FORMAT_R8G8B8A8_UNORM);
    let pso = fx.create_graphics_pso(&pdesc)?;

    let mut cb_bytes = [0u8; 256];
    let col: [f32; 4] = [0.25, 0.5, 1.0, 1.0];
    cb_bytes[..16].copy_from_slice(bytemuck::cast_slice(&col));
    let cb = fx.create_upload_buffer_with_bytes(&cb_bytes)?;
    fx.device.create_constant_buffer_view(
        &D3d12ConstantBufferViewDesc {
            buffer_location: cb.get_gpu_virtual_address(),
            size_in_bytes: 256,
        },
        fx.csu_gpu_cpu(40),
    );

    let rt_desc = tex2d_desc(16, 16, DXGI_FORMAT_R8G8B8A8_UNORM, 1, 1, 1, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
    let rt = fx.create_tex2d(&rt_desc, D3D12_RESOURCE_STATE_RENDER_TARGET, None)?;
    fx.device.create_render_target_view(&rt, None, fx.rtv_cpu(0));

    fx.reset_direct()?;
    fx.direct_list.set_descriptor_heaps(&[&fx.csu_gpu_heap]);
    fx.direct_list.set_graphics_root_signature(&rs);
    fx.direct_list.set_pipeline_state(&pso);
    fx.direct_list.set_graphics_root_descriptor_table(0, fx.csu_gpu_gpu(40));
    fx.direct_list.rs_set_viewports(&[viewport(16, 16)]);
    fx.direct_list.rs_set_scissor_rects(&[scissor_rect(16, 16)]);
    fx.direct_list.om_set_render_targets(&[fx.rtv_cpu(0)], None);
    fx.direct_list.ia_set_primitive_topology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    fx.direct_list.draw_instanced(3, 1, 0, 0);
    fx.close_and_exec_direct(wd, "cbv_desc_table")?;

    let (pix, _) = fx.readback_texture_subresource(&rt, &rt_desc, 0, D3D12_RESOURCE_STATE_RENDER_TARGET, wd)?;
    let px = &pix[..4];
    if (px[0] as i32 - 64).abs() > 2 || (px[1] as i32 - 128).abs() > 2 || px[2] != 255 {
        return Err(format!("CBV descriptor table mismatch: got={px:?}"));
    }
    Ok(format!("CreateConstantBufferView + descriptor table verified (RGBA={px:?})"))
}

// ============================================================================
// 2. Graphics PSO Variants & Draw Modes (17 tests)
// ============================================================================

fn run_blend_test(
    fx: &Dx12Fixture,
    wd: &WatchdogHandle,
    rt_blend: D3d12RenderTargetBlendDesc,
    bg: [f32; 4],
    src: [f32; 4],
    exp: [u8; 4],
    label: &str,
) -> Result<String, String> {
    let params = [root_param_constants(0, 4, D3D12_SHADER_VISIBILITY_PIXEL)];
    let rs = fx.create_root_signature(&params, &[], D3D12_ROOT_SIGNATURE_FLAG_NONE)?;
    let vs = fx.compile_hlsl("vs_fullscreen", HLSL_VS_FULLSCREEN, "main", "vs_5_0")?;
    let ps = fx.compile_hlsl("ps_solid_const", HLSL_PS_SOLID_CONST, "main", "ps_5_0")?;
    let mut pdesc = D3d12GraphicsPipelineStateDesc::for_shaders(&rs, &vs, &ps, DXGI_FORMAT_R8G8B8A8_UNORM);
    pdesc.blend_state.render_target[0] = rt_blend;
    let pso = fx.create_graphics_pso(&pdesc)?;

    let tdesc = tex2d_desc(16, 16, DXGI_FORMAT_R8G8B8A8_UNORM, 1, 1, 1, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
    let rt = fx.create_tex2d(&tdesc, D3D12_RESOURCE_STATE_RENDER_TARGET, None)?;
    fx.device.create_render_target_view(&rt, None, fx.rtv_cpu(0));

    fx.reset_direct()?;
    fx.direct_list.clear_render_target_view(fx.rtv_cpu(0), &bg, None);
    fx.direct_list.set_graphics_root_signature(&rs);
    fx.direct_list.set_pipeline_state(&pso);
    let cbits = [src[0].to_bits(), src[1].to_bits(), src[2].to_bits(), src[3].to_bits()];
    fx.direct_list.set_graphics_root_32bit_constants(0, &cbits, 0);
    fx.direct_list.rs_set_viewports(&[viewport(16, 16)]);
    fx.direct_list.rs_set_scissor_rects(&[scissor_rect(16, 16)]);
    fx.direct_list.om_set_render_targets(&[fx.rtv_cpu(0)], None);
    fx.direct_list.ia_set_primitive_topology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    fx.direct_list.draw_instanced(3, 1, 0, 0);
    fx.close_and_exec_direct(wd, label)?;

    let (pix, _) = fx.readback_texture_subresource(&rt, &tdesc, 0, D3D12_RESOURCE_STATE_RENDER_TARGET, wd)?;
    let px = &pix[..4];
    for c in 0..4 {
        if (px[c] as i32 - exp[c] as i32).abs() > 4 {
            return Err(format!("{label} blend mismatch: expected={exp:?} got={px:?}"));
        }
    }
    Ok(format!("{label} verified (RGBA={px:?})"))
}

fn test_blend_alpha(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    let b = D3d12RenderTargetBlendDesc {
        blend_enable: 1,
        src_blend: D3D12_BLEND_SRC_ALPHA,
        dest_blend: D3D12_BLEND_INV_SRC_ALPHA,
        blend_op: D3D12_BLEND_OP_ADD,
        src_blend_alpha: D3D12_BLEND_ONE,
        dest_blend_alpha: D3D12_BLEND_ZERO,
        ..Default::default()
    };
    run_blend_test(fx, wd, b, [0.2, 0.8, 0.0, 1.0], [1.0, 0.0, 0.6, 0.5], [153, 102, 76, 128], "blend_alpha")
}

fn test_blend_additive(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    let b = D3d12RenderTargetBlendDesc {
        blend_enable: 1,
        src_blend: D3D12_BLEND_ONE,
        dest_blend: D3D12_BLEND_ONE,
        blend_op: D3D12_BLEND_OP_ADD,
        src_blend_alpha: D3D12_BLEND_ONE,
        dest_blend_alpha: D3D12_BLEND_ONE,
        blend_op_alpha: D3D12_BLEND_OP_ADD,
        ..Default::default()
    };
    run_blend_test(fx, wd, b, [0.2, 0.3, 0.4, 1.0], [0.5, 0.4, 0.2, 0.0], [178, 178, 153, 255], "blend_additive")
}

fn test_blend_subtract(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    let b = D3d12RenderTargetBlendDesc {
        blend_enable: 1,
        src_blend: D3D12_BLEND_ONE,
        dest_blend: D3D12_BLEND_ONE,
        blend_op: D3D12_BLEND_OP_REV_SUBTRACT,
        src_blend_alpha: D3D12_BLEND_ONE,
        dest_blend_alpha: D3D12_BLEND_ONE,
        blend_op_alpha: D3D12_BLEND_OP_ADD,
        ..Default::default()
    };
    run_blend_test(fx, wd, b, [0.8, 0.6, 0.4, 1.0], [0.3, 0.2, 0.4, 0.0], [128, 102, 0, 255], "blend_rev_subtract")
}

fn test_blend_min(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    let b = D3d12RenderTargetBlendDesc {
        blend_enable: 1,
        src_blend: D3D12_BLEND_ONE,
        dest_blend: D3D12_BLEND_ONE,
        blend_op: D3D12_BLEND_OP_MIN,
        blend_op_alpha: D3D12_BLEND_OP_MIN,
        ..Default::default()
    };
    run_blend_test(fx, wd, b, [0.8, 0.2, 0.6, 1.0], [0.3, 0.7, 0.4, 1.0], [76, 51, 102, 255], "blend_min")
}

fn test_blend_max(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    let b = D3d12RenderTargetBlendDesc {
        blend_enable: 1,
        src_blend: D3D12_BLEND_ONE,
        dest_blend: D3D12_BLEND_ONE,
        blend_op: D3D12_BLEND_OP_MAX,
        blend_op_alpha: D3D12_BLEND_OP_MAX,
        ..Default::default()
    };
    run_blend_test(fx, wd, b, [0.8, 0.2, 0.6, 1.0], [0.3, 0.7, 0.4, 1.0], [204, 178, 153, 255], "blend_max")
}

fn test_blend_write_mask(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    let b = D3d12RenderTargetBlendDesc {
        blend_enable: 0,
        render_target_write_mask: 0x1 | 0x4, // R and B only; G and A preserved from bg!
        ..Default::default()
    };
    run_blend_test(fx, wd, b, [0.0, 0.8, 0.0, 1.0], [1.0, 0.0, 0.6, 0.0], [255, 204, 153, 255], "blend_write_mask_rb")
}

fn run_cull_test(fx: &Dx12Fixture, wd: &WatchdogHandle, cull_mode: u32, expect_left: bool, expect_right: bool, label: &str) -> Result<String, String> {
    // Left tri = CW (front), Right tri = CCW (back)
    const HLSL_VS_TWO_TRIS: &str = r#"
    float4 main(uint vid : SV_VertexID) : SV_Position {
        float2 p[6] = {
            // Left (CW = front)
            float2(-0.9, -0.5), float2(-0.5, 0.5), float2(-0.1, -0.5),
            // Right (CCW = back)
            float2( 0.1, -0.5), float2( 0.9,-0.5), float2( 0.5,  0.5)
        };
        return float4(p[vid], 0.5, 1.0);
    }
    "#;
    let params = [root_param_constants(0, 4, D3D12_SHADER_VISIBILITY_PIXEL)];
    let rs = fx.create_root_signature(&params, &[], D3D12_ROOT_SIGNATURE_FLAG_NONE)?;
    let vs = fx.compile_hlsl("vs_two_tris_winding", HLSL_VS_TWO_TRIS, "main", "vs_5_0")?;
    let ps = fx.compile_hlsl("ps_solid_const", HLSL_PS_SOLID_CONST, "main", "ps_5_0")?;
    let mut pdesc = D3d12GraphicsPipelineStateDesc::for_shaders(&rs, &vs, &ps, DXGI_FORMAT_R8G8B8A8_UNORM);
    pdesc.rasterizer_state.cull_mode = cull_mode;
    pdesc.rasterizer_state.front_counter_clockwise = 0;
    let pso = fx.create_graphics_pso(&pdesc)?;

    let tdesc = tex2d_desc(64, 32, DXGI_FORMAT_R8G8B8A8_UNORM, 1, 1, 1, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
    let rt = fx.create_tex2d(&tdesc, D3D12_RESOURCE_STATE_RENDER_TARGET, None)?;
    fx.device.create_render_target_view(&rt, None, fx.rtv_cpu(0));

    fx.reset_direct()?;
    fx.direct_list.clear_render_target_view(fx.rtv_cpu(0), &[0.0, 0.0, 0.0, 1.0], None);
    fx.direct_list.set_graphics_root_signature(&rs);
    fx.direct_list.set_pipeline_state(&pso);
    let red: [u32; 4] = [1.0f32.to_bits(), 0, 0, 1.0f32.to_bits()];
    fx.direct_list.set_graphics_root_32bit_constants(0, &red, 0);
    fx.direct_list.rs_set_viewports(&[viewport(64, 32)]);
    fx.direct_list.rs_set_scissor_rects(&[scissor_rect(64, 32)]);
    fx.direct_list.om_set_render_targets(&[fx.rtv_cpu(0)], None);
    fx.direct_list.ia_set_primitive_topology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    fx.direct_list.draw_instanced(6, 1, 0, 0);
    fx.close_and_exec_direct(wd, label)?;

    let (pix, lay) = fx.readback_texture_subresource(&rt, &tdesc, 0, D3D12_RESOURCE_STATE_RENDER_TARGET, wd)?;
    let row = 18 * lay.footprint.row_pitch as usize;
    let left_hit = pix[row + 16 * 4] > 200;
    let right_hit = pix[row + 48 * 4] > 200;
    if left_hit != expect_left || right_hit != expect_right {
        return Err(format!("{label} cull mismatch: left={left_hit} (exp {expect_left}), right={right_hit} (exp {expect_right})"));
    }
    Ok(format!("{label} verified (left_drawn={left_hit}, right_drawn={right_hit})"))
}

fn test_raster_cull_none(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    run_cull_test(fx, wd, D3D12_CULL_MODE_NONE, true, true, "cull_none")
}

fn test_raster_cull_back(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    run_cull_test(fx, wd, D3D12_CULL_MODE_BACK, true, false, "cull_back")
}

fn test_raster_cull_front(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    run_cull_test(fx, wd, D3D12_CULL_MODE_FRONT, false, true, "cull_front")
}

fn test_raster_scissor_clip(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    let params = [root_param_constants(0, 4, D3D12_SHADER_VISIBILITY_PIXEL)];
    let rs = fx.create_root_signature(&params, &[], D3D12_ROOT_SIGNATURE_FLAG_NONE)?;
    let vs = fx.compile_hlsl("vs_fullscreen", HLSL_VS_FULLSCREEN, "main", "vs_5_0")?;
    let ps = fx.compile_hlsl("ps_solid_const", HLSL_PS_SOLID_CONST, "main", "ps_5_0")?;
    let pdesc = D3d12GraphicsPipelineStateDesc::for_shaders(&rs, &vs, &ps, DXGI_FORMAT_R8G8B8A8_UNORM);
    let pso = fx.create_graphics_pso(&pdesc)?;

    let tdesc = tex2d_desc(64, 64, DXGI_FORMAT_R8G8B8A8_UNORM, 1, 1, 1, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
    let rt = fx.create_tex2d(&tdesc, D3D12_RESOURCE_STATE_RENDER_TARGET, None)?;
    fx.device.create_render_target_view(&rt, None, fx.rtv_cpu(0));

    fx.reset_direct()?;
    fx.direct_list.clear_render_target_view(fx.rtv_cpu(0), &[0.0, 0.0, 1.0, 1.0], None);
    fx.direct_list.set_graphics_root_signature(&rs);
    fx.direct_list.set_pipeline_state(&pso);
    let red: [u32; 4] = [1.0f32.to_bits(), 0, 0, 1.0f32.to_bits()];
    fx.direct_list.set_graphics_root_32bit_constants(0, &red, 0);
    fx.direct_list.rs_set_viewports(&[viewport(64, 64)]);
    fx.direct_list.rs_set_scissor_rects(&[D3d12Rect { left: 16, top: 16, right: 48, bottom: 48 }]);
    fx.direct_list.om_set_render_targets(&[fx.rtv_cpu(0)], None);
    fx.direct_list.ia_set_primitive_topology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    fx.direct_list.draw_instanced(3, 1, 0, 0);
    fx.close_and_exec_direct(wd, "scissor_clip")?;

    let (pix, lay) = fx.readback_texture_subresource(&rt, &tdesc, 0, D3D12_RESOURCE_STATE_RENDER_TARGET, wd)?;
    let pitch = lay.footprint.row_pitch as usize;
    let inside = &pix[32 * pitch + 32 * 4..][..4];
    let out1 = &pix[8 * pitch + 8 * 4..][..4];
    let out2 = &pix[56 * pitch + 56 * 4..][..4];
    if inside != [255, 0, 0, 255] || out1 != [0, 0, 255, 255] || out2 != [0, 0, 255, 255] {
        return Err(format!("scissor clip mismatch: inside={inside:?} out1={out1:?} out2={out2:?}"));
    }
    Ok("RSSetScissorRects [16..48, 16..48] clip verified".to_string())
}

fn test_raster_depth_bias(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    let params = [root_param_constants(0, 12, D3D12_SHADER_VISIBILITY_ALL)];
    let rs = fx.create_root_signature(&params, &[], D3D12_ROOT_SIGNATURE_FLAG_NONE)?;
    let vs = fx.compile_hlsl("vs_rect_const", HLSL_VS_RECT_CONST, "main", "vs_5_0")?;
    let ps = fx.compile_hlsl("ps_color_in", HLSL_PS_COLOR_IN, "main", "ps_5_0")?;

    let mut p0 = D3d12GraphicsPipelineStateDesc::for_shaders(&rs, &vs, &ps, DXGI_FORMAT_R8G8B8A8_UNORM);
    p0.dsv_format = DXGI_FORMAT_D32_FLOAT;
    p0.depth_stencil_state.depth_enable = 1;
    p0.depth_stencil_state.depth_func = D3D12_COMPARISON_FUNC_LESS;
    let pso_nobias = fx.create_graphics_pso(&p0)?;

    let mut p1 = p0;
    p1.rasterizer_state.depth_bias = -10000;
    let pso_bias = fx.create_graphics_pso(&p1)?;

    let rt_desc = tex2d_desc(32, 32, DXGI_FORMAT_R8G8B8A8_UNORM, 1, 1, 1, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
    let ds_desc = tex2d_desc(32, 32, DXGI_FORMAT_D32_FLOAT, 1, 1, 1, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL);
    let rt = fx.create_tex2d(&rt_desc, D3D12_RESOURCE_STATE_RENDER_TARGET, None)?;
    let dcv = clear_value_ds(DXGI_FORMAT_D32_FLOAT, 1.0, 0);
    let ds = fx.create_tex2d(&ds_desc, D3D12_RESOURCE_STATE_DEPTH_WRITE, Some(&dcv))?;
    fx.device.create_render_target_view(&rt, None, fx.rtv_cpu(0));
    fx.device.create_depth_stencil_view(&ds, None, fx.dsv_cpu(0));
    let dsv = fx.dsv_cpu(0);

    fx.reset_direct()?;
    fx.direct_list.clear_render_target_view(fx.rtv_cpu(0), &[0.0, 0.0, 0.0, 1.0], None);
    fx.direct_list.clear_depth_stencil_view(dsv, D3D12_CLEAR_FLAG_DEPTH, 1.0, 0);
    fx.direct_list.set_graphics_root_signature(&rs);
    fx.direct_list.rs_set_viewports(&[viewport(32, 32)]);
    fx.direct_list.rs_set_scissor_rects(&[scissor_rect(32, 32)]);
    fx.direct_list.om_set_render_targets(&[fx.rtv_cpu(0)], Some(&dsv));
    fx.direct_list.ia_set_primitive_topology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);

    // Draw green at z=0.5 without bias
    fx.direct_list.set_pipeline_state(&pso_nobias);
    let c_green: [f32; 12] = [-1.0, -1.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.5, 0.0, 0.0, 0.0];
    fx.direct_list.set_graphics_root_32bit_constants(0, bytemuck::cast_slice(&c_green), 0);
    fx.direct_list.draw_instanced(6, 1, 0, 0);

    // Draw red at SAME z=0.5 WITH negative depth bias -> passes LESS!
    fx.direct_list.set_pipeline_state(&pso_bias);
    let c_red: [f32; 12] = [-1.0, -1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.5, 0.0, 0.0, 0.0];
    fx.direct_list.set_graphics_root_32bit_constants(0, bytemuck::cast_slice(&c_red), 0);
    fx.direct_list.draw_instanced(6, 1, 0, 0);
    fx.close_and_exec_direct(wd, "depth_bias")?;

    let (pix, lay) = fx.readback_texture_subresource(&rt, &rt_desc, 0, D3D12_RESOURCE_STATE_RENDER_TARGET, wd)?;
    let px = &pix[16 * lay.footprint.row_pitch as usize + 16 * 4..][..4];
    if px != [255, 0, 0, 255] {
        return Err(format!("depth bias failed on coplanar quads: expected red, got={px:?}"));
    }
    Ok("Rasterizer DepthBias (-10000) broke coplanar z=0.5 tie under LESS".to_string())
}

fn test_depth_write_disabled(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    let params = [root_param_constants(0, 12, D3D12_SHADER_VISIBILITY_ALL)];
    let rs = fx.create_root_signature(&params, &[], D3D12_ROOT_SIGNATURE_FLAG_NONE)?;
    let vs = fx.compile_hlsl("vs_rect_const", HLSL_VS_RECT_CONST, "main", "vs_5_0")?;
    let ps = fx.compile_hlsl("ps_color_in", HLSL_PS_COLOR_IN, "main", "ps_5_0")?;
    let mut pdesc = D3d12GraphicsPipelineStateDesc::for_shaders(&rs, &vs, &ps, DXGI_FORMAT_R8G8B8A8_UNORM);
    pdesc.dsv_format = DXGI_FORMAT_D32_FLOAT;
    pdesc.depth_stencil_state.depth_enable = 1;
    pdesc.depth_stencil_state.depth_write_mask = D3D12_DEPTH_WRITE_MASK_ZERO;
    pdesc.depth_stencil_state.depth_func = D3D12_COMPARISON_FUNC_LESS;
    let pso = fx.create_graphics_pso(&pdesc)?;

    let rt_desc = tex2d_desc(16, 16, DXGI_FORMAT_R8G8B8A8_UNORM, 1, 1, 1, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
    let ds_desc = tex2d_desc(16, 16, DXGI_FORMAT_D32_FLOAT, 1, 1, 1, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL);
    let rt = fx.create_tex2d(&rt_desc, D3D12_RESOURCE_STATE_RENDER_TARGET, None)?;
    let dcv = clear_value_ds(DXGI_FORMAT_D32_FLOAT, 1.0, 0);
    let ds = fx.create_tex2d(&ds_desc, D3D12_RESOURCE_STATE_DEPTH_WRITE, Some(&dcv))?;
    fx.device.create_render_target_view(&rt, None, fx.rtv_cpu(0));
    fx.device.create_depth_stencil_view(&ds, None, fx.dsv_cpu(0));
    let dsv = fx.dsv_cpu(0);

    fx.reset_direct()?;
    fx.direct_list.clear_depth_stencil_view(dsv, D3D12_CLEAR_FLAG_DEPTH, 1.0, 0);
    fx.direct_list.set_graphics_root_signature(&rs);
    fx.direct_list.set_pipeline_state(&pso);
    fx.direct_list.rs_set_viewports(&[viewport(16, 16)]);
    fx.direct_list.rs_set_scissor_rects(&[scissor_rect(16, 16)]);
    fx.direct_list.om_set_render_targets(&[fx.rtv_cpu(0)], Some(&dsv));
    fx.direct_list.ia_set_primitive_topology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);

    // Draw near z=0.2 red (DepthWriteMask=ZERO so depth stays 1.0!), then draw far z=0.8 blue -> blue still passes!
    let c1: [f32; 12] = [-1.0, -1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.2, 0.0, 0.0, 0.0];
    let c2: [f32; 12] = [-1.0, -1.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.8, 0.0, 0.0, 0.0];
    fx.direct_list.set_graphics_root_32bit_constants(0, bytemuck::cast_slice(&c1), 0);
    fx.direct_list.draw_instanced(6, 1, 0, 0);
    fx.direct_list.set_graphics_root_32bit_constants(0, bytemuck::cast_slice(&c2), 0);
    fx.direct_list.draw_instanced(6, 1, 0, 0);
    fx.close_and_exec_direct(wd, "depth_write_zero")?;

    let (pix, _) = fx.readback_texture_subresource(&rt, &rt_desc, 0, D3D12_RESOURCE_STATE_RENDER_TARGET, wd)?;
    if pix[..4] != [0, 0, 255, 255] {
        return Err(format!("DepthWriteMask=ZERO failed: expected blue, got={:?}", &pix[..4]));
    }
    Ok("DepthWriteMask=ZERO preserved depth=1.0 for subsequent draw".to_string())
}

#[repr(C)]
#[derive(Clone, Copy)]
struct PosColVert {
    pos: [f32; 2],
    col: [f32; 4],
}
// SAFETY: Plain f32 POD struct with no padding.
unsafe impl bytemuck::Pod for PosColVert {}
// SAFETY: All zeroes is valid.
unsafe impl bytemuck::Zeroable for PosColVert {}

const HLSL_VS_POSCOL: &str = r#"
struct VSIn {
    float2 pos : POSITION;
    float4 col : COLOR;
};
struct VSOut {
    float4 pos : SV_Position;
    float4 col : COLOR0;
};
VSOut main(VSIn i) {
    VSOut o;
    o.pos = float4(i.pos, 0.5, 1.0);
    o.col = i.col;
    return o;
}
"#;

fn build_poscol_pso(
    fx: &Dx12Fixture,
) -> Result<(ComPtr<TagD3d12RootSignature>, ComPtr<TagD3d12PipelineState>), String> {
    let rs = fx.create_root_signature(&[], &[], D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT)?;
    let vs = fx.compile_hlsl("vs_poscol", HLSL_VS_POSCOL, "main", "vs_5_0")?;
    let ps = fx.compile_hlsl("ps_color_in", HLSL_PS_COLOR_IN, "main", "ps_5_0")?;
    let elems = [
        D3d12InputElementDesc {
            semantic_name: c"POSITION".as_ptr(),
            semantic_index: 0,
            format: DXGI_FORMAT_R32G32_FLOAT,
            input_slot: 0,
            aligned_byte_offset: 0,
            input_slot_class: D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA,
            instance_data_step_rate: 0,
        },
        D3d12InputElementDesc {
            semantic_name: c"COLOR".as_ptr(),
            semantic_index: 0,
            format: DXGI_FORMAT_R32G32B32A32_FLOAT,
            input_slot: 0,
            aligned_byte_offset: 8,
            input_slot_class: D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA,
            instance_data_step_rate: 0,
        },
    ];
    let mut pdesc = D3d12GraphicsPipelineStateDesc::for_shaders(&rs, &vs, &ps, DXGI_FORMAT_R8G8B8A8_UNORM);
    pdesc.input_layout = D3d12InputLayoutDesc {
        input_element_descs: elems.as_ptr(),
        num_elements: elems.len() as u32,
    };
    pdesc.rtv_formats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
    let pso = fx.create_graphics_pso(&pdesc)?;
    Ok((rs, pso))
}

fn test_indexed_draw(fx: &Dx12Fixture, wd: &WatchdogHandle, use_u32: bool) -> Result<String, String> {
    let (rs, pso) = build_poscol_pso(fx)?;
    // Vertices 0..4 = dummy RED quad; vertices 4..8 = target GREEN quad!
    // BaseVertexLocation = 4 must pick vertices 4..8 (GREEN)!
    let verts = [
        PosColVert { pos: [-1.0, -1.0], col: [1.0, 0.0, 0.0, 1.0] },
        PosColVert { pos: [-1.0,  1.0], col: [1.0, 0.0, 0.0, 1.0] },
        PosColVert { pos: [ 1.0,  1.0], col: [1.0, 0.0, 0.0, 1.0] },
        PosColVert { pos: [ 1.0, -1.0], col: [1.0, 0.0, 0.0, 1.0] },
        PosColVert { pos: [-1.0, -1.0], col: [0.0, 1.0, 0.0, 1.0] },
        PosColVert { pos: [-1.0,  1.0], col: [0.0, 1.0, 0.0, 1.0] },
        PosColVert { pos: [ 1.0,  1.0], col: [0.0, 1.0, 0.0, 1.0] },
        PosColVert { pos: [ 1.0, -1.0], col: [0.0, 1.0, 0.0, 1.0] },
    ];
    let vb = fx.create_upload_buffer_with_bytes(bytemuck::cast_slice(&verts))?;
    let (ib, ib_sz, ib_fmt, start_idx) = if use_u32 {
        // Put 2 dummy indices before the real 6 indices to also test StartIndexLocation = 2!
        let idx: [u32; 8] = [0, 0, 0, 1, 2, 0, 2, 3];
        (fx.create_upload_buffer_with_bytes(bytemuck::cast_slice(&idx))?, size_of::<[u32; 8]>() as u32, DXGI_FORMAT_R32_UINT, 2u32)
    } else {
        let idx: [u16; 6] = [0, 1, 2, 0, 2, 3];
        (fx.create_upload_buffer_with_bytes(bytemuck::cast_slice(&idx))?, size_of::<[u16; 6]>() as u32, DXGI_FORMAT_R16_UINT, 0u32)
    };

    let tdesc = tex2d_desc(16, 16, DXGI_FORMAT_R8G8B8A8_UNORM, 1, 1, 1, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
    let rt = fx.create_tex2d(&tdesc, D3D12_RESOURCE_STATE_RENDER_TARGET, None)?;
    fx.device.create_render_target_view(&rt, None, fx.rtv_cpu(0));

    fx.reset_direct()?;
    fx.direct_list.clear_render_target_view(fx.rtv_cpu(0), &[0.0, 0.0, 0.0, 1.0], None);
    fx.direct_list.set_graphics_root_signature(&rs);
    fx.direct_list.set_pipeline_state(&pso);
    fx.direct_list.rs_set_viewports(&[viewport(16, 16)]);
    fx.direct_list.rs_set_scissor_rects(&[scissor_rect(16, 16)]);
    fx.direct_list.om_set_render_targets(&[fx.rtv_cpu(0)], None);
    fx.direct_list.ia_set_primitive_topology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    fx.direct_list.ia_set_vertex_buffers(0, &[D3d12VertexBufferView {
        buffer_location: vb.get_gpu_virtual_address(),
        size_in_bytes: (verts.len() * size_of::<PosColVert>()) as u32,
        stride_in_bytes: size_of::<PosColVert>() as u32,
    }]);
    fx.direct_list.ia_set_index_buffer(&D3d12IndexBufferView {
        buffer_location: ib.get_gpu_virtual_address(),
        size_in_bytes: ib_sz,
        format: ib_fmt,
    });
    fx.direct_list.draw_indexed_instanced(6, 1, start_idx, 4, 0);
    fx.close_and_exec_direct(wd, "indexed_draw")?;

    let (pix, _) = fx.readback_texture_subresource(&rt, &tdesc, 0, D3D12_RESOURCE_STATE_RENDER_TARGET, wd)?;
    if pix[..4] != [0, 255, 0, 255] {
        return Err(format!("DrawIndexedInstanced(u32={use_u32}, BaseVertex=4) mismatch: got={:?}", &pix[..4]));
    }
    Ok(format!("DrawIndexedInstanced ({}, BaseVertex=4, StartIndex={start_idx}) verified", if use_u32 { "R32_UINT" } else { "R16_UINT" }))
}

fn test_indexed_r16_uint(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    test_indexed_draw(fx, wd, false)
}

fn test_indexed_r32_uint(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    test_indexed_draw(fx, wd, true)
}

fn test_instanced_64_quads(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    // Render 8x8 = 64 uniquely colored quads on a 64x64 RT using SV_InstanceID.
    const HLSL_VS_INST64: &str = r#"
    struct VSOut { float4 pos : SV_Position; float4 col : COLOR0; };
    VSOut main(uint vid : SV_VertexID, uint iid : SV_InstanceID) {
        uint gx = iid & 7u;
        uint gy = iid >> 3u;
        float2 cell = float2(2.0 / 8.0, 2.0 / 8.0);
        float2 origin = float2(-1.0 + gx * cell.x, 1.0 - (gy + 1u) * cell.y);
        float2 c[6] = {
            float2(0,0), float2(0,1), float2(1,1),
            float2(0,0), float2(1,1), float2(1,0)
        };
        float2 p = origin + c[vid] * cell;
        VSOut o;
        o.pos = float4(p, 0.5, 1.0);
        o.col = float4((gx * 32.0 + 16.0) / 255.0, (gy * 32.0 + 16.0) / 255.0, (iid * 3.0 + 10.0) / 255.0, 1.0);
        return o;
    }
    "#;
    let rs = fx.create_root_signature(&[], &[], D3D12_ROOT_SIGNATURE_FLAG_NONE)?;
    let vs = fx.compile_hlsl("vs_inst64", HLSL_VS_INST64, "main", "vs_5_0")?;
    let ps = fx.compile_hlsl("ps_color_in", HLSL_PS_COLOR_IN, "main", "ps_5_0")?;
    let pdesc = D3d12GraphicsPipelineStateDesc::for_shaders(&rs, &vs, &ps, DXGI_FORMAT_R8G8B8A8_UNORM);
    let pso = fx.create_graphics_pso(&pdesc)?;

    let tdesc = tex2d_desc(64, 64, DXGI_FORMAT_R8G8B8A8_UNORM, 1, 1, 1, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
    let rt = fx.create_tex2d(&tdesc, D3D12_RESOURCE_STATE_RENDER_TARGET, None)?;
    fx.device.create_render_target_view(&rt, None, fx.rtv_cpu(0));

    fx.reset_direct()?;
    fx.direct_list.clear_render_target_view(fx.rtv_cpu(0), &[0.0, 0.0, 0.0, 1.0], None);
    fx.direct_list.set_graphics_root_signature(&rs);
    fx.direct_list.set_pipeline_state(&pso);
    fx.direct_list.rs_set_viewports(&[viewport(64, 64)]);
    fx.direct_list.rs_set_scissor_rects(&[scissor_rect(64, 64)]);
    fx.direct_list.om_set_render_targets(&[fx.rtv_cpu(0)], None);
    fx.direct_list.ia_set_primitive_topology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    fx.direct_list.draw_instanced(6, 64, 0, 0);
    fx.close_and_exec_direct(wd, "instanced_64")?;

    let (pix, lay) = fx.readback_texture_subresource(&rt, &tdesc, 0, D3D12_RESOURCE_STATE_RENDER_TARGET, wd)?;
    let pitch = lay.footprint.row_pitch as usize;
    for gy in 0..8usize {
        for gx in 0..8usize {
            let iid = gy * 8 + gx;
            let px = &pix[(gy * 8 + 4) * pitch + (gx * 8 + 4) * 4..][..4];
            let er = (gx * 32 + 16) as i32;
            let eg = (gy * 32 + 16) as i32;
            let eb = (iid * 3 + 10) as i32;
            if (px[0] as i32 - er).abs() > 2 || (px[1] as i32 - eg).abs() > 2 || (px[2] as i32 - eb).abs() > 2 {
                return Err(format!("instanced quad ({gx},{gy}) id={iid} mismatch: got={px:?} exp=({er},{eg},{eb})"));
            }
        }
    }
    Ok("DrawInstanced(6, 64) 8x8 instanced grid verified across all 64 quads".to_string())
}

fn test_primitive_triangle_strip(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    let (rs, pso) = build_poscol_pso(fx)?;
    // 4-vertex triangle strip covering full NDC [-1..1]
    let verts = [
        PosColVert { pos: [-1.0, -1.0], col: [0.0, 1.0, 1.0, 1.0] },
        PosColVert { pos: [-1.0,  1.0], col: [0.0, 1.0, 1.0, 1.0] },
        PosColVert { pos: [ 1.0, -1.0], col: [0.0, 1.0, 1.0, 1.0] },
        PosColVert { pos: [ 1.0,  1.0], col: [0.0, 1.0, 1.0, 1.0] },
    ];
    let vb = fx.create_upload_buffer_with_bytes(bytemuck::cast_slice(&verts))?;
    let tdesc = tex2d_desc(32, 32, DXGI_FORMAT_R8G8B8A8_UNORM, 1, 1, 1, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
    let rt = fx.create_tex2d(&tdesc, D3D12_RESOURCE_STATE_RENDER_TARGET, None)?;
    fx.device.create_render_target_view(&rt, None, fx.rtv_cpu(0));

    fx.reset_direct()?;
    fx.direct_list.clear_render_target_view(fx.rtv_cpu(0), &[0.0, 0.0, 0.0, 1.0], None);
    fx.direct_list.set_graphics_root_signature(&rs);
    fx.direct_list.set_pipeline_state(&pso);
    fx.direct_list.rs_set_viewports(&[viewport(32, 32)]);
    fx.direct_list.rs_set_scissor_rects(&[scissor_rect(32, 32)]);
    fx.direct_list.om_set_render_targets(&[fx.rtv_cpu(0)], None);
    fx.direct_list.ia_set_primitive_topology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP);
    fx.direct_list.ia_set_vertex_buffers(0, &[D3d12VertexBufferView {
        buffer_location: vb.get_gpu_virtual_address(),
        size_in_bytes: (verts.len() * size_of::<PosColVert>()) as u32,
        stride_in_bytes: size_of::<PosColVert>() as u32,
    }]);
    fx.direct_list.draw_instanced(4, 1, 0, 0);
    fx.close_and_exec_direct(wd, "tri_strip")?;

    let (pix, lay) = fx.readback_texture_subresource(&rt, &tdesc, 0, D3D12_RESOURCE_STATE_RENDER_TARGET, wd)?;
    let pitch = lay.footprint.row_pitch as usize;
    let tl = &pix[2 * pitch + 2 * 4..][..4];
    let br = &pix[29 * pitch + 29 * 4..][..4];
    if tl != [0, 255, 255, 255] || br != [0, 255, 255, 255] {
        return Err(format!("TRIANGLESTRIP quad coverage mismatch: tl={tl:?} br={br:?}"));
    }
    Ok("D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP 4-vertex quad verified".to_string())
}

fn test_multi_vbo_per_instance(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    const HLSL_VS_2SLOT: &str = r#"
    struct VSIn {
        float2 pos   : POSITION;
        float2 off   : INSTOFFSET;
        float4 col   : INSTCOLOR;
    };
    struct VSOut { float4 pos : SV_Position; float4 col : COLOR0; };
    VSOut main(VSIn i) {
        VSOut o;
        o.pos = float4(i.pos + i.off, 0.5, 1.0);
        o.col = i.col;
        return o;
    }
    "#;
    let rs = fx.create_root_signature(&[], &[], D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT)?;
    let vs = fx.compile_hlsl("vs_2slot_inst", HLSL_VS_2SLOT, "main", "vs_5_0")?;
    let ps = fx.compile_hlsl("ps_color_in", HLSL_PS_COLOR_IN, "main", "ps_5_0")?;
    let elems = [
        D3d12InputElementDesc {
            semantic_name: c"POSITION".as_ptr(),
            semantic_index: 0,
            format: DXGI_FORMAT_R32G32_FLOAT,
            input_slot: 0,
            aligned_byte_offset: 0,
            input_slot_class: D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA,
            instance_data_step_rate: 0,
        },
        D3d12InputElementDesc {
            semantic_name: c"INSTOFFSET".as_ptr(),
            semantic_index: 0,
            format: DXGI_FORMAT_R32G32_FLOAT,
            input_slot: 1,
            aligned_byte_offset: 0,
            input_slot_class: D3D12_INPUT_CLASSIFICATION_PER_INSTANCE_DATA,
            instance_data_step_rate: 1,
        },
        D3d12InputElementDesc {
            semantic_name: c"INSTCOLOR".as_ptr(),
            semantic_index: 0,
            format: DXGI_FORMAT_R32G32B32A32_FLOAT,
            input_slot: 1,
            aligned_byte_offset: 8,
            input_slot_class: D3D12_INPUT_CLASSIFICATION_PER_INSTANCE_DATA,
            instance_data_step_rate: 1,
        },
    ];
    let mut pdesc = D3d12GraphicsPipelineStateDesc::for_shaders(&rs, &vs, &ps, DXGI_FORMAT_R8G8B8A8_UNORM);
    pdesc.input_layout = D3d12InputLayoutDesc {
        input_element_descs: elems.as_ptr(),
        num_elements: elems.len() as u32,
    };
    pdesc.rtv_formats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
    let pso = fx.create_graphics_pso(&pdesc)?;

    let quad: [[f32; 2]; 6] = [
        [-0.4, -0.4], [-0.4, 0.4], [0.4, 0.4],
        [-0.4, -0.4], [ 0.4, 0.4], [0.4, -0.4],
    ];
    let insts: [PosColVert; 2] = [
        PosColVert { pos: [-0.5, 0.0], col: [1.0, 0.0, 0.0, 1.0] },
        PosColVert { pos: [ 0.5, 0.0], col: [0.0, 1.0, 0.0, 1.0] },
    ];
    let vb0 = fx.create_upload_buffer_with_bytes(bytemuck::cast_slice(&quad))?;
    let vb1 = fx.create_upload_buffer_with_bytes(bytemuck::cast_slice(&insts))?;

    let tdesc = tex2d_desc(32, 32, DXGI_FORMAT_R8G8B8A8_UNORM, 1, 1, 1, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
    let rt = fx.create_tex2d(&tdesc, D3D12_RESOURCE_STATE_RENDER_TARGET, None)?;
    fx.device.create_render_target_view(&rt, None, fx.rtv_cpu(0));

    fx.reset_direct()?;
    fx.direct_list.clear_render_target_view(fx.rtv_cpu(0), &[0.0, 0.0, 0.0, 1.0], None);
    fx.direct_list.set_graphics_root_signature(&rs);
    fx.direct_list.set_pipeline_state(&pso);
    fx.direct_list.rs_set_viewports(&[viewport(32, 32)]);
    fx.direct_list.rs_set_scissor_rects(&[scissor_rect(32, 32)]);
    fx.direct_list.om_set_render_targets(&[fx.rtv_cpu(0)], None);
    fx.direct_list.ia_set_primitive_topology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    fx.direct_list.ia_set_vertex_buffers(0, &[
        D3d12VertexBufferView {
            buffer_location: vb0.get_gpu_virtual_address(),
            size_in_bytes: size_of::<[[f32; 2]; 6]>() as u32,
            stride_in_bytes: 8,
        },
        D3d12VertexBufferView {
            buffer_location: vb1.get_gpu_virtual_address(),
            size_in_bytes: size_of::<[PosColVert; 2]>() as u32,
            stride_in_bytes: size_of::<PosColVert>() as u32,
        },
    ]);
    fx.direct_list.draw_instanced(6, 2, 0, 0);
    fx.close_and_exec_direct(wd, "multi_vbo")?;

    let (pix, lay) = fx.readback_texture_subresource(&rt, &tdesc, 0, D3D12_RESOURCE_STATE_RENDER_TARGET, wd)?;
    let row = 16 * lay.footprint.row_pitch as usize;
    let left = &pix[row + 8 * 4..][..4];
    let right = &pix[row + 24 * 4..][..4];
    if left != [255, 0, 0, 255] || right != [0, 255, 0, 255] {
        return Err(format!("multi-VBO per-instance mismatch: left={left:?} right={right:?}"));
    }
    Ok("2-slot VBO (PER_VERTEX slot 0 + PER_INSTANCE slot 1) verified".to_string())
}

// ============================================================================
// 3. Compute PSOs & ExecuteIndirect (9 tests)
// ============================================================================

fn test_compute_uav(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    const N: u32 = 1024;
    let bytes = (N * 4) as u64;
    const HLSL: &str = r#"
    RWStructuredBuffer<uint> gOut : register(u0);
    [numthreads(64, 1, 1)]
    void main(uint3 tid : SV_DispatchThreadID) {
        uint x = tid.x;
        gOut[x] = ((x * x) ^ (x * 0x9E3779B9u)) + 12345u;
    }
    "#;
    let params = [root_param_inline(D3D12_ROOT_PARAMETER_TYPE_UAV, 0, D3D12_SHADER_VISIBILITY_ALL)];
    let rs = fx.create_root_signature(&params, &[], D3D12_ROOT_SIGNATURE_FLAG_NONE)?;
    let cs = fx.compile_hlsl("cs_uav_math", HLSL, "main", "cs_5_0")?;
    let pso = fx.create_compute_pso(&rs, &cs)?;

    let uav = fx.create_buffer(D3D12_HEAP_TYPE_DEFAULT, bytes, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)?;
    let rb = fx.create_buffer(D3D12_HEAP_TYPE_READBACK, bytes, 0, D3D12_RESOURCE_STATE_COPY_DEST)?;

    fx.reset_direct()?;
    fx.direct_list.set_compute_root_signature(&rs);
    fx.direct_list.set_pipeline_state(&pso);
    fx.direct_list.set_compute_root_uav(0, uav.get_gpu_virtual_address());
    fx.direct_list.dispatch(N / 64, 1, 1);
    fx.direct_list.resource_barrier_transition(&uav, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
    fx.direct_list.copy_buffer_region(&rb, 0, &uav, 0, bytes);
    fx.close_and_exec_direct(wd, "compute_uav")?;

    let out = fx.read_readback_buffer(&rb, bytes as usize)?;
    let words: &[u32] = bytemuck::cast_slice(&out);
    for (i, &w) in words.iter().enumerate() {
        let x = i as u32;
        let exp = (x.wrapping_mul(x) ^ x.wrapping_mul(0x9E37_79B9)).wrapping_add(12345);
        if w != exp {
            return Err(format!("dx12_compute_uav mismatch at [{i}]: expected=0x{exp:08X} got=0x{w:08X}"));
        }
    }
    Ok(format!("RWStructuredBuffer<uint> compute math verified across {N} elements"))
}

fn test_compute_structured_float_fma(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    const N: u32 = 1024;
    let bytes = (N * 16) as u64;
    const HLSL: &str = r#"
    StructuredBuffer<float4> gIn : register(t0);
    RWStructuredBuffer<float4> gOut : register(u0);
    [numthreads(64, 1, 1)]
    void main(uint3 tid : SV_DispatchThreadID) {
        float4 v = gIn[tid.x];
        float d = dot(v, float4(1.0, 2.0, 3.0, 4.0));
        gOut[tid.x] = float4(v.x * 2.5 + 1.0, v.y - 0.5, v.z * v.w, d);
    }
    "#;
    let params = [
        root_param_inline(D3D12_ROOT_PARAMETER_TYPE_SRV, 0, D3D12_SHADER_VISIBILITY_ALL),
        root_param_inline(D3D12_ROOT_PARAMETER_TYPE_UAV, 0, D3D12_SHADER_VISIBILITY_ALL),
    ];
    let rs = fx.create_root_signature(&params, &[], D3D12_ROOT_SIGNATURE_FLAG_NONE)?;
    let cs = fx.compile_hlsl("cs_float4_fma", HLSL, "main", "cs_5_0")?;
    let pso = fx.create_compute_pso(&rs, &cs)?;

    let input: Vec<[f32; 4]> = (0..N)
        .map(|i| {
            let f = (i as f32) * 0.01;
            [f, f + 1.0, f + 2.0, 0.5]
        })
        .collect();
    let srv = fx.create_upload_buffer_with_bytes(bytemuck::cast_slice(&input))?;
    let uav = fx.create_buffer(D3D12_HEAP_TYPE_DEFAULT, bytes, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)?;
    let rb = fx.create_buffer(D3D12_HEAP_TYPE_READBACK, bytes, 0, D3D12_RESOURCE_STATE_COPY_DEST)?;

    fx.reset_direct()?;
    fx.direct_list.set_compute_root_signature(&rs);
    fx.direct_list.set_pipeline_state(&pso);
    fx.direct_list.set_compute_root_srv(0, srv.get_gpu_virtual_address());
    fx.direct_list.set_compute_root_uav(1, uav.get_gpu_virtual_address());
    fx.direct_list.dispatch(N / 64, 1, 1);
    fx.direct_list.resource_barrier_transition(&uav, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
    fx.direct_list.copy_buffer_region(&rb, 0, &uav, 0, bytes);
    fx.close_and_exec_direct(wd, "cs_float_fma")?;

    let out = fx.read_readback_buffer(&rb, bytes as usize)?;
    let vecs: &[[f32; 4]] = bytemuck::cast_slice(&out);
    for (i, &got) in vecs.iter().enumerate() {
        let v = input[i];
        let d = v[0] + 2.0 * v[1] + 3.0 * v[2] + 4.0 * v[3];
        let exp = [v[0] * 2.5 + 1.0, v[1] - 0.5, v[2] * v[3], d];
        for c in 0..4 {
            if (got[c] - exp[c]).abs() > 1e-4 {
                return Err(format!("float4 FMA mismatch at [{i}][{c}]: expected={} got={}", exp[c], got[c]));
            }
        }
    }
    Ok(format!("StructuredBuffer<float4> FMA+dot verified across {N} vectors"))
}

fn test_compute_byte_address_buffer(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    const QUADS: u32 = 256; // 256 * 16 = 4096 bytes
    let bytes = (QUADS * 16) as u64;
    const HLSL: &str = r#"
    ByteAddressBuffer gIn : register(t0);
    RWByteAddressBuffer gOut : register(u0);
    [numthreads(64, 1, 1)]
    void main(uint3 tid : SV_DispatchThreadID) {
        uint off = tid.x * 16u;
        uint4 v = gIn.Load4(off);
        gOut.Store4(off, uint4(v.w, v.z ^ 0xFF00FF00u, v.y + 1u, v.x));
    }
    "#;
    let params = [
        root_param_inline(D3D12_ROOT_PARAMETER_TYPE_SRV, 0, D3D12_SHADER_VISIBILITY_ALL),
        root_param_inline(D3D12_ROOT_PARAMETER_TYPE_UAV, 0, D3D12_SHADER_VISIBILITY_ALL),
    ];
    let rs = fx.create_root_signature(&params, &[], D3D12_ROOT_SIGNATURE_FLAG_NONE)?;
    let cs = fx.compile_hlsl("cs_bab_rw", HLSL, "main", "cs_5_0")?;
    let pso = fx.create_compute_pso(&rs, &cs)?;

    let input: Vec<[u32; 4]> = (0..QUADS).map(|i| [i * 4, i * 4 + 1, i * 4 + 2, i * 4 + 3]).collect();
    let srv = fx.create_upload_buffer_with_bytes(bytemuck::cast_slice(&input))?;
    let uav = fx.create_buffer(D3D12_HEAP_TYPE_DEFAULT, bytes, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)?;
    let rb = fx.create_buffer(D3D12_HEAP_TYPE_READBACK, bytes, 0, D3D12_RESOURCE_STATE_COPY_DEST)?;

    fx.reset_direct()?;
    fx.direct_list.set_compute_root_signature(&rs);
    fx.direct_list.set_pipeline_state(&pso);
    fx.direct_list.set_compute_root_srv(0, srv.get_gpu_virtual_address());
    fx.direct_list.set_compute_root_uav(1, uav.get_gpu_virtual_address());
    fx.direct_list.dispatch(QUADS / 64, 1, 1);
    fx.direct_list.resource_barrier_transition(&uav, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
    fx.direct_list.copy_buffer_region(&rb, 0, &uav, 0, bytes);
    fx.close_and_exec_direct(wd, "cs_byte_addr")?;

    let out = fx.read_readback_buffer(&rb, bytes as usize)?;
    let got: &[[u32; 4]] = bytemuck::cast_slice(&out);
    for (i, &g) in got.iter().enumerate() {
        let v = input[i];
        let exp = [v[3], v[2] ^ 0xFF00_FF00, v[1] + 1, v[0]];
        if g != exp {
            return Err(format!("ByteAddressBuffer mismatch at quad {i}: expected={exp:?} got={g:?}"));
        }
    }
    Ok("ByteAddressBuffer/RWByteAddressBuffer Load4/Store4 verified across 4096B".to_string())
}

fn test_compute_interlocked_add_65536(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    const HLSL: &str = r#"
    RWByteAddressBuffer gCounter : register(u0);
    [numthreads(256, 1, 1)]
    void main(uint3 tid : SV_DispatchThreadID) {
        uint orig;
        gCounter.InterlockedAdd(0, 1u, orig);
    }
    "#;
    let params = [root_param_inline(D3D12_ROOT_PARAMETER_TYPE_UAV, 0, D3D12_SHADER_VISIBILITY_ALL)];
    let rs = fx.create_root_signature(&params, &[], D3D12_ROOT_SIGNATURE_FLAG_NONE)?;
    let cs = fx.compile_hlsl("cs_interlocked_65536", HLSL, "main", "cs_5_0")?;
    let pso = fx.create_compute_pso(&rs, &cs)?;

    let up = fx.create_upload_buffer_with_bytes(&[0u8; 256])?;
    let uav = fx.create_buffer(D3D12_HEAP_TYPE_DEFAULT, 256, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_DEST)?;
    let rb = fx.create_buffer(D3D12_HEAP_TYPE_READBACK, 256, 0, D3D12_RESOURCE_STATE_COPY_DEST)?;

    fx.reset_direct()?;
    fx.direct_list.copy_buffer_region(&uav, 0, &up, 0, 256);
    fx.direct_list.resource_barrier_transition(&uav, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    fx.direct_list.set_compute_root_signature(&rs);
    fx.direct_list.set_pipeline_state(&pso);
    fx.direct_list.set_compute_root_uav(0, uav.get_gpu_virtual_address());
    // 256 groups * 256 threads = 65,536 atomic increments!
    fx.direct_list.dispatch(256, 1, 1);
    fx.direct_list.resource_barrier_transition(&uav, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
    fx.direct_list.copy_buffer_region(&rb, 0, &uav, 0, 16);
    fx.close_and_exec_direct(wd, "interlocked_65536")?;

    let out = fx.read_readback_buffer(&rb, 16)?;
    let count = u32::from_le_bytes([out[0], out[1], out[2], out[3]]);
    if count != 65_536 {
        return Err(format!("InterlockedAdd 65,536 threads mismatch: expected=65536 got={count}"));
    }
    Ok("InterlockedAdd across 65,536 threads produced exact atomic sum == 65536".to_string())
}

fn test_compute_groupshared_reduction(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    // 64 groups * 256 threads = 16,384 elements (1..=16384), tree-reduced in groupshared memory -> 64 partial sums -> CPU sums partials == 134,225,920!
    const GROUPS: u32 = 64;
    const N: u32 = GROUPS * 256;
    const HLSL: &str = r#"
    StructuredBuffer<uint> gIn : register(t0);
    RWStructuredBuffer<uint> gPartial : register(u0);
    groupshared uint sdata[256];
    [numthreads(256, 1, 1)]
    void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uint3 dtid : SV_DispatchThreadID) {
        sdata[gtid.x] = gIn[dtid.x];
        GroupMemoryBarrierWithGroupSync();
        for (uint s = 128u; s > 0u; s >>= 1u) {
            if (gtid.x < s) {
                sdata[gtid.x] += sdata[gtid.x + s];
            }
            GroupMemoryBarrierWithGroupSync();
        }
        if (gtid.x == 0u) {
            gPartial[gid.x] = sdata[0];
        }
    }
    "#;
    let params = [
        root_param_inline(D3D12_ROOT_PARAMETER_TYPE_SRV, 0, D3D12_SHADER_VISIBILITY_ALL),
        root_param_inline(D3D12_ROOT_PARAMETER_TYPE_UAV, 0, D3D12_SHADER_VISIBILITY_ALL),
    ];
    let rs = fx.create_root_signature(&params, &[], D3D12_ROOT_SIGNATURE_FLAG_NONE)?;
    let cs = fx.compile_hlsl("cs_groupshared_reduce", HLSL, "main", "cs_5_0")?;
    let pso = fx.create_compute_pso(&rs, &cs)?;

    let input: Vec<u32> = (1..=N).collect();
    let expected_total: u64 = (N as u64) * (N as u64 + 1) / 2;
    let srv = fx.create_upload_buffer_with_bytes(bytemuck::cast_slice(&input))?;
    let uav = fx.create_buffer(D3D12_HEAP_TYPE_DEFAULT, (GROUPS * 4) as u64, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)?;
    let rb = fx.create_buffer(D3D12_HEAP_TYPE_READBACK, (GROUPS * 4) as u64, 0, D3D12_RESOURCE_STATE_COPY_DEST)?;

    fx.reset_direct()?;
    fx.direct_list.set_compute_root_signature(&rs);
    fx.direct_list.set_pipeline_state(&pso);
    fx.direct_list.set_compute_root_srv(0, srv.get_gpu_virtual_address());
    fx.direct_list.set_compute_root_uav(1, uav.get_gpu_virtual_address());
    fx.direct_list.dispatch(GROUPS, 1, 1);
    fx.direct_list.resource_barrier_transition(&uav, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
    fx.direct_list.copy_buffer_region(&rb, 0, &uav, 0, (GROUPS * 4) as u64);
    fx.close_and_exec_direct(wd, "groupshared_reduce")?;

    let out = fx.read_readback_buffer(&rb, (GROUPS * 4) as usize)?;
    let partials: &[u32] = bytemuck::cast_slice(&out);
    let total: u64 = partials.iter().map(|&x| x as u64).sum();
    if total != expected_total {
        return Err(format!("groupshared reduction mismatch: expected={expected_total} got={total}"));
    }
    Ok(format!("groupshared 256-wide tree reduction (16,384 elems) exact sum == {total}"))
}

fn test_compute_uav_tex2d_to_ps_srv(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    const HLSL_CS: &str = r#"
    RWTexture2D<float4> gOut : register(u0);
    [numthreads(8, 8, 1)]
    void main(uint3 tid : SV_DispatchThreadID) {
        bool checker = (((tid.x >> 3) ^ (tid.y >> 3)) & 1u) != 0u;
        gOut[tid.xy] = checker ? float4(1.0, 0.5, 0.0, 1.0) : float4(0.0, 0.25, 1.0, 1.0);
    }
    "#;
    let r_uav = [desc_range(D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 1, 0)];
    let cs_rs = fx.create_root_signature(&[root_param_table(&r_uav, D3D12_SHADER_VISIBILITY_ALL)], &[], D3D12_ROOT_SIGNATURE_FLAG_NONE)?;
    let cs = fx.compile_hlsl("cs_write_tex2d_uav", HLSL_CS, "main", "cs_5_0")?;
    let cs_pso = fx.create_compute_pso(&cs_rs, &cs)?;

    let r_srv = [desc_range(D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 0)];
    let ps_params = [
        root_param_table(&r_srv, D3D12_SHADER_VISIBILITY_PIXEL),
        root_param_constants(0, 4, D3D12_SHADER_VISIBILITY_PIXEL),
    ];
    let samp = [D3d12StaticSamplerDesc {
        filter: D3D12_FILTER_MIN_MAG_MIP_POINT,
        address_u: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        address_v: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        address_w: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        mip_lod_bias: 0.0,
        max_anisotropy: 1,
        comparison_func: D3D12_COMPARISON_FUNC_NEVER,
        border_color: D3D12_STATIC_BORDER_COLOR_OPAQUE_BLACK,
        min_lod: 0.0,
        max_lod: f32::MAX,
        shader_register: 0,
        register_space: 0,
        shader_visibility: D3D12_SHADER_VISIBILITY_PIXEL,
    }];
    let gfx_rs = fx.create_root_signature(&ps_params, &samp, D3D12_ROOT_SIGNATURE_FLAG_NONE)?;
    let vs = fx.compile_hlsl("vs_fullscreen", HLSL_VS_FULLSCREEN, "main", "vs_5_0")?;
    let ps = fx.compile_hlsl("ps_sample_tex_add", HLSL_PS_SAMPLE_TEX_ADD, "main", "ps_5_0")?;
    let pdesc = D3d12GraphicsPipelineStateDesc::for_shaders(&gfx_rs, &vs, &ps, DXGI_FORMAT_R8G8B8A8_UNORM);
    let gfx_pso = fx.create_graphics_pso(&pdesc)?;

    let uav_desc = tex2d_desc(32, 32, DXGI_FORMAT_R8G8B8A8_UNORM, 1, 1, 1, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    let rt_desc = tex2d_desc(32, 32, DXGI_FORMAT_R8G8B8A8_UNORM, 1, 1, 1, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
    let uav_tex = fx.create_tex2d(&uav_desc, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, None)?;
    let rt_tex = fx.create_tex2d(&rt_desc, D3D12_RESOURCE_STATE_RENDER_TARGET, None)?;

    fx.device.create_unordered_access_view(&uav_tex, None, None, fx.csu_gpu_cpu(45));
    fx.device.create_shader_resource_view(&uav_tex, None, fx.csu_gpu_cpu(46));
    fx.device.create_render_target_view(&rt_tex, None, fx.rtv_cpu(0));

    fx.reset_direct()?;
    fx.direct_list.set_descriptor_heaps(&[&fx.csu_gpu_heap]);
    fx.direct_list.set_compute_root_signature(&cs_rs);
    fx.direct_list.set_pipeline_state(&cs_pso);
    fx.direct_list.set_compute_root_descriptor_table(0, fx.csu_gpu_gpu(45));
    fx.direct_list.dispatch(4, 4, 1);

    fx.direct_list.resource_barrier_transition(&uav_tex, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
    fx.direct_list.set_graphics_root_signature(&gfx_rs);
    fx.direct_list.set_pipeline_state(&gfx_pso);
    fx.direct_list.set_graphics_root_descriptor_table(0, fx.csu_gpu_gpu(46));
    let zeros = [0u32; 4];
    fx.direct_list.set_graphics_root_32bit_constants(1, &zeros, 0);
    fx.direct_list.rs_set_viewports(&[viewport(32, 32)]);
    fx.direct_list.rs_set_scissor_rects(&[scissor_rect(32, 32)]);
    fx.direct_list.om_set_render_targets(&[fx.rtv_cpu(0)], None);
    fx.direct_list.ia_set_primitive_topology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    fx.direct_list.draw_instanced(3, 1, 0, 0);
    fx.close_and_exec_direct(wd, "uav_tex_to_srv")?;

    let (pix, lay) = fx.readback_texture_subresource(&rt_tex, &rt_desc, 0, D3D12_RESOURCE_STATE_RENDER_TARGET, wd)?;
    let pitch = lay.footprint.row_pitch as usize;
    let c0 = &pix[4 * pitch + 4 * 4..][..4];   // (0,0) tile -> (0, 64, 255, 255)
    let c1 = &pix[4 * pitch + 12 * 4..][..4];  // (1,0) tile -> (255, 128, 0, 255)
    if c0[0] > 2 || (c0[1] as i32 - 64).abs() > 2 || c0[2] < 253 || c1[0] < 253 || (c1[1] as i32 - 128).abs() > 2 || c1[2] > 2 {
        return Err(format!("UAV Texture2D -> PS SRV mismatch: tile0={c0:?} tile1={c1:?}"));
    }
    Ok(format!("CS RWTexture2D write -> PS SRV sample verified (tile0={c0:?}, tile1={c1:?})"))
}

fn test_compute_clear_uav_uint(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    const N: u32 = 128;
    let bytes = (N * 4) as u64;
    let uav = fx.create_buffer(D3D12_HEAP_TYPE_DEFAULT, bytes, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)?;
    let rb = fx.create_buffer(D3D12_HEAP_TYPE_READBACK, bytes, 0, D3D12_RESOURCE_STATE_COPY_DEST)?;

    let uav_desc = D3d12UnorderedAccessViewDesc {
        format: DXGI_FORMAT_R32_UINT,
        view_dimension: D3D12_UAV_DIMENSION_BUFFER,
        u: D3d12UavUnion {
            buffer: D3d12BufferUav {
                first_element: 0,
                num_elements: N,
                structure_byte_stride: 0,
                counter_offset_in_bytes: 0,
                flags: D3D12_BUFFER_UAV_FLAG_NONE,
            },
        },
    };
    // D3D12 spec requires BOTH a shader-visible GPU handle AND a non-shader-visible CPU handle!
    fx.device.create_unordered_access_view(&uav, None, Some(&uav_desc), fx.csu_cpu_cpu(50));
    fx.device.create_unordered_access_view(&uav, None, Some(&uav_desc), fx.csu_gpu_cpu(50));

    fx.reset_direct()?;
    fx.direct_list.set_descriptor_heaps(&[&fx.csu_gpu_heap]);
    fx.direct_list.clear_uav_uint(
        fx.csu_gpu_gpu(50),
        fx.csu_cpu_cpu(50),
        &uav,
        &[0xCAFE_BABE, 0, 0, 0],
    );
    fx.direct_list.resource_barrier_transition(&uav, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
    fx.direct_list.copy_buffer_region(&rb, 0, &uav, 0, bytes);
    fx.close_and_exec_direct(wd, "clear_uav_uint")?;

    let out = fx.read_readback_buffer(&rb, bytes as usize)?;
    let words: &[u32] = bytemuck::cast_slice(&out);
    if let Some((i, &w)) = words.iter().enumerate().find(|&(_, &v)| v != 0xCAFE_BABE) {
        return Err(format!("ClearUnorderedAccessViewUint mismatch at [{i}]: got=0x{w:08X}"));
    }
    Ok("ClearUnorderedAccessViewUint filled 128 u32s with 0xCAFEBABE".to_string())
}

fn test_execute_indirect_draw(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    // CS writes D3D12_DRAW_ARGUMENTS { 3, 1, 0, 0 } into GPU buffer -> transition UAV->INDIRECT_ARGUMENT -> ExecuteIndirect draws fullscreen triangle!
    const HLSL_CS_FILL: &str = r#"
    RWStructuredBuffer<uint> gArgs : register(u0);
    [numthreads(1, 1, 1)]
    void main() {
        gArgs[0] = 3u; // VertexCountPerInstance
        gArgs[1] = 1u; // InstanceCount
        gArgs[2] = 0u; // StartVertexLocation
        gArgs[3] = 0u; // StartInstanceLocation
    }
    "#;
    let cs_rs = fx.create_root_signature(
        &[root_param_inline(D3D12_ROOT_PARAMETER_TYPE_UAV, 0, D3D12_SHADER_VISIBILITY_ALL)],
        &[],
        D3D12_ROOT_SIGNATURE_FLAG_NONE,
    )?;
    let cs = fx.compile_hlsl("cs_fill_draw_args", HLSL_CS_FILL, "main", "cs_5_0")?;
    let cs_pso = fx.create_compute_pso(&cs_rs, &cs)?;

    let gfx_rs = fx.create_root_signature(
        &[root_param_constants(0, 4, D3D12_SHADER_VISIBILITY_PIXEL)],
        &[],
        D3D12_ROOT_SIGNATURE_FLAG_NONE,
    )?;
    let vs = fx.compile_hlsl("vs_fullscreen", HLSL_VS_FULLSCREEN, "main", "vs_5_0")?;
    let ps = fx.compile_hlsl("ps_solid_const", HLSL_PS_SOLID_CONST, "main", "ps_5_0")?;
    let pdesc = D3d12GraphicsPipelineStateDesc::for_shaders(&gfx_rs, &vs, &ps, DXGI_FORMAT_R8G8B8A8_UNORM);
    let gfx_pso = fx.create_graphics_pso(&pdesc)?;

    let arg_desc = [D3d12IndirectArgumentDesc {
        arg_type: D3D12_INDIRECT_ARGUMENT_TYPE_DRAW,
        data: [0; 3],
    }];
    let cmd_sig = fx
        .device
        .create_command_signature(
            &D3d12CommandSignatureDesc {
                byte_stride: size_of::<D3d12DrawArguments>() as u32,
                num_argument_descs: 1,
                argument_descs: arg_desc.as_ptr(),
                node_mask: 0,
            },
            None,
        )
        .map_err(|hr| format!("CreateCommandSignature(DRAW) failed: {}", format_hresult(hr)))?;

    let arg_buf = fx.create_buffer(D3D12_HEAP_TYPE_DEFAULT, 256, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)?;
    let rt_desc = tex2d_desc(32, 32, DXGI_FORMAT_R8G8B8A8_UNORM, 1, 1, 1, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
    let rt = fx.create_tex2d(&rt_desc, D3D12_RESOURCE_STATE_RENDER_TARGET, None)?;
    fx.device.create_render_target_view(&rt, None, fx.rtv_cpu(0));

    fx.reset_direct()?;
    fx.direct_list.clear_render_target_view(fx.rtv_cpu(0), &[0.0, 0.0, 0.0, 1.0], None);
    // GPU fills draw args
    fx.direct_list.set_compute_root_signature(&cs_rs);
    fx.direct_list.set_pipeline_state(&cs_pso);
    fx.direct_list.set_compute_root_uav(0, arg_buf.get_gpu_virtual_address());
    fx.direct_list.dispatch(1, 1, 1);
    fx.direct_list.resource_barrier_transition(&arg_buf, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT);

    // ExecuteIndirect DRAW
    fx.direct_list.set_graphics_root_signature(&gfx_rs);
    fx.direct_list.set_pipeline_state(&gfx_pso);
    let mag: [u32; 4] = [1.0f32.to_bits(), 0, 1.0f32.to_bits(), 1.0f32.to_bits()];
    fx.direct_list.set_graphics_root_32bit_constants(0, &mag, 0);
    fx.direct_list.rs_set_viewports(&[viewport(32, 32)]);
    fx.direct_list.rs_set_scissor_rects(&[scissor_rect(32, 32)]);
    fx.direct_list.om_set_render_targets(&[fx.rtv_cpu(0)], None);
    fx.direct_list.ia_set_primitive_topology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    fx.direct_list.execute_indirect(&cmd_sig, 1, &arg_buf, 0, None, 0);
    fx.close_and_exec_direct(wd, "exec_indirect_draw")?;

    let (pix, lay) = fx.readback_texture_subresource(&rt, &rt_desc, 0, D3D12_RESOURCE_STATE_RENDER_TARGET, wd)?;
    let px = &pix[16 * lay.footprint.row_pitch as usize + 16 * 4..][..4];
    if px != [255, 0, 255, 255] {
        return Err(format!("ExecuteIndirect(DRAW) mismatch: got={px:?}"));
    }
    Ok("GPU-generated ExecuteIndirect(DRAW) rendered expected magenta fullscreen tri".to_string())
}

fn test_execute_indirect_dispatch(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    const N: u32 = 1024;
    let bytes = (N * 4) as u64;
    const HLSL_CS_FILL: &str = r#"
    RWStructuredBuffer<uint> gArgs : register(u0);
    [numthreads(1, 1, 1)]
    void main() {
        gArgs[0] = 16u; // 16 * 64 = 1024 threads
        gArgs[1] = 1u;
        gArgs[2] = 1u;
    }
    "#;
    let fill_rs = fx.create_root_signature(
        &[root_param_inline(D3D12_ROOT_PARAMETER_TYPE_UAV, 0, D3D12_SHADER_VISIBILITY_ALL)],
        &[],
        D3D12_ROOT_SIGNATURE_FLAG_NONE,
    )?;
    let cs_fill = fx.compile_hlsl("cs_fill_disp_args", HLSL_CS_FILL, "main", "cs_5_0")?;
    let pso_fill = fx.create_compute_pso(&fill_rs, &cs_fill)?;

    let cs_work = fx.compile_hlsl("cs_uav_inc", HLSL_CS_UAV_INC, "main", "cs_5_0")?;
    let pso_work = fx.create_compute_pso(&fill_rs, &cs_work)?;

    let arg_desc = [D3d12IndirectArgumentDesc {
        arg_type: D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH,
        data: [0; 3],
    }];
    let cmd_sig = fx
        .device
        .create_command_signature(
            &D3d12CommandSignatureDesc {
                byte_stride: size_of::<D3d12DispatchArguments>() as u32,
                num_argument_descs: 1,
                argument_descs: arg_desc.as_ptr(),
                node_mask: 0,
            },
            None,
        )
        .map_err(|hr| format!("CreateCommandSignature(DISPATCH) failed: {}", format_hresult(hr)))?;

    let zeros = vec![0u8; bytes as usize];
    let up = fx.create_upload_buffer_with_bytes(&zeros)?;
    let arg_buf = fx.create_buffer(D3D12_HEAP_TYPE_DEFAULT, 256, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)?;
    let uav = fx.create_buffer(D3D12_HEAP_TYPE_DEFAULT, bytes, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_DEST)?;
    let rb = fx.create_buffer(D3D12_HEAP_TYPE_READBACK, bytes, 0, D3D12_RESOURCE_STATE_COPY_DEST)?;

    fx.reset_direct()?;
    fx.direct_list.copy_buffer_region(&uav, 0, &up, 0, bytes);
    fx.direct_list.resource_barrier_transition(&uav, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

    // Fill dispatch args on GPU
    fx.direct_list.set_compute_root_signature(&fill_rs);
    fx.direct_list.set_pipeline_state(&pso_fill);
    fx.direct_list.set_compute_root_uav(0, arg_buf.get_gpu_virtual_address());
    fx.direct_list.dispatch(1, 1, 1);
    fx.direct_list.resource_barrier_transition(&arg_buf, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT);

    // ExecuteIndirect DISPATCH
    fx.direct_list.set_pipeline_state(&pso_work);
    fx.direct_list.set_compute_root_uav(0, uav.get_gpu_virtual_address());
    fx.direct_list.execute_indirect(&cmd_sig, 1, &arg_buf, 0, None, 0);

    fx.direct_list.resource_barrier_transition(&uav, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
    fx.direct_list.copy_buffer_region(&rb, 0, &uav, 0, bytes);
    fx.close_and_exec_direct(wd, "exec_indirect_dispatch")?;

    let out = fx.read_readback_buffer(&rb, bytes as usize)?;
    let words: &[u32] = bytemuck::cast_slice(&out);
    if words.iter().any(|&v| v != 1) {
        return Err("ExecuteIndirect(DISPATCH) did not increment all 1024 lanes".to_string());
    }
    Ok("GPU-generated ExecuteIndirect(DISPATCH 16x1x1) verified across 1024 lanes".to_string())
}

// ============================================================================
// 4. Queries: Occlusion & Timestamps (5 tests)
// ============================================================================

fn run_occlusion_queries(
    fx: &Dx12Fixture,
    wd: &WatchdogHandle,
    specs: &[(f32, bool)], // (z, should_pass)
    label: &str,
) -> Result<Vec<u64>, String> {
    let params = [root_param_constants(0, 12, D3D12_SHADER_VISIBILITY_ALL)];
    let rs = fx.create_root_signature(&params, &[], D3D12_ROOT_SIGNATURE_FLAG_NONE)?;
    let vs = fx.compile_hlsl("vs_rect_const", HLSL_VS_RECT_CONST, "main", "vs_5_0")?;
    let ps = fx.compile_hlsl("ps_color_in", HLSL_PS_COLOR_IN, "main", "ps_5_0")?;
    let mut pdesc = D3d12GraphicsPipelineStateDesc::for_shaders(&rs, &vs, &ps, DXGI_FORMAT_R8G8B8A8_UNORM);
    pdesc.dsv_format = DXGI_FORMAT_D32_FLOAT;
    pdesc.depth_stencil_state.depth_enable = 1;
    pdesc.depth_stencil_state.depth_func = D3D12_COMPARISON_FUNC_LESS;
    let pso = fx.create_graphics_pso(&pdesc)?;

    let qheap = fx
        .device
        .create_query_heap(&D3d12QueryHeapDesc {
            heap_type: D3D12_QUERY_HEAP_TYPE_OCCLUSION,
            count: specs.len() as u32,
            node_mask: 0,
        })
        .map_err(|hr| format!("CreateQueryHeap(OCCLUSION) failed: {}", format_hresult(hr)))?;

    let rt_desc = tex2d_desc(32, 32, DXGI_FORMAT_R8G8B8A8_UNORM, 1, 1, 1, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
    let ds_desc = tex2d_desc(32, 32, DXGI_FORMAT_D32_FLOAT, 1, 1, 1, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL);
    let rt = fx.create_tex2d(&rt_desc, D3D12_RESOURCE_STATE_RENDER_TARGET, None)?;
    let dcv = clear_value_ds(DXGI_FORMAT_D32_FLOAT, 1.0, 0);
    let ds = fx.create_tex2d(&ds_desc, D3D12_RESOURCE_STATE_DEPTH_WRITE, Some(&dcv))?;
    fx.device.create_render_target_view(&rt, None, fx.rtv_cpu(0));
    fx.device.create_depth_stencil_view(&ds, None, fx.dsv_cpu(0));
    let dsv = fx.dsv_cpu(0);

    let rb = fx.create_buffer(D3D12_HEAP_TYPE_READBACK, (specs.len() * 8).max(64) as u64, 0, D3D12_RESOURCE_STATE_COPY_DEST)?;

    fx.reset_direct()?;
    fx.direct_list.clear_render_target_view(fx.rtv_cpu(0), &[0.0, 0.0, 0.0, 1.0], None);
    fx.direct_list.clear_depth_stencil_view(dsv, D3D12_CLEAR_FLAG_DEPTH, 1.0, 0);
    fx.direct_list.set_graphics_root_signature(&rs);
    fx.direct_list.set_pipeline_state(&pso);
    fx.direct_list.rs_set_viewports(&[viewport(32, 32)]);
    fx.direct_list.rs_set_scissor_rects(&[scissor_rect(32, 32)]);
    fx.direct_list.om_set_render_targets(&[fx.rtv_cpu(0)], Some(&dsv));
    fx.direct_list.ia_set_primitive_topology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);

    // Draw an occluder at z = 0.5 first so queries at z < 0.5 pass and z > 0.5 are culled!
    let occl: [f32; 12] = [-1.0, -1.0, 1.0, 1.0, 0.5, 0.5, 0.5, 1.0, 0.5, 0.0, 0.0, 0.0];
    fx.direct_list.set_graphics_root_32bit_constants(0, bytemuck::cast_slice(&occl), 0);
    fx.direct_list.draw_instanced(6, 1, 0, 0);

    for (i, &(z, _)) in specs.iter().enumerate() {
        let c: [f32; 12] = [-1.0, -1.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0, z, 0.0, 0.0, 0.0];
        fx.direct_list.set_graphics_root_32bit_constants(0, bytemuck::cast_slice(&c), 0);
        fx.direct_list.begin_query(&qheap, D3D12_QUERY_TYPE_OCCLUSION, i as u32);
        fx.direct_list.draw_instanced(6, 1, 0, 0);
        fx.direct_list.end_query(&qheap, D3D12_QUERY_TYPE_OCCLUSION, i as u32);
    }

    fx.direct_list.resolve_query_data(&qheap, D3D12_QUERY_TYPE_OCCLUSION, 0, specs.len() as u32, &rb, 0);
    fx.close_and_exec_direct(wd, label)?;

    let raw = fx.read_readback_buffer(&rb, specs.len() * 8)?;
    let counts: Vec<u64> = bytemuck::cast_slice(&raw).to_vec();
    for (i, &(_, should_pass)) in specs.iter().enumerate() {
        if should_pass && counts[i] == 0 {
            return Err(format!("{label} query[{i}] expected visible (>0), got 0"));
        }
        if !should_pass && counts[i] != 0 {
            return Err(format!("{label} query[{i}] expected depth-culled (0), got {}", counts[i]));
        }
    }
    Ok(counts)
}

fn test_query_occlusion_visible(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    let counts = run_occlusion_queries(fx, wd, &[(0.2, true)], "occl_visible")?;
    if counts[0] != 1024 {
        return Err(format!("expected 1024 passed samples for 32x32 visible quad, got {}", counts[0]));
    }
    Ok(format!("OCCLUSION query visible 32x32 quad == {} samples", counts[0]))
}

fn test_query_occlusion_depth_culled(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    let counts = run_occlusion_queries(fx, wd, &[(0.8, false)], "occl_culled")?;
    Ok(format!("OCCLUSION query depth-culled quad == {} samples", counts[0]))
}

fn test_query_occlusion_multi_index(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    // Successively closer visible quads (0.4, 0.2) interleaved with occluded quads (0.8, 0.9)
    let counts = run_occlusion_queries(
        fx,
        wd,
        &[(0.4, true), (0.8, false), (0.2, true), (0.9, false)],
        "occl_multi",
    )?;
    Ok(format!("4-slot OCCLUSION query batch resolved cleanly: {counts:?}"))
}

fn test_query_timestamp_direct(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    let freq = fx
        .direct_queue
        .get_timestamp_frequency()
        .map_err(|hr| format!("DIRECT GetTimestampFrequency failed: {}", format_hresult(hr)))?;
    if freq == 0 {
        return Err("DIRECT GetTimestampFrequency returned 0".to_string());
    }

    let qheap = fx
        .device
        .create_query_heap(&D3d12QueryHeapDesc {
            heap_type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP,
            count: 2,
            node_mask: 0,
        })
        .map_err(|hr| format!("CreateQueryHeap(TIMESTAMP) failed: {}", format_hresult(hr)))?;

    let cs_rs = fx.create_root_signature(
        &[root_param_inline(D3D12_ROOT_PARAMETER_TYPE_UAV, 0, D3D12_SHADER_VISIBILITY_ALL)],
        &[],
        D3D12_ROOT_SIGNATURE_FLAG_NONE,
    )?;
    let cs = fx.compile_hlsl("cs_uav_inc", HLSL_CS_UAV_INC, "main", "cs_5_0")?;
    let pso = fx.create_compute_pso(&cs_rs, &cs)?;
    let uav = fx.create_buffer(D3D12_HEAP_TYPE_DEFAULT, 65536, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)?;
    let rb = fx.create_buffer(D3D12_HEAP_TYPE_READBACK, 64, 0, D3D12_RESOURCE_STATE_COPY_DEST)?;

    fx.reset_direct()?;
    fx.direct_list.end_query(&qheap, D3D12_QUERY_TYPE_TIMESTAMP, 0);
    fx.direct_list.set_compute_root_signature(&cs_rs);
    fx.direct_list.set_pipeline_state(&pso);
    fx.direct_list.set_compute_root_uav(0, uav.get_gpu_virtual_address());
    for _ in 0..8 {
        fx.direct_list.dispatch(256, 1, 1);
        fx.direct_list.resource_barrier_uav(Some(&uav));
    }
    fx.direct_list.end_query(&qheap, D3D12_QUERY_TYPE_TIMESTAMP, 1);
    fx.direct_list.resolve_query_data(&qheap, D3D12_QUERY_TYPE_TIMESTAMP, 0, 2, &rb, 0);
    fx.close_and_exec_direct(wd, "timestamp_direct")?;

    let raw = fx.read_readback_buffer(&rb, 16)?;
    let ts: &[u64] = bytemuck::cast_slice(&raw);
    if ts[1] < ts[0] {
        return Err(format!("non-monotonic DIRECT timestamp: t0={} t1={}", ts[0], ts[1]));
    }
    let delta_us = ((ts[1] - ts[0]) as f64) * 1e6 / (freq as f64);
    Ok(format!("DIRECT TIMESTAMP freq={freq}Hz t0={} t1={} delta={delta_us:.2}us", ts[0], ts[1]))
}

fn test_query_timestamp_compute(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    let freq = fx
        .compute_queue
        .get_timestamp_frequency()
        .map_err(|hr| format!("COMPUTE GetTimestampFrequency failed: {}", format_hresult(hr)))?;
    if freq == 0 {
        return Err("COMPUTE GetTimestampFrequency returned 0".to_string());
    }

    let qheap = fx
        .device
        .create_query_heap(&D3d12QueryHeapDesc {
            heap_type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP,
            count: 2,
            node_mask: 0,
        })
        .map_err(|hr| format!("CreateQueryHeap(TIMESTAMP) failed: {}", format_hresult(hr)))?;

    let cs_rs = fx.create_root_signature(
        &[root_param_inline(D3D12_ROOT_PARAMETER_TYPE_UAV, 0, D3D12_SHADER_VISIBILITY_ALL)],
        &[],
        D3D12_ROOT_SIGNATURE_FLAG_NONE,
    )?;
    let cs = fx.compile_hlsl("cs_uav_inc", HLSL_CS_UAV_INC, "main", "cs_5_0")?;
    let pso = fx.create_compute_pso(&cs_rs, &cs)?;
    let uav = fx.create_buffer(D3D12_HEAP_TYPE_DEFAULT, 65536, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)?;
    let rb = fx.create_buffer(D3D12_HEAP_TYPE_READBACK, 64, 0, D3D12_RESOURCE_STATE_COPY_DEST)?;

    fx.reset_compute()?;
    fx.compute_list.end_query(&qheap, D3D12_QUERY_TYPE_TIMESTAMP, 0);
    fx.compute_list.set_compute_root_signature(&cs_rs);
    fx.compute_list.set_pipeline_state(&pso);
    fx.compute_list.set_compute_root_uav(0, uav.get_gpu_virtual_address());
    for _ in 0..4 {
        fx.compute_list.dispatch(256, 1, 1);
        fx.compute_list.resource_barrier_uav(Some(&uav));
    }
    fx.compute_list.end_query(&qheap, D3D12_QUERY_TYPE_TIMESTAMP, 1);
    fx.compute_list.resolve_query_data(&qheap, D3D12_QUERY_TYPE_TIMESTAMP, 0, 2, &rb, 0);
    fx.close_and_exec_compute(wd, "timestamp_compute")?;

    let raw = fx.read_readback_buffer(&rb, 16)?;
    let ts: &[u64] = bytemuck::cast_slice(&raw);
    if ts[1] < ts[0] {
        return Err(format!("non-monotonic COMPUTE timestamp: t0={} t1={}", ts[0], ts[1]));
    }
    let delta_us = ((ts[1] - ts[0]) as f64) * 1e6 / (freq as f64);
    Ok(format!("COMPUTE TIMESTAMP freq={freq}Hz t0={} t1={} delta={delta_us:.2}us", ts[0], ts[1]))
}
