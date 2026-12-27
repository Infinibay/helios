//! DirectX 11 Color Formats, Depth/Stencil, MRT, Mipmaps, Texture Topologies, MSAA, and Memory Size Matrix (48 tests).

use super::fixture::*;
use crate::backends::CaseOutcome;
use crate::crc::crc32;
use crate::report::{SuiteConfig, TestMetrics, TestResult};
use crate::watchdog::WatchdogHandle;
use std::ptr;

const HLSL_PS_UINT32: &str = r#"
cbuffer UCB : register(b0) {
    uint4 u_val;
};
uint PSMain() : SV_Target {
    return u_val.x;
}
"#;

const HLSL_PS_MRT2: &str = r#"
struct MRT {
    float4 rt0 : SV_Target0;
    float4 rt1 : SV_Target1;
};
MRT PSMain() {
    MRT o;
    o.rt0 = float4(1.0, 0.2, 0.1, 1.0);
    o.rt1 = float4(0.1, 0.9, 0.3, 1.0);
    return o;
}
"#;

const HLSL_PS_MRT4: &str = r#"
struct MRT {
    float4 rt0 : SV_Target0;
    float4 rt1 : SV_Target1;
    float4 rt2 : SV_Target2;
    float4 rt3 : SV_Target3;
};
MRT PSMain() {
    MRT o;
    o.rt0 = float4(0.9, 0.1, 0.1, 1.0);
    o.rt1 = float4(0.1, 0.9, 0.1, 1.0);
    o.rt2 = float4(0.1, 0.1, 0.9, 1.0);
    o.rt3 = float4(0.9, 0.9, 0.1, 1.0);
    return o;
}
"#;

const HLSL_PS_MRT8: &str = r#"
struct MRT {
    float4 rt0 : SV_Target0;
    float4 rt1 : SV_Target1;
    float4 rt2 : SV_Target2;
    float4 rt3 : SV_Target3;
    float4 rt4 : SV_Target4;
    float4 rt5 : SV_Target5;
    float4 rt6 : SV_Target6;
    float4 rt7 : SV_Target7;
};
MRT PSMain() {
    MRT o;
    o.rt0 = float4(0.1, 0.2, 0.3, 1.0);
    o.rt1 = float4(0.2, 0.4, 0.6, 1.0);
    o.rt2 = float4(0.3, 0.6, 0.9, 1.0);
    o.rt3 = float4(0.4, 0.8, 0.2, 1.0);
    o.rt4 = float4(0.5, 0.3, 0.7, 1.0);
    o.rt5 = float4(0.6, 0.5, 0.4, 1.0);
    o.rt6 = float4(0.7, 0.1, 0.8, 1.0);
    o.rt7 = float4(0.8, 0.9, 0.5, 1.0);
    return o;
}
"#;

const HLSL_PS_SAMPLE_MIP_LOD: &str = r#"
Texture2D Tex : register(t0);
SamplerState Samp : register(s0);
struct VSOut {
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};
float4 PSMain(VSOut inp) : SV_Target {
    float lod = 0.0;
    if (inp.uv.x < 0.25) lod = 0.0;
    else if (inp.uv.x < 0.50) lod = 2.0;
    else if (inp.uv.x < 0.75) lod = 4.0;
    else lod = 8.0;
    return Tex.SampleLevel(Samp, float2(0.25, 0.25), lod);
}
"#;

const HLSL_PS_SAMPLE_ARRAY6: &str = r#"
Texture2DArray TexArr : register(t0);
SamplerState Samp : register(s0);
struct VSOut {
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};
float4 PSMain(VSOut inp) : SV_Target {
    uint slice = min((uint)(inp.uv.x * 6.0), 5u);
    return TexArr.Sample(Samp, float3(0.5, 0.5, (float)slice));
}
"#;

const HLSL_PS_SAMPLE_CUBE6: &str = r#"
TextureCube TexCube : register(t0);
SamplerState Samp : register(s0);
struct VSOut {
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};
float4 PSMain(VSOut inp) : SV_Target {
    uint face = min((uint)(inp.uv.x * 6.0), 5u);
    float3 dir;
    if (face == 0u) dir = float3( 1.0,  0.0,  0.0);
    else if (face == 1u) dir = float3(-1.0,  0.0,  0.0);
    else if (face == 2u) dir = float3( 0.0,  1.0,  0.0);
    else if (face == 3u) dir = float3( 0.0, -1.0,  0.0);
    else if (face == 4u) dir = float3( 0.0,  0.0,  1.0);
    else dir = float3( 0.0,  0.0, -1.0);
    return TexCube.Sample(Samp, dir);
}
"#;

const HLSL_PS_SAMPLE_TEX3D: &str = r#"
Texture3D Tex3D : register(t0);
SamplerState Samp : register(s0);
struct VSOut {
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};
float4 PSMain(VSOut inp) : SV_Target {
    uint q = min((uint)(inp.uv.x * 4.0), 3u);
    float z = (q == 0u) ? (0.5 / 16.0)
            : (q == 1u) ? (5.5 / 16.0)
            : (q == 2u) ? (10.5 / 16.0)
            : (15.5 / 16.0);
    return Tex3D.Sample(Samp, float3(0.5, 0.5, z));
}
"#;

const HLSL_CS_WRITE_TEX3D: &str = r#"
RWTexture3D<float4> Out3D : register(u0);
[numthreads(4, 4, 4)]
void CSMain(uint3 tid : SV_DispatchThreadID) {
    Out3D[tid] = float4(tid.x / 15.0, tid.y / 15.0, tid.z / 15.0, 1.0);
}
"#;

const HLSL_VS_DIAG_TRI: &str = r#"
struct VSOut {
    float4 pos : SV_Position;
};
VSOut VSMain(uint vid : SV_VertexID) {
    VSOut o;
    // Tilted diagonal edge crossing across the 64x64 viewport for MSAA partial coverage
    if (vid == 0) o.pos = float4(-1.0, -1.0, 0.5, 1.0);
    else if (vid == 1) o.pos = float4(-1.0,  1.0, 0.5, 1.0);
    else o.pos = float4( 0.65, -1.0, 0.5, 1.0);
    return o;
}
float4 PSMain() : SV_Target {
    return float4(1.0, 0.0, 0.0, 1.0);
}
"#;

const HLSL_PS_TINT_TEX: &str = r#"
Texture2D InTex : register(t0);
float4 PSMain(float4 pos : SV_Position) : SV_Target {
    float4 c = InTex.Load(int3((int)pos.x, (int)pos.y, 0));
    return float4(c.r * 0.5 + 0.25, c.g * 0.5 + 0.1, c.b * 0.5 + 0.2, 1.0);
}
"#;

const HLSL_CS_INC_U32: &str = r#"
RWStructuredBuffer<uint> Buf : register(u0);
[numthreads(64, 1, 1)]
void CSMain(uint3 tid : SV_DispatchThreadID) {
    Buf[tid.x] = Buf[tid.x] + 1u;
}
"#;

fn create_depth_tex_and_dsv(
    dev: &ComPtr,
    w: u32,
    h: u32,
    format: u32,
    samples: u32,
) -> Result<(ComPtr, ComPtr), String> {
    let tex = d3d11_create_texture2d(
        dev,
        &D3D11Texture2DDesc {
            width: w,
            height: h,
            mip_levels: 1,
            array_size: 1,
            format,
            sample_desc: DxgiSampleDesc {
                count: samples,
                quality: 0,
            },
            usage: D3D11_USAGE_DEFAULT,
            bind_flags: D3D11_BIND_DEPTH_STENCIL,
            cpu_access_flags: 0,
            misc_flags: 0,
        },
        None,
    )?;
    let dsv_dim = if samples > 1 {
        D3D11_DSV_DIMENSION_TEXTURE2DMS
    } else {
        D3D11_DSV_DIMENSION_TEXTURE2D
    };
    let dsv = d3d11_create_dsv(
        dev,
        &tex,
        Some(&D3D11DsvDesc {
            format,
            view_dimension: dsv_dim,
            flags: 0,
            u: [0, 0, 0],
        }),
    )?;
    Ok((tex, dsv))
}

#[allow(clippy::too_many_arguments)]
fn draw_ndc_rect(
    fx: &mut Dx11Fixture,
    rtv: &ComPtr,
    dsv: Option<&ComPtr>,
    w: u32,
    h: u32,
    rect: [f32; 4],
    col: [f32; 4],
    z: f32,
) -> Result<(), String> {
    let vs = fx.get_vs("rect_vs", HLSL_RECT_VS, b"VSMain\0")?;
    let ps = fx.get_ps("rect_ps", HLSL_RECT_VS, b"PSMain\0")?;
    let cb = fx.create_dyn_cb(48)?;
    let data: [f32; 12] = [
        rect[0], rect[1], rect[2], rect[3], col[0], col[1], col[2], col[3], z, 0.0, 0.0, 0.0,
    ];
    fx.write_dyn_buf(&cb, bytemuck::cast_slice(&data))?;
    let vp = D3D11Viewport {
        top_left_x: 0.0,
        top_left_y: 0.0,
        width: w as f32,
        height: h as f32,
        min_depth: 0.0,
        max_depth: 1.0,
    };
    ctx_om_set_rtvs(&fx.ctx, &[rtv], dsv);
    ctx_rs_set_viewport(&fx.ctx, &vp);
    ctx_rs_set_state(&fx.ctx, Some(&fx.rs_cull_none));
    ctx_ia_set_input_layout(&fx.ctx, None);
    ctx_ia_set_topology(&fx.ctx, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    ctx_vs_set_shader(&fx.ctx, Some(&vs));
    ctx_ps_set_shader(&fx.ctx, Some(&ps));
    ctx_vs_set_cbs(&fx.ctx, 0, &[Some(&cb)]);
    ctx_ps_set_cbs(&fx.ctx, 0, &[Some(&cb)]);
    ctx_draw(&fx.ctx, 6, 0);
    Ok(())
}

fn run_color_format_test(
    fx: &mut Dx11Fixture,
    format: u32,
    bpp: usize,
    draw_col: [f32; 4],
    verify: impl FnOnce(&[u8]) -> Result<String, String>,
) -> Result<TestMetrics, String> {
    let (tex, rtv) = fx.create_rt_tex(64, 64, format, 0)?;
    ctx_clear_rtv(&fx.ctx, &rtv, &[0.0, 0.0, 0.0, 0.0]);
    fx.draw_solid_fullscreen(&rtv, 64, 64, draw_col, None, 0.0)?;
    let raw = fx.readback_tex2d(&tex, 64, 64, format, bpp)?;
    let mid = ((32 * 64 + 32) as usize) * bpp;
    let note = verify(&raw[mid..mid + bpp])?;
    Ok(TestMetrics {
        frames: 1,
        crc32: Some(crc32(&raw)),
        notes: note,
        ..Default::default()
    })
}

fn run_buf_size_test(
    fx: &mut Dx11Fixture,
    wd: &WatchdogHandle,
    byte_width: u32,
    label: &str,
) -> Result<TestMetrics, String> {
    wd.beat(label, 0);
    let len = byte_width as usize;
    let mut host = vec![0u8; len];
    // Deterministic fast pattern
    for (i, chunk) in host.as_chunks_mut::<4>().0.iter_mut().enumerate() {
        let v = (i as u32)
            .wrapping_mul(0x9E37_79B9)
            .wrapping_add(byte_width);
        *chunk = v.to_le_bytes();
    }
    let exp_crc = crc32(&host);

    let dyn_buf = d3d11_create_buffer(
        &fx.dev,
        &D3D11BufferDesc {
            byte_width,
            usage: D3D11_USAGE_DYNAMIC,
            bind_flags: D3D11_BIND_VERTEX_BUFFER,
            cpu_access_flags: D3D11_CPU_ACCESS_WRITE,
            misc_flags: 0,
            structure_byte_stride: 0,
        },
        None,
    )?;
    let dev_buf = d3d11_create_buffer(
        &fx.dev,
        &D3D11BufferDesc {
            byte_width,
            usage: D3D11_USAGE_DEFAULT,
            bind_flags: D3D11_BIND_SHADER_RESOURCE,
            cpu_access_flags: 0,
            misc_flags: 0,
            structure_byte_stride: 0,
        },
        None,
    )?;
    wd.beat("upload_and_copy", 1);
    fx.write_dyn_buf(&dyn_buf, &host)?;
    ctx_copy_resource(&fx.ctx, &dev_buf, &dyn_buf);
    drop(dyn_buf);

    wd.beat("staging_readback", 2);
    let got = fx.readback_buffer(&dev_buf, byte_width)?;
    drop(dev_buf);
    let got_crc = crc32(&got);
    if got_crc != exp_crc || got[0] != host[0] || got[len - 1] != host[len - 1] {
        return Err(format!(
            "{label} mismatch: exp crc=0x{exp_crc:08X} got=0x{got_crc:08X}"
        ));
    }
    Ok(TestMetrics {
        frames: 1,
        crc32: Some(got_crc),
        notes: format!("{label} ({byte_width}B) upload->copy->readback OK"),
        ..Default::default()
    })
}

pub fn run_tests(
    fx: &mut Dx11Fixture,
    cfg: &SuiteConfig,
    wd: &WatchdogHandle,
    results: &mut Vec<TestResult>,
) {
    // =========================================================================
    // Part 1: 14 Color Formats
    // =========================================================================

    // 1. R8_UNORM
    run_fx(fx, "dx11_fmt_r8_unorm", cfg, wd, results, |fx, _, _| {
        run_color_format_test(fx, DXGI_FORMAT_R8_UNORM, 1, [0.5, 0.0, 0.0, 1.0], |px| {
            if px[0].abs_diff(128) > 2 {
                return Err(format!("R8_UNORM expected ~128 got {}", px[0]));
            }
            Ok(format!("R8_UNORM px={}", px[0]))
        })
    });

    // 2. R8G8_UNORM
    run_fx(fx, "dx11_fmt_r8g8_unorm", cfg, wd, results, |fx, _, _| {
        run_color_format_test(fx, DXGI_FORMAT_R8G8_UNORM, 2, [0.25, 0.75, 0.0, 1.0], |px| {
            if px[0].abs_diff(64) > 2 || px[1].abs_diff(191) > 2 {
                return Err(format!("R8G8_UNORM expected ~(64,191) got {:?}", px));
            }
            Ok(format!("R8G8_UNORM px=({},{})", px[0], px[1]))
        })
    });

    // 3. R8G8B8A8_UNORM
    run_fx(fx, "dx11_fmt_r8g8b8a8_unorm", cfg, wd, results, |fx, _, _| {
        run_color_format_test(fx, DXGI_FORMAT_R8G8B8A8_UNORM, 4, [0.2, 0.4, 0.8, 0.6], |px| {
            let exp = [51u8, 102, 204, 153];
            for c in 0..4 {
                if px[c].abs_diff(exp[c]) > 2 {
                    return Err(format!("RGBA8 expected {:?} got {:?}", exp, px));
                }
            }
            Ok(format!("RGBA8_UNORM px={:?}", px))
        })
    });

    // 4. R8G8B8A8_UNORM_SRGB (linear 0.21404 -> sRGB ~0.5 -> ~128/255)
    run_fx(fx, "dx11_fmt_r8g8b8a8_unorm_srgb", cfg, wd, results, |fx, _, _| {
        run_color_format_test(
            fx,
            DXGI_FORMAT_R8G8B8A8_UNORM_SRGB,
            4,
            [0.214_04, 0.050_87, 0.522_52, 1.0],
            |px| {
                // sRGB encode: 0.214 -> ~128, 0.051 -> ~64, 0.522 -> ~191, alpha linear -> 255
                if px[0].abs_diff(128) > 4
                    || px[1].abs_diff(64) > 4
                    || px[2].abs_diff(191) > 4
                    || px[3] != 255
                {
                    return Err(format!(
                        "RGBA8_SRGB expected ~(128,64,191,255) got {:?}",
                        px
                    ));
                }
                Ok(format!("RGBA8_SRGB encoded={:?}", px))
            },
        )
    });

    // 5. B8G8R8A8_UNORM (channel swizzle: bytes are [B, G, R, A])
    run_fx(fx, "dx11_fmt_b8g8r8a8_unorm", cfg, wd, results, |fx, _, _| {
        run_color_format_test(fx, DXGI_FORMAT_B8G8R8A8_UNORM, 4, [0.8, 0.4, 0.2, 1.0], |px| {
            // B=51, G=102, R=204, A=255
            if px[0].abs_diff(51) > 2
                || px[1].abs_diff(102) > 2
                || px[2].abs_diff(204) > 2
                || px[3] != 255
            {
                return Err(format!("BGRA8 expected ~(51,102,204,255) got {:?}", px));
            }
            Ok(format!("BGRA8_UNORM bytes={:?}", px))
        })
    });

    // 6. B8G8R8A8_UNORM_SRGB
    run_fx(fx, "dx11_fmt_b8g8r8a8_unorm_srgb", cfg, wd, results, |fx, _, _| {
        run_color_format_test(
            fx,
            DXGI_FORMAT_B8G8R8A8_UNORM_SRGB,
            4,
            [0.522_52, 0.214_04, 0.050_87, 1.0],
            |px| {
                // B=~64, G=~128, R=~191, A=255
                if px[0].abs_diff(64) > 4
                    || px[1].abs_diff(128) > 4
                    || px[2].abs_diff(191) > 4
                    || px[3] != 255
                {
                    return Err(format!(
                        "BGRA8_SRGB expected ~(64,128,191,255) got {:?}",
                        px
                    ));
                }
                Ok(format!("BGRA8_SRGB bytes={:?}", px))
            },
        )
    });

    // 7. R16_FLOAT
    run_fx(fx, "dx11_fmt_r16_float", cfg, wd, results, |fx, _, _| {
        run_color_format_test(fx, DXGI_FORMAT_R16_FLOAT, 2, [3.5, 0.0, 0.0, 1.0], |px| {
            let v = f16_to_f32(u16::from_le_bytes([px[0], px[1]]));
            if (v - 3.5).abs() > 0.02 {
                return Err(format!("R16_FLOAT expected 3.5 got {v}"));
            }
            Ok(format!("R16_FLOAT val={v:.3}"))
        })
    });

    // 8. R16G16_FLOAT
    run_fx(fx, "dx11_fmt_r16g16_float", cfg, wd, results, |fx, _, _| {
        run_color_format_test(fx, DXGI_FORMAT_R16G16_FLOAT, 4, [-2.25, 4.75, 0.0, 1.0], |px| {
            let r = f16_to_f32(u16::from_le_bytes([px[0], px[1]]));
            let g = f16_to_f32(u16::from_le_bytes([px[2], px[3]]));
            if (r + 2.25).abs() > 0.02 || (g - 4.75).abs() > 0.02 {
                return Err(format!("R16G16_FLOAT expected (-2.25,4.75) got ({r},{g})"));
            }
            Ok(format!("R16G16_FLOAT val=({r:.2},{g:.2})"))
        })
    });

    // 9. R16G16B16A16_FLOAT
    run_fx(fx, "dx11_fmt_r16g16b16a16_float", cfg, wd, results, |fx, _, _| {
        run_color_format_test(
            fx,
            DXGI_FORMAT_R16G16B16A16_FLOAT,
            8,
            [1.5, -0.5, 8.25, 2.0],
            |px| {
                let vals = [
                    f16_to_f32(u16::from_le_bytes([px[0], px[1]])),
                    f16_to_f32(u16::from_le_bytes([px[2], px[3]])),
                    f16_to_f32(u16::from_le_bytes([px[4], px[5]])),
                    f16_to_f32(u16::from_le_bytes([px[6], px[7]])),
                ];
                let exp = [1.5f32, -0.5, 8.25, 2.0];
                for c in 0..4 {
                    if (vals[c] - exp[c]).abs() > 0.02 {
                        return Err(format!("RGBA16F expected {:?} got {:?}", exp, vals));
                    }
                }
                Ok(format!("RGBA16F vals={:?}", vals))
            },
        )
    });

    // 10. R32_FLOAT
    run_fx(fx, "dx11_fmt_r32_float", cfg, wd, results, |fx, _, _| {
        run_color_format_test(fx, DXGI_FORMAT_R32_FLOAT, 4, [123.456, 0.0, 0.0, 1.0], |px| {
            let v = f32::from_le_bytes([px[0], px[1], px[2], px[3]]);
            if (v - 123.456).abs() > 0.002 {
                return Err(format!("R32_FLOAT expected 123.456 got {v}"));
            }
            Ok(format!("R32_FLOAT val={v:.3}"))
        })
    });

    // 11. R32G32_FLOAT
    run_fx(fx, "dx11_fmt_r32g32_float", cfg, wd, results, |fx, _, _| {
        run_color_format_test(fx, DXGI_FORMAT_R32G32_FLOAT, 8, [-42.5, 99.125, 0.0, 1.0], |px| {
            let r = f32::from_le_bytes([px[0], px[1], px[2], px[3]]);
            let g = f32::from_le_bytes([px[4], px[5], px[6], px[7]]);
            if (r + 42.5).abs() > 0.002 || (g - 99.125).abs() > 0.002 {
                return Err(format!("R32G32_FLOAT expected (-42.5,99.125) got ({r},{g})"));
            }
            Ok(format!("R32G32_FLOAT ({r:.2},{g:.3})"))
        })
    });

    // 12. R32G32B32A32_FLOAT
    run_fx(fx, "dx11_fmt_r32g32b32a32_float", cfg, wd, results, |fx, _, _| {
        run_color_format_test(
            fx,
            DXGI_FORMAT_R32G32B32A32_FLOAT,
            16,
            [1.25, -2.5, 3.75, 42.0],
            |px| {
                let vals = [
                    f32::from_le_bytes([px[0], px[1], px[2], px[3]]),
                    f32::from_le_bytes([px[4], px[5], px[6], px[7]]),
                    f32::from_le_bytes([px[8], px[9], px[10], px[11]]),
                    f32::from_le_bytes([px[12], px[13], px[14], px[15]]),
                ];
                let exp = [1.25f32, -2.5, 3.75, 42.0];
                for c in 0..4 {
                    if (vals[c] - exp[c]).abs() > 0.002 {
                        return Err(format!("RGBA32F expected {:?} got {:?}", exp, vals));
                    }
                }
                Ok(format!("RGBA32F vals={:?}", vals))
            },
        )
    });

    // 13. R32_UINT (integer render target + integer PS)
    run_fx(fx, "dx11_fmt_r32_uint", cfg, wd, results, |fx, _, _| {
        let (tex, rtv) = fx.create_rt_tex(64, 64, DXGI_FORMAT_R32_UINT, 0)?;
        let vs = fx.fs_vs()?;
        let ps = fx.get_ps("ps_uint32", HLSL_PS_UINT32, b"PSMain\0")?;
        let cb = fx.create_dyn_cb(16)?;
        let magic: [u32; 4] = [0xCAFE_BABE, 0, 0, 0];
        fx.write_dyn_buf(&cb, bytemuck::cast_slice(&magic))?;

        let vp = D3D11Viewport {
            top_left_x: 0.0,
            top_left_y: 0.0,
            width: 64.0,
            height: 64.0,
            min_depth: 0.0,
            max_depth: 1.0,
        };
        ctx_om_set_rtvs(&fx.ctx, &[&rtv], None);
        ctx_rs_set_viewport(&fx.ctx, &vp);
        ctx_rs_set_state(&fx.ctx, Some(&fx.rs_cull_none));
        ctx_ia_set_topology(&fx.ctx, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        ctx_vs_set_shader(&fx.ctx, Some(&vs));
        ctx_ps_set_shader(&fx.ctx, Some(&ps));
        ctx_ps_set_cbs(&fx.ctx, 0, &[Some(&cb)]);
        ctx_draw(&fx.ctx, 3, 0);

        let raw = fx.readback_tex2d(&tex, 64, 64, DXGI_FORMAT_R32_UINT, 4)?;
        let mid = (32 * 64 + 32) * 4;
        let got = u32::from_le_bytes([raw[mid], raw[mid + 1], raw[mid + 2], raw[mid + 3]]);
        if got != 0xCAFE_BABE {
            return Err(format!("R32_UINT expected 0xCAFEBABE got 0x{got:08X}"));
        }
        Ok(TestMetrics {
            frames: 1,
            crc32: Some(crc32(&raw)),
            notes: format!("R32_UINT exact=0x{got:08X}"),
            ..Default::default()
        })
    });

    // 14. R10G10B10A2_UNORM (10-bit RGB + 2-bit A)
    run_fx(fx, "dx11_fmt_r10g10b10a2_unorm", cfg, wd, results, |fx, _, _| {
        run_color_format_test(
            fx,
            DXGI_FORMAT_R10G10B10A2_UNORM,
            4,
            [0.5, 0.25, 0.75, 1.0],
            |px| {
                let word = u32::from_le_bytes([px[0], px[1], px[2], px[3]]);
                let r = word & 0x3FF;
                let g = (word >> 10) & 0x3FF;
                let b = (word >> 20) & 0x3FF;
                let a = (word >> 30) & 0x3;
                if r.abs_diff(512) > 4 || g.abs_diff(256) > 4 || b.abs_diff(767) > 4 || a != 3 {
                    return Err(format!(
                        "R10G10B10A2 expected ~(512,256,767,3) got ({r},{g},{b},{a})"
                    ));
                }
                Ok(format!("R10G10B10A2 ({r},{g},{b},{a})"))
            },
        )
    });

    // =========================================================================
    // Part 2: Depth / Stencil Formats & Ops (8 tests)
    // =========================================================================

    // 15. D16_UNORM LESS
    run_fx(fx, "dx11_fmt_d16_unorm_less", cfg, wd, results, |fx, _, _| {
        let (tex, rtv) = fx.create_rt_tex(64, 64, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
        let (_ds, dsv) = create_depth_tex_and_dsv(&fx.dev, 64, 64, DXGI_FORMAT_D16_UNORM, 1)?;
        let dss = d3d11_create_depth_stencil_state(&fx.dev, &D3D11DepthStencilDesc::default())?;
        ctx_clear_rtv(&fx.ctx, &rtv, &[0.0, 0.0, 0.0, 1.0]);
        ctx_clear_dsv(&fx.ctx, &dsv, D3D11_CLEAR_DEPTH, 1.0, 0);
        ctx_om_set_depth_stencil_state(&fx.ctx, Some(&dss), 0);
        fx.draw_solid_fullscreen(&rtv, 64, 64, [0.0, 1.0, 0.0, 1.0], Some(&dsv), 0.3)?;
        fx.draw_solid_fullscreen(&rtv, 64, 64, [1.0, 0.0, 0.0, 1.0], Some(&dsv), 0.7)?;
        let px = fx.readback_tex2d(&tex, 64, 64, DXGI_FORMAT_R8G8B8A8_UNORM, 4)?;
        assert_rgba_px(&px, 64, 32, 32, [0, 255, 0, 255], 1, "d16_less")?;
        Ok(TestMetrics {
            frames: 1,
            crc32: Some(crc32(&px)),
            notes: "D16_UNORM LESS occluded far quad".into(),
            ..Default::default()
        })
    });

    // 16. D32_FLOAT LESS
    run_fx(fx, "dx11_fmt_d32_float_less", cfg, wd, results, |fx, _, _| {
        let (tex, rtv) = fx.create_rt_tex(64, 64, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
        let (_ds, dsv) = create_depth_tex_and_dsv(&fx.dev, 64, 64, DXGI_FORMAT_D32_FLOAT, 1)?;
        let dss = d3d11_create_depth_stencil_state(&fx.dev, &D3D11DepthStencilDesc::default())?;
        ctx_clear_rtv(&fx.ctx, &rtv, &[0.0, 0.0, 0.0, 1.0]);
        ctx_clear_dsv(&fx.ctx, &dsv, D3D11_CLEAR_DEPTH, 1.0, 0);
        ctx_om_set_depth_stencil_state(&fx.ctx, Some(&dss), 0);
        fx.draw_solid_fullscreen(&rtv, 64, 64, [0.0, 0.0, 1.0, 1.0], Some(&dsv), 0.4)?;
        fx.draw_solid_fullscreen(&rtv, 64, 64, [1.0, 0.0, 0.0, 1.0], Some(&dsv), 0.45)?;
        let px = fx.readback_tex2d(&tex, 64, 64, DXGI_FORMAT_R8G8B8A8_UNORM, 4)?;
        assert_rgba_px(&px, 64, 32, 32, [0, 0, 255, 255], 1, "d32_less")?;
        Ok(TestMetrics {
            frames: 1,
            crc32: Some(crc32(&px)),
            notes: "D32_FLOAT LESS near blue won".into(),
            ..Default::default()
        })
    });

    // 17. D32_FLOAT GREATER (reversed-Z)
    run_fx(fx, "dx11_fmt_d32_float_greater", cfg, wd, results, |fx, _, _| {
        let (tex, rtv) = fx.create_rt_tex(64, 64, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
        let (_ds, dsv) = create_depth_tex_and_dsv(&fx.dev, 64, 64, DXGI_FORMAT_D32_FLOAT, 1)?;
        let dss = d3d11_create_depth_stencil_state(
            &fx.dev,
            &D3D11DepthStencilDesc {
                depth_func: D3D11_COMPARISON_GREATER,
                ..Default::default()
            },
        )?;
        ctx_clear_rtv(&fx.ctx, &rtv, &[0.0, 0.0, 0.0, 1.0]);
        ctx_clear_dsv(&fx.ctx, &dsv, D3D11_CLEAR_DEPTH, 0.0, 0);
        ctx_om_set_depth_stencil_state(&fx.ctx, Some(&dss), 0);
        fx.draw_solid_fullscreen(&rtv, 64, 64, [1.0, 0.5, 0.0, 1.0], Some(&dsv), 0.8)?;
        fx.draw_solid_fullscreen(&rtv, 64, 64, [0.0, 0.5, 1.0, 1.0], Some(&dsv), 0.2)?;
        let px = fx.readback_tex2d(&tex, 64, 64, DXGI_FORMAT_R8G8B8A8_UNORM, 4)?;
        assert_rgba_px(&px, 64, 32, 32, [255, 128, 0, 255], 2, "d32_greater")?;
        Ok(TestMetrics {
            frames: 1,
            crc32: Some(crc32(&px)),
            notes: "D32_FLOAT GREATER reversed-Z verified".into(),
            ..Default::default()
        })
    });

    // 18. D32_FLOAT EQUAL
    run_fx(fx, "dx11_fmt_d32_float_equal", cfg, wd, results, |fx, _, _| {
        let (tex, rtv) = fx.create_rt_tex(64, 64, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
        let (_ds, dsv) = create_depth_tex_and_dsv(&fx.dev, 64, 64, DXGI_FORMAT_D32_FLOAT, 1)?;
        let dss_write = d3d11_create_depth_stencil_state(&fx.dev, &D3D11DepthStencilDesc::default())?;
        let dss_eq = d3d11_create_depth_stencil_state(
            &fx.dev,
            &D3D11DepthStencilDesc {
                depth_write_mask: D3D11_DEPTH_WRITE_MASK_ZERO,
                depth_func: D3D11_COMPARISON_EQUAL,
                ..Default::default()
            },
        )?;
        ctx_clear_rtv(&fx.ctx, &rtv, &[0.0, 0.0, 0.0, 1.0]);
        ctx_clear_dsv(&fx.ctx, &dsv, D3D11_CLEAR_DEPTH, 1.0, 0);
        ctx_om_set_depth_stencil_state(&fx.ctx, Some(&dss_write), 0);
        fx.draw_solid_fullscreen(&rtv, 64, 64, [0.2, 0.2, 0.2, 1.0], Some(&dsv), 0.5)?;
        ctx_om_set_depth_stencil_state(&fx.ctx, Some(&dss_eq), 0);
        // Matching z=0.5 should pass (green); non-matching z=0.6 should fail (red)
        fx.draw_solid_fullscreen(&rtv, 64, 64, [0.0, 1.0, 0.0, 1.0], Some(&dsv), 0.5)?;
        fx.draw_solid_fullscreen(&rtv, 64, 64, [1.0, 0.0, 0.0, 1.0], Some(&dsv), 0.6)?;
        let px = fx.readback_tex2d(&tex, 64, 64, DXGI_FORMAT_R8G8B8A8_UNORM, 4)?;
        assert_rgba_px(&px, 64, 32, 32, [0, 255, 0, 255], 1, "d32_equal")?;
        Ok(TestMetrics {
            frames: 1,
            crc32: Some(crc32(&px)),
            notes: "D32_FLOAT EQUAL z=0.5 passed, z=0.6 rejected".into(),
            ..Default::default()
        })
    });

    // 19. D24_UNORM_S8_UINT depth
    run_fx(fx, "dx11_fmt_d24s8_depth", cfg, wd, results, |fx, _, _| {
        let (tex, rtv) = fx.create_rt_tex(64, 64, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
        let (_ds, dsv) =
            create_depth_tex_and_dsv(&fx.dev, 64, 64, DXGI_FORMAT_D24_UNORM_S8_UINT, 1)?;
        let dss = d3d11_create_depth_stencil_state(&fx.dev, &D3D11DepthStencilDesc::default())?;
        ctx_clear_rtv(&fx.ctx, &rtv, &[0.0, 0.0, 0.0, 1.0]);
        ctx_clear_dsv(&fx.ctx, &dsv, D3D11_CLEAR_DEPTH | D3D11_CLEAR_STENCIL, 1.0, 0);
        ctx_om_set_depth_stencil_state(&fx.ctx, Some(&dss), 0);
        fx.draw_solid_fullscreen(&rtv, 64, 64, [0.0, 0.8, 0.8, 1.0], Some(&dsv), 0.25)?;
        fx.draw_solid_fullscreen(&rtv, 64, 64, [1.0, 0.0, 0.0, 1.0], Some(&dsv), 0.75)?;
        let px = fx.readback_tex2d(&tex, 64, 64, DXGI_FORMAT_R8G8B8A8_UNORM, 4)?;
        assert_rgba_px(&px, 64, 32, 32, [0, 204, 204, 255], 2, "d24s8_depth")?;
        Ok(TestMetrics {
            frames: 1,
            crc32: Some(crc32(&px)),
            notes: "D24_UNORM_S8_UINT depth test verified".into(),
            ..Default::default()
        })
    });

    // 20. D24S8 Stencil REPLACE
    run_fx(fx, "dx11_fmt_d24s8_stencil_replace", cfg, wd, results, |fx, _, _| {
        let (tex, rtv) = fx.create_rt_tex(64, 64, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
        let (_ds, dsv) =
            create_depth_tex_and_dsv(&fx.dev, 64, 64, DXGI_FORMAT_D24_UNORM_S8_UINT, 1)?;
        let op_rep = D3D11DepthStencilOpDesc {
            stencil_pass_op: D3D11_STENCIL_OP_REPLACE,
            stencil_func: D3D11_COMPARISON_ALWAYS,
            ..Default::default()
        };
        let dss_write = d3d11_create_depth_stencil_state(
            &fx.dev,
            &D3D11DepthStencilDesc {
                depth_enable: 0,
                stencil_enable: 1,
                front_face: op_rep,
                back_face: op_rep,
                ..Default::default()
            },
        )?;
        let op_eq = D3D11DepthStencilOpDesc {
            stencil_func: D3D11_COMPARISON_EQUAL,
            ..Default::default()
        };
        let dss_test = d3d11_create_depth_stencil_state(
            &fx.dev,
            &D3D11DepthStencilDesc {
                depth_enable: 0,
                stencil_enable: 1,
                front_face: op_eq,
                back_face: op_eq,
                ..Default::default()
            },
        )?;
        ctx_clear_rtv(&fx.ctx, &rtv, &[0.0, 0.0, 1.0, 1.0]);
        ctx_clear_dsv(&fx.ctx, &dsv, D3D11_CLEAR_STENCIL, 1.0, 0);
        // Write stencil=0x5A on left half
        ctx_om_set_depth_stencil_state(&fx.ctx, Some(&dss_write), 0x5A);
        draw_ndc_rect(fx, &rtv, Some(&dsv), 64, 64, [-1.0, -1.0, 0.0, 1.0], [0.0, 0.0, 1.0, 1.0], 0.5)?;
        // Draw fullscreen green only where stencil == 0x5A
        ctx_om_set_depth_stencil_state(&fx.ctx, Some(&dss_test), 0x5A);
        fx.draw_solid_fullscreen(&rtv, 64, 64, [0.0, 1.0, 0.0, 1.0], Some(&dsv), 0.5)?;

        let px = fx.readback_tex2d(&tex, 64, 64, DXGI_FORMAT_R8G8B8A8_UNORM, 4)?;
        assert_rgba_px(&px, 64, 16, 32, [0, 255, 0, 255], 1, "stencil_rep_left")?;
        assert_rgba_px(&px, 64, 48, 32, [0, 0, 255, 255], 1, "stencil_rep_right")?;
        Ok(TestMetrics {
            frames: 1,
            crc32: Some(crc32(&px)),
            notes: "D24S8 stencil REPLACE + EQUAL verified".into(),
            ..Default::default()
        })
    });

    // 21. D24S8 Stencil INCR_SAT
    run_fx(fx, "dx11_fmt_d24s8_stencil_incr_sat", cfg, wd, results, |fx, _, _| {
        let (tex, rtv) = fx.create_rt_tex(64, 64, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
        let (_ds, dsv) =
            create_depth_tex_and_dsv(&fx.dev, 64, 64, DXGI_FORMAT_D24_UNORM_S8_UINT, 1)?;
        let op_inc = D3D11DepthStencilOpDesc {
            stencil_pass_op: D3D11_STENCIL_OP_INCR_SAT,
            stencil_func: D3D11_COMPARISON_ALWAYS,
            ..Default::default()
        };
        let dss_inc = d3d11_create_depth_stencil_state(
            &fx.dev,
            &D3D11DepthStencilDesc {
                depth_enable: 0,
                stencil_enable: 1,
                front_face: op_inc,
                back_face: op_inc,
                ..Default::default()
            },
        )?;
        let op_eq = D3D11DepthStencilOpDesc {
            stencil_func: D3D11_COMPARISON_EQUAL,
            ..Default::default()
        };
        let dss_eq = d3d11_create_depth_stencil_state(
            &fx.dev,
            &D3D11DepthStencilDesc {
                depth_enable: 0,
                stencil_enable: 1,
                front_face: op_eq,
                back_face: op_eq,
                ..Default::default()
            },
        )?;
        ctx_clear_rtv(&fx.ctx, &rtv, &[0.0, 0.0, 0.0, 1.0]);
        ctx_clear_dsv(&fx.ctx, &dsv, D3D11_CLEAR_STENCIL, 1.0, 0);
        ctx_om_set_depth_stencil_state(&fx.ctx, Some(&dss_inc), 0);
        // Pass 1: [-1.0, 0.25], Pass 2: [-0.25, 1.0] -> overlap [-0.25, 0.25] has stencil==2
        draw_ndc_rect(fx, &rtv, Some(&dsv), 64, 64, [-1.0, -1.0, 0.25, 1.0], [0.0, 0.0, 0.0, 1.0], 0.5)?;
        draw_ndc_rect(fx, &rtv, Some(&dsv), 64, 64, [-0.25, -1.0, 1.0, 1.0], [0.0, 0.0, 0.0, 1.0], 0.5)?;

        ctx_om_set_depth_stencil_state(&fx.ctx, Some(&dss_eq), 2);
        fx.draw_solid_fullscreen(&rtv, 64, 64, [1.0, 1.0, 0.0, 1.0], Some(&dsv), 0.5)?;

        let px = fx.readback_tex2d(&tex, 64, 64, DXGI_FORMAT_R8G8B8A8_UNORM, 4)?;
        assert_rgba_px(&px, 64, 32, 32, [255, 255, 0, 255], 1, "stencil_inc_overlap")?;
        assert_rgba_px(&px, 64, 4, 32, [0, 0, 0, 255], 1, "stencil_inc_left")?;
        assert_rgba_px(&px, 64, 60, 32, [0, 0, 0, 255], 1, "stencil_inc_right")?;
        Ok(TestMetrics {
            frames: 1,
            crc32: Some(crc32(&px)),
            notes: "D24S8 stencil INCR_SAT overlap==2 verified".into(),
            ..Default::default()
        })
    });

    // 22. D24S8 Stencil INVERT
    run_fx(fx, "dx11_fmt_d24s8_stencil_invert", cfg, wd, results, |fx, _, _| {
        let (tex, rtv) = fx.create_rt_tex(64, 64, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
        let (_ds, dsv) =
            create_depth_tex_and_dsv(&fx.dev, 64, 64, DXGI_FORMAT_D24_UNORM_S8_UINT, 1)?;
        let op_inv = D3D11DepthStencilOpDesc {
            stencil_pass_op: D3D11_STENCIL_OP_INVERT,
            stencil_func: D3D11_COMPARISON_ALWAYS,
            ..Default::default()
        };
        let dss_inv = d3d11_create_depth_stencil_state(
            &fx.dev,
            &D3D11DepthStencilDesc {
                depth_enable: 0,
                stencil_enable: 1,
                front_face: op_inv,
                back_face: op_inv,
                ..Default::default()
            },
        )?;
        let op_eq = D3D11DepthStencilOpDesc {
            stencil_func: D3D11_COMPARISON_EQUAL,
            ..Default::default()
        };
        let dss_eq = d3d11_create_depth_stencil_state(
            &fx.dev,
            &D3D11DepthStencilDesc {
                depth_enable: 0,
                stencil_enable: 1,
                front_face: op_eq,
                back_face: op_eq,
                ..Default::default()
            },
        )?;
        ctx_clear_rtv(&fx.ctx, &rtv, &[0.0, 0.0, 0.0, 1.0]);
        ctx_clear_dsv(&fx.ctx, &dsv, D3D11_CLEAR_STENCIL, 1.0, 0x0F);
        ctx_om_set_depth_stencil_state(&fx.ctx, Some(&dss_inv), 0);
        draw_ndc_rect(fx, &rtv, Some(&dsv), 64, 64, [-0.5, -0.5, 0.5, 0.5], [0.0, 0.0, 0.0, 1.0], 0.5)?;
        // Inverted 0x0F -> 0xF0 in center
        ctx_om_set_depth_stencil_state(&fx.ctx, Some(&dss_eq), 0xF0);
        fx.draw_solid_fullscreen(&rtv, 64, 64, [1.0, 0.0, 1.0, 1.0], Some(&dsv), 0.5)?;

        let px = fx.readback_tex2d(&tex, 64, 64, DXGI_FORMAT_R8G8B8A8_UNORM, 4)?;
        assert_rgba_px(&px, 64, 32, 32, [255, 0, 255, 255], 1, "stencil_inv_center")?;
        assert_rgba_px(&px, 64, 4, 4, [0, 0, 0, 255], 1, "stencil_inv_outer")?;
        Ok(TestMetrics {
            frames: 1,
            crc32: Some(crc32(&px)),
            notes: "D24S8 stencil INVERT 0x0F->0xF0 verified".into(),
            ..Default::default()
        })
    });

    // =========================================================================
    // Part 3: MRT (2, 4, 8 render targets)
    // =========================================================================

    // 23. MRT 2
    run_fx(fx, "dx11_fmt_mrt_2", cfg, wd, results, |fx, _, _| {
        let vs = fx.fs_vs()?;
        let ps = fx.get_ps("ps_mrt2", HLSL_PS_MRT2, b"PSMain\0")?;
        let mut texs = Vec::new();
        let mut rtvs = Vec::new();
        for _ in 0..2 {
            let (t, r) = fx.create_rt_tex(32, 32, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
            texs.push(t);
            rtvs.push(r);
        }
        let rtv_refs: Vec<&ComPtr> = rtvs.iter().collect();
        let vp = D3D11Viewport {
            top_left_x: 0.0, top_left_y: 0.0, width: 32.0, height: 32.0, min_depth: 0.0, max_depth: 1.0,
        };
        ctx_om_set_rtvs(&fx.ctx, &rtv_refs, None);
        ctx_rs_set_viewport(&fx.ctx, &vp);
        ctx_rs_set_state(&fx.ctx, Some(&fx.rs_cull_none));
        ctx_ia_set_topology(&fx.ctx, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        ctx_vs_set_shader(&fx.ctx, Some(&vs));
        ctx_ps_set_shader(&fx.ctx, Some(&ps));
        ctx_draw(&fx.ctx, 3, 0);

        let exps = [[255u8, 51, 26, 255], [26, 230, 77, 255]];
        let mut last_crc = 0u32;
        for (i, exp) in exps.iter().enumerate() {
            let px = fx.readback_tex2d(&texs[i], 32, 32, DXGI_FORMAT_R8G8B8A8_UNORM, 4)?;
            assert_rgba_px(&px, 32, 16, 16, *exp, 2, "mrt2")?;
            last_crc ^= crc32(&px);
        }
        Ok(TestMetrics {
            frames: 1,
            crc32: Some(last_crc),
            notes: "2 simultaneous RTVs verified".into(),
            ..Default::default()
        })
    });

    // 24. MRT 4
    run_fx(fx, "dx11_fmt_mrt_4", cfg, wd, results, |fx, _, _| {
        let vs = fx.fs_vs()?;
        let ps = fx.get_ps("ps_mrt4", HLSL_PS_MRT4, b"PSMain\0")?;
        let mut texs = Vec::new();
        let mut rtvs = Vec::new();
        for _ in 0..4 {
            let (t, r) = fx.create_rt_tex(32, 32, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
            texs.push(t);
            rtvs.push(r);
        }
        let rtv_refs: Vec<&ComPtr> = rtvs.iter().collect();
        let vp = D3D11Viewport {
            top_left_x: 0.0, top_left_y: 0.0, width: 32.0, height: 32.0, min_depth: 0.0, max_depth: 1.0,
        };
        ctx_om_set_rtvs(&fx.ctx, &rtv_refs, None);
        ctx_rs_set_viewport(&fx.ctx, &vp);
        ctx_rs_set_state(&fx.ctx, Some(&fx.rs_cull_none));
        ctx_ia_set_topology(&fx.ctx, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        ctx_vs_set_shader(&fx.ctx, Some(&vs));
        ctx_ps_set_shader(&fx.ctx, Some(&ps));
        ctx_draw(&fx.ctx, 3, 0);

        let exps = [
            [230u8, 26, 26, 255],
            [26, 230, 26, 255],
            [26, 26, 230, 255],
            [230, 230, 26, 255],
        ];
        let mut last_crc = 0u32;
        for (i, exp) in exps.iter().enumerate() {
            let px = fx.readback_tex2d(&texs[i], 32, 32, DXGI_FORMAT_R8G8B8A8_UNORM, 4)?;
            assert_rgba_px(&px, 32, 16, 16, *exp, 2, "mrt4")?;
            last_crc ^= crc32(&px);
        }
        Ok(TestMetrics {
            frames: 1,
            crc32: Some(last_crc),
            notes: "4 simultaneous RTVs verified".into(),
            ..Default::default()
        })
    });

    // 25. MRT 8
    run_fx(fx, "dx11_fmt_mrt_8", cfg, wd, results, |fx, _, _| {
        let vs = fx.fs_vs()?;
        let ps = fx.get_ps("ps_mrt8", HLSL_PS_MRT8, b"PSMain\0")?;
        let mut texs = Vec::new();
        let mut rtvs = Vec::new();
        for _ in 0..8 {
            let (t, r) = fx.create_rt_tex(32, 32, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
            texs.push(t);
            rtvs.push(r);
        }
        let rtv_refs: Vec<&ComPtr> = rtvs.iter().collect();
        let vp = D3D11Viewport {
            top_left_x: 0.0, top_left_y: 0.0, width: 32.0, height: 32.0, min_depth: 0.0, max_depth: 1.0,
        };
        ctx_om_set_rtvs(&fx.ctx, &rtv_refs, None);
        ctx_rs_set_viewport(&fx.ctx, &vp);
        ctx_rs_set_state(&fx.ctx, Some(&fx.rs_cull_none));
        ctx_ia_set_topology(&fx.ctx, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        ctx_vs_set_shader(&fx.ctx, Some(&vs));
        ctx_ps_set_shader(&fx.ctx, Some(&ps));
        ctx_draw(&fx.ctx, 3, 0);

        let exps = [
            [26u8, 51, 77, 255],
            [51, 102, 153, 255],
            [77, 153, 230, 255],
            [102, 204, 51, 255],
            [128, 77, 179, 255],
            [153, 128, 102, 255],
            [179, 26, 204, 255],
            [204, 230, 128, 255],
        ];
        let mut last_crc = 0u32;
        for (i, exp) in exps.iter().enumerate() {
            let px = fx.readback_tex2d(&texs[i], 32, 32, DXGI_FORMAT_R8G8B8A8_UNORM, 4)?;
            assert_rgba_px(&px, 32, 16, 16, *exp, 2, "mrt8")?;
            last_crc ^= crc32(&px);
        }
        Ok(TestMetrics {
            frames: 1,
            crc32: Some(last_crc),
            notes: "8 simultaneous RTVs verified".into(),
            ..Default::default()
        })
    });

    // =========================================================================
    // Part 4: Mipmaps (3 tests)
    // =========================================================================

    // 26. GenerateMips on 256x256 9-level texture, verify mips 0, 2, 4, 8
    run_fx(fx, "dx11_fmt_generate_mips_256", cfg, wd, results, |fx, _, wd| {
        wd.beat("gen_mips_setup", 0);
        let tex = d3d11_create_texture2d(
            &fx.dev,
            &D3D11Texture2DDesc {
                width: 256,
                height: 256,
                mip_levels: 9,
                array_size: 1,
                format: DXGI_FORMAT_R8G8B8A8_UNORM,
                sample_desc: DxgiSampleDesc { count: 1, quality: 0 },
                usage: D3D11_USAGE_DEFAULT,
                bind_flags: D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_RENDER_TARGET,
                cpu_access_flags: 0,
                misc_flags: D3D11_RESOURCE_MISC_GENERATE_MIPS,
            },
            None,
        )?;
        let srv = d3d11_create_srv(
            &fx.dev,
            &tex,
            Some(&D3D11SrvDesc {
                format: DXGI_FORMAT_R8G8B8A8_UNORM,
                view_dimension: D3D11_SRV_DIMENSION_TEXTURE2D,
                u: [0, 9, 0, 0],
            }),
        )?;
        // Top half red (240,0,0), bottom half blue (0,0,240) -> mip 8 (1x1) averages to (120,0,120)
        let mut mip0 = vec![0u8; 256 * 256 * 4];
        for y in 0..256usize {
            let col = if y < 128 { [240u8, 0, 0, 255] } else { [0u8, 0, 240, 255] };
            for x in 0..256usize {
                mip0[(y * 256 + x) * 4..(y * 256 + x + 1) * 4].copy_from_slice(&col);
            }
        }
        ctx_update_subresource(&fx.ctx, &tex, 0, None, mip0.as_ptr().cast(), 256 * 4, 0);
        ctx_generate_mips(&fx.ctx, &srv);

        let m0 = fx.readback_tex2d_subresource(&tex, 0, 256, 256, DXGI_FORMAT_R8G8B8A8_UNORM, 4)?;
        let m2 = fx.readback_tex2d_subresource(&tex, 2, 64, 64, DXGI_FORMAT_R8G8B8A8_UNORM, 4)?;
        let m4 = fx.readback_tex2d_subresource(&tex, 4, 16, 16, DXGI_FORMAT_R8G8B8A8_UNORM, 4)?;
        let m8 = fx.readback_tex2d_subresource(&tex, 8, 1, 1, DXGI_FORMAT_R8G8B8A8_UNORM, 4)?;

        assert_rgba_px(&m0, 256, 10, 10, [240, 0, 0, 255], 2, "mip0_top")?;
        assert_rgba_px(&m2, 64, 10, 10, [240, 0, 0, 255], 3, "mip2_top")?;
        assert_rgba_px(&m2, 64, 10, 50, [0, 0, 240, 255], 3, "mip2_bot")?;
        assert_rgba_px(&m4, 16, 4, 2, [240, 0, 0, 255], 3, "mip4_top")?;
        assert_rgba_px(&m4, 16, 4, 12, [0, 0, 240, 255], 3, "mip4_bot")?;
        assert_rgba_px(&m8, 1, 0, 0, [120, 0, 120, 255], 4, "mip8_avg")?;

        Ok(TestMetrics {
            frames: 1,
            crc32: Some(crc32(&m8) ^ crc32(&m4)),
            notes: format!("GenerateMips 256x256 mip8={:?}", &m8[..4]),
            ..Default::default()
        })
    });

    // 27. SampleLevel explicit mip LOD sampling
    run_fx(fx, "dx11_fmt_mip_lod_sample", cfg, wd, results, |fx, _, _| {
        let tex = d3d11_create_texture2d(
            &fx.dev,
            &D3D11Texture2DDesc {
                width: 256,
                height: 256,
                mip_levels: 9,
                array_size: 1,
                format: DXGI_FORMAT_R8G8B8A8_UNORM,
                sample_desc: DxgiSampleDesc { count: 1, quality: 0 },
                usage: D3D11_USAGE_DEFAULT,
                bind_flags: D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_RENDER_TARGET,
                cpu_access_flags: 0,
                misc_flags: 0,
            },
            None,
        )?;
        // Clear distinct solid colors into mips 0, 2, 4, 8
        let mip_cols: [(u32, [f32; 4], [u8; 4]); 4] = [
            (0, [1.0, 0.0, 0.0, 1.0], [255, 0, 0, 255]),
            (2, [0.0, 1.0, 0.0, 1.0], [0, 255, 0, 255]),
            (4, [0.0, 0.0, 1.0, 1.0], [0, 0, 255, 255]),
            (8, [1.0, 1.0, 0.0, 1.0], [255, 255, 0, 255]),
        ];
        for &(mip, col, _) in &mip_cols {
            let rtv = d3d11_create_rtv(
                &fx.dev,
                &tex,
                Some(&D3D11RtvDesc {
                    format: DXGI_FORMAT_R8G8B8A8_UNORM,
                    view_dimension: D3D11_RTV_DIMENSION_TEXTURE2D,
                    u: [mip, 0, 0],
                }),
            )?;
            ctx_clear_rtv(&fx.ctx, &rtv, &col);
        }
        let srv = d3d11_create_srv(
            &fx.dev,
            &tex,
            Some(&D3D11SrvDesc {
                format: DXGI_FORMAT_R8G8B8A8_UNORM,
                view_dimension: D3D11_SRV_DIMENSION_TEXTURE2D,
                u: [0, 9, 0, 0],
            }),
        )?;
        let samp = d3d11_create_sampler_state(&fx.dev, &D3D11SamplerDesc::default())?;
        let (out_tex, out_rtv) = fx.create_rt_tex(64, 16, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
        let vs = fx.fs_vs()?;
        let ps = fx.get_ps("ps_mip_lod", HLSL_PS_SAMPLE_MIP_LOD, b"PSMain\0")?;
        let vp = D3D11Viewport {
            top_left_x: 0.0, top_left_y: 0.0, width: 64.0, height: 16.0, min_depth: 0.0, max_depth: 1.0,
        };
        ctx_om_set_rtvs(&fx.ctx, &[&out_rtv], None);
        ctx_rs_set_viewport(&fx.ctx, &vp);
        ctx_rs_set_state(&fx.ctx, Some(&fx.rs_cull_none));
        ctx_ia_set_topology(&fx.ctx, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        ctx_vs_set_shader(&fx.ctx, Some(&vs));
        ctx_ps_set_shader(&fx.ctx, Some(&ps));
        ctx_ps_set_srvs(&fx.ctx, 0, &[Some(&srv)]);
        ctx_ps_set_samplers(&fx.ctx, 0, &[Some(&samp)]);
        ctx_draw(&fx.ctx, 3, 0);

        let px = fx.readback_tex2d(&out_tex, 64, 16, DXGI_FORMAT_R8G8B8A8_UNORM, 4)?;
        assert_rgba_px(&px, 64, 8, 8, mip_cols[0].2, 2, "lod0")?;
        assert_rgba_px(&px, 64, 24, 8, mip_cols[1].2, 2, "lod2")?;
        assert_rgba_px(&px, 64, 40, 8, mip_cols[2].2, 2, "lod4")?;
        assert_rgba_px(&px, 64, 56, 8, mip_cols[3].2, 2, "lod8")?;
        Ok(TestMetrics {
            frames: 1,
            crc32: Some(crc32(&px)),
            notes: "SampleLevel LOD 0/2/4/8 all verified".into(),
            ..Default::default()
        })
    });

    // 28. Per-mip RTV rendering (mips 0..3)
    run_fx(fx, "dx11_fmt_mip_subresource_rtv", cfg, wd, results, |fx, _, _| {
        let tex = d3d11_create_texture2d(
            &fx.dev,
            &D3D11Texture2DDesc {
                width: 64,
                height: 64,
                mip_levels: 4,
                array_size: 1,
                format: DXGI_FORMAT_R8G8B8A8_UNORM,
                sample_desc: DxgiSampleDesc { count: 1, quality: 0 },
                usage: D3D11_USAGE_DEFAULT,
                bind_flags: D3D11_BIND_RENDER_TARGET,
                cpu_access_flags: 0,
                misc_flags: 0,
            },
            None,
        )?;
        let cols: [([f32; 4], [u8; 4]); 4] = [
            ([0.8, 0.2, 0.2, 1.0], [204, 51, 51, 255]),
            ([0.2, 0.8, 0.2, 1.0], [51, 204, 51, 255]),
            ([0.2, 0.2, 0.8, 1.0], [51, 51, 204, 255]),
            ([0.8, 0.8, 0.2, 1.0], [204, 204, 51, 255]),
        ];
        for (m, &(fcol, _)) in cols.iter().enumerate() {
            let dim = 64u32 >> m;
            let rtv = d3d11_create_rtv(
                &fx.dev,
                &tex,
                Some(&D3D11RtvDesc {
                    format: DXGI_FORMAT_R8G8B8A8_UNORM,
                    view_dimension: D3D11_RTV_DIMENSION_TEXTURE2D,
                    u: [m as u32, 0, 0],
                }),
            )?;
            fx.draw_solid_fullscreen(&rtv, dim, dim, fcol, None, 0.0)?;
        }
        let mut crc = 0u32;
        for (m, &(_, exp)) in cols.iter().enumerate() {
            let dim = 64u32 >> m;
            let px = fx.readback_tex2d_subresource(&tex, m as u32, dim, dim, DXGI_FORMAT_R8G8B8A8_UNORM, 4)?;
            assert_rgba_px(&px, dim, dim / 2, dim / 2, exp, 2, "mip_rtv")?;
            crc ^= crc32(&px);
        }
        Ok(TestMetrics {
            frames: 4,
            crc32: Some(crc),
            notes: "Per-mip RTV rendering mips 0..3 verified".into(),
            ..Default::default()
        })
    });

    // =========================================================================
    // Part 5: Texture Topologies (Array, Cube, 3D, 3D UAV)
    // =========================================================================

    // 29. Texture2DArray (6 slices)
    run_fx(fx, "dx11_fmt_tex2d_array_6", cfg, wd, results, |fx, _, _| {
        let arr = d3d11_create_texture2d(
            &fx.dev,
            &D3D11Texture2DDesc {
                width: 32,
                height: 32,
                mip_levels: 1,
                array_size: 6,
                format: DXGI_FORMAT_R8G8B8A8_UNORM,
                sample_desc: DxgiSampleDesc { count: 1, quality: 0 },
                usage: D3D11_USAGE_DEFAULT,
                bind_flags: D3D11_BIND_RENDER_TARGET | D3D11_BIND_SHADER_RESOURCE,
                cpu_access_flags: 0,
                misc_flags: 0,
            },
            None,
        )?;
        let cols: [([f32; 4], [u8; 4]); 6] = [
            ([1.0, 0.0, 0.0, 1.0], [255, 0, 0, 255]),
            ([0.0, 1.0, 0.0, 1.0], [0, 255, 0, 255]),
            ([0.0, 0.0, 1.0, 1.0], [0, 0, 255, 255]),
            ([1.0, 1.0, 0.0, 1.0], [255, 255, 0, 255]),
            ([1.0, 0.0, 1.0, 1.0], [255, 0, 255, 255]),
            ([0.0, 1.0, 1.0, 1.0], [0, 255, 255, 255]),
        ];
        for (s, &(fcol, _)) in cols.iter().enumerate() {
            let rtv = d3d11_create_rtv(
                &fx.dev,
                &arr,
                Some(&D3D11RtvDesc {
                    format: DXGI_FORMAT_R8G8B8A8_UNORM,
                    view_dimension: D3D11_RTV_DIMENSION_TEXTURE2DARRAY,
                    u: [0, s as u32, 1],
                }),
            )?;
            ctx_clear_rtv(&fx.ctx, &rtv, &fcol);
        }
        let srv = d3d11_create_srv(
            &fx.dev,
            &arr,
            Some(&D3D11SrvDesc {
                format: DXGI_FORMAT_R8G8B8A8_UNORM,
                view_dimension: D3D11_SRV_DIMENSION_TEXTURE2DARRAY,
                u: [0, 1, 0, 6],
            }),
        )?;
        let samp = d3d11_create_sampler_state(&fx.dev, &D3D11SamplerDesc::default())?;
        let (out_tex, out_rtv) = fx.create_rt_tex(96, 16, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
        let vs = fx.fs_vs()?;
        let ps = fx.get_ps("ps_arr6", HLSL_PS_SAMPLE_ARRAY6, b"PSMain\0")?;
        let vp = D3D11Viewport {
            top_left_x: 0.0, top_left_y: 0.0, width: 96.0, height: 16.0, min_depth: 0.0, max_depth: 1.0,
        };
        ctx_om_set_rtvs(&fx.ctx, &[&out_rtv], None);
        ctx_rs_set_viewport(&fx.ctx, &vp);
        ctx_rs_set_state(&fx.ctx, Some(&fx.rs_cull_none));
        ctx_ia_set_topology(&fx.ctx, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        ctx_vs_set_shader(&fx.ctx, Some(&vs));
        ctx_ps_set_shader(&fx.ctx, Some(&ps));
        ctx_ps_set_srvs(&fx.ctx, 0, &[Some(&srv)]);
        ctx_ps_set_samplers(&fx.ctx, 0, &[Some(&samp)]);
        ctx_draw(&fx.ctx, 3, 0);

        let px = fx.readback_tex2d(&out_tex, 96, 16, DXGI_FORMAT_R8G8B8A8_UNORM, 4)?;
        for (s, &(_, exp)) in cols.iter().enumerate() {
            assert_rgba_px(&px, 96, (s as u32) * 16 + 8, 8, exp, 2, "tex2d_arr6")?;
        }
        Ok(TestMetrics {
            frames: 1,
            crc32: Some(crc32(&px)),
            notes: "Texture2DArray 6 slices rendered & sampled".into(),
            ..Default::default()
        })
    });

    // 30. TextureCube (6 faces)
    run_fx(fx, "dx11_fmt_texcube_6faces", cfg, wd, results, |fx, _, _| {
        let cube = d3d11_create_texture2d(
            &fx.dev,
            &D3D11Texture2DDesc {
                width: 32,
                height: 32,
                mip_levels: 1,
                array_size: 6,
                format: DXGI_FORMAT_R8G8B8A8_UNORM,
                sample_desc: DxgiSampleDesc { count: 1, quality: 0 },
                usage: D3D11_USAGE_DEFAULT,
                bind_flags: D3D11_BIND_RENDER_TARGET | D3D11_BIND_SHADER_RESOURCE,
                cpu_access_flags: 0,
                misc_flags: D3D11_RESOURCE_MISC_TEXTURECUBE,
            },
            None,
        )?;
        let cols: [([f32; 4], [u8; 4]); 6] = [
            ([0.9, 0.1, 0.1, 1.0], [230, 26, 26, 255]),
            ([0.1, 0.9, 0.1, 1.0], [26, 230, 26, 255]),
            ([0.1, 0.1, 0.9, 1.0], [26, 26, 230, 255]),
            ([0.9, 0.9, 0.1, 1.0], [230, 230, 26, 255]),
            ([0.9, 0.1, 0.9, 1.0], [230, 26, 230, 255]),
            ([0.1, 0.9, 0.9, 1.0], [26, 230, 230, 255]),
        ];
        for (f, &(fcol, _)) in cols.iter().enumerate() {
            let rtv = d3d11_create_rtv(
                &fx.dev,
                &cube,
                Some(&D3D11RtvDesc {
                    format: DXGI_FORMAT_R8G8B8A8_UNORM,
                    view_dimension: D3D11_RTV_DIMENSION_TEXTURE2DARRAY,
                    u: [0, f as u32, 1],
                }),
            )?;
            ctx_clear_rtv(&fx.ctx, &rtv, &fcol);
        }
        let srv = d3d11_create_srv(
            &fx.dev,
            &cube,
            Some(&D3D11SrvDesc {
                format: DXGI_FORMAT_R8G8B8A8_UNORM,
                view_dimension: D3D11_SRV_DIMENSION_TEXTURECUBE,
                u: [0, 1, 0, 0],
            }),
        )?;
        let samp = d3d11_create_sampler_state(&fx.dev, &D3D11SamplerDesc::default())?;
        let (out_tex, out_rtv) = fx.create_rt_tex(96, 16, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
        let vs = fx.fs_vs()?;
        let ps = fx.get_ps("ps_cube6", HLSL_PS_SAMPLE_CUBE6, b"PSMain\0")?;
        let vp = D3D11Viewport {
            top_left_x: 0.0, top_left_y: 0.0, width: 96.0, height: 16.0, min_depth: 0.0, max_depth: 1.0,
        };
        ctx_om_set_rtvs(&fx.ctx, &[&out_rtv], None);
        ctx_rs_set_viewport(&fx.ctx, &vp);
        ctx_rs_set_state(&fx.ctx, Some(&fx.rs_cull_none));
        ctx_ia_set_topology(&fx.ctx, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        ctx_vs_set_shader(&fx.ctx, Some(&vs));
        ctx_ps_set_shader(&fx.ctx, Some(&ps));
        ctx_ps_set_srvs(&fx.ctx, 0, &[Some(&srv)]);
        ctx_ps_set_samplers(&fx.ctx, 0, &[Some(&samp)]);
        ctx_draw(&fx.ctx, 3, 0);

        let px = fx.readback_tex2d(&out_tex, 96, 16, DXGI_FORMAT_R8G8B8A8_UNORM, 4)?;
        for (f, &(_, exp)) in cols.iter().enumerate() {
            assert_rgba_px(&px, 96, (f as u32) * 16 + 8, 8, exp, 2, "texcube_face")?;
        }
        Ok(TestMetrics {
            frames: 1,
            crc32: Some(crc32(&px)),
            notes: "TextureCube 6 faces (+X/-X/+Y/-Y/+Z/-Z) verified".into(),
            ..Default::default()
        })
    });

    // 31. Texture3D (16x16x16) upload + PS sample
    run_fx(fx, "dx11_fmt_tex3d_16", cfg, wd, results, |fx, _, _| {
        let mut vol = vec![0u8; 16 * 16 * 16 * 4];
        for z in 0..16usize {
            let r = (z * 16) as u8;
            let g = (255 - z * 16) as u8;
            let b = ((z * 11 + 20) & 0xFF) as u8;
            for y in 0..16usize {
                for x in 0..16usize {
                    let i = ((z * 16 + y) * 16 + x) * 4;
                    vol[i..i + 4].copy_from_slice(&[r, g, b, 255]);
                }
            }
        }
        let init = D3D11SubresourceData {
            p_sys_mem: vol.as_ptr().cast(),
            sys_mem_pitch: 16 * 4,
            sys_mem_slice_pitch: 16 * 16 * 4,
        };
        let tex3d = d3d11_create_texture3d(
            &fx.dev,
            &D3D11Texture3DDesc {
                width: 16,
                height: 16,
                depth: 16,
                mip_levels: 1,
                format: DXGI_FORMAT_R8G8B8A8_UNORM,
                usage: D3D11_USAGE_DEFAULT,
                bind_flags: D3D11_BIND_SHADER_RESOURCE,
                cpu_access_flags: 0,
                misc_flags: 0,
            },
            Some(&init),
        )?;
        let srv = d3d11_create_srv(
            &fx.dev,
            &tex3d,
            Some(&D3D11SrvDesc {
                format: DXGI_FORMAT_R8G8B8A8_UNORM,
                view_dimension: D3D11_SRV_DIMENSION_TEXTURE3D,
                u: [0, 1, 0, 0],
            }),
        )?;
        let samp = d3d11_create_sampler_state(&fx.dev, &D3D11SamplerDesc::default())?;
        let (out_tex, out_rtv) = fx.create_rt_tex(64, 16, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
        let vs = fx.fs_vs()?;
        let ps = fx.get_ps("ps_tex3d", HLSL_PS_SAMPLE_TEX3D, b"PSMain\0")?;
        let vp = D3D11Viewport {
            top_left_x: 0.0, top_left_y: 0.0, width: 64.0, height: 16.0, min_depth: 0.0, max_depth: 1.0,
        };
        ctx_om_set_rtvs(&fx.ctx, &[&out_rtv], None);
        ctx_rs_set_viewport(&fx.ctx, &vp);
        ctx_rs_set_state(&fx.ctx, Some(&fx.rs_cull_none));
        ctx_ia_set_topology(&fx.ctx, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        ctx_vs_set_shader(&fx.ctx, Some(&vs));
        ctx_ps_set_shader(&fx.ctx, Some(&ps));
        ctx_ps_set_srvs(&fx.ctx, 0, &[Some(&srv)]);
        ctx_ps_set_samplers(&fx.ctx, 0, &[Some(&samp)]);
        ctx_draw(&fx.ctx, 3, 0);

        let px = fx.readback_tex2d(&out_tex, 64, 16, DXGI_FORMAT_R8G8B8A8_UNORM, 4)?;
        for (q, z) in [0usize, 5, 10, 15].iter().enumerate() {
            let exp = [
                (z * 16) as u8,
                (255 - z * 16) as u8,
                ((z * 11 + 20) & 0xFF) as u8,
                255,
            ];
            assert_rgba_px(&px, 64, (q as u32) * 16 + 8, 8, exp, 2, "tex3d_slice")?;
        }
        Ok(TestMetrics {
            frames: 1,
            crc32: Some(crc32(&px)),
            notes: "Texture3D 16x16x16 Z-slices 0/5/10/15 verified".into(),
            ..Default::default()
        })
    });

    // 32. Texture3D CS RWTexture3D write + 3D staging readback
    run_fx(fx, "dx11_fmt_tex3d_uav_write", cfg, wd, results, |fx, _, _| {
        let cs = fx.get_cs("cs_write_3d", HLSL_CS_WRITE_TEX3D, b"CSMain\0")?;
        let tex3d = d3d11_create_texture3d(
            &fx.dev,
            &D3D11Texture3DDesc {
                width: 16,
                height: 16,
                depth: 16,
                mip_levels: 1,
                format: DXGI_FORMAT_R8G8B8A8_UNORM,
                usage: D3D11_USAGE_DEFAULT,
                bind_flags: D3D11_BIND_UNORDERED_ACCESS,
                cpu_access_flags: 0,
                misc_flags: 0,
            },
            None,
        )?;
        let uav = d3d11_create_uav(
            &fx.dev,
            &tex3d,
            Some(&D3D11UavDesc {
                format: DXGI_FORMAT_R8G8B8A8_UNORM,
                view_dimension: D3D11_UAV_DIMENSION_TEXTURE3D,
                u: [0, 0, 16],
            }),
        )?;
        ctx_cs_set_shader(&fx.ctx, Some(&cs));
        ctx_cs_set_uavs(&fx.ctx, 0, &[Some(&uav)], None);
        ctx_dispatch(&fx.ctx, 4, 4, 4);
        ctx_cs_set_uavs(&fx.ctx, 0, &[None], None);

        let st = d3d11_create_texture3d(
            &fx.dev,
            &D3D11Texture3DDesc {
                width: 16,
                height: 16,
                depth: 16,
                mip_levels: 1,
                format: DXGI_FORMAT_R8G8B8A8_UNORM,
                usage: D3D11_USAGE_STAGING,
                bind_flags: 0,
                cpu_access_flags: D3D11_CPU_ACCESS_READ,
                misc_flags: 0,
            },
            None,
        )?;
        ctx_copy_resource(&fx.ctx, &st, &tex3d);
        let m = ctx_map(&fx.ctx, &st, 0, D3D11_MAP_READ)?;
        let row_pitch = (m.row_pitch as usize).max(16 * 4);
        let depth_pitch = (m.depth_pitch as usize).max(row_pitch * 16);
        // SAFETY: staging 3D texture has 16 depth slices of `depth_pitch` bytes.
        let raw = unsafe { std::slice::from_raw_parts(m.p_data.cast::<u8>(), depth_pitch * 16) };
        let mut packed = Vec::with_capacity(16 * 16 * 16 * 4);
        for z in 0..16usize {
            for y in 0..16usize {
                let start = z * depth_pitch + y * row_pitch;
                packed.extend_from_slice(&raw[start..start + 16 * 4]);
            }
        }
        ctx_unmap(&fx.ctx, &st, 0);

        for (x, y, z) in [(0usize, 0usize, 0usize), (15, 0, 15), (7, 8, 12)] {
            let idx = ((z * 16 + y) * 16 + x) * 4;
            let got = [packed[idx], packed[idx + 1], packed[idx + 2], packed[idx + 3]];
            let exp = [(x * 17) as u8, (y * 17) as u8, (z * 17) as u8, 255];
            for c in 0..4 {
                if got[c].abs_diff(exp[c]) > 2 {
                    return Err(format!(
                        "RWTexture3D ({x},{y},{z}) expected {:?} got {:?}",
                        exp, got
                    ));
                }
            }
        }
        Ok(TestMetrics {
            frames: 1,
            crc32: Some(crc32(&packed)),
            notes: "RWTexture3D 16x16x16 CS write + readback verified".into(),
            ..Default::default()
        })
    });

    // =========================================================================
    // Part 6: MSAA 2x / 4x + ResolveSubresource (3 tests)
    // =========================================================================

    for &(name, samples) in &[("dx11_fmt_msaa_2x_resolve", 2u32), ("dx11_fmt_msaa_4x_resolve", 4u32)] {
        run_fx_outcome(fx, name, cfg, wd, results, |fx, _, _| {
            let mut run = || -> Result<CaseOutcome, String> {
                let levels =
                    d3d11_check_multisample_quality_levels(&fx.dev, DXGI_FORMAT_R8G8B8A8_UNORM, samples)?;
                if levels == 0 {
                    return Ok(CaseOutcome::Skip(format!(
                        "MSAA {samples}x not supported on RGBA8"
                    )));
                }
                let msaa = d3d11_create_texture2d(
                    &fx.dev,
                    &D3D11Texture2DDesc {
                        width: 64,
                        height: 64,
                        mip_levels: 1,
                        array_size: 1,
                        format: DXGI_FORMAT_R8G8B8A8_UNORM,
                        sample_desc: DxgiSampleDesc { count: samples, quality: 0 },
                        usage: D3D11_USAGE_DEFAULT,
                        bind_flags: D3D11_BIND_RENDER_TARGET,
                        cpu_access_flags: 0,
                        misc_flags: 0,
                    },
                    None,
                )?;
                let rtv = d3d11_create_rtv(
                    &fx.dev,
                    &msaa,
                    Some(&D3D11RtvDesc {
                        format: DXGI_FORMAT_R8G8B8A8_UNORM,
                        view_dimension: D3D11_RTV_DIMENSION_TEXTURE2DMS,
                        u: [0, 0, 0],
                    }),
                )?;
                let (resolved, _) = fx.create_rt_tex(64, 64, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;

                let vs = fx.get_vs("diag_vs", HLSL_VS_DIAG_TRI, b"VSMain\0")?;
                let ps = fx.get_ps("diag_ps", HLSL_VS_DIAG_TRI, b"PSMain\0")?;
                let rs_ms = d3d11_create_rasterizer_state(
                    &fx.dev,
                    &D3D11RasterizerDesc { multisample_enable: 1, ..Default::default() },
                )?;
                let vp = D3D11Viewport {
                    top_left_x: 0.0, top_left_y: 0.0, width: 64.0, height: 64.0, min_depth: 0.0, max_depth: 1.0,
                };
                ctx_clear_rtv(&fx.ctx, &rtv, &[0.0, 0.0, 1.0, 1.0]);
                ctx_om_set_rtvs(&fx.ctx, &[&rtv], None);
                ctx_rs_set_viewport(&fx.ctx, &vp);
                ctx_rs_set_state(&fx.ctx, Some(&rs_ms));
                ctx_ia_set_topology(&fx.ctx, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
                ctx_vs_set_shader(&fx.ctx, Some(&vs));
                ctx_ps_set_shader(&fx.ctx, Some(&ps));
                ctx_draw(&fx.ctx, 3, 0);
                ctx_om_set_rtvs(&fx.ctx, &[], None);

                ctx_resolve_subresource(&fx.ctx, &resolved, 0, &msaa, 0, DXGI_FORMAT_R8G8B8A8_UNORM);
                let px = fx.readback_tex2d(&resolved, 64, 64, DXGI_FORMAT_R8G8B8A8_UNORM, 4)?;
                assert_rgba_px(&px, 64, 4, 60, [255, 0, 0, 255], 2, "msaa_interior")?;
                assert_rgba_px(&px, 64, 60, 4, [0, 0, 255, 255], 2, "msaa_exterior")?;

                // Count intermediate anti-aliased pixels along the diagonal edge
                let aa_count = px
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .filter(|p| p[0] > 10 && p[0] < 245 && p[2] > 10 && p[2] < 245)
                    .count();
                if aa_count == 0 {
                    return Err(format!(
                        "MSAA {samples}x ResolveSubresource produced 0 anti-aliased edge pixels"
                    ));
                }
                Ok(CaseOutcome::Pass(TestMetrics {
                    frames: 1,
                    crc32: Some(crc32(&px)),
                    notes: format!("MSAA {samples}x resolve: {aa_count} AA edge pixels"),
                    ..Default::default()
                }))
            };
            match run() {
                Ok(o) => o,
                Err(e) => CaseOutcome::Fail { error: e, metrics: TestMetrics::default() },
            }
        });
    }

    // 35. MSAA 4x + MSAA 4x D32_FLOAT depth
    run_fx_outcome(fx, "dx11_fmt_msaa_4x_depth", cfg, wd, results, |fx, _, _| {
        let mut run = || -> Result<CaseOutcome, String> {
            let levels =
                d3d11_check_multisample_quality_levels(&fx.dev, DXGI_FORMAT_R8G8B8A8_UNORM, 4)?;
            if levels == 0 {
                return Ok(CaseOutcome::Skip("MSAA 4x not supported".into()));
            }
            let msaa = d3d11_create_texture2d(
                &fx.dev,
                &D3D11Texture2DDesc {
                    width: 64,
                    height: 64,
                    mip_levels: 1,
                    array_size: 1,
                    format: DXGI_FORMAT_R8G8B8A8_UNORM,
                    sample_desc: DxgiSampleDesc { count: 4, quality: 0 },
                    usage: D3D11_USAGE_DEFAULT,
                    bind_flags: D3D11_BIND_RENDER_TARGET,
                    cpu_access_flags: 0,
                    misc_flags: 0,
                },
                None,
            )?;
            let rtv = d3d11_create_rtv(
                &fx.dev,
                &msaa,
                Some(&D3D11RtvDesc {
                    format: DXGI_FORMAT_R8G8B8A8_UNORM,
                    view_dimension: D3D11_RTV_DIMENSION_TEXTURE2DMS,
                    u: [0, 0, 0],
                }),
            )?;
            let (_ds, dsv) = create_depth_tex_and_dsv(&fx.dev, 64, 64, DXGI_FORMAT_D32_FLOAT, 4)?;
            let dss = d3d11_create_depth_stencil_state(&fx.dev, &D3D11DepthStencilDesc::default())?;
            let (resolved, _) = fx.create_rt_tex(64, 64, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;

            ctx_clear_rtv(&fx.ctx, &rtv, &[0.0, 0.0, 0.0, 1.0]);
            ctx_clear_dsv(&fx.ctx, &dsv, D3D11_CLEAR_DEPTH, 1.0, 0);
            ctx_om_set_depth_stencil_state(&fx.ctx, Some(&dss), 0);
            fx.draw_solid_fullscreen(&rtv, 64, 64, [0.0, 1.0, 0.0, 1.0], Some(&dsv), 0.3)?;
            fx.draw_solid_fullscreen(&rtv, 64, 64, [1.0, 0.0, 0.0, 1.0], Some(&dsv), 0.8)?;
            ctx_om_set_rtvs(&fx.ctx, &[], None);
            ctx_resolve_subresource(&fx.ctx, &resolved, 0, &msaa, 0, DXGI_FORMAT_R8G8B8A8_UNORM);

            let px = fx.readback_tex2d(&resolved, 64, 64, DXGI_FORMAT_R8G8B8A8_UNORM, 4)?;
            assert_rgba_px(&px, 64, 32, 32, [0, 255, 0, 255], 2, "msaa4_depth")?;
            Ok(CaseOutcome::Pass(TestMetrics {
                frames: 1,
                crc32: Some(crc32(&px)),
                notes: "MSAA 4x color + 4x D32_FLOAT depth verified".into(),
                ..Default::default()
            }))
        };
        match run() {
            Ok(o) => o,
            Err(e) => CaseOutcome::Fail { error: e, metrics: TestMetrics::default() },
        }
    });

    // =========================================================================
    // Part 7: Buffer / Memory Size Matrix & Staging Roundtrips (13 tests)
    // =========================================================================

    let sizes: [(&str, u32); 8] = [
        ("dx11_mem_buf_16b", 16),
        ("dx11_mem_buf_256b", 256),
        ("dx11_mem_buf_4kb", 4 * 1024),
        ("dx11_mem_buf_64kb", 64 * 1024),
        ("dx11_mem_buf_1mb", 1024 * 1024),
        ("dx11_mem_buf_4mb", 4 * 1024 * 1024),
        ("dx11_mem_buf_16mb", 16 * 1024 * 1024),
        ("dx11_mem_buf_32mb", 32 * 1024 * 1024),
    ];
    for &(name, sz) in &sizes {
        run_fx(fx, name, cfg, wd, results, |fx, _, wd| {
            run_buf_size_test(fx, wd, sz, name)
        });
    }

    // 44. 1920x1080 RGBA8 upload -> GPU PS tint -> staging readback CRC
    run_fx(fx, "dx11_mem_tex_1080p_roundtrip", cfg, wd, results, |fx, _, wd| {
        const W: u32 = 1920;
        const H: u32 = 1080;
        wd.beat("1080p_gen", 0);
        let mut src_px = vec![0u8; (W * H * 4) as usize];
        for y in 0..H as usize {
            for x in 0..W as usize {
                let i = (y * W as usize + x) * 4;
                src_px[i] = ((x & 0xFF) as u8).wrapping_mul(1);
                src_px[i + 1] = (y & 0xFF) as u8;
                src_px[i + 2] = ((x ^ y) & 0xFF) as u8;
                src_px[i + 3] = 255;
            }
        }
        let init = [D3D11SubresourceData {
            p_sys_mem: src_px.as_ptr().cast(),
            sys_mem_pitch: W * 4,
            sys_mem_slice_pitch: 0,
        }];
        let src_tex = d3d11_create_texture2d(
            &fx.dev,
            &D3D11Texture2DDesc {
                width: W,
                height: H,
                mip_levels: 1,
                array_size: 1,
                format: DXGI_FORMAT_R8G8B8A8_UNORM,
                sample_desc: DxgiSampleDesc { count: 1, quality: 0 },
                usage: D3D11_USAGE_DEFAULT,
                bind_flags: D3D11_BIND_SHADER_RESOURCE,
                cpu_access_flags: 0,
                misc_flags: 0,
            },
            Some(&init),
        )?;
        let srv = d3d11_create_srv(&fx.dev, &src_tex, None)?;
        let (dst_tex, dst_rtv) = fx.create_rt_tex(W, H, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;

        wd.beat("1080p_draw", 1);
        let vs = fx.fs_vs()?;
        let ps = fx.get_ps("ps_tint", HLSL_PS_TINT_TEX, b"PSMain\0")?;
        let vp = D3D11Viewport {
            top_left_x: 0.0, top_left_y: 0.0, width: W as f32, height: H as f32, min_depth: 0.0, max_depth: 1.0,
        };
        ctx_om_set_rtvs(&fx.ctx, &[&dst_rtv], None);
        ctx_rs_set_viewport(&fx.ctx, &vp);
        ctx_rs_set_state(&fx.ctx, Some(&fx.rs_cull_none));
        ctx_ia_set_topology(&fx.ctx, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        ctx_vs_set_shader(&fx.ctx, Some(&vs));
        ctx_ps_set_shader(&fx.ctx, Some(&ps));
        ctx_ps_set_srvs(&fx.ctx, 0, &[Some(&srv)]);
        ctx_draw(&fx.ctx, 3, 0);
        drop(src_tex);

        wd.beat("1080p_readback", 2);
        let got = fx.readback_tex2d(&dst_tex, W, H, DXGI_FORMAT_R8G8B8A8_UNORM, 4)?;
        drop(dst_tex);
        for &(x, y) in &[(0u32, 0u32), (100, 200), (1919, 1079)] {
            let sr = (x & 0xFF) as f32 / 255.0;
            let sg = (y & 0xFF) as f32 / 255.0;
            let sb = ((x ^ y) & 0xFF) as f32 / 255.0;
            let exp = [
                ((sr * 0.5 + 0.25) * 255.0).round() as u8,
                ((sg * 0.5 + 0.10) * 255.0).round() as u8,
                ((sb * 0.5 + 0.20) * 255.0).round() as u8,
                255,
            ];
            assert_rgba_px(&got, W, x, y, exp, 2, "1080p_tint")?;
        }
        let c = crc32(&got);
        Ok(TestMetrics {
            frames: 1,
            crc32: Some(c),
            notes: format!("1920x1080 RGBA8 upload->PS tint->readback crc=0x{c:08X}"),
            ..Default::default()
        })
    });

    // 45. Non-power-of-two odd dimensions (137x93)
    run_fx(fx, "dx11_mem_tex_nonpow2_odd", cfg, wd, results, |fx, _, _| {
        const W: u32 = 137;
        const H: u32 = 93;
        let mut src = vec![0u8; (W * H * 4) as usize];
        for y in 0..H as usize {
            for x in 0..W as usize {
                let i = (y * W as usize + x) * 4;
                src[i] = ((x * 3 + y) & 0xFF) as u8;
                src[i + 1] = ((y * 5 + 7) & 0xFF) as u8;
                src[i + 2] = ((x ^ (y * 2)) & 0xFF) as u8;
                src[i + 3] = 255;
            }
        }
        let init = [D3D11SubresourceData {
            p_sys_mem: src.as_ptr().cast(),
            sys_mem_pitch: W * 4,
            sys_mem_slice_pitch: 0,
        }];
        let tex = d3d11_create_texture2d(
            &fx.dev,
            &D3D11Texture2DDesc {
                width: W,
                height: H,
                mip_levels: 1,
                array_size: 1,
                format: DXGI_FORMAT_R8G8B8A8_UNORM,
                sample_desc: DxgiSampleDesc { count: 1, quality: 0 },
                usage: D3D11_USAGE_DEFAULT,
                bind_flags: D3D11_BIND_SHADER_RESOURCE,
                cpu_access_flags: 0,
                misc_flags: 0,
            },
            Some(&init),
        )?;
        let got = fx.readback_tex2d(&tex, W, H, DXGI_FORMAT_R8G8B8A8_UNORM, 4)?;
        if got != src {
            return Err("137x93 odd-pitch texture roundtrip mismatch".to_string());
        }
        Ok(TestMetrics {
            frames: 1,
            crc32: Some(crc32(&got)),
            notes: "137x93 odd-dimension pitch roundtrip exact match".into(),
            ..Default::default()
        })
    });

    // 46. ClearUnorderedAccessViewUint
    run_fx(fx, "dx11_mem_buf_uav_clear_uint", cfg, wd, results, |fx, _, _| {
        const N: u32 = 1024;
        let buf = d3d11_create_buffer(
            &fx.dev,
            &D3D11BufferDesc {
                byte_width: N * 4,
                usage: D3D11_USAGE_DEFAULT,
                bind_flags: D3D11_BIND_UNORDERED_ACCESS,
                cpu_access_flags: 0,
                misc_flags: D3D11_RESOURCE_MISC_BUFFER_ALLOW_RAW_VIEWS,
                structure_byte_stride: 0,
            },
            None,
        )?;
        let uav = d3d11_create_uav(
            &fx.dev,
            &buf,
            Some(&D3D11UavDesc {
                format: DXGI_FORMAT_R32_TYPELESS,
                view_dimension: D3D11_UAV_DIMENSION_BUFFER,
                u: [0, N, D3D11_BUFFER_UAV_FLAG_RAW],
            }),
        )?;
        ctx_clear_uav_uint(&fx.ctx, &uav, &[0xDEAD_BEEF; 4]);
        let got = fx.readback_buffer_u32(&buf, N)?;
        if got.iter().any(|&v| v != 0xDEAD_BEEF) {
            return Err(format!(
                "ClearUnorderedAccessViewUint mismatch (first=0x{:08X})",
                got[0]
            ));
        }
        Ok(TestMetrics {
            frames: 1,
            crc32: Some(crc32(bytemuck::cast_slice(&got))),
            notes: "ClearUnorderedAccessViewUint 0xDEADBEEF verified".into(),
            ..Default::default()
        })
    });

    // 47. Dynamic Texture2D MAP_WRITE_DISCARD upload -> PS sample
    run_fx(fx, "dx11_mem_dynamic_tex2d_upload", cfg, wd, results, |fx, _, _| {
        let dyn_tex = d3d11_create_texture2d(
            &fx.dev,
            &D3D11Texture2DDesc {
                width: 64,
                height: 64,
                mip_levels: 1,
                array_size: 1,
                format: DXGI_FORMAT_R8G8B8A8_UNORM,
                sample_desc: DxgiSampleDesc { count: 1, quality: 0 },
                usage: D3D11_USAGE_DYNAMIC,
                bind_flags: D3D11_BIND_SHADER_RESOURCE,
                cpu_access_flags: D3D11_CPU_ACCESS_WRITE,
                misc_flags: 0,
            },
            None,
        )?;
        let m = ctx_map(&fx.ctx, &dyn_tex, 0, D3D11_MAP_WRITE_DISCARD)?;
        let pitch = m.row_pitch as usize;
        for y in 0..64usize {
            let row_col: [u8; 4] = if y < 32 { [200, 100, 50, 255] } else { [50, 100, 200, 255] };
            for x in 0..64usize {
                // SAFETY: writing within `y * row_pitch + x * 4` of mapped 64x64 RGBA8 texture.
                unsafe {
                    ptr::copy_nonoverlapping(
                        row_col.as_ptr(),
                        m.p_data.cast::<u8>().add(y * pitch + x * 4),
                        4,
                    );
                }
            }
        }
        ctx_unmap(&fx.ctx, &dyn_tex, 0);

        let srv = d3d11_create_srv(&fx.dev, &dyn_tex, None)?;
        let (out_tex, out_rtv) = fx.create_rt_tex(64, 64, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
        let vs = fx.fs_vs()?;
        let ps = fx.get_ps("ps_tint", HLSL_PS_TINT_TEX, b"PSMain\0")?;
        let vp = D3D11Viewport {
            top_left_x: 0.0, top_left_y: 0.0, width: 64.0, height: 64.0, min_depth: 0.0, max_depth: 1.0,
        };
        ctx_om_set_rtvs(&fx.ctx, &[&out_rtv], None);
        ctx_rs_set_viewport(&fx.ctx, &vp);
        ctx_rs_set_state(&fx.ctx, Some(&fx.rs_cull_none));
        ctx_ia_set_topology(&fx.ctx, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        ctx_vs_set_shader(&fx.ctx, Some(&vs));
        ctx_ps_set_shader(&fx.ctx, Some(&ps));
        ctx_ps_set_srvs(&fx.ctx, 0, &[Some(&srv)]);
        ctx_draw(&fx.ctx, 3, 0);

        let px = fx.readback_tex2d(&out_tex, 64, 64, DXGI_FORMAT_R8G8B8A8_UNORM, 4)?;
        // Top: (200/255*0.5+0.25)*255=164, (100*0.5+25.5)=76, (50*0.5+51)=76
        assert_rgba_px(&px, 64, 16, 16, [164, 76, 76, 255], 3, "dyn_tex_top")?;
        assert_rgba_px(&px, 64, 16, 48, [89, 76, 151, 255], 3, "dyn_tex_bot")?;
        Ok(TestMetrics {
            frames: 1,
            crc32: Some(crc32(&px)),
            notes: "Dynamic Texture2D MAP_WRITE_DISCARD + PS sample OK".into(),
            ..Default::default()
        })
    });

    // 48. Staging MAP_WRITE -> DEFAULT -> CS increment -> Staging MAP_READ
    run_fx(fx, "dx11_mem_staging_rw_roundtrip", cfg, wd, results, |fx, _, _| {
        const N: u32 = 1024;
        let cs = fx.get_cs("cs_inc_u32", HLSL_CS_INC_U32, b"CSMain\0")?;
        let st_w = d3d11_create_buffer(
            &fx.dev,
            &D3D11BufferDesc {
                byte_width: N * 4,
                usage: D3D11_USAGE_STAGING,
                bind_flags: 0,
                cpu_access_flags: D3D11_CPU_ACCESS_WRITE,
                misc_flags: 0,
                structure_byte_stride: 0,
            },
            None,
        )?;
        let dev_buf = d3d11_create_buffer(
            &fx.dev,
            &D3D11BufferDesc {
                byte_width: N * 4,
                usage: D3D11_USAGE_DEFAULT,
                bind_flags: D3D11_BIND_UNORDERED_ACCESS,
                cpu_access_flags: 0,
                misc_flags: D3D11_RESOURCE_MISC_BUFFER_STRUCTURED,
                structure_byte_stride: 4,
            },
            None,
        )?;
        let uav = d3d11_create_uav(
            &fx.dev,
            &dev_buf,
            Some(&D3D11UavDesc {
                format: DXGI_FORMAT_UNKNOWN,
                view_dimension: D3D11_UAV_DIMENSION_BUFFER,
                u: [0, N, 0],
            }),
        )?;
        let input: Vec<u32> = (0..N).map(|i| i * 5 + 100).collect();
        let m = ctx_map(&fx.ctx, &st_w, 0, D3D11_MAP_WRITE)?;
        // SAFETY: `st_w` has `N * 4` bytes and is mapped for write.
        unsafe {
            ptr::copy_nonoverlapping(
                bytemuck::cast_slice(&input).as_ptr(),
                m.p_data.cast::<u8>(),
                (N * 4) as usize,
            );
        }
        ctx_unmap(&fx.ctx, &st_w, 0);

        ctx_copy_resource(&fx.ctx, &dev_buf, &st_w);
        ctx_cs_set_shader(&fx.ctx, Some(&cs));
        ctx_cs_set_uavs(&fx.ctx, 0, &[Some(&uav)], None);
        ctx_dispatch(&fx.ctx, N / 64, 1, 1);
        ctx_cs_set_uavs(&fx.ctx, 0, &[None], None);

        let got = fx.readback_buffer_u32(&dev_buf, N)?;
        for (i, &v) in got.iter().enumerate() {
            let exp = (i as u32) * 5 + 101;
            if v != exp {
                return Err(format!("staging RW mismatch at {i}: exp {exp} got {v}"));
            }
        }
        Ok(TestMetrics {
            frames: 1,
            crc32: Some(crc32(bytemuck::cast_slice(&got))),
            notes: "Staging WRITE->DEFAULT->CS(+1)->Staging READ OK".into(),
            ..Default::default()
        })
    });
}
