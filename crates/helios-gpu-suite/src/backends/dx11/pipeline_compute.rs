//! DirectX 11 Constant Buffers, Draw Modes, Geometry Shaders, SM5 Compute & Atomics,
//! Blend States, Rasterizer States, Samplers, and Input Layouts (47 tests).

use super::fixture::*;
use crate::crc::crc32;
use crate::report::{SuiteConfig, TestMetrics, TestResult};
use crate::watchdog::WatchdogHandle;

// =============================================================================
// HLSL SM5 Shaders for Pipeline & Compute Tests
// =============================================================================

const HLSL_PS_CB_256: &str = r#"
cbuffer BigCB : register(b0) {
    float4 u_arr[16];
};
float4 PSMain() : SV_Target {
    return saturate(u_arr[0] + u_arr[7] + u_arr[15]);
}
"#;

const HLSL_PS_CB_4K: &str = r#"
cbuffer BigCB : register(b0) {
    float4 u_arr[256];
};
float4 PSMain() : SV_Target {
    return saturate(u_arr[0] + u_arr[128] + u_arr[255]);
}
"#;

const HLSL_PS_CB_64K: &str = r#"
cbuffer MaxCB : register(b0) {
    float4 u_arr[4096];
};
float4 PSMain() : SV_Target {
    return saturate(u_arr[0] + u_arr[2047] + u_arr[4095]);
}
"#;

const HLSL_PS_CB_MULTISLOT: &str = r#"
cbuffer CB0 : register(b0) { float4 c0; };
cbuffer CB1 : register(b1) { float4 c1; };
cbuffer CB2 : register(b2) { float4 c2; };
cbuffer CB3 : register(b3) { float4 c3; };
float4 PSMain() : SV_Target {
    return float4(c0.r, c1.g, c2.b, c3.a);
}
"#;

const HLSL_VS_PS_POS_COL: &str = r#"
struct VSIn {
    float2 pos : POSITION;
    float4 col : COLOR0;
};
struct VSOut {
    float4 pos : SV_Position;
    float4 col : COLOR0;
};
VSOut VSMain(VSIn inp) {
    VSOut o;
    o.pos = float4(inp.pos, 0.0, 1.0);
    o.col = inp.col;
    return o;
}
float4 PSMain(VSOut inp) : SV_Target {
    return inp.col;
}
"#;

const HLSL_VS_INSTANCED_64: &str = r#"
struct VSOut {
    float4 pos : SV_Position;
    float4 col : COLOR0;
};
VSOut VSMain(uint vid : SV_VertexID, uint iid : SV_InstanceID) {
    uint gx = iid & 7u;
    uint gy = iid >> 3u;
    float x0 = -1.0 + gx * 0.25;
    float x1 = x0 + 0.25;
    float y1 = 1.0 - gy * 0.25;
    float y0 = y1 - 0.25;
    float2 p;
    if (vid == 0) p = float2(x0, y0);
    else if (vid == 1) p = float2(x0, y1);
    else if (vid == 2) p = float2(x1, y1);
    else if (vid == 3) p = float2(x0, y0);
    else if (vid == 4) p = float2(x1, y1);
    else p = float2(x1, y0);
    VSOut o;
    o.pos = float4(p, 0.0, 1.0);
    o.col = float4((gx * 32u + 16u) / 255.0, (gy * 32u + 16u) / 255.0, ((iid * 3u) & 255u) / 255.0, 1.0);
    return o;
}
float4 PSMain(VSOut inp) : SV_Target { return inp.col; }
"#;

const HLSL_VS_IDX_INST_16: &str = r#"
struct VSIn {
    float2 pos : POSITION;
};
struct VSOut {
    float4 pos : SV_Position;
    float4 col : COLOR0;
};
VSOut VSMain(VSIn inp, uint iid : SV_InstanceID) {
    uint gx = iid & 3u;
    uint gy = iid >> 2u;
    float2 off = float2(-0.75 + gx * 0.5, 0.75 - gy * 0.5);
    VSOut o;
    o.pos = float4(inp.pos * 0.24 + off, 0.0, 1.0);
    o.col = float4((gx * 60u + 20u) / 255.0, (gy * 60u + 20u) / 255.0, 0.5, 1.0);
    return o;
}
float4 PSMain(VSOut inp) : SV_Target { return inp.col; }
"#;

const HLSL_VS_INDIRECT_QUADS: &str = r#"
struct VSOut {
    float4 pos : SV_Position;
    float4 col : COLOR0;
};
VSOut VSMain(uint vid : SV_VertexID, uint iid : SV_InstanceID) {
    float2 offs[4] = {
        float2(-0.5,  0.5),
        float2( 0.5,  0.5),
        float2(-0.5, -0.5),
        float2( 0.5, -0.5)
    };
    float4 cols[4] = {
        float4(1.0, 0.0, 0.0, 1.0),
        float4(0.0, 1.0, 0.0, 1.0),
        float4(0.0, 0.0, 1.0, 1.0),
        float4(1.0, 1.0, 0.0, 1.0)
    };
    float2 corner;
    if (vid == 0) corner = float2(-0.45, -0.45);
    else if (vid == 1) corner = float2(-0.45,  0.45);
    else if (vid == 2) corner = float2( 0.45,  0.45);
    else if (vid == 3) corner = float2(-0.45, -0.45);
    else if (vid == 4) corner = float2( 0.45,  0.45);
    else corner = float2( 0.45, -0.45);
    uint q = iid & 3u;
    VSOut o;
    o.pos = float4(offs[q] + corner, 0.0, 1.0);
    o.col = cols[q];
    return o;
}
float4 PSMain(VSOut inp) : SV_Target { return inp.col; }
"#;

const HLSL_CS_GEN_INDIRECT_DRAW: &str = r#"
RWByteAddressBuffer ArgsOut : register(u0);
[numthreads(1, 1, 1)]
void CSMain() {
    // 4 DrawInstancedIndirect arg tuples (vertex_count=6, inst_count=1, start_v=0, start_i=0..3)
    ArgsOut.Store4(0,  uint4(6, 1, 0, 0));
    ArgsOut.Store4(16, uint4(6, 1, 0, 1));
    ArgsOut.Store4(32, uint4(6, 1, 0, 2));
    ArgsOut.Store4(48, uint4(6, 1, 0, 3));
}
"#;

const HLSL_CS_DISPATCH_FILL: &str = r#"
RWStructuredBuffer<uint> OutBuf : register(u0);
[numthreads(64, 1, 1)]
void CSMain(uint3 tid : SV_DispatchThreadID) {
    OutBuf[tid.x] = tid.x * 11u + 29u;
}
"#;

const HLSL_GS_POINT_TO_QUAD: &str = r#"
struct VSIn {
    float2 pos : POSITION;
    float4 col : COLOR0;
};
struct GSIn {
    float2 pos : POSITION;
    float4 col : COLOR0;
};
struct PSIn {
    float4 pos : SV_Position;
    float4 col : COLOR0;
};
GSIn VSMain(VSIn inp) {
    GSIn o;
    o.pos = inp.pos;
    o.col = inp.col;
    return o;
}
[maxvertexcount(4)]
void GSMain(point GSIn inp[1], inout TriangleStream<PSIn> stream) {
    float s = 0.35;
    float2 c = inp[0].pos;
    float4 col = inp[0].col;
    PSIn v;
    v.col = col;
    v.pos = float4(c + float2(-s, -s), 0.0, 1.0); stream.Append(v);
    v.pos = float4(c + float2(-s,  s), 0.0, 1.0); stream.Append(v);
    v.pos = float4(c + float2( s, -s), 0.0, 1.0); stream.Append(v);
    v.pos = float4(c + float2( s,  s), 0.0, 1.0); stream.Append(v);
    stream.RestartStrip();
}
float4 PSMain(PSIn inp) : SV_Target { return inp.col; }
"#;

const HLSL_GS_RT_ARRAY: &str = r#"
struct GSIn {
    uint idx : TEXCOORD0;
};
struct PSIn {
    float4 pos : SV_Position;
    float4 col : COLOR0;
    uint rt_idx : SV_RenderTargetArrayIndex;
};
GSIn VSMain(uint vid : SV_VertexID) {
    GSIn o;
    o.idx = vid;
    return o;
}
[maxvertexcount(3)]
void GSMain(point GSIn inp[1], inout TriangleStream<PSIn> stream) {
    uint s = inp[0].idx;
    float4 cols[4] = {
        float4(1.0, 0.0, 0.0, 1.0),
        float4(0.0, 1.0, 0.0, 1.0),
        float4(0.0, 0.0, 1.0, 1.0),
        float4(1.0, 1.0, 0.0, 1.0)
    };
    PSIn v;
    v.col = cols[s & 3u];
    v.rt_idx = s & 3u;
    v.pos = float4(-1.0, -1.0, 0.0, 1.0); stream.Append(v);
    v.pos = float4(-1.0,  3.0, 0.0, 1.0); stream.Append(v);
    v.pos = float4( 3.0, -1.0, 0.0, 1.0); stream.Append(v);
    stream.RestartStrip();
}
float4 PSMain(PSIn inp) : SV_Target { return inp.col; }
"#;

const HLSL_CS_STRUCT_MATH: &str = r#"
RWStructuredBuffer<float4> OutBuf : register(u0);
[numthreads(64, 1, 1)]
void CSMain(uint3 tid : SV_DispatchThreadID) {
    float x = (float)tid.x * 0.01;
    OutBuf[tid.x] = float4(sin(x), cos(x), x * x + 1.0, sqrt(x + 1.0));
}
"#;

const HLSL_CS_BYTE_ADDR: &str = r#"
RWByteAddressBuffer Buf : register(u0);
[numthreads(64, 1, 1)]
void CSMain(uint3 tid : SV_DispatchThreadID) {
    uint off = tid.x * 16u;
    uint4 v = Buf.Load4(off);
    v = uint4(v.x + 10u, v.y * 2u, v.z ^ 0x55AAu, v.w + tid.x);
    Buf.Store4(off, v);
}
"#;

const HLSL_CS_RW_TEX2D: &str = r#"
RWTexture2D<float4> OutTex : register(u0);
[numthreads(8, 8, 1)]
void CSMain(uint3 tid : SV_DispatchThreadID) {
    float r = tid.x / 127.0;
    float g = tid.y / 127.0;
    float b = (((tid.x >> 4) ^ (tid.y >> 4)) & 1u) ? 0.8 : 0.2;
    OutTex[tid.xy] = float4(r, g, b, 1.0);
}
"#;

const HLSL_CS_ATOMIC_ADD: &str = r#"
RWByteAddressBuffer Counter : register(u0);
[numthreads(64, 1, 1)]
void CSMain(uint3 tid : SV_DispatchThreadID) {
    uint orig;
    Counter.InterlockedAdd(0, 1u, orig);
}
"#;

const HLSL_CS_GROUPSHARED_REDUCE: &str = r#"
StructuredBuffer<uint> InBuf : register(t0);
RWStructuredBuffer<uint> GroupSums : register(u0);
groupshared uint s_data[256];
[numthreads(256, 1, 1)]
void CSMain(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uint3 dtid : SV_DispatchThreadID) {
    s_data[gtid.x] = InBuf[dtid.x];
    GroupMemoryBarrierWithGroupSync();
    for (uint stride = 128u; stride > 0u; stride >>= 1u) {
        if (gtid.x < stride) {
            s_data[gtid.x] += s_data[gtid.x + stride];
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (gtid.x == 0u) {
        GroupSums[gid.x] = s_data[0];
    }
}
"#;

const HLSL_CS_ATOMIC_MAX: &str = r#"
StructuredBuffer<uint> InBuf : register(t0);
RWByteAddressBuffer Out : register(u0);
[numthreads(64, 1, 1)]
void CSMain(uint3 tid : SV_DispatchThreadID) {
    uint orig;
    Out.InterlockedMax(0, InBuf[tid.x], orig);
}
"#;

const HLSL_CS_ATOMIC_MIN: &str = r#"
StructuredBuffer<uint> InBuf : register(t0);
RWByteAddressBuffer Out : register(u0);
[numthreads(64, 1, 1)]
void CSMain(uint3 tid : SV_DispatchThreadID) {
    uint orig;
    Out.InterlockedMin(0, InBuf[tid.x], orig);
}
"#;

const HLSL_CS_ATOMIC_XOR: &str = r#"
RWByteAddressBuffer Out : register(u0);
[numthreads(64, 1, 1)]
void CSMain(uint3 tid : SV_DispatchThreadID) {
    uint v = (tid.x * 0x45D9F3Bu) ^ tid.x;
    uint orig;
    Out.InterlockedXor(0, v, orig);
}
"#;

const HLSL_CS_ATOMIC_CAS: &str = r#"
RWByteAddressBuffer Out : register(u0);
[numthreads(64, 1, 1)]
void CSMain(uint3 tid : SV_DispatchThreadID) {
    uint cur = Out.Load(0);
    [allow_uav_condition]
    while (true) {
        uint orig;
        Out.InterlockedCompareExchange(0, cur, cur + 1u, orig);
        if (orig == cur) break;
        cur = orig;
    }
}
"#;

const HLSL_CS_APPEND: &str = r#"
AppendStructuredBuffer<uint> AppBuf : register(u0);
[numthreads(64, 1, 1)]
void CSMain(uint3 tid : SV_DispatchThreadID) {
    if ((tid.x & 1u) == 0u) {
        AppBuf.Append(tid.x);
    }
}
"#;

const HLSL_CS_COUNTER_INC: &str = r#"
RWStructuredBuffer<uint> CntBuf : register(u0);
[numthreads(64, 1, 1)]
void CSMain(uint3 tid : SV_DispatchThreadID) {
    uint idx = CntBuf.IncrementCounter();
    CntBuf[tid.x] = idx;
}
"#;

const HLSL_PS_IND_MRT_BLEND: &str = r#"
struct MRT {
    float4 rt0 : SV_Target0;
    float4 rt1 : SV_Target1;
};
MRT PSMain() {
    MRT o;
    o.rt0 = float4(0.3, 0.4, 0.2, 1.0); // additive onto RT0
    o.rt1 = float4(1.0, 0.0, 0.0, 0.5); // 50% alpha onto RT1
    return o;
}
"#;

const HLSL_PS_SAMPLE_UV: &str = r#"
cbuffer SampCB : register(b0) {
    float4 u_uv; // xy = sample UV
};
Texture2D Tex : register(t0);
SamplerState Samp : register(s0);
float4 PSMain() : SV_Target {
    return Tex.Sample(Samp, u_uv.xy);
}
"#;

const HLSL_VS_PER_INST: &str = r#"
struct VSIn {
    float2 pos   : POSITION;
    float2 off   : TEXCOORD0;
    float4 col   : COLOR0;
};
struct VSOut {
    float4 pos : SV_Position;
    float4 col : COLOR0;
};
VSOut VSMain(VSIn inp) {
    VSOut o;
    o.pos = float4(inp.pos + inp.off, 0.0, 1.0);
    o.col = inp.col;
    return o;
}
float4 PSMain(VSOut inp) : SV_Target { return inp.col; }
"#;

const HLSL_VS_STEP2: &str = r#"
struct VSIn {
    float2 pos : POSITION;
    float4 col : COLOR0;
};
struct VSOut {
    float4 pos : SV_Position;
    float4 col : COLOR0;
};
VSOut VSMain(VSIn inp, uint iid : SV_InstanceID) {
    float2 offs[4] = {
        float2(-0.5,  0.5),
        float2( 0.5,  0.5),
        float2(-0.5, -0.5),
        float2( 0.5, -0.5)
    };
    VSOut o;
    o.pos = float4(inp.pos + offs[iid & 3u], 0.0, 1.0);
    o.col = inp.col;
    return o;
}
float4 PSMain(VSOut inp) : SV_Target { return inp.col; }
"#;

fn create_raw_uav_buf(
    dev: &ComPtr,
    byte_width: u32,
    init_u32: Option<&[u32]>,
) -> Result<(ComPtr, ComPtr), String> {
    let sr = init_u32.map(|d| D3D11SubresourceData {
        p_sys_mem: d.as_ptr().cast(),
        sys_mem_pitch: 0,
        sys_mem_slice_pitch: 0,
    });
    let buf = d3d11_create_buffer(
        dev,
        &D3D11BufferDesc {
            byte_width,
            usage: D3D11_USAGE_DEFAULT,
            bind_flags: D3D11_BIND_UNORDERED_ACCESS,
            cpu_access_flags: 0,
            misc_flags: D3D11_RESOURCE_MISC_BUFFER_ALLOW_RAW_VIEWS,
            structure_byte_stride: 0,
        },
        sr.as_ref(),
    )?;
    let uav = d3d11_create_uav(
        dev,
        &buf,
        Some(&D3D11UavDesc {
            format: DXGI_FORMAT_R32_TYPELESS,
            view_dimension: D3D11_UAV_DIMENSION_BUFFER,
            u: [0, byte_width / 4, D3D11_BUFFER_UAV_FLAG_RAW],
        }),
    )?;
    Ok((buf, uav))
}

fn create_2x2_rgba_tex(dev: &ComPtr) -> Result<(ComPtr, ComPtr), String> {
    // 2x2: TL=red, TR=green, BL=blue, BR=white
    let data: [u8; 16] = [
        255, 0, 0, 255, // (0,0) red
        0, 255, 0, 255, // (1,0) green
        0, 0, 255, 255, // (0,1) blue
        255, 255, 255, 255, // (1,1) white
    ];
    let init = [D3D11SubresourceData {
        p_sys_mem: data.as_ptr().cast(),
        sys_mem_pitch: 8,
        sys_mem_slice_pitch: 0,
    }];
    let tex = d3d11_create_texture2d(
        dev,
        &D3D11Texture2DDesc {
            width: 2,
            height: 2,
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
    let srv = d3d11_create_srv(dev, &tex, None)?;
    Ok((tex, srv))
}

fn run_sampler_test(
    fx: &mut Dx11Fixture,
    sdesc: &D3D11SamplerDesc,
    uv: [f32; 2],
) -> Result<[u8; 4], String> {
    let (_src_tex, srv) = create_2x2_rgba_tex(&fx.dev)?;
    let samp = d3d11_create_sampler_state(&fx.dev, sdesc)?;
    let (out_tex, out_rtv) = fx.create_rt_tex(32, 32, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
    let vs = fx.fs_vs()?;
    let ps = fx.get_ps("ps_samp_uv", HLSL_PS_SAMPLE_UV, b"PSMain\0")?;
    let cb = fx.create_dyn_cb(16)?;
    let uv4: [f32; 4] = [uv[0], uv[1], 0.0, 0.0];
    fx.write_dyn_buf(&cb, bytemuck::cast_slice(&uv4))?;

    let vp = D3D11Viewport {
        top_left_x: 0.0, top_left_y: 0.0, width: 32.0, height: 32.0, min_depth: 0.0, max_depth: 1.0,
    };
    ctx_om_set_rtvs(&fx.ctx, &[&out_rtv], None);
    ctx_rs_set_viewport(&fx.ctx, &vp);
    ctx_rs_set_state(&fx.ctx, Some(&fx.rs_cull_none));
    ctx_ia_set_topology(&fx.ctx, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    ctx_vs_set_shader(&fx.ctx, Some(&vs));
    ctx_ps_set_shader(&fx.ctx, Some(&ps));
    ctx_ps_set_cbs(&fx.ctx, 0, &[Some(&cb)]);
    ctx_ps_set_srvs(&fx.ctx, 0, &[Some(&srv)]);
    ctx_ps_set_samplers(&fx.ctx, 0, &[Some(&samp)]);
    ctx_draw(&fx.ctx, 3, 0);

    let px = fx.readback_tex2d(&out_tex, 32, 32, DXGI_FORMAT_R8G8B8A8_UNORM, 4)?;
    let i = (16 * 32 + 16) * 4;
    Ok([px[i], px[i + 1], px[i + 2], px[i + 3]])
}

pub fn run_tests(
    fx: &mut Dx11Fixture,
    cfg: &SuiteConfig,
    wd: &WatchdogHandle,
    results: &mut Vec<TestResult>,
) {
    // =========================================================================
    // Part 1: Constant Buffers (5 tests)
    // =========================================================================

    // 1. CB 16B
    run_fx(fx, "dx11_pipe_cb_16b", cfg, wd, results, |fx, _, _| {
        let (tex, rtv) = fx.create_rt_tex(32, 32, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
        fx.draw_solid_fullscreen(&rtv, 32, 32, [0.4, 0.8, 0.2, 1.0], None, 0.0)?;
        let px = fx.readback_tex2d(&tex, 32, 32, DXGI_FORMAT_R8G8B8A8_UNORM, 4)?;
        assert_rgba_px(&px, 32, 16, 16, [102, 204, 51, 255], 2, "cb16")?;
        Ok(TestMetrics { frames: 1, crc32: Some(crc32(&px)), notes: "16B CB OK".into(), ..Default::default() })
    });

    // 2. CB 256B
    run_fx(fx, "dx11_pipe_cb_256b", cfg, wd, results, |fx, _, _| {
        let (tex, rtv) = fx.create_rt_tex(32, 32, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
        let vs = fx.fs_vs()?;
        let ps = fx.get_ps("ps_cb256", HLSL_PS_CB_256, b"PSMain\0")?;
        let cb = fx.create_dyn_cb(256)?;
        let mut arr = [[0.0f32; 4]; 16];
        arr[0] = [0.2, 0.0, 0.0, 1.0];
        arr[7] = [0.0, 0.5, 0.0, 0.0];
        arr[15] = [0.3, 0.0, 0.7, 0.0];
        fx.write_dyn_buf(&cb, bytemuck::cast_slice(&arr))?;
        let vp = D3D11Viewport { top_left_x: 0.0, top_left_y: 0.0, width: 32.0, height: 32.0, min_depth: 0.0, max_depth: 1.0 };
        ctx_om_set_rtvs(&fx.ctx, &[&rtv], None);
        ctx_rs_set_viewport(&fx.ctx, &vp);
        ctx_rs_set_state(&fx.ctx, Some(&fx.rs_cull_none));
        ctx_ia_set_topology(&fx.ctx, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        ctx_vs_set_shader(&fx.ctx, Some(&vs));
        ctx_ps_set_shader(&fx.ctx, Some(&ps));
        ctx_ps_set_cbs(&fx.ctx, 0, &[Some(&cb)]);
        ctx_draw(&fx.ctx, 3, 0);
        let px = fx.readback_tex2d(&tex, 32, 32, DXGI_FORMAT_R8G8B8A8_UNORM, 4)?;
        assert_rgba_px(&px, 32, 16, 16, [128, 128, 179, 255], 3, "cb256")?;
        Ok(TestMetrics { frames: 1, crc32: Some(crc32(&px)), notes: "256B CB (slot 0+7+15) OK".into(), ..Default::default() })
    });

    // 3. CB 4KB
    run_fx(fx, "dx11_pipe_cb_4kb", cfg, wd, results, |fx, _, _| {
        let (tex, rtv) = fx.create_rt_tex(32, 32, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
        let vs = fx.fs_vs()?;
        let ps = fx.get_ps("ps_cb4k", HLSL_PS_CB_4K, b"PSMain\0")?;
        let cb = fx.create_dyn_cb(4096)?;
        let mut arr = vec![[0.0f32; 4]; 256];
        arr[0] = [0.6, 0.0, 0.0, 1.0];
        arr[128] = [0.0, 0.4, 0.0, 0.0];
        arr[255] = [0.0, 0.2, 0.8, 0.0];
        fx.write_dyn_buf(&cb, bytemuck::cast_slice(&arr))?;
        let vp = D3D11Viewport { top_left_x: 0.0, top_left_y: 0.0, width: 32.0, height: 32.0, min_depth: 0.0, max_depth: 1.0 };
        ctx_om_set_rtvs(&fx.ctx, &[&rtv], None);
        ctx_rs_set_viewport(&fx.ctx, &vp);
        ctx_rs_set_state(&fx.ctx, Some(&fx.rs_cull_none));
        ctx_ia_set_topology(&fx.ctx, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        ctx_vs_set_shader(&fx.ctx, Some(&vs));
        ctx_ps_set_shader(&fx.ctx, Some(&ps));
        ctx_ps_set_cbs(&fx.ctx, 0, &[Some(&cb)]);
        ctx_draw(&fx.ctx, 3, 0);
        let px = fx.readback_tex2d(&tex, 32, 32, DXGI_FORMAT_R8G8B8A8_UNORM, 4)?;
        assert_rgba_px(&px, 32, 16, 16, [153, 153, 204, 255], 3, "cb4k")?;
        Ok(TestMetrics { frames: 1, crc32: Some(crc32(&px)), notes: "4KB CB (slot 0+128+255) OK".into(), ..Default::default() })
    });

    // 4. CB 64KB (max D3D11 CB size)
    run_fx(fx, "dx11_pipe_cb_64kb", cfg, wd, results, |fx, _, _| {
        let (tex, rtv) = fx.create_rt_tex(32, 32, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
        let vs = fx.fs_vs()?;
        let ps = fx.get_ps("ps_cb64k", HLSL_PS_CB_64K, b"PSMain\0")?;
        let cb = fx.create_dyn_cb(65_536)?;
        let mut arr = vec![[0.0f32; 4]; 4096];
        arr[0] = [0.25, 0.0, 0.0, 1.0];
        arr[2047] = [0.0, 0.75, 0.0, 0.0];
        arr[4095] = [0.25, 0.0, 0.5, 0.0];
        fx.write_dyn_buf(&cb, bytemuck::cast_slice(&arr))?;
        let vp = D3D11Viewport { top_left_x: 0.0, top_left_y: 0.0, width: 32.0, height: 32.0, min_depth: 0.0, max_depth: 1.0 };
        ctx_om_set_rtvs(&fx.ctx, &[&rtv], None);
        ctx_rs_set_viewport(&fx.ctx, &vp);
        ctx_rs_set_state(&fx.ctx, Some(&fx.rs_cull_none));
        ctx_ia_set_topology(&fx.ctx, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        ctx_vs_set_shader(&fx.ctx, Some(&vs));
        ctx_ps_set_shader(&fx.ctx, Some(&ps));
        ctx_ps_set_cbs(&fx.ctx, 0, &[Some(&cb)]);
        ctx_draw(&fx.ctx, 3, 0);
        let px = fx.readback_tex2d(&tex, 32, 32, DXGI_FORMAT_R8G8B8A8_UNORM, 4)?;
        assert_rgba_px(&px, 32, 16, 16, [128, 191, 128, 255], 3, "cb64k")?;
        Ok(TestMetrics { frames: 1, crc32: Some(crc32(&px)), notes: "64KB max CB (0+2047+4095) OK".into(), ..Default::default() })
    });

    // 5. CB multi-slot b0..b3
    run_fx(fx, "dx11_pipe_cb_multislot_0_3", cfg, wd, results, |fx, _, _| {
        let (tex, rtv) = fx.create_rt_tex(32, 32, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
        let vs = fx.fs_vs()?;
        let ps = fx.get_ps("ps_cb_multi", HLSL_PS_CB_MULTISLOT, b"PSMain\0")?;
        let cb0 = fx.create_dyn_cb(16)?;
        let cb1 = fx.create_dyn_cb(16)?;
        let cb2 = fx.create_dyn_cb(16)?;
        let cb3 = fx.create_dyn_cb(16)?;
        fx.write_dyn_buf(&cb0, bytemuck::cast_slice(&[0.9f32, 0.0, 0.0, 0.0]))?;
        fx.write_dyn_buf(&cb1, bytemuck::cast_slice(&[0.0f32, 0.6, 0.0, 0.0]))?;
        fx.write_dyn_buf(&cb2, bytemuck::cast_slice(&[0.0f32, 0.0, 0.3, 0.0]))?;
        fx.write_dyn_buf(&cb3, bytemuck::cast_slice(&[0.0f32, 0.0, 0.0, 0.8]))?;

        let vp = D3D11Viewport { top_left_x: 0.0, top_left_y: 0.0, width: 32.0, height: 32.0, min_depth: 0.0, max_depth: 1.0 };
        ctx_om_set_rtvs(&fx.ctx, &[&rtv], None);
        ctx_rs_set_viewport(&fx.ctx, &vp);
        ctx_rs_set_state(&fx.ctx, Some(&fx.rs_cull_none));
        ctx_ia_set_topology(&fx.ctx, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        ctx_vs_set_shader(&fx.ctx, Some(&vs));
        ctx_ps_set_shader(&fx.ctx, Some(&ps));
        ctx_ps_set_cbs(&fx.ctx, 0, &[Some(&cb0), Some(&cb1), Some(&cb2), Some(&cb3)]);
        ctx_draw(&fx.ctx, 3, 0);
        let px = fx.readback_tex2d(&tex, 32, 32, DXGI_FORMAT_R8G8B8A8_UNORM, 4)?;
        assert_rgba_px(&px, 32, 16, 16, [230, 153, 77, 204], 3, "cb_multislot")?;
        Ok(TestMetrics { frames: 1, crc32: Some(crc32(&px)), notes: "Multi-slot CB b0..b3 verified".into(), ..Default::default() })
    });

    // =========================================================================
    // Part 2: Draw Modes (6 tests)
    // =========================================================================

    // 6. DrawIndexed R16_UINT + BaseVertexLocation + StartIndexLocation
    run_fx(fx, "dx11_pipe_draw_indexed_u16", cfg, wd, results, |fx, _, _| {
        let vs_blob = fx.get_blob("vs_pos_col", "vs_5_0", HLSL_VS_PS_POS_COL, b"VSMain\0", b"vs_5_0\0")?;
        let vs = d3d11_create_vs(&fx.dev, blob_bytes(&vs_blob))?;
        let ps = fx.get_ps("ps_pos_col", HLSL_VS_PS_POS_COL, b"PSMain\0")?;
        let elems = [
            D3D11InputElementDesc {
                semantic_name: c"POSITION".as_ptr(), semantic_index: 0, format: DXGI_FORMAT_R32G32_FLOAT,
                input_slot: 0, aligned_byte_offset: 0, input_slot_class: D3D11_INPUT_PER_VERTEX_DATA, instance_data_step_rate: 0,
            },
            D3D11InputElementDesc {
                semantic_name: c"COLOR".as_ptr(), semantic_index: 0, format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                input_slot: 0, aligned_byte_offset: 8, input_slot_class: D3D11_INPUT_PER_VERTEX_DATA, instance_data_step_rate: 0,
            },
        ];
        let layout = d3d11_create_input_layout(&fx.dev, &elems, blob_bytes(&vs_blob))?;
        // 4 dummy red verts + 4 target green verts; BaseVertexLocation = 4 selects green!
        let verts: [[f32; 6]; 8] = [
            [-1.0, -1.0, 1.0, 0.0, 0.0, 1.0], [-1.0, 1.0, 1.0, 0.0, 0.0, 1.0],
            [ 1.0,  1.0, 1.0, 0.0, 0.0, 1.0], [ 1.0, -1.0, 1.0, 0.0, 0.0, 1.0],
            [-1.0, -1.0, 0.0, 1.0, 0.4, 1.0], [-1.0, 1.0, 0.0, 1.0, 0.4, 1.0],
            [ 1.0,  1.0, 0.0, 1.0, 0.4, 1.0], [ 1.0, -1.0, 0.0, 1.0, 0.4, 1.0],
        ];
        let vb = d3d11_create_buffer(
            &fx.dev,
            &D3D11BufferDesc { byte_width: (verts.len() * 24) as u32, usage: D3D11_USAGE_DEFAULT, bind_flags: D3D11_BIND_VERTEX_BUFFER, cpu_access_flags: 0, misc_flags: 0, structure_byte_stride: 0 },
            Some(&D3D11SubresourceData { p_sys_mem: verts.as_ptr().cast(), sys_mem_pitch: 0, sys_mem_slice_pitch: 0 }),
        )?;
        let indices: [u16; 12] = [0, 0, 0, 0, 0, 0, 0, 1, 2, 0, 2, 3]; // start_index=6
        let ib = d3d11_create_buffer(
            &fx.dev,
            &D3D11BufferDesc { byte_width: 24, usage: D3D11_USAGE_DEFAULT, bind_flags: D3D11_BIND_INDEX_BUFFER, cpu_access_flags: 0, misc_flags: 0, structure_byte_stride: 0 },
            Some(&D3D11SubresourceData { p_sys_mem: indices.as_ptr().cast(), sys_mem_pitch: 0, sys_mem_slice_pitch: 0 }),
        )?;
        let (tex, rtv) = fx.create_rt_tex(64, 64, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
        let vp = D3D11Viewport { top_left_x: 0.0, top_left_y: 0.0, width: 64.0, height: 64.0, min_depth: 0.0, max_depth: 1.0 };
        ctx_clear_rtv(&fx.ctx, &rtv, &[0.0, 0.0, 0.0, 1.0]);
        ctx_om_set_rtvs(&fx.ctx, &[&rtv], None);
        ctx_rs_set_viewport(&fx.ctx, &vp);
        ctx_rs_set_state(&fx.ctx, Some(&fx.rs_cull_none));
        ctx_ia_set_input_layout(&fx.ctx, Some(&layout));
        ctx_ia_set_vbs(&fx.ctx, 0, &[Some(&vb)], &[24], &[0]);
        ctx_ia_set_ib(&fx.ctx, Some(&ib), DXGI_FORMAT_R16_UINT, 0);
        ctx_ia_set_topology(&fx.ctx, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        ctx_vs_set_shader(&fx.ctx, Some(&vs));
        ctx_ps_set_shader(&fx.ctx, Some(&ps));
        ctx_draw_indexed(&fx.ctx, 6, 6, 4);

        let px = fx.readback_tex2d(&tex, 64, 64, DXGI_FORMAT_R8G8B8A8_UNORM, 4)?;
        assert_rgba_px(&px, 64, 32, 32, [0, 255, 102, 255], 2, "draw_idx_u16")?;
        Ok(TestMetrics { frames: 1, crc32: Some(crc32(&px)), notes: "DrawIndexed R16_UINT BaseVertex=4 StartIdx=6 OK".into(), ..Default::default() })
    });

    // 7. DrawIndexed R32_UINT + BaseVertexLocation
    run_fx(fx, "dx11_pipe_draw_indexed_u32", cfg, wd, results, |fx, _, _| {
        let vs_blob = fx.get_blob("vs_pos_col", "vs_5_0", HLSL_VS_PS_POS_COL, b"VSMain\0", b"vs_5_0\0")?;
        let vs = d3d11_create_vs(&fx.dev, blob_bytes(&vs_blob))?;
        let ps = fx.get_ps("ps_pos_col", HLSL_VS_PS_POS_COL, b"PSMain\0")?;
        let elems = [
            D3D11InputElementDesc {
                semantic_name: c"POSITION".as_ptr(), semantic_index: 0, format: DXGI_FORMAT_R32G32_FLOAT,
                input_slot: 0, aligned_byte_offset: 0, input_slot_class: D3D11_INPUT_PER_VERTEX_DATA, instance_data_step_rate: 0,
            },
            D3D11InputElementDesc {
                semantic_name: c"COLOR".as_ptr(), semantic_index: 0, format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                input_slot: 0, aligned_byte_offset: 8, input_slot_class: D3D11_INPUT_PER_VERTEX_DATA, instance_data_step_rate: 0,
            },
        ];
        let layout = d3d11_create_input_layout(&fx.dev, &elems, blob_bytes(&vs_blob))?;
        let verts: [[f32; 6]; 8] = [
            [-1.0, -1.0, 1.0, 0.0, 0.0, 1.0], [-1.0, 1.0, 1.0, 0.0, 0.0, 1.0],
            [ 1.0,  1.0, 1.0, 0.0, 0.0, 1.0], [ 1.0, -1.0, 1.0, 0.0, 0.0, 1.0],
            [-1.0, -1.0, 0.3, 0.2, 0.9, 1.0], [-1.0, 1.0, 0.3, 0.2, 0.9, 1.0],
            [ 1.0,  1.0, 0.3, 0.2, 0.9, 1.0], [ 1.0, -1.0, 0.3, 0.2, 0.9, 1.0],
        ];
        let vb = d3d11_create_buffer(
            &fx.dev,
            &D3D11BufferDesc { byte_width: (verts.len() * 24) as u32, usage: D3D11_USAGE_DEFAULT, bind_flags: D3D11_BIND_VERTEX_BUFFER, cpu_access_flags: 0, misc_flags: 0, structure_byte_stride: 0 },
            Some(&D3D11SubresourceData { p_sys_mem: verts.as_ptr().cast(), sys_mem_pitch: 0, sys_mem_slice_pitch: 0 }),
        )?;
        let indices: [u32; 6] = [0, 1, 2, 0, 2, 3];
        let ib = d3d11_create_buffer(
            &fx.dev,
            &D3D11BufferDesc { byte_width: 24, usage: D3D11_USAGE_DEFAULT, bind_flags: D3D11_BIND_INDEX_BUFFER, cpu_access_flags: 0, misc_flags: 0, structure_byte_stride: 0 },
            Some(&D3D11SubresourceData { p_sys_mem: indices.as_ptr().cast(), sys_mem_pitch: 0, sys_mem_slice_pitch: 0 }),
        )?;
        let (tex, rtv) = fx.create_rt_tex(64, 64, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
        let vp = D3D11Viewport { top_left_x: 0.0, top_left_y: 0.0, width: 64.0, height: 64.0, min_depth: 0.0, max_depth: 1.0 };
        ctx_clear_rtv(&fx.ctx, &rtv, &[0.0, 0.0, 0.0, 1.0]);
        ctx_om_set_rtvs(&fx.ctx, &[&rtv], None);
        ctx_rs_set_viewport(&fx.ctx, &vp);
        ctx_rs_set_state(&fx.ctx, Some(&fx.rs_cull_none));
        ctx_ia_set_input_layout(&fx.ctx, Some(&layout));
        ctx_ia_set_vbs(&fx.ctx, 0, &[Some(&vb)], &[24], &[0]);
        ctx_ia_set_ib(&fx.ctx, Some(&ib), DXGI_FORMAT_R32_UINT, 0);
        ctx_ia_set_topology(&fx.ctx, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        ctx_vs_set_shader(&fx.ctx, Some(&vs));
        ctx_ps_set_shader(&fx.ctx, Some(&ps));
        ctx_draw_indexed(&fx.ctx, 6, 0, 4);

        let px = fx.readback_tex2d(&tex, 64, 64, DXGI_FORMAT_R8G8B8A8_UNORM, 4)?;
        assert_rgba_px(&px, 64, 32, 32, [77, 51, 230, 255], 2, "draw_idx_u32")?;
        Ok(TestMetrics { frames: 1, crc32: Some(crc32(&px)), notes: "DrawIndexed R32_UINT BaseVertex=4 OK".into(), ..Default::default() })
    });

    // 8. DrawInstanced (64 quads in 8x8 grid)
    run_fx(fx, "dx11_pipe_draw_instanced_64", cfg, wd, results, |fx, _, _| {
        let vs = fx.get_vs("vs_inst64", HLSL_VS_INSTANCED_64, b"VSMain\0")?;
        let ps = fx.get_ps("ps_inst64", HLSL_VS_INSTANCED_64, b"PSMain\0")?;
        let (tex, rtv) = fx.create_rt_tex(64, 64, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
        let vp = D3D11Viewport { top_left_x: 0.0, top_left_y: 0.0, width: 64.0, height: 64.0, min_depth: 0.0, max_depth: 1.0 };
        ctx_clear_rtv(&fx.ctx, &rtv, &[0.0, 0.0, 0.0, 1.0]);
        ctx_om_set_rtvs(&fx.ctx, &[&rtv], None);
        ctx_rs_set_viewport(&fx.ctx, &vp);
        ctx_rs_set_state(&fx.ctx, Some(&fx.rs_cull_none));
        ctx_ia_set_topology(&fx.ctx, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        ctx_vs_set_shader(&fx.ctx, Some(&vs));
        ctx_ps_set_shader(&fx.ctx, Some(&ps));
        ctx_draw_instanced(&fx.ctx, 6, 64, 0, 0);

        let px = fx.readback_tex2d(&tex, 64, 64, DXGI_FORMAT_R8G8B8A8_UNORM, 4)?;
        for iid in 0..64u32 {
            let gx = iid & 7;
            let gy = iid >> 3;
            let exp = [(gx * 32 + 16) as u8, (gy * 32 + 16) as u8, ((iid * 3) & 255) as u8, 255];
            assert_rgba_px(&px, 64, gx * 8 + 4, gy * 8 + 4, exp, 2, "inst64")?;
        }
        Ok(TestMetrics { frames: 1, crc32: Some(crc32(&px)), notes: "DrawInstanced 64 quads (8x8) all verified".into(), ..Default::default() })
    });

    // 9. DrawIndexedInstanced (16 quads in 4x4 grid)
    run_fx(fx, "dx11_pipe_draw_indexed_instanced", cfg, wd, results, |fx, _, _| {
        let vs_blob = fx.get_blob("vs_idx_inst16", "vs_5_0", HLSL_VS_IDX_INST_16, b"VSMain\0", b"vs_5_0\0")?;
        let vs = d3d11_create_vs(&fx.dev, blob_bytes(&vs_blob))?;
        let ps = fx.get_ps("ps_idx_inst16", HLSL_VS_IDX_INST_16, b"PSMain\0")?;
        let elems = [D3D11InputElementDesc {
            semantic_name: c"POSITION".as_ptr(), semantic_index: 0, format: DXGI_FORMAT_R32G32_FLOAT,
            input_slot: 0, aligned_byte_offset: 0, input_slot_class: D3D11_INPUT_PER_VERTEX_DATA, instance_data_step_rate: 0,
        }];
        let layout = d3d11_create_input_layout(&fx.dev, &elems, blob_bytes(&vs_blob))?;
        let quad: [[f32; 2]; 4] = [[-1.0, -1.0], [-1.0, 1.0], [1.0, 1.0], [1.0, -1.0]];
        let idxs: [u16; 6] = [0, 1, 2, 0, 2, 3];
        let vb = d3d11_create_buffer(
            &fx.dev,
            &D3D11BufferDesc { byte_width: 32, usage: D3D11_USAGE_DEFAULT, bind_flags: D3D11_BIND_VERTEX_BUFFER, cpu_access_flags: 0, misc_flags: 0, structure_byte_stride: 0 },
            Some(&D3D11SubresourceData { p_sys_mem: quad.as_ptr().cast(), sys_mem_pitch: 0, sys_mem_slice_pitch: 0 }),
        )?;
        let ib = d3d11_create_buffer(
            &fx.dev,
            &D3D11BufferDesc { byte_width: 12, usage: D3D11_USAGE_DEFAULT, bind_flags: D3D11_BIND_INDEX_BUFFER, cpu_access_flags: 0, misc_flags: 0, structure_byte_stride: 0 },
            Some(&D3D11SubresourceData { p_sys_mem: idxs.as_ptr().cast(), sys_mem_pitch: 0, sys_mem_slice_pitch: 0 }),
        )?;
        let (tex, rtv) = fx.create_rt_tex(64, 64, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
        let vp = D3D11Viewport { top_left_x: 0.0, top_left_y: 0.0, width: 64.0, height: 64.0, min_depth: 0.0, max_depth: 1.0 };
        ctx_clear_rtv(&fx.ctx, &rtv, &[0.0, 0.0, 0.0, 1.0]);
        ctx_om_set_rtvs(&fx.ctx, &[&rtv], None);
        ctx_rs_set_viewport(&fx.ctx, &vp);
        ctx_rs_set_state(&fx.ctx, Some(&fx.rs_cull_none));
        ctx_ia_set_input_layout(&fx.ctx, Some(&layout));
        ctx_ia_set_vbs(&fx.ctx, 0, &[Some(&vb)], &[8], &[0]);
        ctx_ia_set_ib(&fx.ctx, Some(&ib), DXGI_FORMAT_R16_UINT, 0);
        ctx_ia_set_topology(&fx.ctx, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        ctx_vs_set_shader(&fx.ctx, Some(&vs));
        ctx_ps_set_shader(&fx.ctx, Some(&ps));
        ctx_draw_indexed_instanced(&fx.ctx, 6, 16, 0, 0, 0);

        let px = fx.readback_tex2d(&tex, 64, 64, DXGI_FORMAT_R8G8B8A8_UNORM, 4)?;
        for iid in 0..16u32 {
            let gx = iid & 3;
            let gy = iid >> 2;
            let exp = [(gx * 60 + 20) as u8, (gy * 60 + 20) as u8, 128, 255];
            assert_rgba_px(&px, 64, gx * 16 + 8, gy * 16 + 8, exp, 2, "idx_inst16")?;
        }
        Ok(TestMetrics { frames: 1, crc32: Some(crc32(&px)), notes: "DrawIndexedInstanced 16 quads verified".into(), ..Default::default() })
    });

    // 10. DrawInstancedIndirect (4 GPU-generated indirect draws with per-instance VB StartInstanceLocation=0..3)
    run_fx(fx, "dx11_pipe_draw_instanced_indirect", cfg, wd, results, |fx, _, _| {
        let cs = fx.get_cs("cs_gen_ind", HLSL_CS_GEN_INDIRECT_DRAW, b"CSMain\0")?;
        let vs_blob = fx.get_blob("vs_per_inst", "vs_5_0", HLSL_VS_PER_INST, b"VSMain\0", b"vs_5_0\0")?;
        let vs = d3d11_create_vs(&fx.dev, blob_bytes(&vs_blob))?;
        let ps = fx.get_ps("ps_per_inst", HLSL_VS_PER_INST, b"PSMain\0")?;
        let elems = [
            D3D11InputElementDesc {
                semantic_name: c"POSITION".as_ptr(), semantic_index: 0, format: DXGI_FORMAT_R32G32_FLOAT,
                input_slot: 0, aligned_byte_offset: 0, input_slot_class: D3D11_INPUT_PER_VERTEX_DATA, instance_data_step_rate: 0,
            },
            D3D11InputElementDesc {
                semantic_name: c"TEXCOORD".as_ptr(), semantic_index: 0, format: DXGI_FORMAT_R32G32_FLOAT,
                input_slot: 1, aligned_byte_offset: 0, input_slot_class: D3D11_INPUT_PER_INSTANCE_DATA, instance_data_step_rate: 1,
            },
            D3D11InputElementDesc {
                semantic_name: c"COLOR".as_ptr(), semantic_index: 0, format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                input_slot: 1, aligned_byte_offset: 8, input_slot_class: D3D11_INPUT_PER_INSTANCE_DATA, instance_data_step_rate: 1,
            },
        ];
        let layout = d3d11_create_input_layout(&fx.dev, &elems, blob_bytes(&vs_blob))?;
        let quad: [[f32; 2]; 6] = [
            [-0.45, -0.45], [-0.45, 0.45], [0.45, 0.45],
            [-0.45, -0.45], [ 0.45, 0.45], [0.45, -0.45],
        ];
        let inst: [[f32; 6]; 4] = [
            [-0.5,  0.5, 1.0, 0.0, 0.0, 1.0],
            [ 0.5,  0.5, 0.0, 1.0, 0.0, 1.0],
            [-0.5, -0.5, 0.0, 0.0, 1.0, 1.0],
            [ 0.5, -0.5, 1.0, 1.0, 0.0, 1.0],
        ];
        let vb0 = d3d11_create_buffer(
            &fx.dev,
            &D3D11BufferDesc { byte_width: 48, usage: D3D11_USAGE_DEFAULT, bind_flags: D3D11_BIND_VERTEX_BUFFER, cpu_access_flags: 0, misc_flags: 0, structure_byte_stride: 0 },
            Some(&D3D11SubresourceData { p_sys_mem: quad.as_ptr().cast(), sys_mem_pitch: 0, sys_mem_slice_pitch: 0 }),
        )?;
        let vb1 = d3d11_create_buffer(
            &fx.dev,
            &D3D11BufferDesc { byte_width: 96, usage: D3D11_USAGE_DEFAULT, bind_flags: D3D11_BIND_VERTEX_BUFFER, cpu_access_flags: 0, misc_flags: 0, structure_byte_stride: 0 },
            Some(&D3D11SubresourceData { p_sys_mem: inst.as_ptr().cast(), sys_mem_pitch: 0, sys_mem_slice_pitch: 0 }),
        )?;

        let (src_args, src_uav) = create_raw_uav_buf(&fx.dev, 64, None)?;
        let args_buf = d3d11_create_buffer(
            &fx.dev,
            &D3D11BufferDesc {
                byte_width: 64,
                usage: D3D11_USAGE_DEFAULT,
                bind_flags: 0,
                cpu_access_flags: 0,
                misc_flags: D3D11_RESOURCE_MISC_DRAWINDIRECT_ARGS,
                structure_byte_stride: 0,
            },
            None,
        )?;
        ctx_cs_set_shader(&fx.ctx, Some(&cs));
        ctx_cs_set_uavs(&fx.ctx, 0, &[Some(&src_uav)], None);
        ctx_dispatch(&fx.ctx, 1, 1, 1);
        ctx_cs_set_uavs(&fx.ctx, 0, &[None], None);
        ctx_copy_resource(&fx.ctx, &args_buf, &src_args);

        let (tex, rtv) = fx.create_rt_tex(64, 64, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
        let vp = D3D11Viewport { top_left_x: 0.0, top_left_y: 0.0, width: 64.0, height: 64.0, min_depth: 0.0, max_depth: 1.0 };
        ctx_clear_rtv(&fx.ctx, &rtv, &[0.0, 0.0, 0.0, 1.0]);
        ctx_om_set_rtvs(&fx.ctx, &[&rtv], None);
        ctx_rs_set_viewport(&fx.ctx, &vp);
        ctx_rs_set_state(&fx.ctx, Some(&fx.rs_cull_none));
        ctx_ia_set_input_layout(&fx.ctx, Some(&layout));
        ctx_ia_set_vbs(&fx.ctx, 0, &[Some(&vb0), Some(&vb1)], &[8, 24], &[0, 0]);
        ctx_ia_set_topology(&fx.ctx, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        ctx_vs_set_shader(&fx.ctx, Some(&vs));
        ctx_ps_set_shader(&fx.ctx, Some(&ps));
        for draw_i in 0..4u32 {
            ctx_draw_instanced_indirect(&fx.ctx, &args_buf, draw_i * 16);
        }

        let px = fx.readback_tex2d(&tex, 64, 64, DXGI_FORMAT_R8G8B8A8_UNORM, 4)?;
        assert_rgba_px(&px, 64, 16, 16, [255, 0, 0, 255], 1, "ind_tl")?;
        assert_rgba_px(&px, 64, 48, 16, [0, 255, 0, 255], 1, "ind_tr")?;
        assert_rgba_px(&px, 64, 16, 48, [0, 0, 255, 255], 1, "ind_bl")?;
        assert_rgba_px(&px, 64, 48, 48, [255, 255, 0, 255], 1, "ind_br")?;
        Ok(TestMetrics { frames: 4, crc32: Some(crc32(&px)), notes: "4 GPU-generated DrawInstancedIndirect verified".into(), ..Default::default() })
    });

    // 11. DispatchIndirect
    run_fx(fx, "dx11_pipe_dispatch_indirect", cfg, wd, results, |fx, _, _| {
        const N: u32 = 1024;
        let cs = fx.get_cs("cs_disp_fill", HLSL_CS_DISPATCH_FILL, b"CSMain\0")?;
        let args: [u32; 4] = [N / 64, 1, 1, 0];
        let args_buf = d3d11_create_buffer(
            &fx.dev,
            &D3D11BufferDesc {
                byte_width: 16,
                usage: D3D11_USAGE_DEFAULT,
                bind_flags: 0,
                cpu_access_flags: 0,
                misc_flags: D3D11_RESOURCE_MISC_DRAWINDIRECT_ARGS,
                structure_byte_stride: 0,
            },
            Some(&D3D11SubresourceData { p_sys_mem: args.as_ptr().cast(), sys_mem_pitch: 0, sys_mem_slice_pitch: 0 }),
        )?;
        let out_buf = d3d11_create_buffer(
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
            &out_buf,
            Some(&D3D11UavDesc { format: DXGI_FORMAT_UNKNOWN, view_dimension: D3D11_UAV_DIMENSION_BUFFER, u: [0, N, 0] }),
        )?;
        ctx_cs_set_shader(&fx.ctx, Some(&cs));
        ctx_cs_set_uavs(&fx.ctx, 0, &[Some(&uav)], None);
        ctx_dispatch_indirect(&fx.ctx, &args_buf, 0);
        ctx_cs_set_uavs(&fx.ctx, 0, &[None], None);

        let got = fx.readback_buffer_u32(&out_buf, N)?;
        for (i, &v) in got.iter().enumerate() {
            let exp = (i as u32) * 11 + 29;
            if v != exp {
                return Err(format!("DispatchIndirect mismatch at {i}: exp {exp} got {v}"));
            }
        }
        Ok(TestMetrics { frames: 1, crc32: Some(crc32(bytemuck::cast_slice(&got))), notes: "DispatchIndirect (16,1,1) 1024 elems OK".into(), ..Default::default() })
    });

    // =========================================================================
    // Part 3: Geometry Shader SM5 (2 tests)
    // =========================================================================

    // 12. GS point list -> 4 colored quads
    run_fx(fx, "dx11_pipe_gs_point_to_quad", cfg, wd, results, |fx, _, _| {
        let vs_blob = fx.get_blob("vs_gs_pt", "vs_5_0", HLSL_GS_POINT_TO_QUAD, b"VSMain\0", b"vs_5_0\0")?;
        let vs = d3d11_create_vs(&fx.dev, blob_bytes(&vs_blob))?;
        let gs = fx.get_gs("gs_pt2q", HLSL_GS_POINT_TO_QUAD, b"GSMain\0")?;
        let ps = fx.get_ps("ps_pt2q", HLSL_GS_POINT_TO_QUAD, b"PSMain\0")?;
        let elems = [
            D3D11InputElementDesc {
                semantic_name: c"POSITION".as_ptr(), semantic_index: 0, format: DXGI_FORMAT_R32G32_FLOAT,
                input_slot: 0, aligned_byte_offset: 0, input_slot_class: D3D11_INPUT_PER_VERTEX_DATA, instance_data_step_rate: 0,
            },
            D3D11InputElementDesc {
                semantic_name: c"COLOR".as_ptr(), semantic_index: 0, format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                input_slot: 0, aligned_byte_offset: 8, input_slot_class: D3D11_INPUT_PER_VERTEX_DATA, instance_data_step_rate: 0,
            },
        ];
        let layout = d3d11_create_input_layout(&fx.dev, &elems, blob_bytes(&vs_blob))?;
        let pts: [[f32; 6]; 4] = [
            [-0.5,  0.5, 1.0, 0.0, 0.0, 1.0],
            [ 0.5,  0.5, 0.0, 1.0, 0.0, 1.0],
            [-0.5, -0.5, 0.0, 0.0, 1.0, 1.0],
            [ 0.5, -0.5, 1.0, 1.0, 0.0, 1.0],
        ];
        let vb = d3d11_create_buffer(
            &fx.dev,
            &D3D11BufferDesc { byte_width: 96, usage: D3D11_USAGE_DEFAULT, bind_flags: D3D11_BIND_VERTEX_BUFFER, cpu_access_flags: 0, misc_flags: 0, structure_byte_stride: 0 },
            Some(&D3D11SubresourceData { p_sys_mem: pts.as_ptr().cast(), sys_mem_pitch: 0, sys_mem_slice_pitch: 0 }),
        )?;
        let (tex, rtv) = fx.create_rt_tex(64, 64, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
        let vp = D3D11Viewport { top_left_x: 0.0, top_left_y: 0.0, width: 64.0, height: 64.0, min_depth: 0.0, max_depth: 1.0 };
        ctx_clear_rtv(&fx.ctx, &rtv, &[0.0, 0.0, 0.0, 1.0]);
        ctx_om_set_rtvs(&fx.ctx, &[&rtv], None);
        ctx_rs_set_viewport(&fx.ctx, &vp);
        ctx_rs_set_state(&fx.ctx, Some(&fx.rs_cull_none));
        ctx_ia_set_input_layout(&fx.ctx, Some(&layout));
        ctx_ia_set_vbs(&fx.ctx, 0, &[Some(&vb)], &[24], &[0]);
        ctx_ia_set_topology(&fx.ctx, D3D_PRIMITIVE_TOPOLOGY_POINTLIST);
        ctx_vs_set_shader(&fx.ctx, Some(&vs));
        ctx_gs_set_shader(&fx.ctx, Some(&gs));
        ctx_ps_set_shader(&fx.ctx, Some(&ps));
        ctx_draw(&fx.ctx, 4, 0);
        ctx_gs_set_shader(&fx.ctx, None);

        let px = fx.readback_tex2d(&tex, 64, 64, DXGI_FORMAT_R8G8B8A8_UNORM, 4)?;
        assert_rgba_px(&px, 64, 16, 16, [255, 0, 0, 255], 1, "gs_q0")?;
        assert_rgba_px(&px, 64, 48, 16, [0, 255, 0, 255], 1, "gs_q1")?;
        assert_rgba_px(&px, 64, 16, 48, [0, 0, 255, 255], 1, "gs_q2")?;
        assert_rgba_px(&px, 64, 48, 48, [255, 255, 0, 255], 1, "gs_q3")?;
        assert_rgba_px(&px, 64, 32, 32, [0, 0, 0, 255], 1, "gs_center_gap")?;
        Ok(TestMetrics { frames: 1, crc32: Some(crc32(&px)), notes: "SM5 GS point->4 quads verified".into(), ..Default::default() })
    });

    // 13. GS SV_RenderTargetArrayIndex into 4-slice Texture2DArray
    run_fx(fx, "dx11_pipe_gs_rt_array_index", cfg, wd, results, |fx, _, _| {
        let vs = fx.get_vs("vs_gs_rta", HLSL_GS_RT_ARRAY, b"VSMain\0")?;
        let gs = fx.get_gs("gs_rta", HLSL_GS_RT_ARRAY, b"GSMain\0")?;
        let ps = fx.get_ps("ps_gs_rta", HLSL_GS_RT_ARRAY, b"PSMain\0")?;
        let arr = d3d11_create_texture2d(
            &fx.dev,
            &D3D11Texture2DDesc {
                width: 32, height: 32, mip_levels: 1, array_size: 4,
                format: DXGI_FORMAT_R8G8B8A8_UNORM,
                sample_desc: DxgiSampleDesc { count: 1, quality: 0 },
                usage: D3D11_USAGE_DEFAULT, bind_flags: D3D11_BIND_RENDER_TARGET,
                cpu_access_flags: 0, misc_flags: 0,
            },
            None,
        )?;
        let rtv = d3d11_create_rtv(
            &fx.dev,
            &arr,
            Some(&D3D11RtvDesc {
                format: DXGI_FORMAT_R8G8B8A8_UNORM,
                view_dimension: D3D11_RTV_DIMENSION_TEXTURE2DARRAY,
                u: [0, 0, 4],
            }),
        )?;
        let vp = D3D11Viewport { top_left_x: 0.0, top_left_y: 0.0, width: 32.0, height: 32.0, min_depth: 0.0, max_depth: 1.0 };
        ctx_clear_rtv(&fx.ctx, &rtv, &[0.0, 0.0, 0.0, 1.0]);
        ctx_om_set_rtvs(&fx.ctx, &[&rtv], None);
        ctx_rs_set_viewport(&fx.ctx, &vp);
        ctx_rs_set_state(&fx.ctx, Some(&fx.rs_cull_none));
        ctx_ia_set_topology(&fx.ctx, D3D_PRIMITIVE_TOPOLOGY_POINTLIST);
        ctx_vs_set_shader(&fx.ctx, Some(&vs));
        ctx_gs_set_shader(&fx.ctx, Some(&gs));
        ctx_ps_set_shader(&fx.ctx, Some(&ps));
        ctx_draw(&fx.ctx, 4, 0);
        ctx_gs_set_shader(&fx.ctx, None);

        let exps = [[255u8, 0, 0, 255], [0, 255, 0, 255], [0, 0, 255, 255], [255, 255, 0, 255]];
        let mut crc = 0u32;
        for (s, exp) in exps.iter().enumerate() {
            let px = fx.readback_tex2d_subresource(&arr, s as u32, 32, 32, DXGI_FORMAT_R8G8B8A8_UNORM, 4)?;
            assert_rgba_px(&px, 32, 16, 16, *exp, 1, "gs_rta_slice")?;
            crc ^= crc32(&px);
        }
        Ok(TestMetrics { frames: 1, crc32: Some(crc), notes: "SM5 GS SV_RenderTargetArrayIndex 4 slices OK".into(), ..Default::default() })
    });

    // =========================================================================
    // Part 4: Compute Shader SM5 & Atomics (11 tests)
    // =========================================================================

    // 14. RWStructuredBuffer float4 math
    run_fx(fx, "dx11_compute_rw_structured_math", cfg, wd, results, |fx, _, _| {
        const N: u32 = 16_384;
        let cs = fx.get_cs("cs_math", HLSL_CS_STRUCT_MATH, b"CSMain\0")?;
        let buf = d3d11_create_buffer(
            &fx.dev,
            &D3D11BufferDesc {
                byte_width: N * 16, usage: D3D11_USAGE_DEFAULT, bind_flags: D3D11_BIND_UNORDERED_ACCESS,
                cpu_access_flags: 0, misc_flags: D3D11_RESOURCE_MISC_BUFFER_STRUCTURED, structure_byte_stride: 16,
            },
            None,
        )?;
        let uav = d3d11_create_uav(
            &fx.dev,
            &buf,
            Some(&D3D11UavDesc { format: DXGI_FORMAT_UNKNOWN, view_dimension: D3D11_UAV_DIMENSION_BUFFER, u: [0, N, 0] }),
        )?;
        ctx_cs_set_shader(&fx.ctx, Some(&cs));
        ctx_cs_set_uavs(&fx.ctx, 0, &[Some(&uav)], None);
        ctx_dispatch(&fx.ctx, N / 64, 1, 1);
        ctx_cs_set_uavs(&fx.ctx, 0, &[None], None);

        let raw = fx.readback_buffer(&buf, N * 16)?;
        let floats: &[f32] = bytemuck::cast_slice(&raw);
        for i in [0usize, 1, 42, 1023, 8192, (N - 1) as usize] {
            let x = (i as f32) * 0.01;
            let got = [floats[i * 4], floats[i * 4 + 1], floats[i * 4 + 2], floats[i * 4 + 3]];
            let exp = [x.sin(), x.cos(), x * x + 1.0, (x + 1.0).sqrt()];
            for c in 0..4 {
                if (got[c] - exp[c]).abs() > 1e-3 * exp[c].abs().max(1.0) {
                    return Err(format!("CS math idx {i} ch {c}: exp {} got {}", exp[c], got[c]));
                }
            }
        }
        Ok(TestMetrics { frames: 1, crc32: Some(crc32(&raw)), notes: "16384x float4 sin/cos/fma/sqrt OK".into(), ..Default::default() })
    });

    // 15. RWByteAddressBuffer Load4/Store4
    run_fx(fx, "dx11_compute_rw_byte_address", cfg, wd, results, |fx, _, _| {
        const GROUPS: u32 = 16;
        const THREADS: u32 = GROUPS * 64;
        let cs = fx.get_cs("cs_bab", HLSL_CS_BYTE_ADDR, b"CSMain\0")?;
        let init: Vec<u32> = (0..(THREADS * 4)).map(|i| i * 3 + 7).collect();
        let (buf, uav) = create_raw_uav_buf(&fx.dev, THREADS * 16, Some(&init))?;
        ctx_cs_set_shader(&fx.ctx, Some(&cs));
        ctx_cs_set_uavs(&fx.ctx, 0, &[Some(&uav)], None);
        ctx_dispatch(&fx.ctx, GROUPS, 1, 1);
        ctx_cs_set_uavs(&fx.ctx, 0, &[None], None);

        let got = fx.readback_buffer_u32(&buf, THREADS * 4)?;
        for t in 0..THREADS as usize {
            let b = t * 4;
            let exp = [
                init[b].wrapping_add(10),
                init[b + 1].wrapping_mul(2),
                init[b + 2] ^ 0x55AA,
                init[b + 3].wrapping_add(t as u32),
            ];
            if got[b..b + 4] != exp {
                return Err(format!("RWByteAddressBuffer mismatch at t={t}"));
            }
        }
        Ok(TestMetrics { frames: 1, crc32: Some(crc32(bytemuck::cast_slice(&got))), notes: "RWByteAddressBuffer Load4/Store4 1024x4 OK".into(), ..Default::default() })
    });

    // 16. RWTexture2D procedural pattern
    run_fx(fx, "dx11_compute_rw_texture2d", cfg, wd, results, |fx, _, _| {
        let cs = fx.get_cs("cs_rwtex2d", HLSL_CS_RW_TEX2D, b"CSMain\0")?;
        let tex = d3d11_create_texture2d(
            &fx.dev,
            &D3D11Texture2DDesc {
                width: 128, height: 128, mip_levels: 1, array_size: 1,
                format: DXGI_FORMAT_R8G8B8A8_UNORM,
                sample_desc: DxgiSampleDesc { count: 1, quality: 0 },
                usage: D3D11_USAGE_DEFAULT, bind_flags: D3D11_BIND_UNORDERED_ACCESS,
                cpu_access_flags: 0, misc_flags: 0,
            },
            None,
        )?;
        let uav = d3d11_create_uav(&fx.dev, &tex, None)?;
        ctx_cs_set_shader(&fx.ctx, Some(&cs));
        ctx_cs_set_uavs(&fx.ctx, 0, &[Some(&uav)], None);
        ctx_dispatch(&fx.ctx, 16, 16, 1);
        ctx_cs_set_uavs(&fx.ctx, 0, &[None], None);

        let px = fx.readback_tex2d(&tex, 128, 128, DXGI_FORMAT_R8G8B8A8_UNORM, 4)?;
        assert_rgba_px(&px, 128, 0, 0, [0, 0, 51, 255], 2, "rwtex_0_0")?;
        assert_rgba_px(&px, 128, 127, 127, [255, 255, 51, 255], 2, "rwtex_127_127")?;
        assert_rgba_px(&px, 128, 16, 0, [32, 0, 204, 255], 2, "rwtex_16_0")?;
        Ok(TestMetrics { frames: 1, crc32: Some(crc32(&px)), notes: "RWTexture2D 128x128 procedural pattern OK".into(), ..Default::default() })
    });

    // 17. InterlockedAdd across 65,536 threads
    run_fx(fx, "dx11_compute_interlocked_add_65k", cfg, wd, results, |fx, _, _| {
        let cs = fx.get_cs("cs_atomic_add", HLSL_CS_ATOMIC_ADD, b"CSMain\0")?;
        let (buf, uav) = create_raw_uav_buf(&fx.dev, 16, Some(&[0u32, 0, 0, 0]))?;
        ctx_cs_set_shader(&fx.ctx, Some(&cs));
        ctx_cs_set_uavs(&fx.ctx, 0, &[Some(&uav)], None);
        ctx_dispatch(&fx.ctx, 1024, 1, 1); // 1024 * 64 = 65,536 threads
        ctx_cs_set_uavs(&fx.ctx, 0, &[None], None);

        let got = fx.readback_buffer_u32(&buf, 1)?;
        if got[0] != 65_536 {
            return Err(format!("InterlockedAdd expected 65536 got {}", got[0]));
        }
        Ok(TestMetrics { frames: 1, notes: format!("InterlockedAdd exact sum={}", got[0]), ..Default::default() })
    });

    // 18. groupshared parallel tree reduction
    run_fx(fx, "dx11_compute_groupshared_reduce", cfg, wd, results, |fx, _, _| {
        const GROUPS: u32 = 64;
        const N: u32 = GROUPS * 256; // 16,384
        let cs = fx.get_cs("cs_gs_reduce", HLSL_CS_GROUPSHARED_REDUCE, b"CSMain\0")?;
        let input: Vec<u32> = (1..=N).collect();
        let in_buf = d3d11_create_buffer(
            &fx.dev,
            &D3D11BufferDesc {
                byte_width: N * 4, usage: D3D11_USAGE_DEFAULT, bind_flags: D3D11_BIND_SHADER_RESOURCE,
                cpu_access_flags: 0, misc_flags: D3D11_RESOURCE_MISC_BUFFER_STRUCTURED, structure_byte_stride: 4,
            },
            Some(&D3D11SubresourceData { p_sys_mem: input.as_ptr().cast(), sys_mem_pitch: 0, sys_mem_slice_pitch: 0 }),
        )?;
        let srv = d3d11_create_srv(
            &fx.dev,
            &in_buf,
            Some(&D3D11SrvDesc { format: DXGI_FORMAT_UNKNOWN, view_dimension: D3D11_SRV_DIMENSION_BUFFER, u: [0, N, 0, 0] }),
        )?;
        let out_buf = d3d11_create_buffer(
            &fx.dev,
            &D3D11BufferDesc {
                byte_width: GROUPS * 4, usage: D3D11_USAGE_DEFAULT, bind_flags: D3D11_BIND_UNORDERED_ACCESS,
                cpu_access_flags: 0, misc_flags: D3D11_RESOURCE_MISC_BUFFER_STRUCTURED, structure_byte_stride: 4,
            },
            None,
        )?;
        let uav = d3d11_create_uav(
            &fx.dev,
            &out_buf,
            Some(&D3D11UavDesc { format: DXGI_FORMAT_UNKNOWN, view_dimension: D3D11_UAV_DIMENSION_BUFFER, u: [0, GROUPS, 0] }),
        )?;
        ctx_cs_set_shader(&fx.ctx, Some(&cs));
        ctx_cs_set_srvs(&fx.ctx, 0, &[Some(&srv)]);
        ctx_cs_set_uavs(&fx.ctx, 0, &[Some(&uav)], None);
        ctx_dispatch(&fx.ctx, GROUPS, 1, 1);
        ctx_cs_set_uavs(&fx.ctx, 0, &[None], None);
        ctx_cs_set_srvs(&fx.ctx, 0, &[None]);

        let sums = fx.readback_buffer_u32(&out_buf, GROUPS)?;
        let total: u64 = sums.iter().map(|&x| x as u64).sum();
        let expected: u64 = (N as u64) * (N as u64 + 1) / 2;
        if total != expected {
            return Err(format!("groupshared reduction expected {expected} got {total}"));
        }
        Ok(TestMetrics { frames: 1, notes: format!("groupshared 16k reduction exact={total}"), ..Default::default() })
    });

    // 19. InterlockedMax
    run_fx(fx, "dx11_compute_interlocked_max", cfg, wd, results, |fx, _, _| {
        const N: u32 = 4096;
        let cs = fx.get_cs("cs_imax", HLSL_CS_ATOMIC_MAX, b"CSMain\0")?;
        let mut input: Vec<u32> = (0..N).map(|i| (i.wrapping_mul(2654435761) ^ 0x1234) & 0x0FFF_FFFF).collect();
        input[2713] = 0x7FFF_1234;
        let exp_max = *input.iter().max().unwrap();
        let in_buf = d3d11_create_buffer(
            &fx.dev,
            &D3D11BufferDesc {
                byte_width: N * 4, usage: D3D11_USAGE_DEFAULT, bind_flags: D3D11_BIND_SHADER_RESOURCE,
                cpu_access_flags: 0, misc_flags: D3D11_RESOURCE_MISC_BUFFER_STRUCTURED, structure_byte_stride: 4,
            },
            Some(&D3D11SubresourceData { p_sys_mem: input.as_ptr().cast(), sys_mem_pitch: 0, sys_mem_slice_pitch: 0 }),
        )?;
        let srv = d3d11_create_srv(&fx.dev, &in_buf, Some(&D3D11SrvDesc { format: DXGI_FORMAT_UNKNOWN, view_dimension: D3D11_SRV_DIMENSION_BUFFER, u: [0, N, 0, 0] }))?;
        let (out_buf, uav) = create_raw_uav_buf(&fx.dev, 16, Some(&[0u32; 4]))?;
        ctx_cs_set_shader(&fx.ctx, Some(&cs));
        ctx_cs_set_srvs(&fx.ctx, 0, &[Some(&srv)]);
        ctx_cs_set_uavs(&fx.ctx, 0, &[Some(&uav)], None);
        ctx_dispatch(&fx.ctx, N / 64, 1, 1);
        ctx_cs_set_uavs(&fx.ctx, 0, &[None], None);
        let got = fx.readback_buffer_u32(&out_buf, 1)?[0];
        if got != exp_max {
            return Err(format!("InterlockedMax expected 0x{exp_max:08X} got 0x{got:08X}"));
        }
        Ok(TestMetrics { frames: 1, notes: format!("InterlockedMax=0x{got:08X}"), ..Default::default() })
    });

    // 20. InterlockedMin
    run_fx(fx, "dx11_compute_interlocked_min", cfg, wd, results, |fx, _, _| {
        const N: u32 = 4096;
        let cs = fx.get_cs("cs_imin", HLSL_CS_ATOMIC_MIN, b"CSMain\0")?;
        let mut input: Vec<u32> = (0..N).map(|i| 1000 + ((i.wrapping_mul(1103515245) + 12345) & 0xFFFF)).collect();
        input[1337] = 77;
        let exp_min = *input.iter().min().unwrap();
        let in_buf = d3d11_create_buffer(
            &fx.dev,
            &D3D11BufferDesc {
                byte_width: N * 4, usage: D3D11_USAGE_DEFAULT, bind_flags: D3D11_BIND_SHADER_RESOURCE,
                cpu_access_flags: 0, misc_flags: D3D11_RESOURCE_MISC_BUFFER_STRUCTURED, structure_byte_stride: 4,
            },
            Some(&D3D11SubresourceData { p_sys_mem: input.as_ptr().cast(), sys_mem_pitch: 0, sys_mem_slice_pitch: 0 }),
        )?;
        let srv = d3d11_create_srv(&fx.dev, &in_buf, Some(&D3D11SrvDesc { format: DXGI_FORMAT_UNKNOWN, view_dimension: D3D11_SRV_DIMENSION_BUFFER, u: [0, N, 0, 0] }))?;
        let (out_buf, uav) = create_raw_uav_buf(&fx.dev, 16, Some(&[u32::MAX, 0, 0, 0]))?;
        ctx_cs_set_shader(&fx.ctx, Some(&cs));
        ctx_cs_set_srvs(&fx.ctx, 0, &[Some(&srv)]);
        ctx_cs_set_uavs(&fx.ctx, 0, &[Some(&uav)], None);
        ctx_dispatch(&fx.ctx, N / 64, 1, 1);
        ctx_cs_set_uavs(&fx.ctx, 0, &[None], None);
        let got = fx.readback_buffer_u32(&out_buf, 1)?[0];
        if got != exp_min {
            return Err(format!("InterlockedMin expected {exp_min} got {got}"));
        }
        Ok(TestMetrics { frames: 1, notes: format!("InterlockedMin={got}"), ..Default::default() })
    });

    // 21. InterlockedXor
    run_fx(fx, "dx11_compute_interlocked_xor", cfg, wd, results, |fx, _, _| {
        const N: u32 = 4096;
        let cs = fx.get_cs("cs_ixor", HLSL_CS_ATOMIC_XOR, b"CSMain\0")?;
        let (out_buf, uav) = create_raw_uav_buf(&fx.dev, 16, Some(&[0xA5A5_5A5A, 0, 0, 0]))?;
        ctx_cs_set_shader(&fx.ctx, Some(&cs));
        ctx_cs_set_uavs(&fx.ctx, 0, &[Some(&uav)], None);
        ctx_dispatch(&fx.ctx, N / 64, 1, 1);
        ctx_cs_set_uavs(&fx.ctx, 0, &[None], None);
        let got = fx.readback_buffer_u32(&out_buf, 1)?[0];
        let mut exp = 0xA5A5_5A5Au32;
        for tid in 0..N {
            exp ^= tid.wrapping_mul(0x045D_9F3B) ^ tid;
        }
        if got != exp {
            return Err(format!("InterlockedXor expected 0x{exp:08X} got 0x{got:08X}"));
        }
        Ok(TestMetrics { frames: 1, notes: format!("InterlockedXor=0x{got:08X}"), ..Default::default() })
    });

    // 22. InterlockedCompareExchange CAS add
    run_fx(fx, "dx11_compute_interlocked_cas", cfg, wd, results, |fx, _, _| {
        const N: u32 = 4096;
        let cs = fx.get_cs("cs_icas", HLSL_CS_ATOMIC_CAS, b"CSMain\0")?;
        let (out_buf, uav) = create_raw_uav_buf(&fx.dev, 16, Some(&[0u32; 4]))?;
        ctx_cs_set_shader(&fx.ctx, Some(&cs));
        ctx_cs_set_uavs(&fx.ctx, 0, &[Some(&uav)], None);
        ctx_dispatch(&fx.ctx, N / 64, 1, 1);
        ctx_cs_set_uavs(&fx.ctx, 0, &[None], None);
        let got = fx.readback_buffer_u32(&out_buf, 1)?[0];
        if got != N {
            return Err(format!("InterlockedCompareExchange expected {N} got {got}"));
        }
        Ok(TestMetrics { frames: 1, notes: format!("InterlockedCompareExchange exact={got}"), ..Default::default() })
    });

    // 23. AppendStructuredBuffer + CopyStructureCount
    run_fx(fx, "dx11_compute_append_uav_counter", cfg, wd, results, |fx, _, _| {
        const N: u32 = 4096;
        let cs = fx.get_cs("cs_append", HLSL_CS_APPEND, b"CSMain\0")?;
        let app_buf = d3d11_create_buffer(
            &fx.dev,
            &D3D11BufferDesc {
                byte_width: N * 4, usage: D3D11_USAGE_DEFAULT, bind_flags: D3D11_BIND_UNORDERED_ACCESS,
                cpu_access_flags: 0, misc_flags: D3D11_RESOURCE_MISC_BUFFER_STRUCTURED, structure_byte_stride: 4,
            },
            None,
        )?;
        let uav = d3d11_create_uav(
            &fx.dev,
            &app_buf,
            Some(&D3D11UavDesc {
                format: DXGI_FORMAT_UNKNOWN,
                view_dimension: D3D11_UAV_DIMENSION_BUFFER,
                u: [0, N, D3D11_BUFFER_UAV_FLAG_APPEND],
            }),
        )?;
        let cnt_buf = d3d11_create_buffer(
            &fx.dev,
            &D3D11BufferDesc {
                byte_width: 16, usage: D3D11_USAGE_DEFAULT, bind_flags: D3D11_BIND_SHADER_RESOURCE,
                cpu_access_flags: 0, misc_flags: 0, structure_byte_stride: 0,
            },
            None,
        )?;
        ctx_cs_set_shader(&fx.ctx, Some(&cs));
        ctx_cs_set_uavs(&fx.ctx, 0, &[Some(&uav)], Some(&[0u32]));
        ctx_dispatch(&fx.ctx, N / 64, 1, 1);
        ctx_cs_set_uavs(&fx.ctx, 0, &[None], None);
        ctx_copy_structure_count(&fx.ctx, &cnt_buf, 0, &uav);

        let count = fx.readback_buffer_u32(&cnt_buf, 1)?[0];
        if count != N / 2 {
            return Err(format!("AppendStructuredBuffer count expected {} got {count}", N / 2));
        }
        let mut vals = fx.readback_buffer_u32(&app_buf, count)?;
        vals.sort_unstable();
        for (i, &v) in vals.iter().enumerate() {
            if v != (i as u32) * 2 {
                return Err(format!("AppendStructuredBuffer element mismatch at sorted {i}: exp {} got {v}", i * 2));
            }
        }
        Ok(TestMetrics { frames: 1, notes: format!("AppendStructuredBuffer count={count}, all even IDs verified"), ..Default::default() })
    });

    // 24. UAV Counter IncrementCounter with non-zero initial count (100 -> 612)
    run_fx(fx, "dx11_compute_uav_counter_inc", cfg, wd, results, |fx, _, _| {
        const N: u32 = 512;
        let cs = fx.get_cs("cs_cnt_inc", HLSL_CS_COUNTER_INC, b"CSMain\0")?;
        let buf = d3d11_create_buffer(
            &fx.dev,
            &D3D11BufferDesc {
                byte_width: N * 4, usage: D3D11_USAGE_DEFAULT, bind_flags: D3D11_BIND_UNORDERED_ACCESS,
                cpu_access_flags: 0, misc_flags: D3D11_RESOURCE_MISC_BUFFER_STRUCTURED, structure_byte_stride: 4,
            },
            None,
        )?;
        let uav = d3d11_create_uav(
            &fx.dev,
            &buf,
            Some(&D3D11UavDesc {
                format: DXGI_FORMAT_UNKNOWN,
                view_dimension: D3D11_UAV_DIMENSION_BUFFER,
                u: [0, N, D3D11_BUFFER_UAV_FLAG_COUNTER],
            }),
        )?;
        let cnt_buf = d3d11_create_buffer(
            &fx.dev,
            &D3D11BufferDesc {
                byte_width: 16, usage: D3D11_USAGE_DEFAULT, bind_flags: D3D11_BIND_SHADER_RESOURCE,
                cpu_access_flags: 0, misc_flags: 0, structure_byte_stride: 0,
            },
            None,
        )?;
        ctx_cs_set_shader(&fx.ctx, Some(&cs));
        ctx_cs_set_uavs(&fx.ctx, 0, &[Some(&uav)], Some(&[100u32]));
        ctx_dispatch(&fx.ctx, N / 64, 1, 1);
        ctx_cs_set_uavs(&fx.ctx, 0, &[None], None);
        ctx_copy_structure_count(&fx.ctx, &cnt_buf, 0, &uav);

        let final_cnt = fx.readback_buffer_u32(&cnt_buf, 1)?[0];
        if final_cnt != 612 {
            return Err(format!("UAV counter expected 612 (100+512) got {final_cnt}"));
        }
        Ok(TestMetrics { frames: 1, notes: format!("UAV IncrementCounter 100+512={final_cnt}"), ..Default::default() })
    });

    // =========================================================================
    // Part 5: Blend States (7 tests)
    // =========================================================================

    // 25. Alpha blend
    run_fx(fx, "dx11_pipe_blend_alpha", cfg, wd, results, |fx, _, _| {
        let (tex, rtv) = fx.create_rt_tex(32, 32, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
        let mut bd = D3D11BlendDesc::default();
        bd.render_target[0].blend_enable = 1;
        bd.render_target[0].src_blend = D3D11_BLEND_SRC_ALPHA;
        bd.render_target[0].dest_blend = D3D11_BLEND_INV_SRC_ALPHA;
        bd.render_target[0].src_blend_alpha = D3D11_BLEND_ZERO;
        bd.render_target[0].dest_blend_alpha = D3D11_BLEND_ONE;
        let bs = d3d11_create_blend_state(&fx.dev, &bd)?;
        ctx_clear_rtv(&fx.ctx, &rtv, &[0.0, 0.0, 1.0, 1.0]);
        ctx_om_set_blend_state(&fx.ctx, Some(&bs), &[1.0; 4], 0xFFFF_FFFF);
        fx.draw_solid_fullscreen(&rtv, 32, 32, [1.0, 0.0, 0.0, 0.5], None, 0.0)?;
        let px = fx.readback_tex2d(&tex, 32, 32, DXGI_FORMAT_R8G8B8A8_UNORM, 4)?;
        assert_rgba_px(&px, 32, 16, 16, [128, 0, 128, 255], 3, "blend_alpha")?;
        Ok(TestMetrics { frames: 1, crc32: Some(crc32(&px)), notes: "Alpha blend (128,0,128) OK".into(), ..Default::default() })
    });

    // 26. Additive blend
    run_fx(fx, "dx11_pipe_blend_additive", cfg, wd, results, |fx, _, _| {
        let (tex, rtv) = fx.create_rt_tex(32, 32, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
        let mut bd = D3D11BlendDesc::default();
        bd.render_target[0].blend_enable = 1;
        bd.render_target[0].src_blend = D3D11_BLEND_ONE;
        bd.render_target[0].dest_blend = D3D11_BLEND_ONE;
        bd.render_target[0].src_blend_alpha = D3D11_BLEND_ONE;
        bd.render_target[0].dest_blend_alpha = D3D11_BLEND_ONE;
        let bs = d3d11_create_blend_state(&fx.dev, &bd)?;
        ctx_clear_rtv(&fx.ctx, &rtv, &[0.3, 0.2, 0.1, 1.0]);
        ctx_om_set_blend_state(&fx.ctx, Some(&bs), &[1.0; 4], 0xFFFF_FFFF);
        fx.draw_solid_fullscreen(&rtv, 32, 32, [0.2, 0.4, 0.5, 0.0], None, 0.0)?;
        let px = fx.readback_tex2d(&tex, 32, 32, DXGI_FORMAT_R8G8B8A8_UNORM, 4)?;
        assert_rgba_px(&px, 32, 16, 16, [128, 153, 153, 255], 3, "blend_add")?;
        Ok(TestMetrics { frames: 1, crc32: Some(crc32(&px)), notes: "Additive blend OK".into(), ..Default::default() })
    });

    // 27. Reverse-subtract blend (dst - src)
    run_fx(fx, "dx11_pipe_blend_rev_subtract", cfg, wd, results, |fx, _, _| {
        let (tex, rtv) = fx.create_rt_tex(32, 32, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
        let mut bd = D3D11BlendDesc::default();
        bd.render_target[0].blend_enable = 1;
        bd.render_target[0].src_blend = D3D11_BLEND_ONE;
        bd.render_target[0].dest_blend = D3D11_BLEND_ONE;
        bd.render_target[0].blend_op = D3D11_BLEND_OP_REV_SUBTRACT;
        let bs = d3d11_create_blend_state(&fx.dev, &bd)?;
        ctx_clear_rtv(&fx.ctx, &rtv, &[0.8, 0.7, 0.6, 1.0]);
        ctx_om_set_blend_state(&fx.ctx, Some(&bs), &[1.0; 4], 0xFFFF_FFFF);
        fx.draw_solid_fullscreen(&rtv, 32, 32, [0.3, 0.2, 0.1, 1.0], None, 0.0)?;
        let px = fx.readback_tex2d(&tex, 32, 32, DXGI_FORMAT_R8G8B8A8_UNORM, 4)?;
        assert_rgba_px(&px, 32, 16, 16, [128, 128, 128, 255], 3, "blend_rev_sub")?;
        Ok(TestMetrics { frames: 1, crc32: Some(crc32(&px)), notes: "REV_SUBTRACT blend OK".into(), ..Default::default() })
    });

    // 28. Min blend
    run_fx(fx, "dx11_pipe_blend_min", cfg, wd, results, |fx, _, _| {
        let (tex, rtv) = fx.create_rt_tex(32, 32, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
        let mut bd = D3D11BlendDesc::default();
        bd.render_target[0].blend_enable = 1;
        bd.render_target[0].blend_op = D3D11_BLEND_OP_MIN;
        let bs = d3d11_create_blend_state(&fx.dev, &bd)?;
        ctx_clear_rtv(&fx.ctx, &rtv, &[0.8, 0.2, 0.6, 1.0]);
        ctx_om_set_blend_state(&fx.ctx, Some(&bs), &[1.0; 4], 0xFFFF_FFFF);
        fx.draw_solid_fullscreen(&rtv, 32, 32, [0.3, 0.7, 0.4, 1.0], None, 0.0)?;
        let px = fx.readback_tex2d(&tex, 32, 32, DXGI_FORMAT_R8G8B8A8_UNORM, 4)?;
        assert_rgba_px(&px, 32, 16, 16, [77, 51, 102, 255], 3, "blend_min")?;
        Ok(TestMetrics { frames: 1, crc32: Some(crc32(&px)), notes: "MIN blend OK".into(), ..Default::default() })
    });

    // 29. Max blend
    run_fx(fx, "dx11_pipe_blend_max", cfg, wd, results, |fx, _, _| {
        let (tex, rtv) = fx.create_rt_tex(32, 32, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
        let mut bd = D3D11BlendDesc::default();
        bd.render_target[0].blend_enable = 1;
        bd.render_target[0].blend_op = D3D11_BLEND_OP_MAX;
        let bs = d3d11_create_blend_state(&fx.dev, &bd)?;
        ctx_clear_rtv(&fx.ctx, &rtv, &[0.8, 0.2, 0.6, 1.0]);
        ctx_om_set_blend_state(&fx.ctx, Some(&bs), &[1.0; 4], 0xFFFF_FFFF);
        fx.draw_solid_fullscreen(&rtv, 32, 32, [0.3, 0.7, 0.4, 1.0], None, 0.0)?;
        let px = fx.readback_tex2d(&tex, 32, 32, DXGI_FORMAT_R8G8B8A8_UNORM, 4)?;
        assert_rgba_px(&px, 32, 16, 16, [204, 179, 153, 255], 3, "blend_max")?;
        Ok(TestMetrics { frames: 1, crc32: Some(crc32(&px)), notes: "MAX blend OK".into(), ..Default::default() })
    });

    // 30. Color write mask (G-only)
    run_fx(fx, "dx11_pipe_blend_write_mask_g", cfg, wd, results, |fx, _, _| {
        let (tex, rtv) = fx.create_rt_tex(32, 32, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
        let mut bd = D3D11BlendDesc::default();
        bd.render_target[0].render_target_write_mask = D3D11_COLOR_WRITE_ENABLE_GREEN;
        let bs = d3d11_create_blend_state(&fx.dev, &bd)?;
        ctx_clear_rtv(&fx.ctx, &rtv, &[0.8, 0.1, 0.6, 1.0]);
        ctx_om_set_blend_state(&fx.ctx, Some(&bs), &[1.0; 4], 0xFFFF_FFFF);
        fx.draw_solid_fullscreen(&rtv, 32, 32, [0.2, 0.9, 0.2, 0.2], None, 0.0)?;
        let px = fx.readback_tex2d(&tex, 32, 32, DXGI_FORMAT_R8G8B8A8_UNORM, 4)?;
        assert_rgba_px(&px, 32, 16, 16, [204, 230, 153, 255], 3, "mask_g")?;
        Ok(TestMetrics { frames: 1, crc32: Some(crc32(&px)), notes: "WriteMask G-only preserved R/B/A".into(), ..Default::default() })
    });

    // 31. Independent MRT blend (RT0 additive, RT1 alpha)
    run_fx(fx, "dx11_pipe_blend_independent_mrt", cfg, wd, results, |fx, _, _| {
        let (t0, rtv0) = fx.create_rt_tex(32, 32, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
        let (t1, rtv1) = fx.create_rt_tex(32, 32, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
        let mut bd = D3D11BlendDesc { independent_blend_enable: 1, ..Default::default() };
        // RT0: additive
        bd.render_target[0].blend_enable = 1;
        bd.render_target[0].src_blend = D3D11_BLEND_ONE;
        bd.render_target[0].dest_blend = D3D11_BLEND_ONE;
        bd.render_target[0].src_blend_alpha = D3D11_BLEND_ONE;
        bd.render_target[0].dest_blend_alpha = D3D11_BLEND_ONE;
        // RT1: alpha
        bd.render_target[1].blend_enable = 1;
        bd.render_target[1].src_blend = D3D11_BLEND_SRC_ALPHA;
        bd.render_target[1].dest_blend = D3D11_BLEND_INV_SRC_ALPHA;
        bd.render_target[1].src_blend_alpha = D3D11_BLEND_ZERO;
        bd.render_target[1].dest_blend_alpha = D3D11_BLEND_ONE;
        let bs = d3d11_create_blend_state(&fx.dev, &bd)?;

        ctx_clear_rtv(&fx.ctx, &rtv0, &[0.2, 0.1, 0.3, 1.0]);
        ctx_clear_rtv(&fx.ctx, &rtv1, &[0.0, 0.0, 1.0, 1.0]);
        let vs = fx.fs_vs()?;
        let ps = fx.get_ps("ps_ind_mrt", HLSL_PS_IND_MRT_BLEND, b"PSMain\0")?;
        let vp = D3D11Viewport { top_left_x: 0.0, top_left_y: 0.0, width: 32.0, height: 32.0, min_depth: 0.0, max_depth: 1.0 };
        ctx_om_set_rtvs(&fx.ctx, &[&rtv0, &rtv1], None);
        ctx_om_set_blend_state(&fx.ctx, Some(&bs), &[1.0; 4], 0xFFFF_FFFF);
        ctx_rs_set_viewport(&fx.ctx, &vp);
        ctx_rs_set_state(&fx.ctx, Some(&fx.rs_cull_none));
        ctx_ia_set_topology(&fx.ctx, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        ctx_vs_set_shader(&fx.ctx, Some(&vs));
        ctx_ps_set_shader(&fx.ctx, Some(&ps));
        ctx_draw(&fx.ctx, 3, 0);

        let p0 = fx.readback_tex2d(&t0, 32, 32, DXGI_FORMAT_R8G8B8A8_UNORM, 4)?;
        let p1 = fx.readback_tex2d(&t1, 32, 32, DXGI_FORMAT_R8G8B8A8_UNORM, 4)?;
        // RT0: (0.2+0.3, 0.1+0.4, 0.3+0.2) = (128, 128, 128)
        assert_rgba_px(&p0, 32, 16, 16, [128, 128, 128, 255], 3, "ind_mrt_rt0")?;
        // RT1: 0.5*red + 0.5*blue = (128, 0, 128)
        assert_rgba_px(&p1, 32, 16, 16, [128, 0, 128, 255], 3, "ind_mrt_rt1")?;
        Ok(TestMetrics { frames: 1, crc32: Some(crc32(&p0) ^ crc32(&p1)), notes: "Independent MRT blend (RT0 add, RT1 alpha) OK".into(), ..Default::default() })
    });

    // =========================================================================
    // Part 6: Rasterizer States (6 tests)
    // =========================================================================

    // Helper for cull tests: CW red triangle + CCW green triangle
    let run_cull = |fx: &mut Dx11Fixture, cull_mode: u32| -> Result<Vec<u8>, String> {
        let vs_blob = fx.get_blob("vs_pos_col", "vs_5_0", HLSL_VS_PS_POS_COL, b"VSMain\0", b"vs_5_0\0")?;
        let vs = d3d11_create_vs(&fx.dev, blob_bytes(&vs_blob))?;
        let ps = fx.get_ps("ps_pos_col", HLSL_VS_PS_POS_COL, b"PSMain\0")?;
        let elems = [
            D3D11InputElementDesc {
                semantic_name: c"POSITION".as_ptr(), semantic_index: 0, format: DXGI_FORMAT_R32G32_FLOAT,
                input_slot: 0, aligned_byte_offset: 0, input_slot_class: D3D11_INPUT_PER_VERTEX_DATA, instance_data_step_rate: 0,
            },
            D3D11InputElementDesc {
                semantic_name: c"COLOR".as_ptr(), semantic_index: 0, format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                input_slot: 0, aligned_byte_offset: 8, input_slot_class: D3D11_INPUT_PER_VERTEX_DATA, instance_data_step_rate: 0,
            },
        ];
        let layout = d3d11_create_input_layout(&fx.dev, &elems, blob_bytes(&vs_blob))?;
        // Left half: CW red (front-facing). Right half: CCW green (back-facing).
        let verts: [[f32; 6]; 6] = [
            [-0.9, -0.9, 1.0, 0.0, 0.0, 1.0],
            [-0.9,  0.9, 1.0, 0.0, 0.0, 1.0],
            [-0.1, -0.9, 1.0, 0.0, 0.0, 1.0],
            [ 0.1, -0.9, 0.0, 1.0, 0.0, 1.0],
            [ 0.9, -0.9, 0.0, 1.0, 0.0, 1.0],
            [ 0.1,  0.9, 0.0, 1.0, 0.0, 1.0],
        ];
        let vb = d3d11_create_buffer(
            &fx.dev,
            &D3D11BufferDesc { byte_width: 6 * 24, usage: D3D11_USAGE_DEFAULT, bind_flags: D3D11_BIND_VERTEX_BUFFER, cpu_access_flags: 0, misc_flags: 0, structure_byte_stride: 0 },
            Some(&D3D11SubresourceData { p_sys_mem: verts.as_ptr().cast(), sys_mem_pitch: 0, sys_mem_slice_pitch: 0 }),
        )?;
        let rs = d3d11_create_rasterizer_state(&fx.dev, &D3D11RasterizerDesc { cull_mode, ..Default::default() })?;
        let (tex, rtv) = fx.create_rt_tex(64, 64, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
        let vp = D3D11Viewport { top_left_x: 0.0, top_left_y: 0.0, width: 64.0, height: 64.0, min_depth: 0.0, max_depth: 1.0 };
        ctx_clear_rtv(&fx.ctx, &rtv, &[0.0, 0.0, 0.0, 1.0]);
        ctx_om_set_rtvs(&fx.ctx, &[&rtv], None);
        ctx_rs_set_viewport(&fx.ctx, &vp);
        ctx_rs_set_state(&fx.ctx, Some(&rs));
        ctx_ia_set_input_layout(&fx.ctx, Some(&layout));
        ctx_ia_set_vbs(&fx.ctx, 0, &[Some(&vb)], &[24], &[0]);
        ctx_ia_set_topology(&fx.ctx, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        ctx_vs_set_shader(&fx.ctx, Some(&vs));
        ctx_ps_set_shader(&fx.ctx, Some(&ps));
        ctx_draw(&fx.ctx, 6, 0);
        fx.readback_tex2d(&tex, 64, 64, DXGI_FORMAT_R8G8B8A8_UNORM, 4)
    };

    // 32. Cull Front
    run_fx(fx, "dx11_pipe_rs_cull_front", cfg, wd, results, |fx, _, _| {
        let px = run_cull(fx, D3D11_CULL_FRONT)?;
        assert_rgba_px(&px, 64, 12, 48, [0, 0, 0, 255], 1, "cull_front_cw_culled")?;
        assert_rgba_px(&px, 64, 44, 48, [0, 255, 0, 255], 1, "cull_front_ccw_kept")?;
        Ok(TestMetrics { frames: 1, crc32: Some(crc32(&px)), notes: "CULL_FRONT culled CW, kept CCW".into(), ..Default::default() })
    });

    // 33. Cull Back
    run_fx(fx, "dx11_pipe_rs_cull_back", cfg, wd, results, |fx, _, _| {
        let px = run_cull(fx, D3D11_CULL_BACK)?;
        assert_rgba_px(&px, 64, 12, 48, [255, 0, 0, 255], 1, "cull_back_cw_kept")?;
        assert_rgba_px(&px, 64, 44, 48, [0, 0, 0, 255], 1, "cull_back_ccw_culled")?;
        Ok(TestMetrics { frames: 1, crc32: Some(crc32(&px)), notes: "CULL_BACK kept CW, culled CCW".into(), ..Default::default() })
    });

    // 34. Cull None
    run_fx(fx, "dx11_pipe_rs_cull_none", cfg, wd, results, |fx, _, _| {
        let px = run_cull(fx, D3D11_CULL_NONE)?;
        assert_rgba_px(&px, 64, 12, 48, [255, 0, 0, 255], 1, "cull_none_cw")?;
        assert_rgba_px(&px, 64, 44, 48, [0, 255, 0, 255], 1, "cull_none_ccw")?;
        Ok(TestMetrics { frames: 1, crc32: Some(crc32(&px)), notes: "CULL_NONE rendered both CW & CCW".into(), ..Default::default() })
    });

    // 35. Wireframe
    run_fx(fx, "dx11_pipe_rs_wireframe", cfg, wd, results, |fx, _, _| {
        let vs_blob = fx.get_blob("vs_pos_col", "vs_5_0", HLSL_VS_PS_POS_COL, b"VSMain\0", b"vs_5_0\0")?;
        let vs = d3d11_create_vs(&fx.dev, blob_bytes(&vs_blob))?;
        let ps = fx.get_ps("ps_pos_col", HLSL_VS_PS_POS_COL, b"PSMain\0")?;
        let elems = [
            D3D11InputElementDesc {
                semantic_name: c"POSITION".as_ptr(), semantic_index: 0, format: DXGI_FORMAT_R32G32_FLOAT,
                input_slot: 0, aligned_byte_offset: 0, input_slot_class: D3D11_INPUT_PER_VERTEX_DATA, instance_data_step_rate: 0,
            },
            D3D11InputElementDesc {
                semantic_name: c"COLOR".as_ptr(), semantic_index: 0, format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                input_slot: 0, aligned_byte_offset: 8, input_slot_class: D3D11_INPUT_PER_VERTEX_DATA, instance_data_step_rate: 0,
            },
        ];
        let layout = d3d11_create_input_layout(&fx.dev, &elems, blob_bytes(&vs_blob))?;
        let tri: [[f32; 6]; 3] = [
            [-0.8, -0.8, 1.0, 1.0, 0.0, 1.0],
            [ 0.0,  0.8, 1.0, 1.0, 0.0, 1.0],
            [ 0.8, -0.8, 1.0, 1.0, 0.0, 1.0],
        ];
        let vb = d3d11_create_buffer(
            &fx.dev,
            &D3D11BufferDesc { byte_width: 72, usage: D3D11_USAGE_DEFAULT, bind_flags: D3D11_BIND_VERTEX_BUFFER, cpu_access_flags: 0, misc_flags: 0, structure_byte_stride: 0 },
            Some(&D3D11SubresourceData { p_sys_mem: tri.as_ptr().cast(), sys_mem_pitch: 0, sys_mem_slice_pitch: 0 }),
        )?;
        let rs = d3d11_create_rasterizer_state(&fx.dev, &D3D11RasterizerDesc { fill_mode: D3D11_FILL_WIREFRAME, ..Default::default() })?;
        let (tex, rtv) = fx.create_rt_tex(64, 64, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
        let vp = D3D11Viewport { top_left_x: 0.0, top_left_y: 0.0, width: 64.0, height: 64.0, min_depth: 0.0, max_depth: 1.0 };
        ctx_clear_rtv(&fx.ctx, &rtv, &[0.0, 0.0, 0.0, 1.0]);
        ctx_om_set_rtvs(&fx.ctx, &[&rtv], None);
        ctx_rs_set_viewport(&fx.ctx, &vp);
        ctx_rs_set_state(&fx.ctx, Some(&rs));
        ctx_ia_set_input_layout(&fx.ctx, Some(&layout));
        ctx_ia_set_vbs(&fx.ctx, 0, &[Some(&vb)], &[24], &[0]);
        ctx_ia_set_topology(&fx.ctx, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        ctx_vs_set_shader(&fx.ctx, Some(&vs));
        ctx_ps_set_shader(&fx.ctx, Some(&ps));
        ctx_draw(&fx.ctx, 3, 0);

        let px = fx.readback_tex2d(&tex, 64, 64, DXGI_FORMAT_R8G8B8A8_UNORM, 4)?;
        // Interior must remain black
        assert_rgba_px(&px, 64, 32, 38, [0, 0, 0, 255], 1, "wire_interior")?;
        let lit = px.as_chunks::<4>().0.iter().filter(|p| p[0] > 200 && p[1] > 200).count();
        if !(40..=800).contains(&lit) {
            return Err(format!("wireframe lit pixel count out of range: {lit}"));
        }
        Ok(TestMetrics { frames: 1, crc32: Some(crc32(&px)), notes: format!("FILL_WIREFRAME edge pixels={lit}, hollow interior OK"), ..Default::default() })
    });

    // 36. Scissor rect clipping
    run_fx(fx, "dx11_pipe_rs_scissor", cfg, wd, results, |fx, _, _| {
        let (tex, rtv) = fx.create_rt_tex(64, 64, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
        let rs = d3d11_create_rasterizer_state(&fx.dev, &D3D11RasterizerDesc { scissor_enable: 1, ..Default::default() })?;
        let vs = fx.fs_vs()?;
        let ps = fx.solid_ps()?;
        let cb = fx.create_dyn_cb(16)?;
        fx.write_dyn_buf(&cb, bytemuck::cast_slice(&[1.0f32, 0.0, 0.0, 1.0]))?;
        let vp = D3D11Viewport { top_left_x: 0.0, top_left_y: 0.0, width: 64.0, height: 64.0, min_depth: 0.0, max_depth: 1.0 };
        ctx_clear_rtv(&fx.ctx, &rtv, &[0.0, 0.0, 1.0, 1.0]);
        ctx_om_set_rtvs(&fx.ctx, &[&rtv], None);
        ctx_rs_set_viewport(&fx.ctx, &vp);
        ctx_rs_set_state(&fx.ctx, Some(&rs));
        ctx_rs_set_scissor_rects(&fx.ctx, &[D3D11Rect { left: 16, top: 16, right: 48, bottom: 48 }]);
        ctx_ia_set_topology(&fx.ctx, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        ctx_vs_set_shader(&fx.ctx, Some(&vs));
        ctx_ps_set_shader(&fx.ctx, Some(&ps));
        ctx_ps_set_cbs(&fx.ctx, 0, &[Some(&cb)]);
        ctx_draw(&fx.ctx, 3, 0);

        let px = fx.readback_tex2d(&tex, 64, 64, DXGI_FORMAT_R8G8B8A8_UNORM, 4)?;
        assert_rgba_px(&px, 64, 32, 32, [255, 0, 0, 255], 1, "scissor_in")?;
        assert_rgba_px(&px, 64, 4, 4, [0, 0, 255, 255], 1, "scissor_out_tl")?;
        assert_rgba_px(&px, 64, 60, 60, [0, 0, 255, 255], 1, "scissor_out_br")?;
        Ok(TestMetrics { frames: 1, crc32: Some(crc32(&px)), notes: "Scissor rect (16..48) clipped cleanly".into(), ..Default::default() })
    });

    // 37. Depth bias (coplanar quads at identical z=0.5, negative bias wins LESS)
    run_fx(fx, "dx11_pipe_rs_depth_bias", cfg, wd, results, |fx, _, _| {
        let (tex, rtv) = fx.create_rt_tex(64, 64, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
        let ds = d3d11_create_texture2d(
            &fx.dev,
            &D3D11Texture2DDesc {
                width: 64, height: 64, mip_levels: 1, array_size: 1, format: DXGI_FORMAT_D24_UNORM_S8_UINT,
                sample_desc: DxgiSampleDesc { count: 1, quality: 0 },
                usage: D3D11_USAGE_DEFAULT, bind_flags: D3D11_BIND_DEPTH_STENCIL, cpu_access_flags: 0, misc_flags: 0,
            },
            None,
        )?;
        let dsv = d3d11_create_dsv(&fx.dev, &ds, None)?;
        let dss = d3d11_create_depth_stencil_state(&fx.dev, &D3D11DepthStencilDesc::default())?;
        let rs_biased = d3d11_create_rasterizer_state(
            &fx.dev,
            &D3D11RasterizerDesc { depth_bias: -1000, ..Default::default() },
        )?;
        ctx_clear_rtv(&fx.ctx, &rtv, &[0.0, 0.0, 0.0, 1.0]);
        ctx_clear_dsv(&fx.ctx, &dsv, D3D11_CLEAR_DEPTH, 1.0, 0);
        ctx_om_set_depth_stencil_state(&fx.ctx, Some(&dss), 0);
        // Pass 1: blue at z=0.5, bias=0
        fx.draw_solid_fullscreen(&rtv, 64, 64, [0.0, 0.0, 1.0, 1.0], Some(&dsv), 0.5)?;
        // Pass 2: red at IDENTICAL z=0.5, but with depth_bias = -1000 so it passes LESS!
        let vs = fx.get_vs("fs_z_vs", HLSL_FS_Z_VS, b"VSMain\0")?;
        let ps = fx.solid_ps()?;
        let cb = fx.create_dyn_cb(32)?;
        fx.write_dyn_buf(&cb, bytemuck::cast_slice(&[1.0f32, 0.0, 0.0, 1.0, 0.5, 0.0, 0.0, 0.0]))?;
        ctx_rs_set_state(&fx.ctx, Some(&rs_biased));
        ctx_vs_set_shader(&fx.ctx, Some(&vs));
        ctx_ps_set_shader(&fx.ctx, Some(&ps));
        ctx_vs_set_cbs(&fx.ctx, 0, &[Some(&cb)]);
        ctx_ps_set_cbs(&fx.ctx, 0, &[Some(&cb)]);
        ctx_draw(&fx.ctx, 3, 0);

        let px = fx.readback_tex2d(&tex, 64, 64, DXGI_FORMAT_R8G8B8A8_UNORM, 4)?;
        assert_rgba_px(&px, 64, 32, 32, [255, 0, 0, 255], 1, "depth_bias")?;
        Ok(TestMetrics { frames: 1, crc32: Some(crc32(&px)), notes: "DepthBias=-1000 beat coplanar z=0.5".into(), ..Default::default() })
    });

    // =========================================================================
    // Part 7: Sampler States (6 tests)
    // =========================================================================

    // 38. Point filter at UV (0.5, 0.5) -> crisp single texel (not blended ~128)
    run_fx(fx, "dx11_pipe_samp_point", cfg, wd, results, |fx, _, _| {
        let got = run_sampler_test(fx, &D3D11SamplerDesc::default(), [0.5, 0.5])?;
        // Every channel of every texel in 2x2 is 0 or 255; point filter must not produce ~128!
        if got[0..3].iter().any(|&c| c > 10 && c < 245) {
            return Err(format!("POINT filter unexpectedly blended: {:?}", got));
        }
        Ok(TestMetrics { frames: 1, notes: format!("POINT sample={:?}", got), ..Default::default() })
    });

    // 39. Linear filter at UV (0.5, 0.5) -> bilinear average of R,G,B,W = (128, 128, 128, 255)
    run_fx(fx, "dx11_pipe_samp_linear", cfg, wd, results, |fx, _, _| {
        let sd = D3D11SamplerDesc { filter: D3D11_FILTER_MIN_MAG_MIP_LINEAR, ..Default::default() };
        let got = run_sampler_test(fx, &sd, [0.5, 0.5])?;
        for c in 0..3 {
            if got[c].abs_diff(128) > 4 {
                return Err(format!("LINEAR expected ~(128,128,128,255) got {:?}", got));
            }
        }
        Ok(TestMetrics { frames: 1, notes: format!("LINEAR bilinear avg={:?}", got), ..Default::default() })
    });

    // 40. Address WRAP: UV (1.25, 0.25) -> wraps to (0.25, 0.25) = red (255,0,0)
    run_fx(fx, "dx11_pipe_samp_wrap", cfg, wd, results, |fx, _, _| {
        let sd = D3D11SamplerDesc {
            address_u: D3D11_TEXTURE_ADDRESS_WRAP,
            address_v: D3D11_TEXTURE_ADDRESS_WRAP,
            ..Default::default()
        };
        let got = run_sampler_test(fx, &sd, [1.25, 0.25])?;
        if got[0] < 250 || got[1] > 5 || got[2] > 5 {
            return Err(format!("WRAP expected red (255,0,0) got {:?}", got));
        }
        Ok(TestMetrics { frames: 1, notes: format!("WRAP UV(1.25,0.25)={:?}", got), ..Default::default() })
    });

    // 41. Address CLAMP: UV (1.25, 0.25) -> clamps to (1.0, 0.25) = green (0,255,0)
    run_fx(fx, "dx11_pipe_samp_clamp", cfg, wd, results, |fx, _, _| {
        let sd = D3D11SamplerDesc {
            address_u: D3D11_TEXTURE_ADDRESS_CLAMP,
            address_v: D3D11_TEXTURE_ADDRESS_CLAMP,
            ..Default::default()
        };
        let got = run_sampler_test(fx, &sd, [1.25, 0.25])?;
        if got[0] > 5 || got[1] < 250 || got[2] > 5 {
            return Err(format!("CLAMP expected green (0,255,0) got {:?}", got));
        }
        Ok(TestMetrics { frames: 1, notes: format!("CLAMP UV(1.25,0.25)={:?}", got), ..Default::default() })
    });

    // 42. Address MIRROR: UV (1.25, 0.25) -> mirrors to (0.75, 0.25)=green; (1.75, 0.25)->(0.25,0.25)=red
    run_fx(fx, "dx11_pipe_samp_mirror", cfg, wd, results, |fx, _, _| {
        let sd = D3D11SamplerDesc {
            address_u: D3D11_TEXTURE_ADDRESS_MIRROR,
            address_v: D3D11_TEXTURE_ADDRESS_MIRROR,
            ..Default::default()
        };
        let g1 = run_sampler_test(fx, &sd, [1.25, 0.25])?;
        let g2 = run_sampler_test(fx, &sd, [1.75, 0.25])?;
        if g1[1] < 250 || g1[0] > 5 || g2[0] < 250 || g2[1] > 5 {
            return Err(format!("MIRROR expected green then red, got {:?} / {:?}", g1, g2));
        }
        Ok(TestMetrics { frames: 2, notes: "MIRROR 1.25->green, 1.75->red OK".to_string(), ..Default::default() })
    });

    // 43. Address BORDER
    run_fx(fx, "dx11_pipe_samp_border", cfg, wd, results, |fx, _, _| {
        let sd = D3D11SamplerDesc {
            address_u: D3D11_TEXTURE_ADDRESS_BORDER,
            address_v: D3D11_TEXTURE_ADDRESS_BORDER,
            border_color: [0.2, 0.8, 0.4, 1.0],
            ..Default::default()
        };
        let got = run_sampler_test(fx, &sd, [1.5, 0.5])?;
        if got[0].abs_diff(51) > 3 || got[1].abs_diff(204) > 3 || got[2].abs_diff(102) > 3 {
            return Err(format!("BORDER expected ~(51,204,102,255) got {:?}", got));
        }
        Ok(TestMetrics { frames: 1, notes: format!("BORDER color={:?}", got), ..Default::default() })
    });

    // =========================================================================
    // Part 8: Input Layouts (4 tests)
    // =========================================================================

    // 44. Multi-slot vertex buffers (pos in slot 0, color in slot 1)
    run_fx(fx, "dx11_pipe_ia_multislot_vb", cfg, wd, results, |fx, _, _| {
        let vs_blob = fx.get_blob("vs_pos_col", "vs_5_0", HLSL_VS_PS_POS_COL, b"VSMain\0", b"vs_5_0\0")?;
        let vs = d3d11_create_vs(&fx.dev, blob_bytes(&vs_blob))?;
        let ps = fx.get_ps("ps_pos_col", HLSL_VS_PS_POS_COL, b"PSMain\0")?;
        let elems = [
            D3D11InputElementDesc {
                semantic_name: c"POSITION".as_ptr(), semantic_index: 0, format: DXGI_FORMAT_R32G32_FLOAT,
                input_slot: 0, aligned_byte_offset: 0, input_slot_class: D3D11_INPUT_PER_VERTEX_DATA, instance_data_step_rate: 0,
            },
            D3D11InputElementDesc {
                semantic_name: c"COLOR".as_ptr(), semantic_index: 0, format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                input_slot: 1, aligned_byte_offset: 0, input_slot_class: D3D11_INPUT_PER_VERTEX_DATA, instance_data_step_rate: 0,
            },
        ];
        let layout = d3d11_create_input_layout(&fx.dev, &elems, blob_bytes(&vs_blob))?;
        let pos: [[f32; 2]; 3] = [[-1.0, -1.0], [-1.0, 3.0], [3.0, -1.0]];
        let col: [[f32; 4]; 3] = [[0.9, 0.3, 0.7, 1.0]; 3];
        let vb0 = d3d11_create_buffer(
            &fx.dev,
            &D3D11BufferDesc { byte_width: 24, usage: D3D11_USAGE_DEFAULT, bind_flags: D3D11_BIND_VERTEX_BUFFER, cpu_access_flags: 0, misc_flags: 0, structure_byte_stride: 0 },
            Some(&D3D11SubresourceData { p_sys_mem: pos.as_ptr().cast(), sys_mem_pitch: 0, sys_mem_slice_pitch: 0 }),
        )?;
        let vb1 = d3d11_create_buffer(
            &fx.dev,
            &D3D11BufferDesc { byte_width: 48, usage: D3D11_USAGE_DEFAULT, bind_flags: D3D11_BIND_VERTEX_BUFFER, cpu_access_flags: 0, misc_flags: 0, structure_byte_stride: 0 },
            Some(&D3D11SubresourceData { p_sys_mem: col.as_ptr().cast(), sys_mem_pitch: 0, sys_mem_slice_pitch: 0 }),
        )?;
        let (tex, rtv) = fx.create_rt_tex(32, 32, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
        let vp = D3D11Viewport { top_left_x: 0.0, top_left_y: 0.0, width: 32.0, height: 32.0, min_depth: 0.0, max_depth: 1.0 };
        ctx_om_set_rtvs(&fx.ctx, &[&rtv], None);
        ctx_rs_set_viewport(&fx.ctx, &vp);
        ctx_rs_set_state(&fx.ctx, Some(&fx.rs_cull_none));
        ctx_ia_set_input_layout(&fx.ctx, Some(&layout));
        ctx_ia_set_vbs(&fx.ctx, 0, &[Some(&vb0), Some(&vb1)], &[8, 16], &[0, 0]);
        ctx_ia_set_topology(&fx.ctx, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        ctx_vs_set_shader(&fx.ctx, Some(&vs));
        ctx_ps_set_shader(&fx.ctx, Some(&ps));
        ctx_draw(&fx.ctx, 3, 0);

        let px = fx.readback_tex2d(&tex, 32, 32, DXGI_FORMAT_R8G8B8A8_UNORM, 4)?;
        assert_rgba_px(&px, 32, 16, 16, [230, 77, 179, 255], 2, "multislot_vb")?;
        Ok(TestMetrics { frames: 1, crc32: Some(crc32(&px)), notes: "Multi-slot VB (slot0 pos, slot1 color) OK".into(), ..Default::default() })
    });

    // 45. Per-instance data step rate = 1
    run_fx(fx, "dx11_pipe_ia_per_instance_step", cfg, wd, results, |fx, _, _| {
        let vs_blob = fx.get_blob("vs_per_inst", "vs_5_0", HLSL_VS_PER_INST, b"VSMain\0", b"vs_5_0\0")?;
        let vs = d3d11_create_vs(&fx.dev, blob_bytes(&vs_blob))?;
        let ps = fx.get_ps("ps_per_inst", HLSL_VS_PER_INST, b"PSMain\0")?;
        let elems = [
            D3D11InputElementDesc {
                semantic_name: c"POSITION".as_ptr(), semantic_index: 0, format: DXGI_FORMAT_R32G32_FLOAT,
                input_slot: 0, aligned_byte_offset: 0, input_slot_class: D3D11_INPUT_PER_VERTEX_DATA, instance_data_step_rate: 0,
            },
            D3D11InputElementDesc {
                semantic_name: c"TEXCOORD".as_ptr(), semantic_index: 0, format: DXGI_FORMAT_R32G32_FLOAT,
                input_slot: 1, aligned_byte_offset: 0, input_slot_class: D3D11_INPUT_PER_INSTANCE_DATA, instance_data_step_rate: 1,
            },
            D3D11InputElementDesc {
                semantic_name: c"COLOR".as_ptr(), semantic_index: 0, format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                input_slot: 1, aligned_byte_offset: 8, input_slot_class: D3D11_INPUT_PER_INSTANCE_DATA, instance_data_step_rate: 1,
            },
        ];
        let layout = d3d11_create_input_layout(&fx.dev, &elems, blob_bytes(&vs_blob))?;
        let quad: [[f32; 2]; 6] = [
            [-0.45, -0.45], [-0.45, 0.45], [0.45, 0.45],
            [-0.45, -0.45], [ 0.45, 0.45], [0.45, -0.45],
        ];
        let inst: [[f32; 6]; 4] = [
            [-0.5,  0.5, 1.0, 0.0, 0.0, 1.0],
            [ 0.5,  0.5, 0.0, 1.0, 0.0, 1.0],
            [-0.5, -0.5, 0.0, 0.0, 1.0, 1.0],
            [ 0.5, -0.5, 1.0, 1.0, 0.0, 1.0],
        ];
        let vb0 = d3d11_create_buffer(
            &fx.dev,
            &D3D11BufferDesc { byte_width: 48, usage: D3D11_USAGE_DEFAULT, bind_flags: D3D11_BIND_VERTEX_BUFFER, cpu_access_flags: 0, misc_flags: 0, structure_byte_stride: 0 },
            Some(&D3D11SubresourceData { p_sys_mem: quad.as_ptr().cast(), sys_mem_pitch: 0, sys_mem_slice_pitch: 0 }),
        )?;
        let vb1 = d3d11_create_buffer(
            &fx.dev,
            &D3D11BufferDesc { byte_width: 96, usage: D3D11_USAGE_DEFAULT, bind_flags: D3D11_BIND_VERTEX_BUFFER, cpu_access_flags: 0, misc_flags: 0, structure_byte_stride: 0 },
            Some(&D3D11SubresourceData { p_sys_mem: inst.as_ptr().cast(), sys_mem_pitch: 0, sys_mem_slice_pitch: 0 }),
        )?;
        let (tex, rtv) = fx.create_rt_tex(64, 64, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
        let vp = D3D11Viewport { top_left_x: 0.0, top_left_y: 0.0, width: 64.0, height: 64.0, min_depth: 0.0, max_depth: 1.0 };
        ctx_clear_rtv(&fx.ctx, &rtv, &[0.0, 0.0, 0.0, 1.0]);
        ctx_om_set_rtvs(&fx.ctx, &[&rtv], None);
        ctx_rs_set_viewport(&fx.ctx, &vp);
        ctx_rs_set_state(&fx.ctx, Some(&fx.rs_cull_none));
        ctx_ia_set_input_layout(&fx.ctx, Some(&layout));
        ctx_ia_set_vbs(&fx.ctx, 0, &[Some(&vb0), Some(&vb1)], &[8, 24], &[0, 0]);
        ctx_ia_set_topology(&fx.ctx, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        ctx_vs_set_shader(&fx.ctx, Some(&vs));
        ctx_ps_set_shader(&fx.ctx, Some(&ps));
        ctx_draw_instanced(&fx.ctx, 6, 4, 0, 0);

        let px = fx.readback_tex2d(&tex, 64, 64, DXGI_FORMAT_R8G8B8A8_UNORM, 4)?;
        assert_rgba_px(&px, 64, 16, 16, [255, 0, 0, 255], 1, "per_inst_tl")?;
        assert_rgba_px(&px, 64, 48, 16, [0, 255, 0, 255], 1, "per_inst_tr")?;
        assert_rgba_px(&px, 64, 16, 48, [0, 0, 255, 255], 1, "per_inst_bl")?;
        assert_rgba_px(&px, 64, 48, 48, [255, 255, 0, 255], 1, "per_inst_br")?;
        Ok(TestMetrics { frames: 1, crc32: Some(crc32(&px)), notes: "PER_INSTANCE_DATA step_rate=1 verified".into(), ..Default::default() })
    });

    // 46. Per-instance data step rate = 2 (instances 0,1 share color A; 2,3 share color B)
    run_fx(fx, "dx11_pipe_ia_step_rate_2", cfg, wd, results, |fx, _, _| {
        let vs_blob = fx.get_blob("vs_step2", "vs_5_0", HLSL_VS_STEP2, b"VSMain\0", b"vs_5_0\0")?;
        let vs = d3d11_create_vs(&fx.dev, blob_bytes(&vs_blob))?;
        let ps = fx.get_ps("ps_step2", HLSL_VS_STEP2, b"PSMain\0")?;
        let elems = [
            D3D11InputElementDesc {
                semantic_name: c"POSITION".as_ptr(), semantic_index: 0, format: DXGI_FORMAT_R32G32_FLOAT,
                input_slot: 0, aligned_byte_offset: 0, input_slot_class: D3D11_INPUT_PER_VERTEX_DATA, instance_data_step_rate: 0,
            },
            D3D11InputElementDesc {
                semantic_name: c"COLOR".as_ptr(), semantic_index: 0, format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                input_slot: 1, aligned_byte_offset: 0, input_slot_class: D3D11_INPUT_PER_INSTANCE_DATA, instance_data_step_rate: 2,
            },
        ];
        let layout = d3d11_create_input_layout(&fx.dev, &elems, blob_bytes(&vs_blob))?;
        let quad: [[f32; 2]; 6] = [
            [-0.45, -0.45], [-0.45, 0.45], [0.45, 0.45],
            [-0.45, -0.45], [ 0.45, 0.45], [0.45, -0.45],
        ];
        let cols: [[f32; 4]; 2] = [
            [0.0, 1.0, 1.0, 1.0], // instances 0 & 1 (top row)
            [1.0, 0.0, 1.0, 1.0], // instances 2 & 3 (bottom row)
        ];
        let vb0 = d3d11_create_buffer(
            &fx.dev,
            &D3D11BufferDesc { byte_width: 48, usage: D3D11_USAGE_DEFAULT, bind_flags: D3D11_BIND_VERTEX_BUFFER, cpu_access_flags: 0, misc_flags: 0, structure_byte_stride: 0 },
            Some(&D3D11SubresourceData { p_sys_mem: quad.as_ptr().cast(), sys_mem_pitch: 0, sys_mem_slice_pitch: 0 }),
        )?;
        let vb1 = d3d11_create_buffer(
            &fx.dev,
            &D3D11BufferDesc { byte_width: 32, usage: D3D11_USAGE_DEFAULT, bind_flags: D3D11_BIND_VERTEX_BUFFER, cpu_access_flags: 0, misc_flags: 0, structure_byte_stride: 0 },
            Some(&D3D11SubresourceData { p_sys_mem: cols.as_ptr().cast(), sys_mem_pitch: 0, sys_mem_slice_pitch: 0 }),
        )?;
        let (tex, rtv) = fx.create_rt_tex(64, 64, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
        let vp = D3D11Viewport { top_left_x: 0.0, top_left_y: 0.0, width: 64.0, height: 64.0, min_depth: 0.0, max_depth: 1.0 };
        ctx_clear_rtv(&fx.ctx, &rtv, &[0.0, 0.0, 0.0, 1.0]);
        ctx_om_set_rtvs(&fx.ctx, &[&rtv], None);
        ctx_rs_set_viewport(&fx.ctx, &vp);
        ctx_rs_set_state(&fx.ctx, Some(&fx.rs_cull_none));
        ctx_ia_set_input_layout(&fx.ctx, Some(&layout));
        ctx_ia_set_vbs(&fx.ctx, 0, &[Some(&vb0), Some(&vb1)], &[8, 16], &[0, 0]);
        ctx_ia_set_topology(&fx.ctx, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        ctx_vs_set_shader(&fx.ctx, Some(&vs));
        ctx_ps_set_shader(&fx.ctx, Some(&ps));
        ctx_draw_instanced(&fx.ctx, 6, 4, 0, 0);

        let px = fx.readback_tex2d(&tex, 64, 64, DXGI_FORMAT_R8G8B8A8_UNORM, 4)?;
        assert_rgba_px(&px, 64, 16, 16, [0, 255, 255, 255], 1, "step2_0")?;
        assert_rgba_px(&px, 64, 48, 16, [0, 255, 255, 255], 1, "step2_1")?;
        assert_rgba_px(&px, 64, 16, 48, [255, 0, 255, 255], 1, "step2_2")?;
        assert_rgba_px(&px, 64, 48, 48, [255, 0, 255, 255], 1, "step2_3")?;
        Ok(TestMetrics { frames: 1, crc32: Some(crc32(&px)), notes: "InstanceDataStepRate=2 verified".into(), ..Default::default() })
    });

    // 47. Bufferless SV_VertexID / SV_InstanceID draw
    run_fx(fx, "dx11_pipe_ia_bufferless_sv_id", cfg, wd, results, |fx, _, _| {
        let vs = fx.get_vs("vs_ind_q", HLSL_VS_INDIRECT_QUADS, b"VSMain\0")?;
        let ps = fx.get_ps("ps_ind_q", HLSL_VS_INDIRECT_QUADS, b"PSMain\0")?;
        let (tex, rtv) = fx.create_rt_tex(64, 64, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
        let vp = D3D11Viewport { top_left_x: 0.0, top_left_y: 0.0, width: 64.0, height: 64.0, min_depth: 0.0, max_depth: 1.0 };
        ctx_clear_rtv(&fx.ctx, &rtv, &[0.0, 0.0, 0.0, 1.0]);
        ctx_om_set_rtvs(&fx.ctx, &[&rtv], None);
        ctx_rs_set_viewport(&fx.ctx, &vp);
        ctx_rs_set_state(&fx.ctx, Some(&fx.rs_cull_none));
        ctx_ia_set_input_layout(&fx.ctx, None);
        ctx_ia_set_topology(&fx.ctx, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        ctx_vs_set_shader(&fx.ctx, Some(&vs));
        ctx_ps_set_shader(&fx.ctx, Some(&ps));
        ctx_draw_instanced(&fx.ctx, 6, 4, 0, 0);

        let px = fx.readback_tex2d(&tex, 64, 64, DXGI_FORMAT_R8G8B8A8_UNORM, 4)?;
        assert_rgba_px(&px, 64, 16, 16, [255, 0, 0, 255], 1, "sv_tl")?;
        assert_rgba_px(&px, 64, 48, 16, [0, 255, 0, 255], 1, "sv_tr")?;
        assert_rgba_px(&px, 64, 16, 48, [0, 0, 255, 255], 1, "sv_bl")?;
        assert_rgba_px(&px, 64, 48, 48, [255, 255, 0, 255], 1, "sv_br")?;
        Ok(TestMetrics { frames: 1, crc32: Some(crc32(&px)), notes: "Bufferless SV_VertexID+SV_InstanceID verified".into(), ..Default::default() })
    });
}
