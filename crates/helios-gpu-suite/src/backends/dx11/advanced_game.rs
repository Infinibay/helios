//! DirectX 11 Wave 2 advanced real-game GPU test suite (68 tests).
//!
//! Covers all major modern game-engine DX11 paths:
//! - CPU-encoded deterministic BC1/BC1_SRGB/BC2/BC3/BC3_SRGB/BC4/BC5/BC6H_UF16/BC7/BC7_SRGB
//!   compressed textures, BC3 mip-chain, and BC7 block-aligned `CopySubresourceRegion` (12 tests)
//! - Typeless depth-as-SRV shadow mapping (`R32_TYPELESS`, `R24G8_TYPELESS`), PCF `SampleCmpLevelZero`,
//!   Reverse-Z depth, and simultaneous read-only DSV + depth SRV (4 tests)
//! - SM5 hardware tessellation (tri patch, quad patch, `fractional_even`, tess->GS) (4 tests)
//! - Stream Output + `DrawAuto()` (VS, GS expansion, multi-slot), `ID3D11DeviceContext1` CB1 slice
//!   offsets, `AppendStructuredBuffer` + `CopyStructureCount` -> `DrawInstancedIndirect`,
//!   `D3D11_QUERY_PIPELINE_STATISTICS` / `SO_STATISTICS`, 4-thread parallel `DeferredContext` +
//!   `MAP_WRITE_DISCARD`, multi-pass Deferred G-buffer lighting, PS RTV+UAV,
//!   `DrawIndexedInstancedIndirect`, and `ClearUnorderedAccessViewFloat` (14 tests)
//! - Extended DXGI formats (SNORM, UNORM16, UINT16, SINT32, B5G6R5, R11G11B10_FLOAT,
//!   `TextureCubeArray`, typed `Buffer<float4>` SRV, typed `RWBuffer<uint>` UAV) (14 tests)
//! - Shader intrinsics & advanced pipeline states (`ddx`/`ddy`, `SampleGrad`, `SampleBias`,
//!   `GatherRed`, `SV_ViewportArrayIndex`, 4x MSAA `AlphaToCoverage`, `SV_IsFrontFace`,
//!   bitcast/f16/bit ops, `clip`, `SV_Depth` export, `SV_RenderTargetArrayIndex`, slope-scaled
//!   depth bias, 4x multi-scissor, dual blend factor, 16x anisotropic, VS SRV fetch, DS heightmap
//!   displacement, cubemap mip `SampleLevel`, `Texture2DMS::Load`, 100x mixed pipeline soak) (20 tests)

use super::fixture::*;
use crate::backends::CaseOutcome;
use crate::crc::crc32;
use crate::report::{SuiteConfig, TestMetrics, TestResult};
use crate::watchdog::WatchdogHandle;
use std::ptr;

// =============================================================================
// Deterministic CPU Block-Compression Encoders (BC1..BC7)
// =============================================================================

struct BitWriter128 {
    val: u128,
    pos: u32,
}

impl BitWriter128 {
    fn new() -> Self {
        Self { val: 0, pos: 0 }
    }

    fn push(&mut self, bits: u32, count: u32) {
        let mask = if count == 32 {
            u32::MAX
        } else {
            (1u32 << count) - 1
        };
        self.val |= ((bits & mask) as u128) << self.pos;
        self.pos += count;
    }

    fn finish(self) -> [u8; 16] {
        debug_assert_eq!(self.pos, 128);
        self.val.to_le_bytes()
    }
}

/// Encode a 4x4 BC1 block (8 bytes) with 4-quadrant 2x2 index pattern (0, 1, 2, 3).
/// Requires `c0 > c1` for 4-color opaque mode.
fn encode_bc1_block(c0: u16, c1: u16, indices: [u8; 16]) -> [u8; 8] {
    let mut idx_bits = 0u32;
    for (i, &idx) in indices.iter().enumerate() {
        idx_bits |= ((idx & 3) as u32) << (2 * i);
    }
    let mut out = [0u8; 8];
    out[0..2].copy_from_slice(&c0.to_le_bytes());
    out[2..4].copy_from_slice(&c1.to_le_bytes());
    out[4..8].copy_from_slice(&idx_bits.to_le_bytes());
    out
}

/// Standard 2x2 sub-quadrant layout inside a 4x4 BC block:
/// TL = q0, TR = q1, BL = q2, BR = q3.
fn quad_indices_4x4(q0: u8, q1: u8, q2: u8, q3: u8) -> [u8; 16] {
    let mut out = [0u8; 16];
    for y in 0..4 {
        for x in 0..4 {
            out[y * 4 + x] = match (x >= 2, y >= 2) {
                (false, false) => q0,
                (true, false) => q1,
                (false, true) => q2,
                (true, true) => q3,
            };
        }
    }
    out
}

/// Encode a 4x4 BC4 (or BC3 alpha) 8-byte interpolated channel block (`a0 > a1` => 8-value mode).
fn encode_bc4_block(a0: u8, a1: u8, indices: [u8; 16]) -> [u8; 8] {
    let mut bits = 0u64;
    for (i, &idx) in indices.iter().enumerate() {
        bits |= ((idx & 7) as u64) << (3 * i);
    }
    let mut out = [0u8; 8];
    out[0] = a0;
    out[1] = a1;
    out[2..8].copy_from_slice(&bits.to_le_bytes()[0..6]);
    out
}

/// Encode a 4x4 BC2 block (16 bytes): 64-bit explicit 4-bit alpha + 64-bit BC1 color.
fn encode_bc2_block(alpha4: [u8; 16], c0: u16, c1: u16, color_idx: [u8; 16]) -> [u8; 16] {
    let mut a_bits = 0u64;
    for (i, &a) in alpha4.iter().enumerate() {
        a_bits |= ((a & 0xF) as u64) << (4 * i);
    }
    let c_blk = encode_bc1_block(c0, c1, color_idx);
    let mut out = [0u8; 16];
    out[0..8].copy_from_slice(&a_bits.to_le_bytes());
    out[8..16].copy_from_slice(&c_blk);
    out
}

/// Encode a 4x4 BC3 block (16 bytes): 64-bit BC4 alpha + 64-bit BC1 color.
fn encode_bc3_block(
    a0: u8,
    a1: u8,
    alpha_idx: [u8; 16],
    c0: u16,
    c1: u16,
    color_idx: [u8; 16],
) -> [u8; 16] {
    let a_blk = encode_bc4_block(a0, a1, alpha_idx);
    let c_blk = encode_bc1_block(c0, c1, color_idx);
    let mut out = [0u8; 16];
    out[0..8].copy_from_slice(&a_blk);
    out[8..16].copy_from_slice(&c_blk);
    out
}

/// Encode a 4x4 BC5 block (16 bytes): R BC4 block + G BC4 block.
fn encode_bc5_block(
    r0: u8,
    r1: u8,
    r_idx: [u8; 16],
    g0: u8,
    g1: u8,
    g_idx: [u8; 16],
) -> [u8; 16] {
    let r_blk = encode_bc4_block(r0, r1, r_idx);
    let g_blk = encode_bc4_block(g0, g1, g_idx);
    let mut out = [0u8; 16];
    out[0..8].copy_from_slice(&r_blk);
    out[8..16].copy_from_slice(&g_blk);
    out
}

/// Encode a 4x4 BC6H_UF16 Mode 11 (`00011`, 1-subset, 10-bit untransformed endpoints, 4-bit indices).
/// `indices[0]` (anchor) must be in `0..8` (MSB implicitly 0).
fn encode_bc6h_mode11(e0: [u16; 3], e1: [u16; 3], indices: [u8; 16]) -> [u8; 16] {
    debug_assert!(indices[0] < 8);
    let mut w = BitWriter128::new();
    w.push(0b00011, 5);
    w.push(e0[0] as u32, 10);
    w.push(e0[1] as u32, 10);
    w.push(e0[2] as u32, 10);
    w.push(e1[0] as u32, 10);
    w.push(e1[1] as u32, 10);
    w.push(e1[2] as u32, 10);
    w.push(indices[0] as u32, 3);
    for &idx in &indices[1..] {
        w.push(idx as u32, 4);
    }
    w.finish()
}

/// Encode a 4x4 BC7 Mode 6 (`1000000`, 1-subset, RGBA 7-bit endpoints + 1-bit P-bits, 4-bit indices).
/// `e0`/`e1` are 8-bit RGBA endpoints whose LSB matches `p0`/`p1` respectively.
/// `indices[0]` (anchor) must be in `0..8`.
fn encode_bc7_mode6(e0: [u8; 4], e1: [u8; 4], p0: u8, p1: u8, indices: [u8; 16]) -> [u8; 16] {
    debug_assert!(indices[0] < 8);
    let mut w = BitWriter128::new();
    w.push(0b100_0000, 7);
    w.push((e0[0] >> 1) as u32, 7);
    w.push((e1[0] >> 1) as u32, 7);
    w.push((e0[1] >> 1) as u32, 7);
    w.push((e1[1] >> 1) as u32, 7);
    w.push((e0[2] >> 1) as u32, 7);
    w.push((e1[2] >> 1) as u32, 7);
    w.push((e0[3] >> 1) as u32, 7);
    w.push((e1[3] >> 1) as u32, 7);
    w.push((p0 & 1) as u32, 1);
    w.push((p1 & 1) as u32, 1);
    w.push(indices[0] as u32, 3);
    for &idx in &indices[1..] {
        w.push(idx as u32, 4);
    }
    w.finish()
}

/// Tile a single BC block across a `w x h` texture (`w`, `h` multiples of 4).
fn tile_bc_blocks(block: &[u8], w: u32, h: u32) -> (Vec<u8>, u32) {
    let bx = (w / 4).max(1) as usize;
    let by = (h / 4).max(1) as usize;
    let bsz = block.len();
    let mut out = Vec::with_capacity(bx * by * bsz);
    for _ in 0..(bx * by) {
        out.extend_from_slice(block);
    }
    (out, (bx * bsz) as u32)
}

// =============================================================================
// Shared Helper Functions
// =============================================================================

fn make_vp(w: u32, h: u32) -> D3D11Viewport {
    D3D11Viewport {
        top_left_x: 0.0,
        top_left_y: 0.0,
        width: w as f32,
        height: h as f32,
        min_depth: 0.0,
        max_depth: 1.0,
    }
}

fn create_default_buf(
    dev: &ComPtr,
    data: &[u8],
    bind_flags: u32,
    misc_flags: u32,
    stride: u32,
) -> Result<ComPtr, String> {
    let init = D3D11SubresourceData {
        p_sys_mem: data.as_ptr().cast(),
        sys_mem_pitch: 0,
        sys_mem_slice_pitch: 0,
    };
    d3d11_create_buffer(
        dev,
        &D3D11BufferDesc {
            byte_width: data.len() as u32,
            usage: D3D11_USAGE_DEFAULT,
            bind_flags,
            cpu_access_flags: 0,
            misc_flags,
            structure_byte_stride: stride,
        },
        Some(&init),
    )
}

/// Upload a 64x64 BC texture, sample it into a 64x64 RGBA8 RT with point sampling, and return pixels.
fn sample_bc_tex_to_rgba8(
    fx: &mut Dx11Fixture,
    format: u32,
    block_bytes: &[u8],
    scale: f32,
) -> Result<Vec<u8>, String> {
    const W: u32 = 64;
    const H: u32 = 64;
    let (data, row_pitch) = tile_bc_blocks(block_bytes, W, H);
    let init = [D3D11SubresourceData {
        p_sys_mem: data.as_ptr().cast(),
        sys_mem_pitch: row_pitch,
        sys_mem_slice_pitch: 0,
    }];
    let tex = d3d11_create_texture2d(
        &fx.dev,
        &D3D11Texture2DDesc {
            width: W,
            height: H,
            mip_levels: 1,
            array_size: 1,
            format,
            sample_desc: DxgiSampleDesc {
                count: 1,
                quality: 0,
            },
            usage: D3D11_USAGE_DEFAULT,
            bind_flags: D3D11_BIND_SHADER_RESOURCE,
            cpu_access_flags: 0,
            misc_flags: 0,
        },
        Some(&init),
    )?;
    let srv = d3d11_create_srv(&fx.dev, &tex, None)?;
    let (rt, rtv) = fx.create_rt_tex(W, H, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
    let samp = d3d11_create_sampler_state(&fx.dev, &D3D11SamplerDesc::default())?;
    let vs = fx.fs_vs()?;
    let ps = fx.get_ps("adv_sample_scale_ps", HLSL_SAMPLE_SCALE_PS, b"PSMain\0")?;
    let cb = fx.create_dyn_cb(16)?;
    let cb_data = [scale, 0.0f32, 0.0, 0.0];
    fx.write_dyn_buf(&cb, bytemuck::cast_slice(&cb_data))?;

    ctx_clear_rtv(&fx.ctx, &rtv, &[0.0, 0.0, 0.0, 1.0]);
    ctx_om_set_rtvs(&fx.ctx, &[&rtv], None);
    ctx_rs_set_viewport(&fx.ctx, &make_vp(W, H));
    ctx_rs_set_state(&fx.ctx, Some(&fx.rs_cull_none));
    ctx_ia_set_input_layout(&fx.ctx, None);
    ctx_ia_set_topology(&fx.ctx, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    ctx_vs_set_shader(&fx.ctx, Some(&vs));
    ctx_ps_set_shader(&fx.ctx, Some(&ps));
    ctx_ps_set_srvs(&fx.ctx, 0, &[Some(&srv)]);
    ctx_ps_set_samplers(&fx.ctx, 0, &[Some(&samp)]);
    ctx_ps_set_cbs(&fx.ctx, 0, &[Some(&cb)]);
    ctx_draw(&fx.ctx, 3, 0);

    fx.readback_tex2d(&rt, W, H, DXGI_FORMAT_R8G8B8A8_UNORM, 4)
}

fn verify_bc_4quad(px: &[u8], q: [[u8; 4]; 4], tol: u8, tag: &str) -> Result<(), String> {
    // Check block at (16, 16) -> TL=(16,16), TR=(18,16), BL=(16,18), BR=(18,18)
    assert_rgba_px(px, 64, 16, 16, q[0], tol, &format!("{tag}_q0"))?;
    assert_rgba_px(px, 64, 18, 16, q[1], tol, &format!("{tag}_q1"))?;
    assert_rgba_px(px, 64, 16, 18, q[2], tol, &format!("{tag}_q2"))?;
    assert_rgba_px(px, 64, 18, 18, q[3], tol, &format!("{tag}_q3"))?;
    // Also verify another distant block at (48, 48)
    assert_rgba_px(px, 64, 48, 48, q[0], tol, &format!("{tag}_far_q0"))?;
    assert_rgba_px(px, 64, 50, 50, q[3], tol, &format!("{tag}_far_q3"))?;
    Ok(())
}

// =============================================================================
// HLSL SM5 Shaders for Wave 2 Tests
// =============================================================================

const HLSL_SAMPLE_SCALE_PS: &str = r#"
Texture2D g_tex : register(t0);
SamplerState g_samp : register(s0);
cbuffer ScaleCB : register(b0) { float4 u_scale; };
struct VSOut { float4 pos : SV_Position; float2 uv : TEXCOORD0; };
float4 PSMain(VSOut inp) : SV_Target {
    float4 c = g_tex.Sample(g_samp, inp.uv);
    return float4(c.rgb * u_scale.x, c.a);
}
"#;

const HLSL_SAMPLE_LEVEL_PS: &str = r#"
Texture2D g_tex : register(t0);
SamplerState g_samp : register(s0);
cbuffer MipCB : register(b0) { float4 u_mip; };
struct VSOut { float4 pos : SV_Position; float2 uv : TEXCOORD0; };
float4 PSMain(VSOut inp) : SV_Target {
    return g_tex.SampleLevel(g_samp, inp.uv, u_mip.x);
}
"#;

const HLSL_SHADOW_CMP_PS: &str = r#"
Texture2D<float> g_shadow : register(t0);
SamplerComparisonState g_cmp : register(s0);
cbuffer ShadowCB : register(b0) { float4 u_z; };
struct VSOut { float4 pos : SV_Position; float2 uv : TEXCOORD0; };
float4 PSMain(VSOut inp) : SV_Target {
    float lit = g_shadow.SampleCmpLevelZero(g_cmp, inp.uv, u_z.x);
    return float4(lit, lit, lit, 1.0);
}
"#;

const HLSL_DEPTH_READ_PS: &str = r#"
Texture2D<float> g_depth : register(t0);
SamplerState g_samp : register(s0);
struct VSOut { float4 pos : SV_Position; float2 uv : TEXCOORD0; };
float4 PSMain(VSOut inp) : SV_Target {
    float d = g_depth.SampleLevel(g_samp, inp.uv, 0);
    return float4(d, d, d, 1.0);
}
"#;

const HLSL_TESS_TRI: &str = r#"
struct VSOut { float3 pos : POSITION; float3 col : COLOR0; };
VSOut VSMain(uint vid : SV_VertexID) {
    VSOut o;
    if (vid == 0) { o.pos = float3(-0.8, -0.8, 0.0); o.col = float3(1, 0, 0); }
    else if (vid == 1) { o.pos = float3(0.0, 0.8, 0.0); o.col = float3(0, 1, 0); }
    else { o.pos = float3(0.8, -0.8, 0.0); o.col = float3(0, 0, 1); }
    return o;
}
struct PatchConst {
    float edges[3] : SV_TessFactor;
    float inside   : SV_InsideTessFactor;
};
PatchConst HSPatch(InputPatch<VSOut, 3> patch, uint pid : SV_PrimitiveID) {
    PatchConst pc;
    pc.edges[0] = 4.0;
    pc.edges[1] = 4.0;
    pc.edges[2] = 4.0;
    pc.inside   = 4.0;
    return pc;
}
[domain("tri")]
[partitioning("integer")]
[outputtopology("triangle_cw")]
[outputcontrolpoints(3)]
[patchconstantfunc("HSPatch")]
VSOut HSMain(InputPatch<VSOut, 3> patch, uint i : SV_OutputControlPointID) {
    return patch[i];
}
struct DSOut { float4 pos : SV_Position; float4 col : COLOR0; };
[domain("tri")]
DSOut DSMain(PatchConst pc, float3 bary : SV_DomainLocation, const OutputPatch<VSOut, 3> patch) {
    DSOut o;
    float3 p = patch[0].pos * bary.x + patch[1].pos * bary.y + patch[2].pos * bary.z;
    // Displace interior vertices upward in Y proportional to barycentric product
    float disp = bary.x * bary.y * bary.z * 27.0;
    p.y += disp * 0.15;
    float3 c = patch[0].col * bary.x + patch[1].col * bary.y + patch[2].col * bary.z;
    // Boost green at displaced center so displacement is observable
    o.pos = float4(p, 1.0);
    o.col = float4(c.r, saturate(c.g + disp * 0.4), c.b, 1.0);
    return o;
}
float4 PSMain(DSOut inp) : SV_Target { return inp.col; }
"#;

const HLSL_TESS_QUAD: &str = r#"
struct VSOut { float2 pos : POSITION; };
VSOut VSMain(uint vid : SV_VertexID) {
    VSOut o;
    if (vid == 0) o.pos = float2(-1.0, 1.0);
    else if (vid == 1) o.pos = float2(1.0, 1.0);
    else if (vid == 2) o.pos = float2(-1.0, -1.0);
    else o.pos = float2(1.0, -1.0);
    return o;
}
VSOut VSMain2Patch(uint vid : SV_VertexID) {
    VSOut o;
    uint patch = vid / 4;
    uint c = vid & 3;
    float x0 = (patch == 0) ? -1.0 : 0.0;
    float x1 = (patch == 0) ?  0.0 : 1.0;
    if (c == 0) o.pos = float2(x0, 1.0);
    else if (c == 1) o.pos = float2(x1, 1.0);
    else if (c == 2) o.pos = float2(x0, -1.0);
    else o.pos = float2(x1, -1.0);
    return o;
}
struct PatchConst {
    float edges[4]  : SV_TessFactor;
    float inside[2] : SV_InsideTessFactor;
};
PatchConst HSPatchInt(InputPatch<VSOut, 4> patch) {
    PatchConst pc;
    pc.edges[0] = 4.0; pc.edges[1] = 4.0; pc.edges[2] = 4.0; pc.edges[3] = 4.0;
    pc.inside[0] = 4.0; pc.inside[1] = 4.0;
    return pc;
}
[domain("quad")]
[partitioning("integer")]
[outputtopology("triangle_cw")]
[outputcontrolpoints(4)]
[patchconstantfunc("HSPatchInt")]
VSOut HSMainInt(InputPatch<VSOut, 4> patch, uint i : SV_OutputControlPointID) {
    return patch[i];
}
PatchConst HSPatchFrac(InputPatch<VSOut, 4> patch) {
    PatchConst pc;
    pc.edges[0] = 3.5; pc.edges[1] = 3.5; pc.edges[2] = 3.5; pc.edges[3] = 3.5;
    pc.inside[0] = 3.5; pc.inside[1] = 3.5;
    return pc;
}
[domain("quad")]
[partitioning("fractional_even")]
[outputtopology("triangle_cw")]
[outputcontrolpoints(4)]
[patchconstantfunc("HSPatchFrac")]
VSOut HSMainFrac(InputPatch<VSOut, 4> patch, uint i : SV_OutputControlPointID) {
    return patch[i];
}
struct DSOut { float4 pos : SV_Position; float4 col : COLOR0; };
[domain("quad")]
DSOut DSMain(PatchConst pc, float2 uv : SV_DomainLocation, const OutputPatch<VSOut, 4> patch) {
    float2 top = lerp(patch[0].pos, patch[1].pos, uv.x);
    float2 bot = lerp(patch[2].pos, patch[3].pos, uv.x);
    float2 p = lerp(top, bot, uv.y);
    DSOut o;
    o.pos = float4(p, 0.0, 1.0);
    o.col = float4(uv.x, uv.y, 0.5, 1.0);
    return o;
}
[maxvertexcount(3)]
void GSMain(triangle DSOut inp[3], inout TriangleStream<DSOut> stream) {
    // Override DS col.b (0.5) based on tessellated triangle centroid X to prove VS->HS->DS->GS->PS.
    float cx = (inp[0].pos.x + inp[1].pos.x + inp[2].pos.x) * (1.0 / 3.0);
    float b = (cx > 0.0) ? 1.0 : 0.25;
    [unroll]
    for (int i = 0; i < 3; ++i) {
        DSOut o = inp[i];
        o.col.b = b;
        stream.Append(o);
    }
    stream.RestartStrip();
}
float4 PSMain(DSOut inp) : SV_Target { return inp.col; }
"#;

const HLSL_SO_VS_DRAW_AUTO: &str = r#"
struct SOOut {
    float4 pos : POSITION;
    float4 col : COLOR0;
};
SOOut VSMain(uint vid : SV_VertexID) {
    SOOut o;
    if (vid == 0) { o.pos = float4(-1.0, -1.0, 0.0, 1.0); o.col = float4(0.2, 0.8, 0.4, 1.0); }
    else if (vid == 1) { o.pos = float4(-1.0, 3.0, 0.0, 1.0); o.col = float4(0.2, 0.8, 0.4, 1.0); }
    else { o.pos = float4(3.0, -1.0, 0.0, 1.0); o.col = float4(0.2, 0.8, 0.4, 1.0); }
    return o;
}
SOOut VSMainMulti(uint vid : SV_VertexID) {
    SOOut o;
    if (vid == 0) { o.pos = float4(-1.0, -1.0, 0.0, 1.0); o.col = float4(0.3, 0.85, 0.45, 1.0); }
    else if (vid == 1) { o.pos = float4(-1.0, 3.0, 0.0, 1.0); o.col = float4(0.3, 0.85, 0.45, 1.0); }
    else { o.pos = float4(3.0, -1.0, 0.0, 1.0); o.col = float4(0.3, 0.85, 0.45, 1.0); }
    return o;
}
struct DrawOut {
    float4 pos : SV_Position;
    float4 col : COLOR0;
};
DrawOut VSDraw(float4 pos : POSITION, float4 col : COLOR0) {
    DrawOut o;
    o.pos = pos;
    o.col = col;
    return o;
}
float4 PSDraw(DrawOut inp) : SV_Target { return inp.col; }
"#;

const HLSL_SO_GS_EXPAND: &str = r#"
struct VSOut { float4 pos : POSITION; };
struct GSOut { float4 pos : POSITION; float4 col : COLOR0; };
VSOut VSMain(uint vid : SV_VertexID) {
    VSOut o;
    o.pos = float4((float)vid, 0.0, 0.0, 1.0);
    return o;
}
[maxvertexcount(6)]
void GSMain(point VSOut inp[1], inout TriangleStream<GSOut> stream) {
    float id = inp[0].pos.x;
    float x0 = (id < 0.5) ? -1.0 : 0.0;
    float x1 = (id < 0.5) ?  0.0 : 1.0;
    float4 col = (id < 0.5) ? float4(1.0, 0.2, 0.2, 1.0) : float4(0.2, 0.4, 1.0, 1.0);
    float2 pts[6] = {
        float2(x0, -1.0), float2(x0, 1.0), float2(x1, 1.0),
        float2(x0, -1.0), float2(x1, 1.0), float2(x1, -1.0)
    };
    [unroll]
    for (int i = 0; i < 6; ++i) {
        GSOut o;
        o.pos = float4(pts[i], 0.0, 1.0);
        o.col = col;
        stream.Append(o);
        if (i == 2) stream.RestartStrip();
    }
    stream.RestartStrip();
}
"#;

const HLSL_APPEND_CS: &str = r#"
AppendStructuredBuffer<float4> g_append : register(u0);
[numthreads(1, 1, 1)]
void CSMain(uint3 tid : SV_DispatchThreadID) {
    g_append.Append(float4(1.0, 0.0, 0.0, 1.0));
    g_append.Append(float4(0.0, 1.0, 0.0, 1.0));
    g_append.Append(float4(0.0, 0.0, 1.0, 1.0));
}
"#;

const HLSL_INDIRECT_STRIPS: &str = r#"
StructuredBuffer<float4> g_colors : register(t0);
struct VSOut { float4 pos : SV_Position; float4 col : COLOR0; };
VSOut VSMain(uint vid : SV_VertexID, uint iid : SV_InstanceID) {
    float x0 = -1.0 + (float)iid * 0.5;
    float x1 = x0 + 0.5;
    float2 pts[6] = {
        float2(x0, -1.0), float2(x0, 1.0), float2(x1, 1.0),
        float2(x0, -1.0), float2(x1, 1.0), float2(x1, -1.0)
    };
    VSOut o;
    o.pos = float4(pts[vid], 0.0, 1.0);
    o.col = g_colors[iid];
    return o;
}
float4 PSMain(VSOut inp) : SV_Target { return inp.col; }
"#;

const HLSL_CS_256: &str = r#"
RWStructuredBuffer<uint> g_buf : register(u0);
[numthreads(8, 4, 1)]
void CSMain(uint3 tid : SV_DispatchThreadID) {
    uint idx = tid.y * 32 + tid.x;
    g_buf[idx] = idx + 1;
}
"#;

const HLSL_GBUFFER_PASS: &str = r#"
struct VSOut { float4 pos : SV_Position; float2 uv : TEXCOORD0; };
struct GBufOut {
    float4 albedo : SV_Target0;
    float4 normal : SV_Target1;
};
GBufOut PSMain(VSOut inp) {
    GBufOut o;
    if (inp.uv.x < 0.5) {
        o.albedo = float4(0.8, 0.4, 0.2, 1.0);
        // Normal facing light (0, 0, 1)
        o.normal = float4(0.0, 0.0, 1.0, 1.0);
    } else {
        o.albedo = float4(0.2, 0.8, 0.6, 1.0);
        // Normal perpendicular/angled (0.866, 0, 0.5) -> NdotL = 0.5
        o.normal = float4(0.8660254, 0.0, 0.5, 1.0);
    }
    return o;
}
"#;

const HLSL_DEFERRED_LIGHT_PS: &str = r#"
Texture2D g_albedo : register(t0);
Texture2D g_normal : register(t1);
Texture2D<float> g_depth : register(t2);
SamplerState g_samp : register(s0);
struct VSOut { float4 pos : SV_Position; float2 uv : TEXCOORD0; };
float4 PSMain(VSOut inp) : SV_Target {
    float d = g_depth.SampleLevel(g_samp, inp.uv, 0);
    if (d >= 0.999) return float4(0.0, 0.0, 0.0, 1.0);
    float3 alb = g_albedo.Sample(g_samp, inp.uv).rgb;
    float3 nrm = normalize(g_normal.Sample(g_samp, inp.uv).xyz);
    float ndotl = saturate(dot(nrm, float3(0.0, 0.0, 1.0)));
    // HDR light intensity = 2.0
    return float4(alb * ndotl * 2.0, 1.0);
}
"#;

const HLSL_TONEMAP_PS: &str = r#"
Texture2D g_hdr : register(t0);
SamplerState g_samp : register(s0);
struct VSOut { float4 pos : SV_Position; float2 uv : TEXCOORD0; };
float4 PSMain(VSOut inp) : SV_Target {
    float3 hdr = g_hdr.Sample(g_samp, inp.uv).rgb;
    // Simple Reinhard tone mapping: c / (1 + c)
    float3 ldr = hdr / (1.0 + hdr);
    return float4(ldr, 1.0);
}
"#;

const HLSL_PS_RTV_AND_UAV: &str = r#"
RWStructuredBuffer<uint> g_uav : register(u1);
struct VSOut { float4 pos : SV_Position; float2 uv : TEXCOORD0; };
float4 PSMain(VSOut inp) : SV_Target0 {
    InterlockedAdd(g_uav[0], 1);
    if ((uint)inp.pos.x == 16 && (uint)inp.pos.y == 16) {
        g_uav[1] = 0xCAFEBABEu;
    }
    return float4(0.25, 0.75, 0.5, 1.0);
}
"#;

const HLSL_INDEXED_INST_VS: &str = r#"
struct VSIn { float2 pos : POSITION; };
struct VSOut { float4 pos : SV_Position; float4 col : COLOR0; };
VSOut VSMain(VSIn inp, uint iid : SV_InstanceID) {
    float2 off = float2((iid & 1) ? 0.5 : -0.5, (iid >= 2) ? -0.5 : 0.5);
    float4 cols[4] = {
        float4(1, 0, 0, 1),
        float4(0, 1, 0, 1),
        float4(0, 0, 1, 1),
        float4(1, 1, 0, 1)
    };
    VSOut o;
    o.pos = float4(inp.pos * 0.5 + off, 0.0, 1.0);
    o.col = cols[iid & 3];
    return o;
}
float4 PSMain(VSOut inp) : SV_Target { return inp.col; }
"#;

const HLSL_POS_COL_VB: &str = r#"
struct VSIn { float4 pos : POSITION; float4 col : COLOR0; };
struct VSOut { float4 pos : SV_Position; float4 col : COLOR0; };
VSOut VSMain(VSIn inp) {
    VSOut o;
    o.pos = inp.pos;
    o.col = inp.col;
    return o;
}
float4 PSMain(VSOut inp) : SV_Target { return inp.col; }
"#;

// =============================================================================
// Public Entry Point (Part 1: Tests 1..34, Part 2: Tests 35..68)
// =============================================================================

pub fn run_tests(
    fx: &mut Dx11Fixture,
    cfg: &SuiteConfig,
    wd: &WatchdogHandle,
    results: &mut Vec<TestResult>,
) {
    run_bc_and_shadow_tests(fx, cfg, wd, results);
    run_tess_so_cb1_stats_tests(fx, cfg, wd, results);
    run_extra_format_tests(fx, cfg, wd, results);
    run_shader_and_state_tests(fx, cfg, wd, results);
}

fn run_bc_and_shadow_tests(
    fx: &mut Dx11Fixture,
    cfg: &SuiteConfig,
    wd: &WatchdogHandle,
    results: &mut Vec<TestResult>,
) {
    // Shared BC1 endpoints: c0 = pure red (0xF800 = 255,0,0), c1 = pure green (0x07E0 = 0,255,0)
    let bc1_idx = quad_indices_4x4(0, 1, 2, 3);
    let bc1_blk = encode_bc1_block(0xF800, 0x07E0, bc1_idx);

    // 1. dx11_fmt_bc1_unorm
    run_fx(fx, "dx11_fmt_bc1_unorm", cfg, wd, results, |fx, _, _| {
        let px = sample_bc_tex_to_rgba8(fx, DXGI_FORMAT_BC1_UNORM, &bc1_blk, 1.0)?;
        verify_bc_4quad(
            &px,
            [
                [255, 0, 0, 255],
                [0, 255, 0, 255],
                [170, 85, 0, 255],
                [85, 170, 0, 255],
            ],
            6,
            "bc1_unorm",
        )?;
        Ok(TestMetrics {
            crc32: Some(crc32(&px)),
            notes: "BC1_UNORM 64x64 4-quadrant exact decode".into(),
            ..Default::default()
        })
    });

    // 2. dx11_fmt_bc1_unorm_srgb
    run_fx(
        fx,
        "dx11_fmt_bc1_unorm_srgb",
        cfg,
        wd,
        results,
        |fx, _, _| {
            let px = sample_bc_tex_to_rgba8(fx, DXGI_FORMAT_BC1_UNORM_SRGB, &bc1_blk, 1.0)?;
            // Mid-tone sRGB (170, 85, 0) linearizes to (~102, ~23, 0); NVIDIA 6-bit G interp within tol=10
            verify_bc_4quad(
                &px,
                [
                    [255, 0, 0, 255],
                    [0, 255, 0, 255],
                    [102, 23, 0, 255],
                    [23, 102, 0, 255],
                ],
                10,
                "bc1_srgb",
            )?;
            Ok(TestMetrics {
                crc32: Some(crc32(&px)),
                notes: "BC1_UNORM_SRGB 64x64 sRGB->linear decode".into(),
                ..Default::default()
            })
        },
    );

    // 3. dx11_fmt_bc2_unorm
    run_fx(fx, "dx11_fmt_bc2_unorm", cfg, wd, results, |fx, _, _| {
        let a4 = quad_indices_4x4(0xF, 0xA, 0x5, 0x2);
        let blk = encode_bc2_block(a4, 0xF800, 0x07E0, bc1_idx);
        let px = sample_bc_tex_to_rgba8(fx, DXGI_FORMAT_BC2_UNORM, &blk, 1.0)?;
        verify_bc_4quad(
            &px,
            [
                [255, 0, 0, 255],
                [0, 255, 0, 170],
                [170, 85, 0, 85],
                [85, 170, 0, 34],
            ],
            6,
            "bc2_unorm",
        )?;
        Ok(TestMetrics {
            crc32: Some(crc32(&px)),
            notes: "BC2_UNORM 64x64 explicit 4-bit alpha + color exact".into(),
            ..Default::default()
        })
    });

    // Shared BC3 interpolated alpha: a0=240, a1=30 (step=30 -> idx 0=240, 1=30, 2=210, 5=120)
    let bc3_a_idx = quad_indices_4x4(0, 1, 2, 5);
    let bc3_blk = encode_bc3_block(240, 30, bc3_a_idx, 0xF800, 0x07E0, bc1_idx);

    // 4. dx11_fmt_bc3_unorm
    run_fx(fx, "dx11_fmt_bc3_unorm", cfg, wd, results, |fx, _, _| {
        let px = sample_bc_tex_to_rgba8(fx, DXGI_FORMAT_BC3_UNORM, &bc3_blk, 1.0)?;
        verify_bc_4quad(
            &px,
            [
                [255, 0, 0, 240],
                [0, 255, 0, 30],
                [170, 85, 0, 210],
                [85, 170, 0, 120],
            ],
            6,
            "bc3_unorm",
        )?;
        Ok(TestMetrics {
            crc32: Some(crc32(&px)),
            notes: "BC3_UNORM 64x64 interpolated alpha + color exact".into(),
            ..Default::default()
        })
    });

    // 5. dx11_fmt_bc3_unorm_srgb
    run_fx(
        fx,
        "dx11_fmt_bc3_unorm_srgb",
        cfg,
        wd,
        results,
        |fx, _, _| {
            let px = sample_bc_tex_to_rgba8(fx, DXGI_FORMAT_BC3_UNORM_SRGB, &bc3_blk, 1.0)?;
            // RGB linearized, alpha remains linear!
            verify_bc_4quad(
                &px,
                [
                    [255, 0, 0, 240],
                    [0, 255, 0, 30],
                    [102, 23, 0, 210],
                    [23, 102, 0, 120],
                ],
                10,
                "bc3_srgb",
            )?;
            Ok(TestMetrics {
                crc32: Some(crc32(&px)),
                notes: "BC3_UNORM_SRGB 64x64 linear RGB + linear alpha verified".into(),
                ..Default::default()
            })
        },
    );

    // 6. dx11_fmt_bc4_unorm
    run_fx(fx, "dx11_fmt_bc4_unorm", cfg, wd, results, |fx, _, _| {
        let blk = encode_bc4_block(240, 30, bc3_a_idx);
        let px = sample_bc_tex_to_rgba8(fx, DXGI_FORMAT_BC4_UNORM, &blk, 1.0)?;
        verify_bc_4quad(
            &px,
            [
                [240, 0, 0, 255],
                [30, 0, 0, 255],
                [210, 0, 0, 255],
                [120, 0, 0, 255],
            ],
            3,
            "bc4_unorm",
        )?;
        Ok(TestMetrics {
            crc32: Some(crc32(&px)),
            notes: "BC4_UNORM 64x64 single-channel R exact".into(),
            ..Default::default()
        })
    });

    // 7. dx11_fmt_bc5_unorm
    run_fx(fx, "dx11_fmt_bc5_unorm", cfg, wd, results, |fx, _, _| {
        // G endpoints: 210, 70 -> step=20 -> idx 0=210, 1=70, 2=190, 5=130
        let g_idx = quad_indices_4x4(0, 1, 2, 5);
        let blk = encode_bc5_block(240, 30, bc3_a_idx, 210, 70, g_idx);
        let px = sample_bc_tex_to_rgba8(fx, DXGI_FORMAT_BC5_UNORM, &blk, 1.0)?;
        verify_bc_4quad(
            &px,
            [
                [240, 210, 0, 255],
                [30, 70, 0, 255],
                [210, 190, 0, 255],
                [120, 130, 0, 255],
            ],
            3,
            "bc5_unorm",
        )?;
        Ok(TestMetrics {
            crc32: Some(crc32(&px)),
            notes: "BC5_UNORM 64x64 dual-channel RG exact".into(),
            ..Default::default()
        })
    });

    // 8. dx11_fmt_bc6h_uf16
    run_fx(fx, "dx11_fmt_bc6h_uf16", cfg, wd, results, |fx, _, _| {
        // Mode 11: e0=(495->1.0, 0->0.0, 429->0.250), e1=(528->2.0 HDR!, 462->0.500, 0->0.0)
        // Anchor texel 0 has index 0 (<8). PS scales RGB by 0.5 -> HDR 2.0 becomes 1.0 (255)!
        let idx = quad_indices_4x4(0, 15, 0, 15);
        let blk = encode_bc6h_mode11([495, 0, 429], [528, 462, 0], idx);
        let px = sample_bc_tex_to_rgba8(fx, DXGI_FORMAT_BC6H_UF16, &blk, 0.5)?;
        verify_bc_4quad(
            &px,
            [
                [128, 0, 32, 255],
                [255, 64, 0, 255],
                [128, 0, 32, 255],
                [255, 64, 0, 255],
            ],
            4,
            "bc6h_uf16",
        )?;
        Ok(TestMetrics {
            crc32: Some(crc32(&px)),
            notes: "BC6H_UF16 Mode 11 HDR > 1.0 decode verified".into(),
            ..Default::default()
        })
    });

    // Shared BC7 Mode 6 block: e0=(254,0,0,254) p0=0, e1=(0,254,128,128) p1=0
    // idx 0 -> (254,0,0,254), idx 10 (w=43) -> (83,171,86,170),
    // idx 5 (w=21) -> (171,83,42,212), idx 15 (w=64) -> (0,254,128,128)
    let bc7_idx = quad_indices_4x4(0, 10, 5, 15);
    let bc7_blk = encode_bc7_mode6([254, 0, 0, 254], [0, 254, 128, 128], 0, 0, bc7_idx);

    // 9. dx11_fmt_bc7_unorm
    run_fx(fx, "dx11_fmt_bc7_unorm", cfg, wd, results, |fx, _, _| {
        let px = sample_bc_tex_to_rgba8(fx, DXGI_FORMAT_BC7_UNORM, &bc7_blk, 1.0)?;
        verify_bc_4quad(
            &px,
            [
                [254, 0, 0, 254],
                [83, 171, 86, 170],
                [171, 83, 42, 212],
                [0, 254, 128, 128],
            ],
            3,
            "bc7_unorm",
        )?;
        Ok(TestMetrics {
            crc32: Some(crc32(&px)),
            notes: "BC7_UNORM Mode 6 RGBA exact decode".into(),
            ..Default::default()
        })
    });

    // 10. dx11_fmt_bc7_unorm_srgb
    run_fx(
        fx,
        "dx11_fmt_bc7_unorm_srgb",
        cfg,
        wd,
        results,
        |fx, _, _| {
            let px = sample_bc_tex_to_rgba8(fx, DXGI_FORMAT_BC7_UNORM_SRGB, &bc7_blk, 1.0)?;
            // sRGB linearizations: 254->253, 171->104, 128->55, 86->24, 83->22, 42->6; alpha linear!
            verify_bc_4quad(
                &px,
                [
                    [253, 0, 0, 254],
                    [22, 104, 24, 170],
                    [104, 22, 6, 212],
                    [0, 253, 55, 128],
                ],
                5,
                "bc7_srgb",
            )?;
            Ok(TestMetrics {
                crc32: Some(crc32(&px)),
                notes: "BC7_UNORM_SRGB Mode 6 sRGB RGB + linear alpha verified".into(),
                ..Default::default()
            })
        },
    );

    // 11. dx11_fmt_bc3_mipchain_4lvl
    run_fx(
        fx,
        "dx11_fmt_bc3_mipchain_4lvl",
        cfg,
        wd,
        results,
        |fx, _, _| {
            let mip_colors: [(u16, u8, [u8; 4]); 4] = [
                (0xF800, 240, [255, 0, 0, 240]),   // mip 0 (64x64): red, a=240
                (0x07E0, 180, [0, 255, 0, 180]),   // mip 1 (32x32): green, a=180
                (0x001F, 120, [0, 0, 255, 120]),   // mip 2 (16x16): blue, a=120
                (0xFFE0, 60, [255, 255, 0, 60]),   // mip 3 (8x8): yellow, a=60
            ];
            let mut mip_bufs: Vec<Vec<u8>> = Vec::with_capacity(4);
            let mut pitches: Vec<u32> = Vec::with_capacity(4);
            for (lvl, &(c565, alpha, _)) in mip_colors.iter().enumerate() {
                let sz = 64u32 >> lvl;
                let blk = encode_bc3_block(alpha, 0, [0; 16], c565, 0, [0; 16]);
                let (buf, pitch) = tile_bc_blocks(&blk, sz, sz);
                mip_bufs.push(buf);
                pitches.push(pitch);
            }
            let init: Vec<D3D11SubresourceData> = mip_bufs
                .iter()
                .zip(pitches.iter())
                .map(|(b, &p)| D3D11SubresourceData {
                    p_sys_mem: b.as_ptr().cast(),
                    sys_mem_pitch: p,
                    sys_mem_slice_pitch: 0,
                })
                .collect();
            let tex = d3d11_create_texture2d(
                &fx.dev,
                &D3D11Texture2DDesc {
                    width: 64,
                    height: 64,
                    mip_levels: 4,
                    array_size: 1,
                    format: DXGI_FORMAT_BC3_UNORM,
                    sample_desc: DxgiSampleDesc {
                        count: 1,
                        quality: 0,
                    },
                    usage: D3D11_USAGE_DEFAULT,
                    bind_flags: D3D11_BIND_SHADER_RESOURCE,
                    cpu_access_flags: 0,
                    misc_flags: 0,
                },
                Some(&init),
            )?;
            let srv = d3d11_create_srv(&fx.dev, &tex, None)?;
            let (rt, rtv) = fx.create_rt_tex(16, 16, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
            let samp = d3d11_create_sampler_state(&fx.dev, &D3D11SamplerDesc::default())?;
            let vs = fx.fs_vs()?;
            let ps = fx.get_ps("adv_sample_lvl_ps", HLSL_SAMPLE_LEVEL_PS, b"PSMain\0")?;
            let cb = fx.create_dyn_cb(16)?;

            let mut last_crc = 0u32;
            for (lvl, &(_, _, exp)) in mip_colors.iter().enumerate() {
                let cb_data = [lvl as f32, 0.0, 0.0, 0.0];
                fx.write_dyn_buf(&cb, bytemuck::cast_slice(&cb_data))?;
                ctx_om_set_rtvs(&fx.ctx, &[&rtv], None);
                ctx_rs_set_viewport(&fx.ctx, &make_vp(16, 16));
                ctx_rs_set_state(&fx.ctx, Some(&fx.rs_cull_none));
                ctx_ia_set_input_layout(&fx.ctx, None);
                ctx_ia_set_topology(&fx.ctx, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
                ctx_vs_set_shader(&fx.ctx, Some(&vs));
                ctx_ps_set_shader(&fx.ctx, Some(&ps));
                ctx_ps_set_srvs(&fx.ctx, 0, &[Some(&srv)]);
                ctx_ps_set_samplers(&fx.ctx, 0, &[Some(&samp)]);
                ctx_ps_set_cbs(&fx.ctx, 0, &[Some(&cb)]);
                ctx_draw(&fx.ctx, 3, 0);
                let px = fx.readback_tex2d(&rt, 16, 16, DXGI_FORMAT_R8G8B8A8_UNORM, 4)?;
                assert_rgba_px(&px, 16, 8, 8, exp, 3, &format!("bc3_mip{lvl}"))?;
                last_crc ^= crc32(&px);
            }
            Ok(TestMetrics {
                crc32: Some(last_crc),
                notes: "BC3_UNORM 4-level mipchain (64..8) exact".into(),
                ..Default::default()
            })
        },
    );

    // 12. dx11_fmt_bc7_copy_subresource_rect
    run_fx(
        fx,
        "dx11_fmt_bc7_copy_subresource_rect",
        cfg,
        wd,
        results,
        |fx, _, _| {
            let red_blk = encode_bc7_mode6([254, 0, 0, 254], [254, 0, 0, 254], 0, 0, [0; 16]);
            let grn_blk = encode_bc7_mode6([0, 254, 0, 254], [0, 254, 0, 254], 0, 0, [0; 16]);
            let (dst_data, dst_pitch) = tile_bc_blocks(&red_blk, 64, 64);
            let (src_data, src_pitch) = tile_bc_blocks(&grn_blk, 16, 16);

            let dst_tex = d3d11_create_texture2d(
                &fx.dev,
                &D3D11Texture2DDesc {
                    width: 64,
                    height: 64,
                    mip_levels: 1,
                    array_size: 1,
                    format: DXGI_FORMAT_BC7_UNORM,
                    sample_desc: DxgiSampleDesc {
                        count: 1,
                        quality: 0,
                    },
                    usage: D3D11_USAGE_DEFAULT,
                    bind_flags: D3D11_BIND_SHADER_RESOURCE,
                    cpu_access_flags: 0,
                    misc_flags: 0,
                },
                Some(&[D3D11SubresourceData {
                    p_sys_mem: dst_data.as_ptr().cast(),
                    sys_mem_pitch: dst_pitch,
                    sys_mem_slice_pitch: 0,
                }]),
            )?;
            let src_tex = d3d11_create_texture2d(
                &fx.dev,
                &D3D11Texture2DDesc {
                    width: 16,
                    height: 16,
                    mip_levels: 1,
                    array_size: 1,
                    format: DXGI_FORMAT_BC7_UNORM,
                    sample_desc: DxgiSampleDesc {
                        count: 1,
                        quality: 0,
                    },
                    usage: D3D11_USAGE_DEFAULT,
                    bind_flags: D3D11_BIND_SHADER_RESOURCE,
                    cpu_access_flags: 0,
                    misc_flags: 0,
                },
                Some(&[D3D11SubresourceData {
                    p_sys_mem: src_data.as_ptr().cast(),
                    sys_mem_pitch: src_pitch,
                    sys_mem_slice_pitch: 0,
                }]),
            )?;

            ctx_copy_subresource_region(&fx.ctx, &dst_tex, 0, 16, 16, 0, &src_tex, 0, None);

            let srv = d3d11_create_srv(&fx.dev, &dst_tex, None)?;
            let (rt, rtv) = fx.create_rt_tex(64, 64, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
            let samp = d3d11_create_sampler_state(&fx.dev, &D3D11SamplerDesc::default())?;
            let vs = fx.fs_vs()?;
            let ps = fx.get_ps("adv_sample_scale_ps", HLSL_SAMPLE_SCALE_PS, b"PSMain\0")?;
            let cb = fx.create_dyn_cb(16)?;
            fx.write_dyn_buf(&cb, bytemuck::cast_slice(&[1.0f32, 0.0, 0.0, 0.0]))?;

            ctx_om_set_rtvs(&fx.ctx, &[&rtv], None);
            ctx_rs_set_viewport(&fx.ctx, &make_vp(64, 64));
            ctx_rs_set_state(&fx.ctx, Some(&fx.rs_cull_none));
            ctx_ia_set_input_layout(&fx.ctx, None);
            ctx_ia_set_topology(&fx.ctx, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
            ctx_vs_set_shader(&fx.ctx, Some(&vs));
            ctx_ps_set_shader(&fx.ctx, Some(&ps));
            ctx_ps_set_srvs(&fx.ctx, 0, &[Some(&srv)]);
            ctx_ps_set_samplers(&fx.ctx, 0, &[Some(&samp)]);
            ctx_ps_set_cbs(&fx.ctx, 0, &[Some(&cb)]);
            ctx_draw(&fx.ctx, 3, 0);

            let px = fx.readback_tex2d(&rt, 64, 64, DXGI_FORMAT_R8G8B8A8_UNORM, 4)?;
            assert_rgba_px(&px, 64, 8, 8, [254, 0, 0, 254], 3, "bc7_outside_tl")?;
            assert_rgba_px(&px, 64, 24, 24, [0, 254, 0, 254], 3, "bc7_patch_center")?;
            assert_rgba_px(&px, 64, 40, 40, [254, 0, 0, 254], 3, "bc7_outside_br")?;
            Ok(TestMetrics {
                crc32: Some(crc32(&px)),
                notes: "BC7 16x16 CopySubresourceRegion at (16,16) verified".into(),
                ..Default::default()
            })
        },
    );

    // 13 & 14: Typeless depth-as-SRV shadow maps (R32_TYPELESS and R24G8_TYPELESS)
    for &(name, tex_fmt, dsv_fmt, srv_fmt) in &[
        (
            "dx11_pipe_shadow_r32_typeless_pcf",
            DXGI_FORMAT_R32_TYPELESS,
            DXGI_FORMAT_D32_FLOAT,
            DXGI_FORMAT_R32_FLOAT,
        ),
        (
            "dx11_pipe_shadow_r24g8_typeless_pcf",
            DXGI_FORMAT_R24G8_TYPELESS,
            DXGI_FORMAT_D24_UNORM_S8_UINT,
            DXGI_FORMAT_R24_UNORM_X8_TYPELESS,
        ),
    ] {
        run_fx(fx, name, cfg, wd, results, |fx, _, _| {
            const SZ: u32 = 64;
            let depth_tex = d3d11_create_texture2d(
                &fx.dev,
                &D3D11Texture2DDesc {
                    width: SZ,
                    height: SZ,
                    mip_levels: 1,
                    array_size: 1,
                    format: tex_fmt,
                    sample_desc: DxgiSampleDesc {
                        count: 1,
                        quality: 0,
                    },
                    usage: D3D11_USAGE_DEFAULT,
                    bind_flags: D3D11_BIND_DEPTH_STENCIL | D3D11_BIND_SHADER_RESOURCE,
                    cpu_access_flags: 0,
                    misc_flags: 0,
                },
                None,
            )?;
            let dsv = d3d11_create_dsv(
                &fx.dev,
                &depth_tex,
                Some(&D3D11DsvDesc {
                    format: dsv_fmt,
                    view_dimension: D3D11_DSV_DIMENSION_TEXTURE2D,
                    flags: 0,
                    u: [0, 0, 0],
                }),
            )?;
            let srv = d3d11_create_srv(
                &fx.dev,
                &depth_tex,
                Some(&D3D11SrvDesc {
                    format: srv_fmt,
                    view_dimension: D3D11_SRV_DIMENSION_TEXTURE2D,
                    u: [0, 1, 0, 0],
                }),
            )?;

            // Pass 1: Render left-half occluder at z=0.4 into shadow map
            let rect_vs = fx.get_vs("adv_rect_vs", HLSL_RECT_VS, b"VSMain\0")?;
            let cb_occ = fx.create_dyn_cb(48)?;
            let occ_data: [f32; 12] = [
                -1.0, -1.0, 0.0, 1.0, // left half
                1.0, 1.0, 1.0, 1.0, // color (unused)
                0.4, 0.0, 0.0, 0.0, // z = 0.4
            ];
            fx.write_dyn_buf(&cb_occ, bytemuck::cast_slice(&occ_data))?;
            let dss = d3d11_create_depth_stencil_state(&fx.dev, &D3D11DepthStencilDesc::default())?;

            ctx_clear_dsv(&fx.ctx, &dsv, D3D11_CLEAR_DEPTH, 1.0, 0);
            ctx_om_set_rtvs(&fx.ctx, &[], Some(&dsv));
            ctx_om_set_depth_stencil_state(&fx.ctx, Some(&dss), 0);
            ctx_rs_set_viewport(&fx.ctx, &make_vp(SZ, SZ));
            ctx_rs_set_state(&fx.ctx, Some(&fx.rs_cull_none));
            ctx_ia_set_input_layout(&fx.ctx, None);
            ctx_ia_set_topology(&fx.ctx, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
            ctx_vs_set_shader(&fx.ctx, Some(&rect_vs));
            ctx_ps_set_shader(&fx.ctx, None);
            ctx_vs_set_cbs(&fx.ctx, 0, &[Some(&cb_occ)]);
            ctx_draw(&fx.ctx, 6, 0);

            // Unbind DSV before binding depth texture as SRV
            ctx_om_set_rtvs(&fx.ctx, &[], None);

            // Pass 2: Sample shadow map with PCF comparison sampler at receiver z=0.6
            let (rt, rtv) = fx.create_rt_tex(SZ, SZ, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
            let cmp_samp = d3d11_create_sampler_state(
                &fx.dev,
                &D3D11SamplerDesc {
                    filter: D3D11_FILTER_COMPARISON_MIN_MAG_LINEAR_MIP_POINT,
                    address_u: D3D11_TEXTURE_ADDRESS_CLAMP,
                    address_v: D3D11_TEXTURE_ADDRESS_CLAMP,
                    address_w: D3D11_TEXTURE_ADDRESS_CLAMP,
                    comparison_func: D3D11_COMPARISON_LESS_EQUAL,
                    ..Default::default()
                },
            )?;
            let fs_vs = fx.fs_vs()?;
            let sh_ps = fx.get_ps("adv_shadow_cmp_ps", HLSL_SHADOW_CMP_PS, b"PSMain\0")?;
            let cb_z = fx.create_dyn_cb(16)?;
            fx.write_dyn_buf(&cb_z, bytemuck::cast_slice(&[0.6f32, 0.0, 0.0, 0.0]))?;

            ctx_clear_rtv(&fx.ctx, &rtv, &[0.5, 0.0, 0.5, 1.0]);
            ctx_om_set_rtvs(&fx.ctx, &[&rtv], None);
            ctx_om_set_depth_stencil_state(&fx.ctx, None, 0);
            ctx_rs_set_viewport(&fx.ctx, &make_vp(SZ, SZ));
            ctx_vs_set_shader(&fx.ctx, Some(&fs_vs));
            ctx_ps_set_shader(&fx.ctx, Some(&sh_ps));
            ctx_ps_set_srvs(&fx.ctx, 0, &[Some(&srv)]);
            ctx_ps_set_samplers(&fx.ctx, 0, &[Some(&cmp_samp)]);
            ctx_ps_set_cbs(&fx.ctx, 0, &[Some(&cb_z)]);
            ctx_draw(&fx.ctx, 3, 0);

            let px = fx.readback_tex2d(&rt, SZ, SZ, DXGI_FORMAT_R8G8B8A8_UNORM, 4)?;
            assert_rgba_px(&px, SZ, 16, 32, [0, 0, 0, 255], 2, "shadowed_left")?;
            assert_rgba_px(&px, SZ, 48, 32, [255, 255, 255, 255], 2, "lit_right")?;
            Ok(TestMetrics {
                crc32: Some(crc32(&px)),
                notes: format!("{name}: PCF SampleCmpLevelZero shadowed=0 lit=255"),
                ..Default::default()
            })
        });
    }

    // 15. dx11_pipe_shadow_reverse_z
    run_fx(
        fx,
        "dx11_pipe_shadow_reverse_z",
        cfg,
        wd,
        results,
        |fx, _, _| {
            const SZ: u32 = 64;
            let (rt, rtv) = fx.create_rt_tex(SZ, SZ, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
            let dtex = d3d11_create_texture2d(
                &fx.dev,
                &D3D11Texture2DDesc {
                    width: SZ,
                    height: SZ,
                    mip_levels: 1,
                    array_size: 1,
                    format: DXGI_FORMAT_D32_FLOAT,
                    sample_desc: DxgiSampleDesc {
                        count: 1,
                        quality: 0,
                    },
                    usage: D3D11_USAGE_DEFAULT,
                    bind_flags: D3D11_BIND_DEPTH_STENCIL,
                    cpu_access_flags: 0,
                    misc_flags: 0,
                },
                None,
            )?;
            let dsv = d3d11_create_dsv(&fx.dev, &dtex, None)?;
            let dss = d3d11_create_depth_stencil_state(
                &fx.dev,
                &D3D11DepthStencilDesc {
                    depth_enable: 1,
                    depth_write_mask: D3D11_DEPTH_WRITE_MASK_ALL,
                    depth_func: D3D11_COMPARISON_GREATER_EQUAL,
                    ..Default::default()
                },
            )?;
            ctx_clear_rtv(&fx.ctx, &rtv, &[0.0, 0.0, 0.0, 1.0]);
            ctx_clear_dsv(&fx.ctx, &dsv, D3D11_CLEAR_DEPTH, 0.0, 0);
            ctx_om_set_depth_stencil_state(&fx.ctx, Some(&dss), 0);

            // Far z=0.2 (red), then Near z=0.8 (green) overwrites, then Farther z=0.1 (blue) rejected!
            fx.draw_solid_fullscreen(&rtv, SZ, SZ, [1.0, 0.0, 0.0, 1.0], Some(&dsv), 0.2)?;
            fx.draw_solid_fullscreen(&rtv, SZ, SZ, [0.0, 1.0, 0.0, 1.0], Some(&dsv), 0.8)?;
            fx.draw_solid_fullscreen(&rtv, SZ, SZ, [0.0, 0.0, 1.0, 1.0], Some(&dsv), 0.1)?;

            let px = fx.readback_tex2d(&rt, SZ, SZ, DXGI_FORMAT_R8G8B8A8_UNORM, 4)?;
            assert_rgba_px(&px, SZ, 32, 32, [0, 255, 0, 255], 2, "reverse_z_winner")?;
            Ok(TestMetrics {
                crc32: Some(crc32(&px)),
                notes: "Reverse-Z (clear 0.0, GREATER_EQUAL) z=0.8 beat z=0.2 and rejected z=0.1"
                    .into(),
                ..Default::default()
            })
        },
    );

    // 16. dx11_pipe_shadow_readonly_dsv_srv
    run_fx(
        fx,
        "dx11_pipe_shadow_readonly_dsv_srv",
        cfg,
        wd,
        results,
        |fx, _, _| {
            const SZ: u32 = 64;
            let dtex = d3d11_create_texture2d(
                &fx.dev,
                &D3D11Texture2DDesc {
                    width: SZ,
                    height: SZ,
                    mip_levels: 1,
                    array_size: 1,
                    format: DXGI_FORMAT_R32_TYPELESS,
                    sample_desc: DxgiSampleDesc {
                        count: 1,
                        quality: 0,
                    },
                    usage: D3D11_USAGE_DEFAULT,
                    bind_flags: D3D11_BIND_DEPTH_STENCIL | D3D11_BIND_SHADER_RESOURCE,
                    cpu_access_flags: 0,
                    misc_flags: 0,
                },
                None,
            )?;
            let dsv_rw = d3d11_create_dsv(
                &fx.dev,
                &dtex,
                Some(&D3D11DsvDesc {
                    format: DXGI_FORMAT_D32_FLOAT,
                    view_dimension: D3D11_DSV_DIMENSION_TEXTURE2D,
                    flags: 0,
                    u: [0, 0, 0],
                }),
            )?;
            let dsv_ro = d3d11_create_dsv(
                &fx.dev,
                &dtex,
                Some(&D3D11DsvDesc {
                    format: DXGI_FORMAT_D32_FLOAT,
                    view_dimension: D3D11_DSV_DIMENSION_TEXTURE2D,
                    flags: D3D11_DSV_READ_ONLY_DEPTH,
                    u: [0, 0, 0],
                }),
            )?;
            let srv = d3d11_create_srv(
                &fx.dev,
                &dtex,
                Some(&D3D11SrvDesc {
                    format: DXGI_FORMAT_R32_FLOAT,
                    view_dimension: D3D11_SRV_DIMENSION_TEXTURE2D,
                    u: [0, 1, 0, 0],
                }),
            )?;

            // Pass 1: write left-half depth = 0.4
            let rect_vs = fx.get_vs("adv_rect_vs", HLSL_RECT_VS, b"VSMain\0")?;
            let cb_occ = fx.create_dyn_cb(48)?;
            let occ_data: [f32; 12] = [-1.0, -1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.4, 0.0, 0.0, 0.0];
            fx.write_dyn_buf(&cb_occ, bytemuck::cast_slice(&occ_data))?;
            let dss_rw =
                d3d11_create_depth_stencil_state(&fx.dev, &D3D11DepthStencilDesc::default())?;
            ctx_clear_dsv(&fx.ctx, &dsv_rw, D3D11_CLEAR_DEPTH, 1.0, 0);
            ctx_om_set_rtvs(&fx.ctx, &[], Some(&dsv_rw));
            ctx_om_set_depth_stencil_state(&fx.ctx, Some(&dss_rw), 0);
            ctx_rs_set_viewport(&fx.ctx, &make_vp(SZ, SZ));
            ctx_rs_set_state(&fx.ctx, Some(&fx.rs_cull_none));
            ctx_ia_set_input_layout(&fx.ctx, None);
            ctx_ia_set_topology(&fx.ctx, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
            ctx_vs_set_shader(&fx.ctx, Some(&rect_vs));
            ctx_ps_set_shader(&fx.ctx, None);
            ctx_vs_set_cbs(&fx.ctx, 0, &[Some(&cb_occ)]);
            ctx_draw(&fx.ctx, 6, 0);

            // Pass 2: bind READ_ONLY DSV + Depth SRV simultaneously!
            let (rt, rtv) = fx.create_rt_tex(SZ, SZ, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
            let dss_ro = d3d11_create_depth_stencil_state(
                &fx.dev,
                &D3D11DepthStencilDesc {
                    depth_enable: 1,
                    depth_write_mask: D3D11_DEPTH_WRITE_MASK_ZERO,
                    depth_func: D3D11_COMPARISON_LESS,
                    ..Default::default()
                },
            )?;
            let samp = d3d11_create_sampler_state(&fx.dev, &D3D11SamplerDesc::default())?;
            let fs_z_vs = fx.get_vs("fs_z_vs", HLSL_FS_Z_VS, b"VSMain\0")?;
            let depth_ps = fx.get_ps("adv_depth_read_ps", HLSL_DEPTH_READ_PS, b"PSMain\0")?;
            let cb_z = fx.create_dyn_cb(32)?;

            ctx_clear_rtv(&fx.ctx, &rtv, &[1.0, 0.0, 0.0, 1.0]);
            ctx_om_set_rtvs(&fx.ctx, &[&rtv], Some(&dsv_ro));
            ctx_om_set_depth_stencil_state(&fx.ctx, Some(&dss_ro), 0);
            ctx_rs_set_viewport(&fx.ctx, &make_vp(SZ, SZ));
            ctx_vs_set_shader(&fx.ctx, Some(&fs_z_vs));
            ctx_ps_set_shader(&fx.ctx, Some(&depth_ps));
            ctx_ps_set_srvs(&fx.ctx, 0, &[Some(&srv)]);
            ctx_ps_set_samplers(&fx.ctx, 0, &[Some(&samp)]);

            // Draw at z=0.5: fails on left (0.5 >= 0.4 -> keeps red), passes on right (reads depth 1.0 -> white)
            let z5: [f32; 8] = [0.0, 0.0, 0.0, 1.0, 0.5, 0.0, 0.0, 0.0];
            fx.write_dyn_buf(&cb_z, bytemuck::cast_slice(&z5))?;
            ctx_vs_set_cbs(&fx.ctx, 0, &[Some(&cb_z)]);
            ctx_draw(&fx.ctx, 3, 0);

            // Draw top-left rect at z=0.2: passes depth test (0.2 < 0.4) AND reads depth SRV=0.4 (~102)!
            let top_left: [f32; 12] = [-1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.2, 0.0, 0.0, 0.0];
            fx.write_dyn_buf(&cb_occ, bytemuck::cast_slice(&top_left))?;
            // Use fs_z_vs with viewport clipped to top-left 32x32 so uv maps nicely
            let z2: [f32; 8] = [0.0, 0.0, 0.0, 1.0, 0.2, 0.0, 0.0, 0.0];
            fx.write_dyn_buf(&cb_z, bytemuck::cast_slice(&z2))?;
            let tl_vp = D3D11Viewport {
                top_left_x: 0.0,
                top_left_y: 0.0,
                width: 32.0,
                height: 32.0,
                min_depth: 0.0,
                max_depth: 1.0,
            };
            ctx_rs_set_viewport(&fx.ctx, &tl_vp);
            ctx_draw(&fx.ctx, 3, 0);

            let px = fx.readback_tex2d(&rt, SZ, SZ, DXGI_FORMAT_R8G8B8A8_UNORM, 4)?;
            assert_rgba_px(&px, SZ, 16, 48, [255, 0, 0, 255], 2, "ro_dsv_rejected_bl")?;
            assert_rgba_px(&px, SZ, 48, 32, [255, 255, 255, 255], 2, "ro_dsv_passed_right")?;
            // Top-left sampled depth 0.4 at uv=(0.25, 0.25) inside left half -> ~102
            assert_rgba_px(&px, SZ, 8, 8, [102, 102, 102, 255], 4, "ro_dsv_sampled_04")?;
            Ok(TestMetrics {
                crc32: Some(crc32(&px)),
                notes: "Simultaneous READ_ONLY_DEPTH DSV + R32_FLOAT SRV verified".into(),
                ..Default::default()
            })
        },
    );
}

fn run_tess_so_cb1_stats_tests(
    fx: &mut Dx11Fixture,
    cfg: &SuiteConfig,
    wd: &WatchdogHandle,
    results: &mut Vec<TestResult>,
) {
    // 17. dx11_pipe_tess_tri_patch
    run_fx(
        fx,
        "dx11_pipe_tess_tri_patch",
        cfg,
        wd,
        results,
        |fx, _, _| {
            const SZ: u32 = 64;
            let (rt, rtv) = fx.create_rt_tex(SZ, SZ, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
            let vs = fx.get_vs("adv_tess_tri_vs", HLSL_TESS_TRI, b"VSMain\0")?;
            let hs = fx.get_hs("adv_tess_tri_hs", HLSL_TESS_TRI, b"HSMain\0")?;
            let ds = fx.get_ds("adv_tess_tri_ds", HLSL_TESS_TRI, b"DSMain\0")?;
            let ps = fx.get_ps("adv_tess_tri_ps", HLSL_TESS_TRI, b"PSMain\0")?;

            ctx_clear_rtv(&fx.ctx, &rtv, &[0.0, 0.0, 0.0, 1.0]);
            ctx_om_set_rtvs(&fx.ctx, &[&rtv], None);
            ctx_rs_set_viewport(&fx.ctx, &make_vp(SZ, SZ));
            ctx_rs_set_state(&fx.ctx, Some(&fx.rs_cull_none));
            ctx_ia_set_input_layout(&fx.ctx, None);
            ctx_ia_set_topology(&fx.ctx, D3D_PRIMITIVE_TOPOLOGY_3_CONTROL_POINT_PATCHLIST);
            ctx_vs_set_shader(&fx.ctx, Some(&vs));
            ctx_hs_set_shader(&fx.ctx, Some(&hs));
            ctx_ds_set_shader(&fx.ctx, Some(&ds));
            ctx_ps_set_shader(&fx.ctx, Some(&ps));
            ctx_draw(&fx.ctx, 3, 0);

            let px = fx.readback_tex2d(&rt, SZ, SZ, DXGI_FORMAT_R8G8B8A8_UNORM, 4)?;
            // Center of displaced triangle should have boosted green (> 120) and non-zero R/B
            let c_idx = ((32 * SZ + 32) * 4) as usize;
            if px[c_idx + 1] < 130 || px[c_idx] < 40 || px[c_idx + 2] < 40 {
                return Err(format!(
                    "tess tri center unexpected: {:?}",
                    &px[c_idx..c_idx + 4]
                ));
            }
            // Outside top-left corner should remain clear black
            assert_rgba_px(&px, SZ, 2, 2, [0, 0, 0, 255], 2, "tess_tri_bg")?;
            Ok(TestMetrics {
                crc32: Some(crc32(&px)),
                notes: format!(
                    "SM5 triangle patch tessellation (factor 4) center={:?}",
                    &px[c_idx..c_idx + 4]
                ),
                ..Default::default()
            })
        },
    );

    // 18. dx11_pipe_tess_quad_patch
    run_fx(
        fx,
        "dx11_pipe_tess_quad_patch",
        cfg,
        wd,
        results,
        |fx, _, _| {
            const SZ: u32 = 64;
            let (rt, rtv) = fx.create_rt_tex(SZ, SZ, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
            let vs = fx.get_vs("adv_tess_quad_vs", HLSL_TESS_QUAD, b"VSMain\0")?;
            let hs = fx.get_hs("adv_tess_quad_hs_int", HLSL_TESS_QUAD, b"HSMainInt\0")?;
            let ds = fx.get_ds("adv_tess_quad_ds", HLSL_TESS_QUAD, b"DSMain\0")?;
            let ps = fx.get_ps("adv_tess_quad_ps", HLSL_TESS_QUAD, b"PSMain\0")?;

            ctx_clear_rtv(&fx.ctx, &rtv, &[0.0, 0.0, 0.0, 1.0]);
            ctx_om_set_rtvs(&fx.ctx, &[&rtv], None);
            ctx_rs_set_viewport(&fx.ctx, &make_vp(SZ, SZ));
            ctx_rs_set_state(&fx.ctx, Some(&fx.rs_cull_none));
            ctx_ia_set_input_layout(&fx.ctx, None);
            ctx_ia_set_topology(&fx.ctx, D3D_PRIMITIVE_TOPOLOGY_4_CONTROL_POINT_PATCHLIST);
            ctx_vs_set_shader(&fx.ctx, Some(&vs));
            ctx_hs_set_shader(&fx.ctx, Some(&hs));
            ctx_ds_set_shader(&fx.ctx, Some(&ds));
            ctx_ps_set_shader(&fx.ctx, Some(&ps));
            ctx_draw(&fx.ctx, 4, 0);

            let px = fx.readback_tex2d(&rt, SZ, SZ, DXGI_FORMAT_R8G8B8A8_UNORM, 4)?;
            assert_rgba_px(&px, SZ, 32, 32, [128, 128, 128, 255], 6, "tess_quad_center")?;
            assert_rgba_px(&px, SZ, 2, 2, [8, 8, 128, 255], 12, "tess_quad_tl")?;
            assert_rgba_px(&px, SZ, 61, 61, [245, 245, 128, 255], 12, "tess_quad_br")?;
            Ok(TestMetrics {
                crc32: Some(crc32(&px)),
                notes: "SM5 quad patch integer tessellation (factor 4) verified".into(),
                ..Default::default()
            })
        },
    );

    // 19. dx11_pipe_tess_fractional_even
    run_fx(
        fx,
        "dx11_pipe_tess_fractional_even",
        cfg,
        wd,
        results,
        |fx, _, _| {
            const SZ: u32 = 64;
            let (rt, rtv) = fx.create_rt_tex(SZ, SZ, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
            let vs = fx.get_vs("adv_tess_quad_vs", HLSL_TESS_QUAD, b"VSMain\0")?;
            let hs = fx.get_hs("adv_tess_quad_hs_frac", HLSL_TESS_QUAD, b"HSMainFrac\0")?;
            let ds = fx.get_ds("adv_tess_quad_ds", HLSL_TESS_QUAD, b"DSMain\0")?;
            let ps = fx.get_ps("adv_tess_quad_ps", HLSL_TESS_QUAD, b"PSMain\0")?;

            ctx_clear_rtv(&fx.ctx, &rtv, &[0.0, 0.0, 0.0, 1.0]);
            ctx_om_set_rtvs(&fx.ctx, &[&rtv], None);
            ctx_rs_set_viewport(&fx.ctx, &make_vp(SZ, SZ));
            ctx_rs_set_state(&fx.ctx, Some(&fx.rs_cull_none));
            ctx_ia_set_input_layout(&fx.ctx, None);
            ctx_ia_set_topology(&fx.ctx, D3D_PRIMITIVE_TOPOLOGY_4_CONTROL_POINT_PATCHLIST);
            ctx_vs_set_shader(&fx.ctx, Some(&vs));
            ctx_hs_set_shader(&fx.ctx, Some(&hs));
            ctx_ds_set_shader(&fx.ctx, Some(&ds));
            ctx_ps_set_shader(&fx.ctx, Some(&ps));
            ctx_draw(&fx.ctx, 4, 0);

            let px = fx.readback_tex2d(&rt, SZ, SZ, DXGI_FORMAT_R8G8B8A8_UNORM, 4)?;
            assert_rgba_px(&px, SZ, 32, 32, [128, 128, 128, 255], 6, "tess_frac_center")?;
            assert_rgba_px(&px, SZ, 60, 4, [240, 16, 128, 255], 12, "tess_frac_tr")?;
            Ok(TestMetrics {
                crc32: Some(crc32(&px)),
                notes: "SM5 quad patch fractional_even (3.5) tessellation verified".into(),
                ..Default::default()
            })
        },
    );

    // 20. dx11_pipe_tess_to_gs
    run_fx(fx, "dx11_pipe_tess_to_gs", cfg, wd, results, |fx, _, _| {
        const SZ: u32 = 64;
        let (rt, rtv) = fx.create_rt_tex(SZ, SZ, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
        let vs = fx.get_vs("adv_tess_quad2_vs", HLSL_TESS_QUAD, b"VSMain2Patch\0")?;
        let hs = fx.get_hs("adv_tess_quad_hs_int", HLSL_TESS_QUAD, b"HSMainInt\0")?;
        let ds = fx.get_ds("adv_tess_quad_ds", HLSL_TESS_QUAD, b"DSMain\0")?;
        let gs = fx.get_gs("adv_tess_quad_gs", HLSL_TESS_QUAD, b"GSMain\0")?;
        let ps = fx.get_ps("adv_tess_quad_ps", HLSL_TESS_QUAD, b"PSMain\0")?;

        ctx_clear_rtv(&fx.ctx, &rtv, &[0.0, 0.0, 0.0, 1.0]);
        ctx_om_set_rtvs(&fx.ctx, &[&rtv], None);
        ctx_rs_set_viewport(&fx.ctx, &make_vp(SZ, SZ));
        ctx_rs_set_state(&fx.ctx, Some(&fx.rs_cull_none));
        ctx_ia_set_input_layout(&fx.ctx, None);
        ctx_ia_set_topology(&fx.ctx, D3D_PRIMITIVE_TOPOLOGY_4_CONTROL_POINT_PATCHLIST);
        ctx_vs_set_shader(&fx.ctx, Some(&vs));
        ctx_hs_set_shader(&fx.ctx, Some(&hs));
        ctx_ds_set_shader(&fx.ctx, Some(&ds));
        ctx_gs_set_shader(&fx.ctx, Some(&gs));
        ctx_ps_set_shader(&fx.ctx, Some(&ps));
        ctx_draw(&fx.ctx, 8, 0); // 2 quad patches (pid 0 left, pid 1 right)

        let px = fx.readback_tex2d(&rt, SZ, SZ, DXGI_FORMAT_R8G8B8A8_UNORM, 4)?;
        // Left tessellated triangles (cx < 0) have B=64, right (cx > 0) have B=255 (overriding DS B=128)
        assert_rgba_px(&px, SZ, 16, 32, [128, 128, 64, 255], 8, "tess_gs_left")?;
        assert_rgba_px(&px, SZ, 48, 32, [128, 128, 255, 255], 8, "tess_gs_right")?;
        Ok(TestMetrics {
            crc32: Some(crc32(&px)),
            notes: "SM5 2-patch VS->HS->DS->GS->PS centroid transform verified".into(),
            ..Default::default()
        })
    });

    // 21. dx11_pipe_so_vs_draw_auto
    run_fx(
        fx,
        "dx11_pipe_so_vs_draw_auto",
        cfg,
        wd,
        results,
        |fx, _, _| {
            const SZ: u32 = 32;
            let vs_so_blob = fx.get_blob(
                "adv_so_vs",
                "vs_5_0",
                HLSL_SO_VS_DRAW_AUTO,
                b"VSMain\0",
                b"vs_5_0\0",
            )?;
            let vs_so = d3d11_create_vs(&fx.dev, blob_bytes(&vs_so_blob))?;
            let decls = [
                D3D11SoDeclarationEntry {
                    stream: 0,
                    semantic_name: c"POSITION".as_ptr(),
                    semantic_index: 0,
                    start_component: 0,
                    component_count: 4,
                    output_slot: 0,
                },
                D3D11SoDeclarationEntry {
                    stream: 0,
                    semantic_name: c"COLOR".as_ptr(),
                    semantic_index: 0,
                    start_component: 0,
                    component_count: 4,
                    output_slot: 0,
                },
            ];
            let gs_so = d3d11_create_gs_with_so(
                &fx.dev,
                blob_bytes(&vs_so_blob),
                &decls,
                &[32],
                D3D11_SO_NO_RASTERIZED_STREAM,
            )?;
            let so_buf = d3d11_create_buffer(
                &fx.dev,
                &D3D11BufferDesc {
                    byte_width: 32 * 8,
                    usage: D3D11_USAGE_DEFAULT,
                    bind_flags: D3D11_BIND_STREAM_OUTPUT | D3D11_BIND_VERTEX_BUFFER,
                    cpu_access_flags: 0,
                    misc_flags: 0,
                    structure_byte_stride: 0,
                },
                None,
            )?;

            // Pass 1: Stream Output from VS (POINTLIST streams each VS vertex through passthrough SO)
            ctx_om_set_rtvs(&fx.ctx, &[], None);
            ctx_ia_set_input_layout(&fx.ctx, None);
            ctx_ia_set_topology(&fx.ctx, D3D_PRIMITIVE_TOPOLOGY_POINTLIST);
            ctx_vs_set_shader(&fx.ctx, Some(&vs_so));
            ctx_gs_set_shader(&fx.ctx, Some(&gs_so));
            ctx_ps_set_shader(&fx.ctx, None);
            ctx_so_set_targets(&fx.ctx, &[Some(&so_buf)], &[0]);
            ctx_draw(&fx.ctx, 3, 0);
            ctx_so_set_targets(&fx.ctx, &[], &[]);
            ctx_gs_set_shader(&fx.ctx, None);

            // Pass 2: Rebind SO buffer as VB and render with DrawAuto()
            let vs_draw_blob = fx.get_blob(
                "adv_so_vs_draw",
                "vs_5_0",
                HLSL_SO_VS_DRAW_AUTO,
                b"VSDraw\0",
                b"vs_5_0\0",
            )?;
            let vs_draw = d3d11_create_vs(&fx.dev, blob_bytes(&vs_draw_blob))?;
            let ps_draw = fx.get_ps("adv_so_ps_draw", HLSL_SO_VS_DRAW_AUTO, b"PSDraw\0")?;
            let il = d3d11_create_input_layout(
                &fx.dev,
                &[
                    D3D11InputElementDesc {
                        semantic_name: c"POSITION".as_ptr(),
                        semantic_index: 0,
                        format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                        input_slot: 0,
                        aligned_byte_offset: 0,
                        input_slot_class: D3D11_INPUT_PER_VERTEX_DATA,
                        instance_data_step_rate: 0,
                    },
                    D3D11InputElementDesc {
                        semantic_name: c"COLOR".as_ptr(),
                        semantic_index: 0,
                        format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                        input_slot: 0,
                        aligned_byte_offset: 16,
                        input_slot_class: D3D11_INPUT_PER_VERTEX_DATA,
                        instance_data_step_rate: 0,
                    },
                ],
                blob_bytes(&vs_draw_blob),
            )?;
            let (rt, rtv) = fx.create_rt_tex(SZ, SZ, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
            ctx_clear_rtv(&fx.ctx, &rtv, &[0.0, 0.0, 0.0, 1.0]);
            ctx_om_set_rtvs(&fx.ctx, &[&rtv], None);
            ctx_rs_set_viewport(&fx.ctx, &make_vp(SZ, SZ));
            ctx_rs_set_state(&fx.ctx, Some(&fx.rs_cull_none));
            ctx_ia_set_input_layout(&fx.ctx, Some(&il));
            ctx_ia_set_vbs(&fx.ctx, 0, &[Some(&so_buf)], &[32], &[0]);
            ctx_ia_set_topology(&fx.ctx, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
            ctx_vs_set_shader(&fx.ctx, Some(&vs_draw));
            ctx_ps_set_shader(&fx.ctx, Some(&ps_draw));
            ctx_draw_auto(&fx.ctx);

            let px = fx.readback_tex2d(&rt, SZ, SZ, DXGI_FORMAT_R8G8B8A8_UNORM, 4)?;
            assert_rgba_px(&px, SZ, 16, 16, [51, 204, 102, 255], 3, "so_vs_draw_auto")?;
            Ok(TestMetrics {
                crc32: Some(crc32(&px)),
                notes: "VS->StreamOutput->DrawAuto() exact pixels verified".into(),
                ..Default::default()
            })
        },
    );

    // 22. dx11_pipe_so_gs_expand_draw_auto
    run_fx(
        fx,
        "dx11_pipe_so_gs_expand_draw_auto",
        cfg,
        wd,
        results,
        |fx, _, _| {
            const SZ: u32 = 64;
            let vs = fx.get_vs("adv_so_gs_vs", HLSL_SO_GS_EXPAND, b"VSMain\0")?;
            let gs_blob = fx.get_blob(
                "adv_so_gs_exp",
                "gs_5_0",
                HLSL_SO_GS_EXPAND,
                b"GSMain\0",
                b"gs_5_0\0",
            )?;
            let decls = [
                D3D11SoDeclarationEntry {
                    stream: 0,
                    semantic_name: c"POSITION".as_ptr(),
                    semantic_index: 0,
                    start_component: 0,
                    component_count: 4,
                    output_slot: 0,
                },
                D3D11SoDeclarationEntry {
                    stream: 0,
                    semantic_name: c"COLOR".as_ptr(),
                    semantic_index: 0,
                    start_component: 0,
                    component_count: 4,
                    output_slot: 0,
                },
            ];
            let gs_so = d3d11_create_gs_with_so(
                &fx.dev,
                blob_bytes(&gs_blob),
                &decls,
                &[32],
                D3D11_SO_NO_RASTERIZED_STREAM,
            )?;
            let so_buf = d3d11_create_buffer(
                &fx.dev,
                &D3D11BufferDesc {
                    byte_width: 32 * 32,
                    usage: D3D11_USAGE_DEFAULT,
                    bind_flags: D3D11_BIND_STREAM_OUTPUT | D3D11_BIND_VERTEX_BUFFER,
                    cpu_access_flags: 0,
                    misc_flags: 0,
                    structure_byte_stride: 0,
                },
                None,
            )?;

            ctx_om_set_rtvs(&fx.ctx, &[], None);
            ctx_ia_set_input_layout(&fx.ctx, None);
            ctx_ia_set_topology(&fx.ctx, D3D_PRIMITIVE_TOPOLOGY_POINTLIST);
            ctx_vs_set_shader(&fx.ctx, Some(&vs));
            ctx_gs_set_shader(&fx.ctx, Some(&gs_so));
            ctx_ps_set_shader(&fx.ctx, None);
            ctx_so_set_targets(&fx.ctx, &[Some(&so_buf)], &[0]);
            ctx_draw(&fx.ctx, 2, 0);
            ctx_so_set_targets(&fx.ctx, &[], &[]);
            ctx_gs_set_shader(&fx.ctx, None);

            let vs_draw_blob = fx.get_blob(
                "adv_so_vs_draw",
                "vs_5_0",
                HLSL_SO_VS_DRAW_AUTO,
                b"VSDraw\0",
                b"vs_5_0\0",
            )?;
            let vs_draw = d3d11_create_vs(&fx.dev, blob_bytes(&vs_draw_blob))?;
            let ps_draw = fx.get_ps("adv_so_ps_draw", HLSL_SO_VS_DRAW_AUTO, b"PSDraw\0")?;
            let il = d3d11_create_input_layout(
                &fx.dev,
                &[
                    D3D11InputElementDesc {
                        semantic_name: c"POSITION".as_ptr(),
                        semantic_index: 0,
                        format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                        input_slot: 0,
                        aligned_byte_offset: 0,
                        input_slot_class: D3D11_INPUT_PER_VERTEX_DATA,
                        instance_data_step_rate: 0,
                    },
                    D3D11InputElementDesc {
                        semantic_name: c"COLOR".as_ptr(),
                        semantic_index: 0,
                        format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                        input_slot: 0,
                        aligned_byte_offset: 16,
                        input_slot_class: D3D11_INPUT_PER_VERTEX_DATA,
                        instance_data_step_rate: 0,
                    },
                ],
                blob_bytes(&vs_draw_blob),
            )?;
            let (rt, rtv) = fx.create_rt_tex(SZ, SZ, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
            ctx_clear_rtv(&fx.ctx, &rtv, &[0.0, 0.0, 0.0, 1.0]);
            ctx_om_set_rtvs(&fx.ctx, &[&rtv], None);
            ctx_rs_set_viewport(&fx.ctx, &make_vp(SZ, SZ));
            ctx_rs_set_state(&fx.ctx, Some(&fx.rs_cull_none));
            ctx_ia_set_input_layout(&fx.ctx, Some(&il));
            ctx_ia_set_vbs(&fx.ctx, 0, &[Some(&so_buf)], &[32], &[0]);
            ctx_ia_set_topology(&fx.ctx, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
            ctx_vs_set_shader(&fx.ctx, Some(&vs_draw));
            ctx_ps_set_shader(&fx.ctx, Some(&ps_draw));
            ctx_draw_auto(&fx.ctx);

            let px = fx.readback_tex2d(&rt, SZ, SZ, DXGI_FORMAT_R8G8B8A8_UNORM, 4)?;
            assert_rgba_px(&px, SZ, 16, 32, [255, 51, 51, 255], 3, "so_gs_left")?;
            assert_rgba_px(&px, SZ, 48, 32, [51, 102, 255, 255], 3, "so_gs_right")?;
            Ok(TestMetrics {
                crc32: Some(crc32(&px)),
                notes: "GS 2 points -> 2 quads -> SO -> DrawAuto() verified".into(),
                ..Default::default()
            })
        },
    );

    // 23. dx11_pipe_cb1_vs_offsets (ID3D11DeviceContext1::VSSetConstantBuffers1)
    run_fx_outcome(
        fx,
        "dx11_pipe_cb1_vs_offsets",
        cfg,
        wd,
        results,
        |fx, _, _| {
            let ctx1 = match fx.ctx.query_interface(&IID_ID3D11DEVICECONTEXT1) {
                Ok(c) => c,
                Err(hr) => {
                    return CaseOutcome::Skip(format!(
                        "ID3D11DeviceContext1 unavailable (hr={})",
                        fmt_hr(hr)
                    ));
                }
            };
            let mut run = || -> Result<TestMetrics, String> {
                const SZ: u32 = 64;
                let (rt, rtv) = fx.create_rt_tex(SZ, SZ, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
                let vs = fx.get_vs("adv_rect_vs", HLSL_RECT_VS, b"VSMain\0")?;
                let ps = fx.get_ps("adv_rect_ps", HLSL_RECT_VS, b"PSMain\0")?;

                // Single 4KB CB with 4 x 256-byte (16-constant) slices at 0, 16, 32, 48
                let mut cb_bytes = vec![0u8; 4096];
                let slices: [([f32; 4], [f32; 4]); 4] = [
                    ([-1.0, 0.0, 0.0, 1.0], [1.0, 0.0, 0.0, 1.0]), // TL: red
                    ([0.0, 0.0, 1.0, 1.0], [0.0, 1.0, 0.0, 1.0]),  // TR: green
                    ([-1.0, -1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 1.0]), // BL: blue
                    ([0.0, -1.0, 1.0, 0.0], [1.0, 1.0, 0.0, 1.0]), // BR: yellow
                ];
                for (i, (rect, col)) in slices.iter().enumerate() {
                    let off = i * 256;
                    let data: [f32; 12] = [
                        rect[0], rect[1], rect[2], rect[3], col[0], col[1], col[2], col[3], 0.0,
                        0.0, 0.0, 0.0,
                    ];
                    cb_bytes[off..off + 48].copy_from_slice(bytemuck::cast_slice(&data));
                }
                let cb = create_default_buf(&fx.dev, &cb_bytes, D3D11_BIND_CONSTANT_BUFFER, 0, 0)?;

                ctx_clear_rtv(&fx.ctx, &rtv, &[0.0, 0.0, 0.0, 1.0]);
                ctx_om_set_rtvs(&fx.ctx, &[&rtv], None);
                ctx_rs_set_viewport(&fx.ctx, &make_vp(SZ, SZ));
                ctx_rs_set_state(&fx.ctx, Some(&fx.rs_cull_none));
                ctx_ia_set_input_layout(&fx.ctx, None);
                ctx_ia_set_topology(&fx.ctx, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
                ctx_vs_set_shader(&fx.ctx, Some(&vs));
                ctx_ps_set_shader(&fx.ctx, Some(&ps));

                for first in [0u32, 16, 32, 48] {
                    ctx1_vs_set_cbs1(&ctx1, 0, &[Some(&cb)], &[first], &[16]);
                    ctx_draw(&fx.ctx, 6, 0);
                }

                let px = fx.readback_tex2d(&rt, SZ, SZ, DXGI_FORMAT_R8G8B8A8_UNORM, 4)?;
                assert_rgba_px(&px, SZ, 16, 16, [255, 0, 0, 255], 2, "cb1_vs_tl")?;
                assert_rgba_px(&px, SZ, 48, 16, [0, 255, 0, 255], 2, "cb1_vs_tr")?;
                assert_rgba_px(&px, SZ, 16, 48, [0, 0, 255, 255], 2, "cb1_vs_bl")?;
                assert_rgba_px(&px, SZ, 48, 48, [255, 255, 0, 255], 2, "cb1_vs_br")?;
                Ok(TestMetrics {
                    crc32: Some(crc32(&px)),
                    notes: "ID3D11DeviceContext1::VSSetConstantBuffers1 slices 0,16,32,48 verified"
                        .into(),
                    ..Default::default()
                })
            };
            match run() {
                Ok(m) => CaseOutcome::Pass(m),
                Err(e) => CaseOutcome::Fail {
                    error: e,
                    metrics: TestMetrics::default(),
                },
            }
        },
    );

    // 24. dx11_pipe_cb1_ps_offsets (ID3D11DeviceContext1::PSSetConstantBuffers1)
    run_fx_outcome(
        fx,
        "dx11_pipe_cb1_ps_offsets",
        cfg,
        wd,
        results,
        |fx, _, _| {
            let ctx1 = match fx.ctx.query_interface(&IID_ID3D11DEVICECONTEXT1) {
                Ok(c) => c,
                Err(hr) => {
                    return CaseOutcome::Skip(format!(
                        "ID3D11DeviceContext1 unavailable (hr={})",
                        fmt_hr(hr)
                    ));
                }
            };
            let mut run = || -> Result<TestMetrics, String> {
                const SZ: u32 = 64;
                let (rt, rtv) = fx.create_rt_tex(SZ, SZ, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
                let vs = fx.fs_vs()?;
                let ps = fx.solid_ps()?;

                let mut cb_bytes = vec![0u8; 4096];
                let cols: [[f32; 4]; 4] = [
                    [1.0, 0.0, 0.5, 1.0],
                    [0.0, 1.0, 0.5, 1.0],
                    [0.5, 0.0, 1.0, 1.0],
                    [1.0, 0.5, 0.0, 1.0],
                ];
                for (i, c) in cols.iter().enumerate() {
                    let off = i * 256;
                    cb_bytes[off..off + 16].copy_from_slice(bytemuck::cast_slice(c));
                }
                let cb = create_default_buf(&fx.dev, &cb_bytes, D3D11_BIND_CONSTANT_BUFFER, 0, 0)?;

                ctx_clear_rtv(&fx.ctx, &rtv, &[0.0, 0.0, 0.0, 1.0]);
                ctx_om_set_rtvs(&fx.ctx, &[&rtv], None);
                ctx_rs_set_state(&fx.ctx, Some(&fx.rs_cull_none));
                ctx_ia_set_input_layout(&fx.ctx, None);
                ctx_ia_set_topology(&fx.ctx, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
                ctx_vs_set_shader(&fx.ctx, Some(&vs));
                ctx_ps_set_shader(&fx.ctx, Some(&ps));

                let vps = [
                    D3D11Viewport { top_left_x: 0.0, top_left_y: 0.0, width: 32.0, height: 32.0, min_depth: 0.0, max_depth: 1.0 },
                    D3D11Viewport { top_left_x: 32.0, top_left_y: 0.0, width: 32.0, height: 32.0, min_depth: 0.0, max_depth: 1.0 },
                    D3D11Viewport { top_left_x: 0.0, top_left_y: 32.0, width: 32.0, height: 32.0, min_depth: 0.0, max_depth: 1.0 },
                    D3D11Viewport { top_left_x: 32.0, top_left_y: 32.0, width: 32.0, height: 32.0, min_depth: 0.0, max_depth: 1.0 },
                ];
                for (i, vp) in vps.iter().enumerate() {
                    ctx_rs_set_viewport(&fx.ctx, vp);
                    ctx1_ps_set_cbs1(&ctx1, 0, &[Some(&cb)], &[(i as u32) * 16], &[16]);
                    ctx_draw(&fx.ctx, 3, 0);
                }

                let px = fx.readback_tex2d(&rt, SZ, SZ, DXGI_FORMAT_R8G8B8A8_UNORM, 4)?;
                assert_rgba_px(&px, SZ, 16, 16, [255, 0, 128, 255], 3, "cb1_ps_tl")?;
                assert_rgba_px(&px, SZ, 48, 16, [0, 255, 128, 255], 3, "cb1_ps_tr")?;
                assert_rgba_px(&px, SZ, 16, 48, [128, 0, 255, 255], 3, "cb1_ps_bl")?;
                assert_rgba_px(&px, SZ, 48, 48, [255, 128, 0, 255], 3, "cb1_ps_br")?;
                Ok(TestMetrics {
                    crc32: Some(crc32(&px)),
                    notes: "ID3D11DeviceContext1::PSSetConstantBuffers1 slices 0,16,32,48 verified"
                        .into(),
                    ..Default::default()
                })
            };
            match run() {
                Ok(m) => CaseOutcome::Pass(m),
                Err(e) => CaseOutcome::Fail {
                    error: e,
                    metrics: TestMetrics::default(),
                },
            }
        },
    );

    // 25. dx11_compute_append_copy_structure_count_indirect
    run_fx(
        fx,
        "dx11_compute_append_copy_structure_count_indirect",
        cfg,
        wd,
        results,
        |fx, _, _| {
            const W: u32 = 64;
            const H: u32 = 32;
            let cs = fx.get_cs("adv_append_cs", HLSL_APPEND_CS, b"CSMain\0")?;
            let vs = fx.get_vs("adv_ind_strips_vs", HLSL_INDIRECT_STRIPS, b"VSMain\0")?;
            let ps = fx.get_ps("adv_ind_strips_ps", HLSL_INDIRECT_STRIPS, b"PSMain\0")?;

            let append_buf = d3d11_create_buffer(
                &fx.dev,
                &D3D11BufferDesc {
                    byte_width: 16 * 16,
                    usage: D3D11_USAGE_DEFAULT,
                    bind_flags: D3D11_BIND_UNORDERED_ACCESS | D3D11_BIND_SHADER_RESOURCE,
                    cpu_access_flags: 0,
                    misc_flags: D3D11_RESOURCE_MISC_BUFFER_STRUCTURED,
                    structure_byte_stride: 16,
                },
                None,
            )?;
            let append_uav = d3d11_create_uav(
                &fx.dev,
                &append_buf,
                Some(&D3D11UavDesc {
                    format: DXGI_FORMAT_UNKNOWN,
                    view_dimension: D3D11_UAV_DIMENSION_BUFFER,
                    u: [0, 16, D3D11_BUFFER_UAV_FLAG_APPEND],
                }),
            )?;
            let append_srv = d3d11_create_srv(
                &fx.dev,
                &append_buf,
                Some(&D3D11SrvDesc {
                    format: DXGI_FORMAT_UNKNOWN,
                    view_dimension: D3D11_SRV_DIMENSION_BUFFER,
                    u: [0, 16, 0, 0],
                }),
            )?;

            // Indirect args buffer: { VertexCountPerInstance=6, InstanceCount=0, StartVertex=0, StartInstance=0 }
            let args_init: [u32; 4] = [6, 0, 0, 0];
            let args_buf = create_default_buf(
                &fx.dev,
                bytemuck::cast_slice(&args_init),
                0,
                D3D11_RESOURCE_MISC_DRAWINDIRECT_ARGS,
                0,
            )?;

            // Dispatch CS to append 3 items
            ctx_cs_set_shader(&fx.ctx, Some(&cs));
            ctx_cs_set_uavs(&fx.ctx, 0, &[Some(&append_uav)], Some(&[0]));
            ctx_dispatch(&fx.ctx, 1, 1, 1);
            ctx_cs_set_uavs(&fx.ctx, 0, &[None], None);

            // Copy structure count (3) into InstanceCount at byte offset 4
            ctx_copy_structure_count(&fx.ctx, &args_buf, 4, &append_uav);

            // DrawInstancedIndirect -> draws exactly 3 strips (R, G, B), leaving 4th strip clear gray!
            let (rt, rtv) = fx.create_rt_tex(W, H, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
            ctx_clear_rtv(&fx.ctx, &rtv, &[0.2, 0.2, 0.2, 1.0]);
            ctx_om_set_rtvs(&fx.ctx, &[&rtv], None);
            ctx_rs_set_viewport(&fx.ctx, &make_vp(W, H));
            ctx_rs_set_state(&fx.ctx, Some(&fx.rs_cull_none));
            ctx_ia_set_input_layout(&fx.ctx, None);
            ctx_ia_set_topology(&fx.ctx, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
            ctx_vs_set_shader(&fx.ctx, Some(&vs));
            ctx_ps_set_shader(&fx.ctx, Some(&ps));
            ctx_vs_set_srvs(&fx.ctx, 0, &[Some(&append_srv)]);
            ctx_draw_instanced_indirect(&fx.ctx, &args_buf, 0);

            let px = fx.readback_tex2d(&rt, W, H, DXGI_FORMAT_R8G8B8A8_UNORM, 4)?;
            assert_rgba_px(&px, W, 8, 16, [255, 0, 0, 255], 2, "ind_strip0")?;
            assert_rgba_px(&px, W, 24, 16, [0, 255, 0, 255], 2, "ind_strip1")?;
            assert_rgba_px(&px, W, 40, 16, [0, 0, 255, 255], 2, "ind_strip2")?;
            assert_rgba_px(&px, W, 56, 16, [51, 51, 51, 255], 2, "ind_strip3_clear")?;
            Ok(TestMetrics {
                crc32: Some(crc32(&px)),
                notes: "AppendStructuredBuffer(3) -> CopyStructureCount -> DrawInstancedIndirect exact".into(),
                ..Default::default()
            })
        },
    );

    // 26. dx11_sync_query_pipeline_stats_gfx
    run_fx(
        fx,
        "dx11_sync_query_pipeline_stats_gfx",
        cfg,
        wd,
        results,
        |fx, _, wd| {
            const SZ: u32 = 32;
            let (rt, rtv) = fx.create_rt_tex(SZ, SZ, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
            let vs = fx.get_vs("adv_rect_vs", HLSL_RECT_VS, b"VSMain\0")?;
            let ps = fx.get_ps("adv_rect_ps", HLSL_RECT_VS, b"PSMain\0")?;
            let cb = fx.create_dyn_cb(48)?;
            let data: [f32; 12] = [-1.0, -1.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0];
            fx.write_dyn_buf(&cb, bytemuck::cast_slice(&data))?;
            let q = d3d11_create_query(&fx.dev, D3D11_QUERY_PIPELINE_STATISTICS)?;

            ctx_om_set_rtvs(&fx.ctx, &[&rtv], None);
            ctx_rs_set_viewport(&fx.ctx, &make_vp(SZ, SZ));
            ctx_rs_set_state(&fx.ctx, Some(&fx.rs_cull_none));
            ctx_ia_set_input_layout(&fx.ctx, None);
            ctx_ia_set_topology(&fx.ctx, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
            ctx_vs_set_shader(&fx.ctx, Some(&vs));
            ctx_ps_set_shader(&fx.ctx, Some(&ps));
            ctx_vs_set_cbs(&fx.ctx, 0, &[Some(&cb)]);

            ctx_begin(&fx.ctx, &q);
            ctx_draw(&fx.ctx, 6, 0);
            ctx_end(&fx.ctx, &q);

            let stats: D3D11QueryDataPipelineStatistics =
                fx.wait_query_data(&q, wd, "pipeline_stats_gfx")?;
            let _ = rt;
            if stats.ia_vertices != 6 || stats.ia_primitives != 2 || stats.vs_invocations != 6 {
                return Err(format!(
                    "pipeline stats mismatch: IA_V={} IA_P={} VS={} PS={}",
                    stats.ia_vertices, stats.ia_primitives, stats.vs_invocations, stats.ps_invocations
                ));
            }
            if stats.ps_invocations < 1024 {
                return Err(format!(
                    "PSInvocations too low: got {} expected >= 1024",
                    stats.ps_invocations
                ));
            }
            Ok(TestMetrics {
                notes: format!(
                    "PipelineStats: IAV={} IAP={} VS={} PS={}",
                    stats.ia_vertices, stats.ia_primitives, stats.vs_invocations, stats.ps_invocations
                ),
                ..Default::default()
            })
        },
    );

    // 27. dx11_sync_query_pipeline_stats_cs
    run_fx(
        fx,
        "dx11_sync_query_pipeline_stats_cs",
        cfg,
        wd,
        results,
        |fx, _, wd| {
            let cs = fx.get_cs("adv_cs_256", HLSL_CS_256, b"CSMain\0")?;
            let buf = d3d11_create_buffer(
                &fx.dev,
                &D3D11BufferDesc {
                    byte_width: 256 * 4,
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
                &buf,
                Some(&D3D11UavDesc {
                    format: DXGI_FORMAT_UNKNOWN,
                    view_dimension: D3D11_UAV_DIMENSION_BUFFER,
                    u: [0, 256, 0],
                }),
            )?;
            let q = d3d11_create_query(&fx.dev, D3D11_QUERY_PIPELINE_STATISTICS)?;

            ctx_cs_set_shader(&fx.ctx, Some(&cs));
            ctx_cs_set_uavs(&fx.ctx, 0, &[Some(&uav)], None);
            ctx_begin(&fx.ctx, &q);
            ctx_dispatch(&fx.ctx, 4, 2, 1); // 4*2 groups * (8*4 threads) = 256 invocations
            ctx_end(&fx.ctx, &q);

            let stats: D3D11QueryDataPipelineStatistics =
                fx.wait_query_data(&q, wd, "pipeline_stats_cs")?;
            if stats.cs_invocations != 256 {
                return Err(format!(
                    "CSInvocations mismatch: got {} expected 256",
                    stats.cs_invocations
                ));
            }
            Ok(TestMetrics {
                notes: format!("PipelineStats CSInvocations={} exact", stats.cs_invocations),
                ..Default::default()
            })
        },
    );

    // 28. dx11_sync_query_so_stats
    run_fx(
        fx,
        "dx11_sync_query_so_stats",
        cfg,
        wd,
        results,
        |fx, _, wd| {
            let vs = fx.get_vs("adv_so_gs_vs", HLSL_SO_GS_EXPAND, b"VSMain\0")?;
            let gs_blob = fx.get_blob(
                "adv_so_gs_exp",
                "gs_5_0",
                HLSL_SO_GS_EXPAND,
                b"GSMain\0",
                b"gs_5_0\0",
            )?;
            let decls = [
                D3D11SoDeclarationEntry {
                    stream: 0,
                    semantic_name: c"POSITION".as_ptr(),
                    semantic_index: 0,
                    start_component: 0,
                    component_count: 4,
                    output_slot: 0,
                },
                D3D11SoDeclarationEntry {
                    stream: 0,
                    semantic_name: c"COLOR".as_ptr(),
                    semantic_index: 0,
                    start_component: 0,
                    component_count: 4,
                    output_slot: 0,
                },
            ];
            let gs_so = d3d11_create_gs_with_so(
                &fx.dev,
                blob_bytes(&gs_blob),
                &decls,
                &[32],
                D3D11_SO_NO_RASTERIZED_STREAM,
            )?;
            let so_buf = d3d11_create_buffer(
                &fx.dev,
                &D3D11BufferDesc {
                    byte_width: 32 * 32,
                    usage: D3D11_USAGE_DEFAULT,
                    bind_flags: D3D11_BIND_STREAM_OUTPUT,
                    cpu_access_flags: 0,
                    misc_flags: 0,
                    structure_byte_stride: 0,
                },
                None,
            )?;
            let q = d3d11_create_query(&fx.dev, D3D11_QUERY_SO_STATISTICS)?;

            ctx_om_set_rtvs(&fx.ctx, &[], None);
            ctx_ia_set_input_layout(&fx.ctx, None);
            ctx_ia_set_topology(&fx.ctx, D3D_PRIMITIVE_TOPOLOGY_POINTLIST);
            ctx_vs_set_shader(&fx.ctx, Some(&vs));
            ctx_gs_set_shader(&fx.ctx, Some(&gs_so));
            ctx_ps_set_shader(&fx.ctx, None);
            ctx_so_set_targets(&fx.ctx, &[Some(&so_buf)], &[0]);
            ctx_begin(&fx.ctx, &q);
            ctx_draw(&fx.ctx, 2, 0); // 2 points -> 4 triangles
            ctx_end(&fx.ctx, &q);
            ctx_so_set_targets(&fx.ctx, &[], &[]);

            let so: D3D11QueryDataSoStatistics = fx.wait_query_data(&q, wd, "so_stats")?;
            if so.num_primitives_written != 4 || so.primitives_storage_needed != 4 {
                return Err(format!(
                    "SO stats mismatch: written={} needed={} expected 4/4",
                    so.num_primitives_written, so.primitives_storage_needed
                ));
            }
            Ok(TestMetrics {
                notes: "D3D11_QUERY_SO_STATISTICS written=4 needed=4 exact".into(),
                ..Default::default()
            })
        },
    );

    // 29. dx11_order_deferred_mt_4thread_map_discard
    run_fx(
        fx,
        "dx11_order_deferred_mt_4thread_map_discard",
        cfg,
        wd,
        results,
        |fx, _, wd| {
            const SZ: u32 = 128;
            let (rt, rtv) = fx.create_rt_tex(SZ, SZ, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
            ctx_clear_rtv(&fx.ctx, &rtv, &[0.0, 0.0, 0.0, 1.0]);

            let vs_blob = fx.get_blob(
                "adv_pos_col_vb_vs",
                "vs_5_0",
                HLSL_POS_COL_VB,
                b"VSMain\0",
                b"vs_5_0\0",
            )?;
            let vs = d3d11_create_vs(&fx.dev, blob_bytes(&vs_blob))?;
            let ps = fx.get_ps("adv_pos_col_vb_ps", HLSL_POS_COL_VB, b"PSMain\0")?;
            let il = d3d11_create_input_layout(
                &fx.dev,
                &[
                    D3D11InputElementDesc {
                        semantic_name: c"POSITION".as_ptr(),
                        semantic_index: 0,
                        format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                        input_slot: 0,
                        aligned_byte_offset: 0,
                        input_slot_class: D3D11_INPUT_PER_VERTEX_DATA,
                        instance_data_step_rate: 0,
                    },
                    D3D11InputElementDesc {
                        semantic_name: c"COLOR".as_ptr(),
                        semantic_index: 0,
                        format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                        input_slot: 0,
                        aligned_byte_offset: 16,
                        input_slot_class: D3D11_INPUT_PER_VERTEX_DATA,
                        instance_data_step_rate: 0,
                    },
                ],
                blob_bytes(&vs_blob),
            )?;

            let quads: [([f32; 4], [f32; 4]); 4] = [
                ([-1.0, 0.0, 0.0, 1.0], [1.0, 0.0, 0.0, 1.0]),
                ([0.0, 0.0, 1.0, 1.0], [0.0, 1.0, 0.0, 1.0]),
                ([-1.0, -1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 1.0]),
                ([0.0, -1.0, 1.0, 0.0], [1.0, 1.0, 0.0, 1.0]),
            ];

            let mut work = Vec::with_capacity(4);
            for &(rect, col) in &quads {
                let def = SendComPtr(d3d11_create_deferred_context(&fx.dev)?);
                let dyn_vb = SendComPtr(d3d11_create_buffer(
                    &fx.dev,
                    &D3D11BufferDesc {
                        byte_width: 6 * 32,
                        usage: D3D11_USAGE_DYNAMIC,
                        bind_flags: D3D11_BIND_VERTEX_BUFFER,
                        cpu_access_flags: D3D11_CPU_ACCESS_WRITE,
                        misc_flags: 0,
                        structure_byte_stride: 0,
                    },
                    None,
                )?);
                work.push((
                    def,
                    dyn_vb,
                    SendComPtr(rtv.clone()),
                    SendComPtr(vs.clone()),
                    SendComPtr(ps.clone()),
                    SendComPtr(il.clone()),
                    SendComPtr(fx.rs_cull_none.clone()),
                    rect,
                    col,
                ));
            }

            wd.beat("mt_deferred_map_spawn", 1);
            let mut handles = Vec::with_capacity(4);
            for (def, dyn_vb, t_rtv, t_vs, t_ps, t_il, t_rs, r, c) in work {
                handles.push(std::thread::spawn(move || -> Result<SendComPtr, String> {
                    // Map(MAP_WRITE_DISCARD) on dynamic VB inside worker thread's DeferredContext!
                    let verts: [[f32; 8]; 6] = [
                        [r[0], r[1], 0.0, 1.0, c[0], c[1], c[2], c[3]],
                        [r[0], r[3], 0.0, 1.0, c[0], c[1], c[2], c[3]],
                        [r[2], r[3], 0.0, 1.0, c[0], c[1], c[2], c[3]],
                        [r[0], r[1], 0.0, 1.0, c[0], c[1], c[2], c[3]],
                        [r[2], r[3], 0.0, 1.0, c[0], c[1], c[2], c[3]],
                        [r[2], r[1], 0.0, 1.0, c[0], c[1], c[2], c[3]],
                    ];
                    let bytes: &[u8] = bytemuck::cast_slice(&verts);
                    let mapped = ctx_map(def.as_com(), dyn_vb.as_com(), 0, D3D11_MAP_WRITE_DISCARD)?;
                    // SAFETY: Dynamic VB is 192 bytes and mapped for write on this thread's deferred context.
                    unsafe {
                        ptr::copy_nonoverlapping(bytes.as_ptr(), mapped.p_data.cast::<u8>(), bytes.len());
                    }
                    ctx_unmap(def.as_com(), dyn_vb.as_com(), 0);

                    ctx_om_set_rtvs(def.as_com(), &[t_rtv.as_com()], None);
                    ctx_rs_set_viewport(def.as_com(), &make_vp(SZ, SZ));
                    ctx_rs_set_state(def.as_com(), Some(t_rs.as_com()));
                    ctx_ia_set_input_layout(def.as_com(), Some(t_il.as_com()));
                    ctx_ia_set_vbs(def.as_com(), 0, &[Some(dyn_vb.as_com())], &[32], &[0]);
                    ctx_ia_set_topology(def.as_com(), D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
                    ctx_vs_set_shader(def.as_com(), Some(t_vs.as_com()));
                    ctx_ps_set_shader(def.as_com(), Some(t_ps.as_com()));
                    ctx_draw(def.as_com(), 6, 0);
                    let cl = ctx_finish_command_list(def.as_com(), false)?;
                    Ok(SendComPtr(cl))
                }));
            }

            let mut cls = Vec::with_capacity(4);
            for h in handles {
                let cl = h
                    .join()
                    .map_err(|_| "MT deferred Map worker panicked".to_string())??;
                cls.push(cl.0);
            }
            for cl in &cls {
                ctx_execute_command_list(&fx.ctx, cl, false);
            }

            let px = fx.readback_tex2d(&rt, SZ, SZ, DXGI_FORMAT_R8G8B8A8_UNORM, 4)?;
            assert_rgba_px(&px, SZ, 32, 32, [255, 0, 0, 255], 2, "mt_map_tl")?;
            assert_rgba_px(&px, SZ, 96, 32, [0, 255, 0, 255], 2, "mt_map_tr")?;
            assert_rgba_px(&px, SZ, 32, 96, [0, 0, 255, 255], 2, "mt_map_bl")?;
            assert_rgba_px(&px, SZ, 96, 96, [255, 255, 0, 255], 2, "mt_map_br")?;
            Ok(TestMetrics {
                frames: 4,
                crc32: Some(crc32(&px)),
                notes: "4-thread DeferredContext + Map(WRITE_DISCARD) verified".into(),
                ..Default::default()
            })
        },
    );

    // 30. dx11_pipe_deferred_gbuffer_lighting
    run_fx(
        fx,
        "dx11_pipe_deferred_gbuffer_lighting",
        cfg,
        wd,
        results,
        |fx, _, _| {
            const SZ: u32 = 64;
            let (alb_tex, alb_rtv) =
                fx.create_rt_tex(SZ, SZ, DXGI_FORMAT_R8G8B8A8_UNORM, D3D11_BIND_SHADER_RESOURCE)?;
            let (nrm_tex, nrm_rtv) = fx.create_rt_tex(
                SZ,
                SZ,
                DXGI_FORMAT_R16G16B16A16_FLOAT,
                D3D11_BIND_SHADER_RESOURCE,
            )?;
            let dtex = d3d11_create_texture2d(
                &fx.dev,
                &D3D11Texture2DDesc {
                    width: SZ,
                    height: SZ,
                    mip_levels: 1,
                    array_size: 1,
                    format: DXGI_FORMAT_R32_TYPELESS,
                    sample_desc: DxgiSampleDesc {
                        count: 1,
                        quality: 0,
                    },
                    usage: D3D11_USAGE_DEFAULT,
                    bind_flags: D3D11_BIND_DEPTH_STENCIL | D3D11_BIND_SHADER_RESOURCE,
                    cpu_access_flags: 0,
                    misc_flags: 0,
                },
                None,
            )?;
            let dsv = d3d11_create_dsv(
                &fx.dev,
                &dtex,
                Some(&D3D11DsvDesc {
                    format: DXGI_FORMAT_D32_FLOAT,
                    view_dimension: D3D11_DSV_DIMENSION_TEXTURE2D,
                    flags: 0,
                    u: [0, 0, 0],
                }),
            )?;
            let alb_srv = d3d11_create_srv(&fx.dev, &alb_tex, None)?;
            let nrm_srv = d3d11_create_srv(&fx.dev, &nrm_tex, None)?;
            let dep_srv = d3d11_create_srv(
                &fx.dev,
                &dtex,
                Some(&D3D11SrvDesc {
                    format: DXGI_FORMAT_R32_FLOAT,
                    view_dimension: D3D11_SRV_DIMENSION_TEXTURE2D,
                    u: [0, 1, 0, 0],
                }),
            )?;
            let (hdr_tex, hdr_rtv) = fx.create_rt_tex(
                SZ,
                SZ,
                DXGI_FORMAT_R16G16B16A16_FLOAT,
                D3D11_BIND_SHADER_RESOURCE,
            )?;
            let hdr_srv = d3d11_create_srv(&fx.dev, &hdr_tex, None)?;
            let (ldr_tex, ldr_rtv) = fx.create_rt_tex(SZ, SZ, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;

            let fs_vs = fx.fs_vs()?;
            let fs_z_vs = fx.get_vs("fs_z_vs", HLSL_FS_Z_VS, b"VSMain\0")?;
            let gbuf_ps = fx.get_ps("adv_gbuf_ps", HLSL_GBUFFER_PASS, b"PSMain\0")?;
            let light_ps = fx.get_ps("adv_def_light_ps", HLSL_DEFERRED_LIGHT_PS, b"PSMain\0")?;
            let tone_ps = fx.get_ps("adv_tonemap_ps", HLSL_TONEMAP_PS, b"PSMain\0")?;
            let samp = d3d11_create_sampler_state(&fx.dev, &D3D11SamplerDesc::default())?;
            let dss = d3d11_create_depth_stencil_state(&fx.dev, &D3D11DepthStencilDesc::default())?;
            let cb_z = fx.create_dyn_cb(32)?;
            fx.write_dyn_buf(
                &cb_z,
                bytemuck::cast_slice(&[0.0f32, 0.0, 0.0, 1.0, 0.5, 0.0, 0.0, 0.0]),
            )?;

            // Pass 1: G-buffer MRT (Albedo + Normal + Depth) in top 48 rows, leaving bottom 16 rows sky (d=1.0)
            ctx_clear_rtv(&fx.ctx, &alb_rtv, &[0.0, 0.0, 0.0, 1.0]);
            ctx_clear_rtv(&fx.ctx, &nrm_rtv, &[0.0, 0.0, 0.0, 1.0]);
            ctx_clear_dsv(&fx.ctx, &dsv, D3D11_CLEAR_DEPTH, 1.0, 0);
            ctx_om_set_rtvs(&fx.ctx, &[&alb_rtv, &nrm_rtv], Some(&dsv));
            ctx_om_set_depth_stencil_state(&fx.ctx, Some(&dss), 0);
            let vp_geo = D3D11Viewport {
                top_left_x: 0.0,
                top_left_y: 0.0,
                width: SZ as f32,
                height: 48.0,
                min_depth: 0.0,
                max_depth: 1.0,
            };
            ctx_rs_set_viewport(&fx.ctx, &vp_geo);
            ctx_rs_set_state(&fx.ctx, Some(&fx.rs_cull_none));
            ctx_ia_set_input_layout(&fx.ctx, None);
            ctx_ia_set_topology(&fx.ctx, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
            ctx_vs_set_shader(&fx.ctx, Some(&fs_z_vs));
            ctx_ps_set_shader(&fx.ctx, Some(&gbuf_ps));
            ctx_vs_set_cbs(&fx.ctx, 0, &[Some(&cb_z)]);
            ctx_draw(&fx.ctx, 3, 0);

            // Pass 2: Deferred Lighting into HDR RGBA16F
            ctx_om_set_rtvs(&fx.ctx, &[&hdr_rtv], None);
            ctx_om_set_depth_stencil_state(&fx.ctx, None, 0);
            ctx_rs_set_viewport(&fx.ctx, &make_vp(SZ, SZ));
            ctx_vs_set_shader(&fx.ctx, Some(&fs_vs));
            ctx_ps_set_shader(&fx.ctx, Some(&light_ps));
            ctx_ps_set_srvs(&fx.ctx, 0, &[Some(&alb_srv), Some(&nrm_srv), Some(&dep_srv)]);
            ctx_ps_set_samplers(&fx.ctx, 0, &[Some(&samp)]);
            ctx_draw(&fx.ctx, 3, 0);
            ctx_ps_set_srvs(&fx.ctx, 0, &[None, None, None]);

            // Pass 3: Reinhard Tone-map HDR -> RGBA8
            ctx_om_set_rtvs(&fx.ctx, &[&ldr_rtv], None);
            ctx_ps_set_shader(&fx.ctx, Some(&tone_ps));
            ctx_ps_set_srvs(&fx.ctx, 0, &[Some(&hdr_srv)]);
            ctx_draw(&fx.ctx, 3, 0);

            let px = fx.readback_tex2d(&ldr_tex, SZ, SZ, DXGI_FORMAT_R8G8B8A8_UNORM, 4)?;
            // Left (16, 24): hdr=(1.6, 0.8, 0.4) -> reinhard=(0.615, 0.444, 0.286) -> (157, 113, 73, 255)
            assert_rgba_px(&px, SZ, 16, 24, [157, 113, 73, 255], 4, "def_lit_left")?;
            // Right (48, 24): hdr=(0.2, 0.8, 0.6) -> reinhard=(0.167, 0.444, 0.375) -> (43, 113, 96, 255)
            assert_rgba_px(&px, SZ, 48, 24, [43, 113, 96, 255], 4, "def_lit_right")?;
            // Sky (32, 56): depth=1.0 -> black (0, 0, 0, 255)
            assert_rgba_px(&px, SZ, 32, 56, [0, 0, 0, 255], 2, "def_sky")?;
            Ok(TestMetrics {
                crc32: Some(crc32(&px)),
                notes: "3-pass Deferred G-buffer -> HDR Lighting -> Tonemap exact".into(),
                ..Default::default()
            })
        },
    );

    // 31. dx11_pipe_ps_rtv_and_uav (OMSetRenderTargetsAndUnorderedAccessViews)
    run_fx(
        fx,
        "dx11_pipe_ps_rtv_and_uav",
        cfg,
        wd,
        results,
        |fx, _, _| {
            const SZ: u32 = 32;
            let (rt, rtv) = fx.create_rt_tex(SZ, SZ, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
            let uav_buf = create_default_buf(
                &fx.dev,
                bytemuck::cast_slice(&[0u32, 0u32]),
                D3D11_BIND_UNORDERED_ACCESS,
                D3D11_RESOURCE_MISC_BUFFER_STRUCTURED,
                4,
            )?;
            let uav = d3d11_create_uav(
                &fx.dev,
                &uav_buf,
                Some(&D3D11UavDesc {
                    format: DXGI_FORMAT_UNKNOWN,
                    view_dimension: D3D11_UAV_DIMENSION_BUFFER,
                    u: [0, 2, 0],
                }),
            )?;
            let vs = fx.fs_vs()?;
            let ps = fx.get_ps("adv_ps_rtv_uav", HLSL_PS_RTV_AND_UAV, b"PSMain\0")?;

            ctx_clear_rtv(&fx.ctx, &rtv, &[0.0, 0.0, 0.0, 1.0]);
            ctx_om_set_rtvs_and_uavs(&fx.ctx, &[&rtv], None, 1, &[Some(&uav)], None);
            ctx_rs_set_viewport(&fx.ctx, &make_vp(SZ, SZ));
            ctx_rs_set_state(&fx.ctx, Some(&fx.rs_cull_none));
            ctx_ia_set_input_layout(&fx.ctx, None);
            ctx_ia_set_topology(&fx.ctx, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
            ctx_vs_set_shader(&fx.ctx, Some(&vs));
            ctx_ps_set_shader(&fx.ctx, Some(&ps));
            ctx_draw(&fx.ctx, 3, 0);
            ctx_om_set_rtvs_and_uavs(&fx.ctx, &[], None, 1, &[None], None);

            let px = fx.readback_tex2d(&rt, SZ, SZ, DXGI_FORMAT_R8G8B8A8_UNORM, 4)?;
            assert_rgba_px(&px, SZ, 16, 16, [64, 191, 128, 255], 3, "ps_rtv_uav_color")?;
            let uav_out = fx.readback_buffer_u32(&uav_buf, 2)?;
            if uav_out[0] != SZ * SZ || uav_out[1] != 0xCAFE_BABE {
                return Err(format!(
                    "PS UAV mismatch: got {:?} expected [{}, 0xCAFEBABE]",
                    uav_out,
                    SZ * SZ
                ));
            }
            Ok(TestMetrics {
                crc32: Some(crc32(&px)),
                notes: format!(
                    "OMSetRenderTargetsAndUnorderedAccessViews: RTV ok, UAV count={} magic=0x{:X}",
                    uav_out[0], uav_out[1]
                ),
                ..Default::default()
            })
        },
    );

    // 32. dx11_pipe_draw_indexed_instanced_indirect
    run_fx(
        fx,
        "dx11_pipe_draw_indexed_instanced_indirect",
        cfg,
        wd,
        results,
        |fx, _, _| {
            const SZ: u32 = 64;
            let (rt, rtv) = fx.create_rt_tex(SZ, SZ, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
            let vs_blob = fx.get_blob(
                "adv_idx_inst_vs",
                "vs_5_0",
                HLSL_INDEXED_INST_VS,
                b"VSMain\0",
                b"vs_5_0\0",
            )?;
            let vs = d3d11_create_vs(&fx.dev, blob_bytes(&vs_blob))?;
            let ps = fx.get_ps("adv_idx_inst_ps", HLSL_INDEXED_INST_VS, b"PSMain\0")?;
            let il = d3d11_create_input_layout(
                &fx.dev,
                &[D3D11InputElementDesc {
                    semantic_name: c"POSITION".as_ptr(),
                    semantic_index: 0,
                    format: DXGI_FORMAT_R32G32_FLOAT,
                    input_slot: 0,
                    aligned_byte_offset: 0,
                    input_slot_class: D3D11_INPUT_PER_VERTEX_DATA,
                    instance_data_step_rate: 0,
                }],
                blob_bytes(&vs_blob),
            )?;
            let verts: [[f32; 2]; 4] = [[-1.0, -1.0], [-1.0, 1.0], [1.0, 1.0], [1.0, -1.0]];
            let indices: [u16; 6] = [0, 1, 2, 0, 2, 3];
            let vb = create_default_buf(
                &fx.dev,
                bytemuck::cast_slice(&verts),
                D3D11_BIND_VERTEX_BUFFER,
                0,
                0,
            )?;
            let ib = create_default_buf(
                &fx.dev,
                bytemuck::cast_slice(&indices),
                D3D11_BIND_INDEX_BUFFER,
                0,
                0,
            )?;
            let args: [u32; 5] = [6, 4, 0, 0, 0];
            let args_buf = create_default_buf(
                &fx.dev,
                bytemuck::cast_slice(&args),
                0,
                D3D11_RESOURCE_MISC_DRAWINDIRECT_ARGS,
                0,
            )?;

            ctx_clear_rtv(&fx.ctx, &rtv, &[0.0, 0.0, 0.0, 1.0]);
            ctx_om_set_rtvs(&fx.ctx, &[&rtv], None);
            ctx_rs_set_viewport(&fx.ctx, &make_vp(SZ, SZ));
            ctx_rs_set_state(&fx.ctx, Some(&fx.rs_cull_none));
            ctx_ia_set_input_layout(&fx.ctx, Some(&il));
            ctx_ia_set_vbs(&fx.ctx, 0, &[Some(&vb)], &[8], &[0]);
            ctx_ia_set_ib(&fx.ctx, Some(&ib), DXGI_FORMAT_R16_UINT, 0);
            ctx_ia_set_topology(&fx.ctx, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
            ctx_vs_set_shader(&fx.ctx, Some(&vs));
            ctx_ps_set_shader(&fx.ctx, Some(&ps));
            ctx_draw_indexed_instanced_indirect(&fx.ctx, &args_buf, 0);

            let px = fx.readback_tex2d(&rt, SZ, SZ, DXGI_FORMAT_R8G8B8A8_UNORM, 4)?;
            assert_rgba_px(&px, SZ, 16, 16, [255, 0, 0, 255], 2, "ind_idx_tl")?;
            assert_rgba_px(&px, SZ, 48, 16, [0, 255, 0, 255], 2, "ind_idx_tr")?;
            assert_rgba_px(&px, SZ, 16, 48, [0, 0, 255, 255], 2, "ind_idx_bl")?;
            assert_rgba_px(&px, SZ, 48, 48, [255, 255, 0, 255], 2, "ind_idx_br")?;
            Ok(TestMetrics {
                crc32: Some(crc32(&px)),
                notes: "DrawIndexedInstancedIndirect (4 quadrants) exact".into(),
                ..Default::default()
            })
        },
    );

    // 33. dx11_pipe_uav_clear_float
    run_fx(
        fx,
        "dx11_pipe_uav_clear_float",
        cfg,
        wd,
        results,
        |fx, _, _| {
            const SZ: u32 = 32;
            let tex = d3d11_create_texture2d(
                &fx.dev,
                &D3D11Texture2DDesc {
                    width: SZ,
                    height: SZ,
                    mip_levels: 1,
                    array_size: 1,
                    format: DXGI_FORMAT_R8G8B8A8_UNORM,
                    sample_desc: DxgiSampleDesc {
                        count: 1,
                        quality: 0,
                    },
                    usage: D3D11_USAGE_DEFAULT,
                    bind_flags: D3D11_BIND_UNORDERED_ACCESS,
                    cpu_access_flags: 0,
                    misc_flags: 0,
                },
                None,
            )?;
            let uav = d3d11_create_uav(
                &fx.dev,
                &tex,
                Some(&D3D11UavDesc {
                    format: DXGI_FORMAT_R8G8B8A8_UNORM,
                    view_dimension: D3D11_UAV_DIMENSION_TEXTURE2D,
                    u: [0, 0, 0],
                }),
            )?;
            ctx_clear_uav_float(&fx.ctx, &uav, &[0.25, 0.5, 0.75, 1.0]);
            let px = fx.readback_tex2d(&tex, SZ, SZ, DXGI_FORMAT_R8G8B8A8_UNORM, 4)?;
            assert_rgba_px(&px, SZ, 16, 16, [64, 128, 191, 255], 2, "clear_uav_float")?;
            Ok(TestMetrics {
                crc32: Some(crc32(&px)),
                notes: "ClearUnorderedAccessViewFloat on Texture2D UAV exact".into(),
                ..Default::default()
            })
        },
    );

    // 34. dx11_pipe_so_multi_slot
    run_fx(
        fx,
        "dx11_pipe_so_multi_slot",
        cfg,
        wd,
        results,
        |fx, _, _| {
            const SZ: u32 = 32;
            // Use distinct VS bytecode (`VSMainMulti`) so DXVK's passthrough-SO shader cache
            // does not collide with `dx11_pipe_so_vs_draw_auto`'s 1-slot SO shader on the same device.
            let vs_so_blob = fx.get_blob(
                "adv_so_vs_multi",
                "vs_5_0",
                HLSL_SO_VS_DRAW_AUTO,
                b"VSMainMulti\0",
                b"vs_5_0\0",
            )?;
            let vs_so = d3d11_create_vs(&fx.dev, blob_bytes(&vs_so_blob))?;
            let decls = [
                D3D11SoDeclarationEntry {
                    stream: 0,
                    semantic_name: c"POSITION".as_ptr(),
                    semantic_index: 0,
                    start_component: 0,
                    component_count: 4,
                    output_slot: 0,
                },
                D3D11SoDeclarationEntry {
                    stream: 0,
                    semantic_name: c"COLOR".as_ptr(),
                    semantic_index: 0,
                    start_component: 0,
                    component_count: 4,
                    output_slot: 1,
                },
            ];
            let gs_so = d3d11_create_gs_with_so(
                &fx.dev,
                blob_bytes(&vs_so_blob),
                &decls,
                &[16, 16],
                D3D11_SO_NO_RASTERIZED_STREAM,
            )?;
            let so_desc = D3D11BufferDesc {
                byte_width: 16 * 8,
                usage: D3D11_USAGE_DEFAULT,
                bind_flags: D3D11_BIND_STREAM_OUTPUT | D3D11_BIND_VERTEX_BUFFER,
                cpu_access_flags: 0,
                misc_flags: 0,
                structure_byte_stride: 0,
            };
            let so_pos = d3d11_create_buffer(&fx.dev, &so_desc, None)?;
            let so_col = d3d11_create_buffer(&fx.dev, &so_desc, None)?;

            ctx_om_set_rtvs(&fx.ctx, &[], None);
            ctx_ia_set_input_layout(&fx.ctx, None);
            ctx_ia_set_topology(&fx.ctx, D3D_PRIMITIVE_TOPOLOGY_POINTLIST);
            ctx_vs_set_shader(&fx.ctx, Some(&vs_so));
            ctx_gs_set_shader(&fx.ctx, Some(&gs_so));
            ctx_ps_set_shader(&fx.ctx, None);
            ctx_so_set_targets(&fx.ctx, &[Some(&so_pos), Some(&so_col)], &[0, 0]);
            ctx_draw(&fx.ctx, 3, 0);
            ctx_so_set_targets(&fx.ctx, &[], &[]);
            ctx_gs_set_shader(&fx.ctx, None);

            let vs_draw_blob = fx.get_blob(
                "adv_so_vs_draw",
                "vs_5_0",
                HLSL_SO_VS_DRAW_AUTO,
                b"VSDraw\0",
                b"vs_5_0\0",
            )?;
            let vs_draw = d3d11_create_vs(&fx.dev, blob_bytes(&vs_draw_blob))?;
            let ps_draw = fx.get_ps("adv_so_ps_draw", HLSL_SO_VS_DRAW_AUTO, b"PSDraw\0")?;
            let il = d3d11_create_input_layout(
                &fx.dev,
                &[
                    D3D11InputElementDesc {
                        semantic_name: c"POSITION".as_ptr(),
                        semantic_index: 0,
                        format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                        input_slot: 0,
                        aligned_byte_offset: 0,
                        input_slot_class: D3D11_INPUT_PER_VERTEX_DATA,
                        instance_data_step_rate: 0,
                    },
                    D3D11InputElementDesc {
                        semantic_name: c"COLOR".as_ptr(),
                        semantic_index: 0,
                        format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                        input_slot: 1,
                        aligned_byte_offset: 0,
                        input_slot_class: D3D11_INPUT_PER_VERTEX_DATA,
                        instance_data_step_rate: 0,
                    },
                ],
                blob_bytes(&vs_draw_blob),
            )?;
            let (rt, rtv) = fx.create_rt_tex(SZ, SZ, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
            ctx_clear_rtv(&fx.ctx, &rtv, &[0.0, 0.0, 0.0, 1.0]);
            ctx_om_set_rtvs(&fx.ctx, &[&rtv], None);
            ctx_rs_set_viewport(&fx.ctx, &make_vp(SZ, SZ));
            ctx_rs_set_state(&fx.ctx, Some(&fx.rs_cull_none));
            ctx_ia_set_input_layout(&fx.ctx, Some(&il));
            ctx_ia_set_vbs(&fx.ctx, 0, &[Some(&so_pos), Some(&so_col)], &[16, 16], &[0, 0]);
            ctx_ia_set_topology(&fx.ctx, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
            ctx_vs_set_shader(&fx.ctx, Some(&vs_draw));
            ctx_ps_set_shader(&fx.ctx, Some(&ps_draw));
            ctx_draw_auto(&fx.ctx);

            let px = fx.readback_tex2d(&rt, SZ, SZ, DXGI_FORMAT_R8G8B8A8_UNORM, 4)?;
            assert_rgba_px(&px, SZ, 16, 16, [77, 217, 115, 255], 3, "so_multi_slot")?;
            Ok(TestMetrics {
                crc32: Some(crc32(&px)),
                notes: "Multi-slot StreamOutput (slot0=POS, slot1=COL) -> DrawAuto() exact".into(),
                ..Default::default()
            })
        },
    );
}

// =============================================================================
// Part 2: Extended Formats (35..48) & Shader Intrinsics / States (49..68)
// =============================================================================

const HLSL_SNORM_SAMPLE_PS: &str = r#"
Texture2D g_tex : register(t0);
SamplerState g_samp : register(s0);
struct VSOut { float4 pos : SV_Position; float2 uv : TEXCOORD0; };
float4 PSMain(VSOut inp) : SV_Target {
    float4 c = g_tex.Sample(g_samp, inp.uv);
    return float4(c.rgb * 0.5 + 0.5, 1.0);
}
"#;

const HLSL_INT_OUT_PS: &str = r#"
struct VSOut { float4 pos : SV_Position; float2 uv : TEXCOORD0; };
uint PSU16(VSOut inp) : SV_Target { return 42424u; }
uint4 PSU16x4(VSOut inp) : SV_Target { return uint4(1000u, 20000u, 40000u, 65000u); }
int PSS32(VSOut inp) : SV_Target { return -1234567; }
int4 PSS32x4(VSOut inp) : SV_Target { return int4(-100000, 0, 123456, -7777); }
"#;

const HLSL_CUBE_ARRAY_PS: &str = r#"
TextureCubeArray g_cubes : register(t0);
SamplerState g_samp : register(s0);
cbuffer CubeCB : register(b0) { float4 u_dir_idx; };
struct VSOut { float4 pos : SV_Position; float2 uv : TEXCOORD0; };
float4 PSMain(VSOut inp) : SV_Target {
    return g_cubes.SampleLevel(g_samp, u_dir_idx, 0);
}
"#;

const HLSL_TYPED_BUF_SRV_PS: &str = r#"
Buffer<float4> g_buf : register(t0);
struct VSOut { float4 pos : SV_Position; float2 uv : TEXCOORD0; };
float4 PSMain(VSOut inp) : SV_Target {
    uint q = (inp.uv.x >= 0.5 ? 1u : 0u) + (inp.uv.y >= 0.5 ? 2u : 0u);
    return g_buf[q];
}
"#;

const HLSL_TYPED_BUF_UAV_CS: &str = r#"
RWBuffer<uint> g_out : register(u0);
[numthreads(64, 1, 1)]
void CSMain(uint3 tid : SV_DispatchThreadID) {
    g_out[tid.x] = tid.x * 7u + 3u;
}
"#;

const HLSL_DDX_DDY_PS: &str = r#"
struct VSOut { float4 pos : SV_Position; float2 uv : TEXCOORD0; };
float4 PSMain(VSOut inp) : SV_Target {
    float dx = abs(ddx(inp.uv.x)) * 32.0; // on 64x64 RT => 32/64 = 0.5 (~128)
    float dy = abs(ddy(inp.uv.y)) * 48.0; // on 64x64 RT => 48/64 = 0.75 (~191)
    return float4(dx, dy, 0.25, 1.0);
}
"#;

const HLSL_SAMPLE_GRAD_BIAS_PS: &str = r#"
Texture2D g_tex : register(t0);
SamplerState g_samp : register(s0);
struct VSOut { float4 pos : SV_Position; float2 uv : TEXCOORD0; };
float4 PSGrad(VSOut inp) : SV_Target {
    float g = (inp.uv.x < 0.5) ? (1.0 / 64.0) : (4.0 / 64.0);
    return g_tex.SampleGrad(g_samp, inp.uv, float2(g, 0.0), float2(0.0, g));
}
float4 PSBias(VSOut inp) : SV_Target {
    float b = (inp.uv.x < 0.5) ? 0.0 : 2.0;
    return g_tex.SampleBias(g_samp, inp.uv, b);
}
float4 PSGather(VSOut inp) : SV_Target {
    return g_tex.GatherRed(g_samp, float2(0.25, 0.25));
}
"#;

const HLSL_GS_VP_ARRAY: &str = r#"
struct VSOut { float4 pos : POSITION; };
struct GSOut {
    float4 pos : SV_Position;
    float4 col : COLOR0;
    uint vp : SV_ViewportArrayIndex;
};
VSOut VSMain(uint vid : SV_VertexID) {
    VSOut o;
    o.pos = float4(0, 0, 0, 1);
    return o;
}
[maxvertexcount(12)]
void GSMain(point VSOut inp[1], inout TriangleStream<GSOut> stream) {
    float4 cols[4] = {
        float4(1, 0, 0, 1),
        float4(0, 1, 0, 1),
        float4(0, 0, 1, 1),
        float4(1, 1, 0, 1)
    };
    float2 tri[3] = { float2(-1, -1), float2(-1, 3), float2(3, -1) };
    [unroll]
    for (uint v = 0; v < 4; ++v) {
        [unroll]
        for (uint i = 0; i < 3; ++i) {
            GSOut o;
            o.pos = float4(tri[i], 0.0, 1.0);
            o.col = cols[v];
            o.vp = v;
            stream.Append(o);
        }
        stream.RestartStrip();
    }
}
float4 PSMain(GSOut inp) : SV_Target { return inp.col; }
"#;

const HLSL_GS_RT_ARRAY: &str = r#"
struct VSOut { float4 pos : POSITION; };
struct GSOut {
    float4 pos : SV_Position;
    float4 col : COLOR0;
    uint rt : SV_RenderTargetArrayIndex;
};
VSOut VSMain(uint vid : SV_VertexID) {
    VSOut o;
    o.pos = float4(0, 0, 0, 1);
    return o;
}
[maxvertexcount(12)]
void GSMain(point VSOut inp[1], inout TriangleStream<GSOut> stream) {
    float4 cols[4] = {
        float4(1, 0, 0, 1),
        float4(0, 1, 0, 1),
        float4(0, 0, 1, 1),
        float4(1, 0, 1, 1)
    };
    float2 tri[3] = { float2(-1, -1), float2(-1, 3), float2(3, -1) };
    [unroll]
    for (uint s = 0; s < 4; ++s) {
        [unroll]
        for (uint i = 0; i < 3; ++i) {
            GSOut o;
            o.pos = float4(tri[i], 0.0, 1.0);
            o.col = cols[s];
            o.rt = s;
            stream.Append(o);
        }
        stream.RestartStrip();
    }
}
float4 PSMain(GSOut inp) : SV_Target { return inp.col; }
"#;

const HLSL_FRONT_FACE: &str = r#"
struct VSOut { float4 pos : SV_Position; };
VSOut VSMain(uint vid : SV_VertexID) {
    // Left half: CW triangle (front-facing). Right half: CCW triangle (back-facing).
    float2 pts[6] = {
        float2(-0.95, -0.95), float2(-0.95,  0.95), float2(-0.05,  0.95),
        float2( 0.05, -0.95), float2( 0.95,  0.95), float2( 0.05,  0.95)
    };
    VSOut o;
    o.pos = float4(pts[vid], 0.0, 1.0);
    return o;
}
float4 PSMain(VSOut inp, bool isFront : SV_IsFrontFace) : SV_Target {
    return isFront ? float4(0.0, 1.0, 0.0, 1.0) : float4(0.0, 0.0, 1.0, 1.0);
}
"#;

const HLSL_BITCAST_CS: &str = r#"
RWStructuredBuffer<uint> g_out : register(u0);
[numthreads(1, 1, 1)]
void CSMain(uint3 tid : SV_DispatchThreadID) {
    float f = asfloat(0x3F800000u); // 1.0f
    g_out[0] = asuint(f * 2.0f);    // 0x40000000
    uint h = f32tof16(1.5f);        // 0x3E00
    g_out[1] = h;
    g_out[2] = asuint(f16tof32(h)); // 0x3FC00000
    g_out[3] = countbits(0xF0F00F0Fu);    // 16
    g_out[4] = firstbithigh(0x00100000u); // 20
    g_out[5] = reversebits(0x80000003u);  // 0xC0000001
}
"#;

const HLSL_CLIP_PS: &str = r#"
struct VSOut { float4 pos : SV_Position; float2 uv : TEXCOORD0; };
float4 PSMain(VSOut inp) : SV_Target {
    clip(inp.uv.x - 0.5);
    return float4(0.0, 1.0, 0.0, 1.0);
}
"#;

const HLSL_SV_DEPTH_PS: &str = r#"
struct VSOut { float4 pos : SV_Position; float2 uv : TEXCOORD0; };
struct PSOut {
    float4 col : SV_Target;
    float  dep : SV_Depth;
};
PSOut PSMain(VSOut inp) {
    PSOut o;
    o.col = float4(0.0, 1.0, 0.0, 1.0);
    o.dep = (inp.uv.x < 0.5) ? 0.2 : 0.8;
    return o;
}
"#;

const HLSL_SLOPE_QUAD: &str = r#"
cbuffer ColCB : register(b0) { float4 u_col; };
struct VSOut { float4 pos : SV_Position; };
VSOut VSMain(uint vid : SV_VertexID) {
    // Sloped fullscreen quad: z=0.2 on left (x=-1), z=0.8 on right (x=+1)
    float3 pts[6] = {
        float3(-1, -1, 0.2), float3(-1, 1, 0.2), float3(1, 1, 0.8),
        float3(-1, -1, 0.2), float3( 1, 1, 0.8), float3(1, -1, 0.8)
    };
    VSOut o;
    o.pos = float4(pts[vid], 1.0);
    return o;
}
float4 PSMain(VSOut inp) : SV_Target { return u_col; }
"#;

const HLSL_VS_SRV_FETCH: &str = r#"
StructuredBuffer<float4> g_verts : register(t0);
struct VSOut { float4 pos : SV_Position; float4 col : COLOR0; };
VSOut VSMain(uint vid : SV_VertexID) {
    VSOut o;
    o.pos = g_verts[vid * 2];
    o.col = g_verts[vid * 2 + 1];
    return o;
}
float4 PSMain(VSOut inp) : SV_Target { return inp.col; }
"#;

const HLSL_DS_SRV_DISP: &str = r#"
Texture2D g_height : register(t0);
SamplerState g_samp : register(s0);
struct VSOut { float2 pos : POSITION; };
VSOut VSMain(uint vid : SV_VertexID) {
    VSOut o;
    if (vid == 0) o.pos = float2(-1.0, 1.0);
    else if (vid == 1) o.pos = float2(1.0, 1.0);
    else if (vid == 2) o.pos = float2(-1.0, -1.0);
    else o.pos = float2(1.0, -1.0);
    return o;
}
struct PatchConst {
    float edges[4]  : SV_TessFactor;
    float inside[2] : SV_InsideTessFactor;
};
PatchConst HSPatch(InputPatch<VSOut, 4> patch) {
    PatchConst pc;
    pc.edges[0] = 2.0; pc.edges[1] = 2.0; pc.edges[2] = 2.0; pc.edges[3] = 2.0;
    pc.inside[0] = 2.0; pc.inside[1] = 2.0;
    return pc;
}
[domain("quad")]
[partitioning("integer")]
[outputtopology("triangle_cw")]
[outputcontrolpoints(4)]
[patchconstantfunc("HSPatch")]
VSOut HSMain(InputPatch<VSOut, 4> patch, uint i : SV_OutputControlPointID) { return patch[i]; }
struct DSOut { float4 pos : SV_Position; float4 col : COLOR0; };
[domain("quad")]
DSOut DSMain(PatchConst pc, float2 uv : SV_DomainLocation, const OutputPatch<VSOut, 4> patch) {
    float2 top = lerp(patch[0].pos, patch[1].pos, uv.x);
    float2 bot = lerp(patch[2].pos, patch[3].pos, uv.x);
    float2 p = lerp(top, bot, uv.y);
    float4 h = g_height.SampleLevel(g_samp, uv, 0);
    DSOut o;
    o.pos = float4(p, 0.0, 1.0);
    o.col = h;
    return o;
}
float4 PSMain(DSOut inp) : SV_Target { return inp.col; }
"#;

const HLSL_CUBE_MIP_PS: &str = r#"
TextureCube g_cube : register(t0);
SamplerState g_samp : register(s0);
cbuffer MipCB : register(b0) { float4 u_mip; };
struct VSOut { float4 pos : SV_Position; float2 uv : TEXCOORD0; };
float4 PSMain(VSOut inp) : SV_Target {
    return g_cube.SampleLevel(g_samp, float3(1.0, 0.0, 0.0), u_mip.x);
}
"#;

const HLSL_TEX2DMS_LOAD_PS: &str = r#"
Texture2DMS<float4, 4> g_ms : register(t0);
struct VSOut { float4 pos : SV_Position; float2 uv : TEXCOORD0; };
float4 PSMain(VSOut inp) : SV_Target {
    int2 xy = int2(inp.pos.xy);
    float4 sum = g_ms.Load(xy, 0) + g_ms.Load(xy, 1) + g_ms.Load(xy, 2) + g_ms.Load(xy, 3);
    return sum * 0.25;
}
"#;

fn create_4mip_rgba8_tex(fx: &Dx11Fixture) -> Result<(ComPtr, ComPtr), String> {
    let mip_cols: [[u8; 4]; 4] = [
        [255, 0, 0, 255],   // mip 0 (64x64): red
        [0, 255, 0, 255],   // mip 1 (32x32): green
        [0, 0, 255, 255],   // mip 2 (16x16): blue
        [255, 255, 0, 255], // mip 3 (8x8): yellow
    ];
    let mut bufs = Vec::with_capacity(4);
    let mut pitches = Vec::with_capacity(4);
    for (lvl, &c) in mip_cols.iter().enumerate() {
        let sz = 64usize >> lvl;
        let mut b = Vec::with_capacity(sz * sz * 4);
        for _ in 0..(sz * sz) {
            b.extend_from_slice(&c);
        }
        pitches.push((sz * 4) as u32);
        bufs.push(b);
    }
    let init: Vec<D3D11SubresourceData> = bufs
        .iter()
        .zip(pitches.iter())
        .map(|(b, &p)| D3D11SubresourceData {
            p_sys_mem: b.as_ptr().cast(),
            sys_mem_pitch: p,
            sys_mem_slice_pitch: 0,
        })
        .collect();
    let tex = d3d11_create_texture2d(
        &fx.dev,
        &D3D11Texture2DDesc {
            width: 64,
            height: 64,
            mip_levels: 4,
            array_size: 1,
            format: DXGI_FORMAT_R8G8B8A8_UNORM,
            sample_desc: DxgiSampleDesc {
                count: 1,
                quality: 0,
            },
            usage: D3D11_USAGE_DEFAULT,
            bind_flags: D3D11_BIND_SHADER_RESOURCE,
            cpu_access_flags: 0,
            misc_flags: 0,
        },
        Some(&init),
    )?;
    let srv = d3d11_create_srv(&fx.dev, &tex, None)?;
    Ok((tex, srv))
}

fn run_extra_format_tests(
    fx: &mut Dx11Fixture,
    cfg: &SuiteConfig,
    wd: &WatchdogHandle,
    results: &mut Vec<TestResult>,
) {
    // 35. dx11_fmt_r8_snorm
    run_fx(fx, "dx11_fmt_r8_snorm", cfg, wd, results, |fx, _, _| {
        const SZ: u32 = 32;
        let mut data = vec![0u8; (SZ * SZ) as usize];
        for y in 0..SZ {
            for x in 0..SZ {
                let v: i8 = match (x >= 16, y >= 16) {
                    (false, false) => -127,
                    (true, false) => 0,
                    (false, true) => 64,
                    (true, true) => 127,
                };
                data[(y * SZ + x) as usize] = v as u8;
            }
        }
        let tex = d3d11_create_texture2d(
            &fx.dev,
            &D3D11Texture2DDesc {
                width: SZ,
                height: SZ,
                mip_levels: 1,
                array_size: 1,
                format: DXGI_FORMAT_R8_SNORM,
                sample_desc: DxgiSampleDesc {
                    count: 1,
                    quality: 0,
                },
                usage: D3D11_USAGE_DEFAULT,
                bind_flags: D3D11_BIND_SHADER_RESOURCE,
                cpu_access_flags: 0,
                misc_flags: 0,
            },
            Some(&[D3D11SubresourceData {
                p_sys_mem: data.as_ptr().cast(),
                sys_mem_pitch: SZ,
                sys_mem_slice_pitch: 0,
            }]),
        )?;
        let srv = d3d11_create_srv(&fx.dev, &tex, None)?;
        let (rt, rtv) = fx.create_rt_tex(SZ, SZ, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
        let samp = d3d11_create_sampler_state(&fx.dev, &D3D11SamplerDesc::default())?;
        let vs = fx.fs_vs()?;
        let ps = fx.get_ps("adv_snorm_ps", HLSL_SNORM_SAMPLE_PS, b"PSMain\0")?;

        ctx_om_set_rtvs(&fx.ctx, &[&rtv], None);
        ctx_rs_set_viewport(&fx.ctx, &make_vp(SZ, SZ));
        ctx_rs_set_state(&fx.ctx, Some(&fx.rs_cull_none));
        ctx_ia_set_input_layout(&fx.ctx, None);
        ctx_ia_set_topology(&fx.ctx, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        ctx_vs_set_shader(&fx.ctx, Some(&vs));
        ctx_ps_set_shader(&fx.ctx, Some(&ps));
        ctx_ps_set_srvs(&fx.ctx, 0, &[Some(&srv)]);
        ctx_ps_set_samplers(&fx.ctx, 0, &[Some(&samp)]);
        ctx_draw(&fx.ctx, 3, 0);

        let px = fx.readback_tex2d(&rt, SZ, SZ, DXGI_FORMAT_R8G8B8A8_UNORM, 4)?;
        assert_rgba_px(&px, SZ, 8, 8, [0, 128, 128, 255], 3, "r8_snorm_neg")?;
        assert_rgba_px(&px, SZ, 24, 8, [128, 128, 128, 255], 3, "r8_snorm_zero")?;
        assert_rgba_px(&px, SZ, 8, 24, [192, 128, 128, 255], 3, "r8_snorm_half")?;
        assert_rgba_px(&px, SZ, 24, 24, [255, 128, 128, 255], 3, "r8_snorm_pos")?;
        Ok(TestMetrics {
            crc32: Some(crc32(&px)),
            notes: "R8_SNORM signed [-1, 0, +0.5, +1] exact".into(),
            ..Default::default()
        })
    });

    // 36. dx11_fmt_r8g8b8a8_snorm
    run_fx(
        fx,
        "dx11_fmt_r8g8b8a8_snorm",
        cfg,
        wd,
        results,
        |fx, _, _| {
            const SZ: u32 = 16;
            let (rt, rtv) = fx.create_rt_tex(SZ, SZ, DXGI_FORMAT_R8G8B8A8_SNORM, 0)?;
            fx.draw_solid_fullscreen(&rtv, SZ, SZ, [-1.0, 0.0, 0.5, 1.0], None, 0.0)?;
            let raw = fx.readback_tex2d(&rt, SZ, SZ, DXGI_FORMAT_R8G8B8A8_SNORM, 4)?;
            let idx = ((8 * SZ + 8) * 4) as usize;
            let got = [
                raw[idx] as i8,
                raw[idx + 1] as i8,
                raw[idx + 2] as i8,
                raw[idx + 3] as i8,
            ];
            let exp = [-127i8, 0, 64, 127];
            for c in 0..4 {
                if (got[c] as i32 - exp[c] as i32).abs() > 2 {
                    return Err(format!("R8G8B8A8_SNORM mismatch: got {got:?} exp {exp:?}"));
                }
            }
            Ok(TestMetrics {
                crc32: Some(crc32(&raw)),
                notes: format!("R8G8B8A8_SNORM RT readback {got:?} exact"),
                ..Default::default()
            })
        },
    );

    // 37. dx11_fmt_r16_unorm
    run_fx(fx, "dx11_fmt_r16_unorm", cfg, wd, results, |fx, _, _| {
        const SZ: u32 = 16;
        let (rt, rtv) = fx.create_rt_tex(SZ, SZ, DXGI_FORMAT_R16_UNORM, 0)?;
        fx.draw_solid_fullscreen(&rtv, SZ, SZ, [0.25, 0.0, 0.0, 1.0], None, 0.0)?;
        let raw = fx.readback_tex2d(&rt, SZ, SZ, DXGI_FORMAT_R16_UNORM, 2)?;
        let idx = ((8 * SZ + 8) * 2) as usize;
        let v = u16::from_le_bytes([raw[idx], raw[idx + 1]]);
        if v.abs_diff(16384) > 32 {
            return Err(format!("R16_UNORM got {v} expected ~16384"));
        }
        Ok(TestMetrics {
            crc32: Some(crc32(&raw)),
            notes: format!("R16_UNORM readback={v} exact"),
            ..Default::default()
        })
    });

    // 38. dx11_fmt_r16g16_unorm
    run_fx(fx, "dx11_fmt_r16g16_unorm", cfg, wd, results, |fx, _, _| {
        const SZ: u32 = 16;
        let (rt, rtv) = fx.create_rt_tex(SZ, SZ, DXGI_FORMAT_R16G16_UNORM, 0)?;
        fx.draw_solid_fullscreen(&rtv, SZ, SZ, [0.25, 0.75, 0.0, 1.0], None, 0.0)?;
        let raw = fx.readback_tex2d(&rt, SZ, SZ, DXGI_FORMAT_R16G16_UNORM, 4)?;
        let idx = ((8 * SZ + 8) * 4) as usize;
        let r = u16::from_le_bytes([raw[idx], raw[idx + 1]]);
        let g = u16::from_le_bytes([raw[idx + 2], raw[idx + 3]]);
        if r.abs_diff(16384) > 32 || g.abs_diff(49151) > 32 {
            return Err(format!("R16G16_UNORM got ({r},{g}) exp (16384,49151)"));
        }
        Ok(TestMetrics {
            crc32: Some(crc32(&raw)),
            notes: format!("R16G16_UNORM readback=({r},{g}) exact"),
            ..Default::default()
        })
    });

    // 39. dx11_fmt_r16g16b16a16_unorm
    run_fx(
        fx,
        "dx11_fmt_r16g16b16a16_unorm",
        cfg,
        wd,
        results,
        |fx, _, _| {
            const SZ: u32 = 16;
            let (rt, rtv) = fx.create_rt_tex(SZ, SZ, DXGI_FORMAT_R16G16B16A16_UNORM, 0)?;
            fx.draw_solid_fullscreen(&rtv, SZ, SZ, [0.25, 0.5, 0.75, 1.0], None, 0.0)?;
            let raw = fx.readback_tex2d(&rt, SZ, SZ, DXGI_FORMAT_R16G16B16A16_UNORM, 8)?;
            let idx = ((8 * SZ + 8) * 8) as usize;
            let vals = [
                u16::from_le_bytes([raw[idx], raw[idx + 1]]),
                u16::from_le_bytes([raw[idx + 2], raw[idx + 3]]),
                u16::from_le_bytes([raw[idx + 4], raw[idx + 5]]),
                u16::from_le_bytes([raw[idx + 6], raw[idx + 7]]),
            ];
            let exp = [16384u16, 32768, 49151, 65535];
            for c in 0..4 {
                if vals[c].abs_diff(exp[c]) > 32 {
                    return Err(format!("RGBA16_UNORM got {vals:?} exp {exp:?}"));
                }
            }
            Ok(TestMetrics {
                crc32: Some(crc32(&raw)),
                notes: format!("R16G16B16A16_UNORM readback={vals:?} exact"),
                ..Default::default()
            })
        },
    );

    // 40. dx11_fmt_r16_uint
    run_fx(fx, "dx11_fmt_r16_uint", cfg, wd, results, |fx, _, _| {
        const SZ: u32 = 16;
        let (rt, rtv) = fx.create_rt_tex(SZ, SZ, DXGI_FORMAT_R16_UINT, 0)?;
        let vs = fx.fs_vs()?;
        let ps = fx.get_ps("adv_ps_u16", HLSL_INT_OUT_PS, b"PSU16\0")?;
        ctx_om_set_rtvs(&fx.ctx, &[&rtv], None);
        ctx_rs_set_viewport(&fx.ctx, &make_vp(SZ, SZ));
        ctx_rs_set_state(&fx.ctx, Some(&fx.rs_cull_none));
        ctx_ia_set_input_layout(&fx.ctx, None);
        ctx_ia_set_topology(&fx.ctx, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        ctx_vs_set_shader(&fx.ctx, Some(&vs));
        ctx_ps_set_shader(&fx.ctx, Some(&ps));
        ctx_draw(&fx.ctx, 3, 0);

        let raw = fx.readback_tex2d(&rt, SZ, SZ, DXGI_FORMAT_R16_UINT, 2)?;
        let idx = ((8 * SZ + 8) * 2) as usize;
        let v = u16::from_le_bytes([raw[idx], raw[idx + 1]]);
        if v != 42424 {
            return Err(format!("R16_UINT got {v} exp 42424"));
        }
        Ok(TestMetrics {
            crc32: Some(crc32(&raw)),
            notes: "R16_UINT exact 42424".into(),
            ..Default::default()
        })
    });

    // 41. dx11_fmt_r16g16b16a16_uint
    run_fx(
        fx,
        "dx11_fmt_r16g16b16a16_uint",
        cfg,
        wd,
        results,
        |fx, _, _| {
            const SZ: u32 = 16;
            let (rt, rtv) = fx.create_rt_tex(SZ, SZ, DXGI_FORMAT_R16G16B16A16_UINT, 0)?;
            let vs = fx.fs_vs()?;
            let ps = fx.get_ps("adv_ps_u16x4", HLSL_INT_OUT_PS, b"PSU16x4\0")?;
            ctx_om_set_rtvs(&fx.ctx, &[&rtv], None);
            ctx_rs_set_viewport(&fx.ctx, &make_vp(SZ, SZ));
            ctx_rs_set_state(&fx.ctx, Some(&fx.rs_cull_none));
            ctx_ia_set_input_layout(&fx.ctx, None);
            ctx_ia_set_topology(&fx.ctx, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
            ctx_vs_set_shader(&fx.ctx, Some(&vs));
            ctx_ps_set_shader(&fx.ctx, Some(&ps));
            ctx_draw(&fx.ctx, 3, 0);

            let raw = fx.readback_tex2d(&rt, SZ, SZ, DXGI_FORMAT_R16G16B16A16_UINT, 8)?;
            let idx = ((8 * SZ + 8) * 8) as usize;
            let got = [
                u16::from_le_bytes([raw[idx], raw[idx + 1]]),
                u16::from_le_bytes([raw[idx + 2], raw[idx + 3]]),
                u16::from_le_bytes([raw[idx + 4], raw[idx + 5]]),
                u16::from_le_bytes([raw[idx + 6], raw[idx + 7]]),
            ];
            if got != [1000, 20000, 40000, 65000] {
                return Err(format!("RGBA16_UINT got {got:?}"));
            }
            Ok(TestMetrics {
                crc32: Some(crc32(&raw)),
                notes: "R16G16B16A16_UINT exact [1000,20000,40000,65000]".into(),
                ..Default::default()
            })
        },
    );

    // 42. dx11_fmt_r32_sint
    run_fx(fx, "dx11_fmt_r32_sint", cfg, wd, results, |fx, _, _| {
        const SZ: u32 = 16;
        let (rt, rtv) = fx.create_rt_tex(SZ, SZ, DXGI_FORMAT_R32_SINT, 0)?;
        let vs = fx.fs_vs()?;
        let ps = fx.get_ps("adv_ps_s32", HLSL_INT_OUT_PS, b"PSS32\0")?;
        ctx_om_set_rtvs(&fx.ctx, &[&rtv], None);
        ctx_rs_set_viewport(&fx.ctx, &make_vp(SZ, SZ));
        ctx_rs_set_state(&fx.ctx, Some(&fx.rs_cull_none));
        ctx_ia_set_input_layout(&fx.ctx, None);
        ctx_ia_set_topology(&fx.ctx, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        ctx_vs_set_shader(&fx.ctx, Some(&vs));
        ctx_ps_set_shader(&fx.ctx, Some(&ps));
        ctx_draw(&fx.ctx, 3, 0);

        let raw = fx.readback_tex2d(&rt, SZ, SZ, DXGI_FORMAT_R32_SINT, 4)?;
        let idx = ((8 * SZ + 8) * 4) as usize;
        let v = i32::from_le_bytes([raw[idx], raw[idx + 1], raw[idx + 2], raw[idx + 3]]);
        if v != -1_234_567 {
            return Err(format!("R32_SINT got {v} exp -1234567"));
        }
        Ok(TestMetrics {
            crc32: Some(crc32(&raw)),
            notes: "R32_SINT exact -1234567".into(),
            ..Default::default()
        })
    });

    // 43. dx11_fmt_r32g32b32a32_sint
    run_fx(
        fx,
        "dx11_fmt_r32g32b32a32_sint",
        cfg,
        wd,
        results,
        |fx, _, _| {
            const SZ: u32 = 16;
            let (rt, rtv) = fx.create_rt_tex(SZ, SZ, DXGI_FORMAT_R32G32B32A32_SINT, 0)?;
            let vs = fx.fs_vs()?;
            let ps = fx.get_ps("adv_ps_s32x4", HLSL_INT_OUT_PS, b"PSS32x4\0")?;
            ctx_om_set_rtvs(&fx.ctx, &[&rtv], None);
            ctx_rs_set_viewport(&fx.ctx, &make_vp(SZ, SZ));
            ctx_rs_set_state(&fx.ctx, Some(&fx.rs_cull_none));
            ctx_ia_set_input_layout(&fx.ctx, None);
            ctx_ia_set_topology(&fx.ctx, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
            ctx_vs_set_shader(&fx.ctx, Some(&vs));
            ctx_ps_set_shader(&fx.ctx, Some(&ps));
            ctx_draw(&fx.ctx, 3, 0);

            let raw = fx.readback_tex2d(&rt, SZ, SZ, DXGI_FORMAT_R32G32B32A32_SINT, 16)?;
            let idx = ((8 * SZ + 8) * 16) as usize;
            let got = [
                i32::from_le_bytes(raw[idx..idx + 4].try_into().unwrap()),
                i32::from_le_bytes(raw[idx + 4..idx + 8].try_into().unwrap()),
                i32::from_le_bytes(raw[idx + 8..idx + 12].try_into().unwrap()),
                i32::from_le_bytes(raw[idx + 12..idx + 16].try_into().unwrap()),
            ];
            if got != [-100_000, 0, 123_456, -7777] {
                return Err(format!("RGBA32_SINT got {got:?}"));
            }
            Ok(TestMetrics {
                crc32: Some(crc32(&raw)),
                notes: "R32G32B32A32_SINT exact [-100000,0,123456,-7777]".into(),
                ..Default::default()
            })
        },
    );

    // 44. dx11_fmt_b5g6r5_unorm
    run_fx_outcome(
        fx,
        "dx11_fmt_b5g6r5_unorm",
        cfg,
        wd,
        results,
        |fx, _, _| {
            let sup = d3d11_check_format_support(&fx.dev, DXGI_FORMAT_B5G6R5_UNORM).unwrap_or(0);
            let req = D3D11_FORMAT_SUPPORT_TEXTURE2D | D3D11_FORMAT_SUPPORT_SHADER_SAMPLE;
            if (sup & req) != req {
                return CaseOutcome::Skip(format!(
                    "B5G6R5_UNORM unsupported by adapter (support=0x{sup:X})"
                ));
            }
            let mut run = || -> Result<TestMetrics, String> {
                const SZ: u32 = 32;
                let mut data = vec![0u16; (SZ * SZ) as usize];
                for y in 0..SZ {
                    for x in 0..SZ {
                        data[(y * SZ + x) as usize] = match (x >= 16, y >= 16) {
                            (false, false) => 0xF800, // R=31 -> 255,0,0
                            (true, false) => 0x07E0,  // G=63 -> 0,255,0
                            (false, true) => 0x001F,  // B=31 -> 0,0,255
                            (true, true) => 0x8410,   // R=16,G=32,B=16 -> ~132,130,132
                        };
                    }
                }
                let tex = d3d11_create_texture2d(
                    &fx.dev,
                    &D3D11Texture2DDesc {
                        width: SZ,
                        height: SZ,
                        mip_levels: 1,
                        array_size: 1,
                        format: DXGI_FORMAT_B5G6R5_UNORM,
                        sample_desc: DxgiSampleDesc {
                            count: 1,
                            quality: 0,
                        },
                        usage: D3D11_USAGE_DEFAULT,
                        bind_flags: D3D11_BIND_SHADER_RESOURCE,
                        cpu_access_flags: 0,
                        misc_flags: 0,
                    },
                    Some(&[D3D11SubresourceData {
                        p_sys_mem: data.as_ptr().cast(),
                        sys_mem_pitch: SZ * 2,
                        sys_mem_slice_pitch: 0,
                    }]),
                )?;
                let srv = d3d11_create_srv(&fx.dev, &tex, None)?;
                let (rt, rtv) = fx.create_rt_tex(SZ, SZ, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
                let samp = d3d11_create_sampler_state(&fx.dev, &D3D11SamplerDesc::default())?;
                let vs = fx.fs_vs()?;
                let ps = fx.get_ps("adv_sample_scale_ps", HLSL_SAMPLE_SCALE_PS, b"PSMain\0")?;
                let cb = fx.create_dyn_cb(16)?;
                fx.write_dyn_buf(&cb, bytemuck::cast_slice(&[1.0f32, 0.0, 0.0, 0.0]))?;

                ctx_om_set_rtvs(&fx.ctx, &[&rtv], None);
                ctx_rs_set_viewport(&fx.ctx, &make_vp(SZ, SZ));
                ctx_rs_set_state(&fx.ctx, Some(&fx.rs_cull_none));
                ctx_ia_set_input_layout(&fx.ctx, None);
                ctx_ia_set_topology(&fx.ctx, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
                ctx_vs_set_shader(&fx.ctx, Some(&vs));
                ctx_ps_set_shader(&fx.ctx, Some(&ps));
                ctx_ps_set_srvs(&fx.ctx, 0, &[Some(&srv)]);
                ctx_ps_set_samplers(&fx.ctx, 0, &[Some(&samp)]);
                ctx_ps_set_cbs(&fx.ctx, 0, &[Some(&cb)]);
                ctx_draw(&fx.ctx, 3, 0);

                let px = fx.readback_tex2d(&rt, SZ, SZ, DXGI_FORMAT_R8G8B8A8_UNORM, 4)?;
                assert_rgba_px(&px, SZ, 8, 8, [255, 0, 0, 255], 3, "b5g6r5_r")?;
                assert_rgba_px(&px, SZ, 24, 8, [0, 255, 0, 255], 3, "b5g6r5_g")?;
                assert_rgba_px(&px, SZ, 8, 24, [0, 0, 255, 255], 3, "b5g6r5_b")?;
                assert_rgba_px(&px, SZ, 24, 24, [132, 130, 132, 255], 5, "b5g6r5_mid")?;
                Ok(TestMetrics {
                    crc32: Some(crc32(&px)),
                    notes: "B5G6R5_UNORM 4-quadrant exact decode".into(),
                    ..Default::default()
                })
            };
            match run() {
                Ok(m) => CaseOutcome::Pass(m),
                Err(e) => CaseOutcome::Fail {
                    error: e,
                    metrics: TestMetrics::default(),
                },
            }
        },
    );

    // 45. dx11_fmt_r11g11b10_float
    run_fx(
        fx,
        "dx11_fmt_r11g11b10_float",
        cfg,
        wd,
        results,
        |fx, _, _| {
            const SZ: u32 = 16;
            let (hdr_tex, hdr_rtv) = fx.create_rt_tex(
                SZ,
                SZ,
                DXGI_FORMAT_R11G11B10_FLOAT,
                D3D11_BIND_SHADER_RESOURCE,
            )?;
            let hdr_srv = d3d11_create_srv(&fx.dev, &hdr_tex, None)?;
            // Render HDR (2.0, 0.5, 0.25) -> scale by 0.5 in PS -> (1.0, 0.25, 0.125) -> (255, 64, 32, 255)
            fx.draw_solid_fullscreen(&hdr_rtv, SZ, SZ, [2.0, 0.5, 0.25, 1.0], None, 0.0)?;

            let (rt, rtv) = fx.create_rt_tex(SZ, SZ, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
            let samp = d3d11_create_sampler_state(&fx.dev, &D3D11SamplerDesc::default())?;
            let vs = fx.fs_vs()?;
            let ps = fx.get_ps("adv_sample_scale_ps", HLSL_SAMPLE_SCALE_PS, b"PSMain\0")?;
            let cb = fx.create_dyn_cb(16)?;
            fx.write_dyn_buf(&cb, bytemuck::cast_slice(&[0.5f32, 0.0, 0.0, 0.0]))?;

            ctx_om_set_rtvs(&fx.ctx, &[&rtv], None);
            ctx_rs_set_viewport(&fx.ctx, &make_vp(SZ, SZ));
            ctx_vs_set_shader(&fx.ctx, Some(&vs));
            ctx_ps_set_shader(&fx.ctx, Some(&ps));
            ctx_ps_set_srvs(&fx.ctx, 0, &[Some(&hdr_srv)]);
            ctx_ps_set_samplers(&fx.ctx, 0, &[Some(&samp)]);
            ctx_ps_set_cbs(&fx.ctx, 0, &[Some(&cb)]);
            ctx_draw(&fx.ctx, 3, 0);

            let px = fx.readback_tex2d(&rt, SZ, SZ, DXGI_FORMAT_R8G8B8A8_UNORM, 4)?;
            assert_rgba_px(&px, SZ, 8, 8, [255, 64, 32, 255], 3, "r11g11b10_hdr")?;
            Ok(TestMetrics {
                crc32: Some(crc32(&px)),
                notes: "R11G11B10_FLOAT HDR RT -> SRV roundtrip exact".into(),
                ..Default::default()
            })
        },
    );

    // 46. dx11_fmt_texcube_array_2cubes
    run_fx(
        fx,
        "dx11_fmt_texcube_array_2cubes",
        cfg,
        wd,
        results,
        |fx, _, _| {
            const FACE_SZ: u32 = 8;
            let face_colors: [[u8; 4]; 12] = [
                [255, 20, 20, 255],
                [20, 255, 20, 255],
                [20, 20, 255, 255],
                [255, 255, 20, 255],
                [255, 20, 255, 255],
                [20, 255, 255, 255],
                [180, 60, 40, 255],
                [60, 180, 40, 255],
                [40, 60, 180, 255],
                [180, 180, 60, 255],
                [180, 60, 180, 255],
                [60, 180, 180, 255],
            ];
            let mut bufs = Vec::with_capacity(12);
            for &c in &face_colors {
                let mut b = Vec::with_capacity((FACE_SZ * FACE_SZ * 4) as usize);
                for _ in 0..(FACE_SZ * FACE_SZ) {
                    b.extend_from_slice(&c);
                }
                bufs.push(b);
            }
            let init: Vec<D3D11SubresourceData> = bufs
                .iter()
                .map(|b| D3D11SubresourceData {
                    p_sys_mem: b.as_ptr().cast(),
                    sys_mem_pitch: FACE_SZ * 4,
                    sys_mem_slice_pitch: 0,
                })
                .collect();
            let tex = d3d11_create_texture2d(
                &fx.dev,
                &D3D11Texture2DDesc {
                    width: FACE_SZ,
                    height: FACE_SZ,
                    mip_levels: 1,
                    array_size: 12,
                    format: DXGI_FORMAT_R8G8B8A8_UNORM,
                    sample_desc: DxgiSampleDesc {
                        count: 1,
                        quality: 0,
                    },
                    usage: D3D11_USAGE_DEFAULT,
                    bind_flags: D3D11_BIND_SHADER_RESOURCE,
                    cpu_access_flags: 0,
                    misc_flags: D3D11_RESOURCE_MISC_TEXTURECUBE,
                },
                Some(&init),
            )?;
            let srv = d3d11_create_srv(
                &fx.dev,
                &tex,
                Some(&D3D11SrvDesc {
                    format: DXGI_FORMAT_R8G8B8A8_UNORM,
                    view_dimension: D3D11_SRV_DIMENSION_TEXTURECUBEARRAY,
                    u: [0, 1, 0, 2], // MostDetailedMip=0, MipLevels=1, First2DArrayFace=0, NumCubes=2
                }),
            )?;
            let (rt, rtv) = fx.create_rt_tex(8, 8, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
            let samp = d3d11_create_sampler_state(&fx.dev, &D3D11SamplerDesc::default())?;
            let vs = fx.fs_vs()?;
            let ps = fx.get_ps("adv_cube_arr_ps", HLSL_CUBE_ARRAY_PS, b"PSMain\0")?;
            let cb = fx.create_dyn_cb(16)?;

            let dirs: [[f32; 3]; 6] = [
                [1.0, 0.0, 0.0],
                [-1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, -1.0, 0.0],
                [0.0, 0.0, 1.0],
                [0.0, 0.0, -1.0],
            ];
            let mut acc_crc = 0u32;
            for cube in 0..2usize {
                for (face, &d) in dirs.iter().enumerate() {
                    let cb_data = [d[0], d[1], d[2], cube as f32];
                    fx.write_dyn_buf(&cb, bytemuck::cast_slice(&cb_data))?;
                    ctx_om_set_rtvs(&fx.ctx, &[&rtv], None);
                    ctx_rs_set_viewport(&fx.ctx, &make_vp(8, 8));
                    ctx_rs_set_state(&fx.ctx, Some(&fx.rs_cull_none));
                    ctx_ia_set_input_layout(&fx.ctx, None);
                    ctx_ia_set_topology(&fx.ctx, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
                    ctx_vs_set_shader(&fx.ctx, Some(&vs));
                    ctx_ps_set_shader(&fx.ctx, Some(&ps));
                    ctx_ps_set_srvs(&fx.ctx, 0, &[Some(&srv)]);
                    ctx_ps_set_samplers(&fx.ctx, 0, &[Some(&samp)]);
                    ctx_ps_set_cbs(&fx.ctx, 0, &[Some(&cb)]);
                    ctx_draw(&fx.ctx, 3, 0);

                    let px = fx.readback_tex2d(&rt, 8, 8, DXGI_FORMAT_R8G8B8A8_UNORM, 4)?;
                    let idx = cube * 6 + face;
                    assert_rgba_px(
                        &px,
                        8,
                        4,
                        4,
                        face_colors[idx],
                        2,
                        &format!("cubearr_c{cube}_f{face}"),
                    )?;
                    acc_crc ^= crc32(&px);
                }
            }
            Ok(TestMetrics {
                crc32: Some(acc_crc),
                notes: "TextureCubeArray (2 cubes x 6 faces = 12 faces) exact".into(),
                ..Default::default()
            })
        },
    );

    // 47. dx11_fmt_typed_buffer_srv
    run_fx(
        fx,
        "dx11_fmt_typed_buffer_srv",
        cfg,
        wd,
        results,
        |fx, _, _| {
            const SZ: u32 = 32;
            let cols: [[f32; 4]; 4] = [
                [1.0, 0.0, 0.0, 1.0],
                [0.0, 1.0, 0.0, 1.0],
                [0.0, 0.0, 1.0, 1.0],
                [1.0, 1.0, 0.0, 1.0],
            ];
            let buf = create_default_buf(
                &fx.dev,
                bytemuck::cast_slice(&cols),
                D3D11_BIND_SHADER_RESOURCE,
                0,
                0,
            )?;
            let srv = d3d11_create_srv(
                &fx.dev,
                &buf,
                Some(&D3D11SrvDesc {
                    format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                    view_dimension: D3D11_SRV_DIMENSION_BUFFER,
                    u: [0, 4, 0, 0],
                }),
            )?;
            let (rt, rtv) = fx.create_rt_tex(SZ, SZ, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
            let vs = fx.fs_vs()?;
            let ps = fx.get_ps("adv_typed_buf_ps", HLSL_TYPED_BUF_SRV_PS, b"PSMain\0")?;

            ctx_om_set_rtvs(&fx.ctx, &[&rtv], None);
            ctx_rs_set_viewport(&fx.ctx, &make_vp(SZ, SZ));
            ctx_rs_set_state(&fx.ctx, Some(&fx.rs_cull_none));
            ctx_ia_set_input_layout(&fx.ctx, None);
            ctx_ia_set_topology(&fx.ctx, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
            ctx_vs_set_shader(&fx.ctx, Some(&vs));
            ctx_ps_set_shader(&fx.ctx, Some(&ps));
            ctx_ps_set_srvs(&fx.ctx, 0, &[Some(&srv)]);
            ctx_draw(&fx.ctx, 3, 0);

            let px = fx.readback_tex2d(&rt, SZ, SZ, DXGI_FORMAT_R8G8B8A8_UNORM, 4)?;
            assert_rgba_px(&px, SZ, 8, 8, [255, 0, 0, 255], 2, "tbuf_tl")?;
            assert_rgba_px(&px, SZ, 24, 8, [0, 255, 0, 255], 2, "tbuf_tr")?;
            assert_rgba_px(&px, SZ, 8, 24, [0, 0, 255, 255], 2, "tbuf_bl")?;
            assert_rgba_px(&px, SZ, 24, 24, [255, 255, 0, 255], 2, "tbuf_br")?;
            Ok(TestMetrics {
                crc32: Some(crc32(&px)),
                notes: "Typed Buffer<float4> SRV 4-element fetch exact".into(),
                ..Default::default()
            })
        },
    );

    // 48. dx11_fmt_typed_buffer_uav
    run_fx(
        fx,
        "dx11_fmt_typed_buffer_uav",
        cfg,
        wd,
        results,
        |fx, _, _| {
            let buf = d3d11_create_buffer(
                &fx.dev,
                &D3D11BufferDesc {
                    byte_width: 64 * 4,
                    usage: D3D11_USAGE_DEFAULT,
                    bind_flags: D3D11_BIND_UNORDERED_ACCESS,
                    cpu_access_flags: 0,
                    misc_flags: 0,
                    structure_byte_stride: 0,
                },
                None,
            )?;
            let uav = d3d11_create_uav(
                &fx.dev,
                &buf,
                Some(&D3D11UavDesc {
                    format: DXGI_FORMAT_R32_UINT,
                    view_dimension: D3D11_UAV_DIMENSION_BUFFER,
                    u: [0, 64, 0],
                }),
            )?;
            let cs = fx.get_cs("adv_typed_uav_cs", HLSL_TYPED_BUF_UAV_CS, b"CSMain\0")?;
            ctx_cs_set_shader(&fx.ctx, Some(&cs));
            ctx_cs_set_uavs(&fx.ctx, 0, &[Some(&uav)], None);
            ctx_dispatch(&fx.ctx, 1, 1, 1);
            ctx_cs_set_uavs(&fx.ctx, 0, &[None], None);

            let out = fx.readback_buffer_u32(&buf, 64)?;
            for (i, &v) in out.iter().enumerate() {
                let exp = (i as u32) * 7 + 3;
                if v != exp {
                    return Err(format!("RWBuffer<uint>[{i}] got {v} exp {exp}"));
                }
            }
            Ok(TestMetrics {
                crc32: Some(crc32(bytemuck::cast_slice(&out))),
                notes: "Typed RWBuffer<uint> UAV 64 elements exact".into(),
                ..Default::default()
            })
        },
    );
}

fn run_shader_and_state_tests(
    fx: &mut Dx11Fixture,
    cfg: &SuiteConfig,
    wd: &WatchdogHandle,
    results: &mut Vec<TestResult>,
) {
    // 49. dx11_pipe_shader_ddx_ddy
    run_fx(
        fx,
        "dx11_pipe_shader_ddx_ddy",
        cfg,
        wd,
        results,
        |fx, _, _| {
            const SZ: u32 = 64;
            let (rt, rtv) = fx.create_rt_tex(SZ, SZ, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
            let vs = fx.fs_vs()?;
            let ps = fx.get_ps("adv_ddx_ddy_ps", HLSL_DDX_DDY_PS, b"PSMain\0")?;
            ctx_om_set_rtvs(&fx.ctx, &[&rtv], None);
            ctx_rs_set_viewport(&fx.ctx, &make_vp(SZ, SZ));
            ctx_rs_set_state(&fx.ctx, Some(&fx.rs_cull_none));
            ctx_ia_set_input_layout(&fx.ctx, None);
            ctx_ia_set_topology(&fx.ctx, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
            ctx_vs_set_shader(&fx.ctx, Some(&vs));
            ctx_ps_set_shader(&fx.ctx, Some(&ps));
            ctx_draw(&fx.ctx, 3, 0);

            let px = fx.readback_tex2d(&rt, SZ, SZ, DXGI_FORMAT_R8G8B8A8_UNORM, 4)?;
            assert_rgba_px(&px, SZ, 32, 32, [128, 191, 64, 255], 3, "ddx_ddy")?;
            Ok(TestMetrics {
                crc32: Some(crc32(&px)),
                notes: "PS ddx/ddy screen-space derivatives exact (0.5, 0.75)".into(),
                ..Default::default()
            })
        },
    );

    // 50. dx11_pipe_shader_sample_grad
    run_fx(
        fx,
        "dx11_pipe_shader_sample_grad",
        cfg,
        wd,
        results,
        |fx, _, _| {
            const SZ: u32 = 64;
            let (_tex, srv) = create_4mip_rgba8_tex(fx)?;
            let (rt, rtv) = fx.create_rt_tex(SZ, SZ, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
            let samp = d3d11_create_sampler_state(&fx.dev, &D3D11SamplerDesc::default())?;
            let vs = fx.fs_vs()?;
            let ps = fx.get_ps("adv_grad_ps", HLSL_SAMPLE_GRAD_BIAS_PS, b"PSGrad\0")?;

            ctx_om_set_rtvs(&fx.ctx, &[&rtv], None);
            ctx_rs_set_viewport(&fx.ctx, &make_vp(SZ, SZ));
            ctx_rs_set_state(&fx.ctx, Some(&fx.rs_cull_none));
            ctx_ia_set_input_layout(&fx.ctx, None);
            ctx_ia_set_topology(&fx.ctx, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
            ctx_vs_set_shader(&fx.ctx, Some(&vs));
            ctx_ps_set_shader(&fx.ctx, Some(&ps));
            ctx_ps_set_srvs(&fx.ctx, 0, &[Some(&srv)]);
            ctx_ps_set_samplers(&fx.ctx, 0, &[Some(&samp)]);
            ctx_draw(&fx.ctx, 3, 0);

            let px = fx.readback_tex2d(&rt, SZ, SZ, DXGI_FORMAT_R8G8B8A8_UNORM, 4)?;
            assert_rgba_px(&px, SZ, 16, 32, [255, 0, 0, 255], 2, "sample_grad_mip0")?;
            assert_rgba_px(&px, SZ, 48, 32, [0, 0, 255, 255], 2, "sample_grad_mip2")?;
            Ok(TestMetrics {
                crc32: Some(crc32(&px)),
                notes: "SampleGrad mip0(red) vs mip2(blue) exact".into(),
                ..Default::default()
            })
        },
    );

    // 51. dx11_pipe_shader_sample_bias
    run_fx(
        fx,
        "dx11_pipe_shader_sample_bias",
        cfg,
        wd,
        results,
        |fx, _, _| {
            const SZ: u32 = 64;
            let (_tex, srv) = create_4mip_rgba8_tex(fx)?;
            let (rt, rtv) = fx.create_rt_tex(SZ, SZ, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
            let samp = d3d11_create_sampler_state(&fx.dev, &D3D11SamplerDesc::default())?;
            let vs = fx.fs_vs()?;
            let ps = fx.get_ps("adv_bias_ps", HLSL_SAMPLE_GRAD_BIAS_PS, b"PSBias\0")?;

            ctx_om_set_rtvs(&fx.ctx, &[&rtv], None);
            ctx_rs_set_viewport(&fx.ctx, &make_vp(SZ, SZ));
            ctx_rs_set_state(&fx.ctx, Some(&fx.rs_cull_none));
            ctx_ia_set_input_layout(&fx.ctx, None);
            ctx_ia_set_topology(&fx.ctx, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
            ctx_vs_set_shader(&fx.ctx, Some(&vs));
            ctx_ps_set_shader(&fx.ctx, Some(&ps));
            ctx_ps_set_srvs(&fx.ctx, 0, &[Some(&srv)]);
            ctx_ps_set_samplers(&fx.ctx, 0, &[Some(&samp)]);
            ctx_draw(&fx.ctx, 3, 0);

            let px = fx.readback_tex2d(&rt, SZ, SZ, DXGI_FORMAT_R8G8B8A8_UNORM, 4)?;
            assert_rgba_px(&px, SZ, 16, 32, [255, 0, 0, 255], 2, "sample_bias_0")?;
            assert_rgba_px(&px, SZ, 48, 32, [0, 0, 255, 255], 2, "sample_bias_2")?;
            Ok(TestMetrics {
                crc32: Some(crc32(&px)),
                notes: "SampleBias (+0.0 -> mip0, +2.0 -> mip2) exact".into(),
                ..Default::default()
            })
        },
    );

    // 52. dx11_pipe_shader_gather_red
    run_fx(
        fx,
        "dx11_pipe_shader_gather_red",
        cfg,
        wd,
        results,
        |fx, _, _| {
            // 4x4 texture with distinct red channel in top-left 2x2:
            // (0,0)=51, (1,0)=102, (1,1)=153, (0,1)=204
            let mut texels = [0u8; 4 * 4 * 4];
            texels[0] = 51; // (0,0) -> w
            texels[4] = 102; // (1,0) -> z
            texels[4 * 4] = 204; // (0,1) -> x
            texels[4 * 4 + 4] = 153; // (1,1) -> y
            let tex = d3d11_create_texture2d(
                &fx.dev,
                &D3D11Texture2DDesc {
                    width: 4,
                    height: 4,
                    mip_levels: 1,
                    array_size: 1,
                    format: DXGI_FORMAT_R8G8B8A8_UNORM,
                    sample_desc: DxgiSampleDesc {
                        count: 1,
                        quality: 0,
                    },
                    usage: D3D11_USAGE_DEFAULT,
                    bind_flags: D3D11_BIND_SHADER_RESOURCE,
                    cpu_access_flags: 0,
                    misc_flags: 0,
                },
                Some(&[D3D11SubresourceData {
                    p_sys_mem: texels.as_ptr().cast(),
                    sys_mem_pitch: 16,
                    sys_mem_slice_pitch: 0,
                }]),
            )?;
            let srv = d3d11_create_srv(&fx.dev, &tex, None)?;
            let (rt, rtv) = fx.create_rt_tex(16, 16, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
            let samp = d3d11_create_sampler_state(&fx.dev, &D3D11SamplerDesc::default())?;
            let vs = fx.fs_vs()?;
            let ps = fx.get_ps("adv_gather_ps", HLSL_SAMPLE_GRAD_BIAS_PS, b"PSGather\0")?;

            ctx_om_set_rtvs(&fx.ctx, &[&rtv], None);
            ctx_rs_set_viewport(&fx.ctx, &make_vp(16, 16));
            ctx_rs_set_state(&fx.ctx, Some(&fx.rs_cull_none));
            ctx_ia_set_input_layout(&fx.ctx, None);
            ctx_ia_set_topology(&fx.ctx, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
            ctx_vs_set_shader(&fx.ctx, Some(&vs));
            ctx_ps_set_shader(&fx.ctx, Some(&ps));
            ctx_ps_set_srvs(&fx.ctx, 0, &[Some(&srv)]);
            ctx_ps_set_samplers(&fx.ctx, 0, &[Some(&samp)]);
            ctx_draw(&fx.ctx, 3, 0);

            let px = fx.readback_tex2d(&rt, 16, 16, DXGI_FORMAT_R8G8B8A8_UNORM, 4)?;
            assert_rgba_px(&px, 16, 8, 8, [204, 153, 102, 51], 2, "gather_red")?;
            Ok(TestMetrics {
                crc32: Some(crc32(&px)),
                notes: "GatherRed 2x2 quad [204,153,102,51] exact".into(),
                ..Default::default()
            })
        },
    );

    // 53. dx11_pipe_gs_viewport_array_4
    run_fx(
        fx,
        "dx11_pipe_gs_viewport_array_4",
        cfg,
        wd,
        results,
        |fx, _, _| {
            const SZ: u32 = 64;
            let (rt, rtv) = fx.create_rt_tex(SZ, SZ, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
            let vs = fx.get_vs("adv_gs_vp_vs", HLSL_GS_VP_ARRAY, b"VSMain\0")?;
            let gs = fx.get_gs("adv_gs_vp_gs", HLSL_GS_VP_ARRAY, b"GSMain\0")?;
            let ps = fx.get_ps("adv_gs_vp_ps", HLSL_GS_VP_ARRAY, b"PSMain\0")?;
            let vps = [
                D3D11Viewport { top_left_x: 0.0, top_left_y: 0.0, width: 32.0, height: 32.0, min_depth: 0.0, max_depth: 1.0 },
                D3D11Viewport { top_left_x: 32.0, top_left_y: 0.0, width: 32.0, height: 32.0, min_depth: 0.0, max_depth: 1.0 },
                D3D11Viewport { top_left_x: 0.0, top_left_y: 32.0, width: 32.0, height: 32.0, min_depth: 0.0, max_depth: 1.0 },
                D3D11Viewport { top_left_x: 32.0, top_left_y: 32.0, width: 32.0, height: 32.0, min_depth: 0.0, max_depth: 1.0 },
            ];
            ctx_clear_rtv(&fx.ctx, &rtv, &[0.0, 0.0, 0.0, 1.0]);
            ctx_om_set_rtvs(&fx.ctx, &[&rtv], None);
            ctx_rs_set_viewports(&fx.ctx, &vps);
            ctx_rs_set_state(&fx.ctx, Some(&fx.rs_cull_none));
            ctx_ia_set_input_layout(&fx.ctx, None);
            ctx_ia_set_topology(&fx.ctx, D3D_PRIMITIVE_TOPOLOGY_POINTLIST);
            ctx_vs_set_shader(&fx.ctx, Some(&vs));
            ctx_gs_set_shader(&fx.ctx, Some(&gs));
            ctx_ps_set_shader(&fx.ctx, Some(&ps));
            ctx_draw(&fx.ctx, 1, 0);

            let px = fx.readback_tex2d(&rt, SZ, SZ, DXGI_FORMAT_R8G8B8A8_UNORM, 4)?;
            assert_rgba_px(&px, SZ, 16, 16, [255, 0, 0, 255], 2, "vp_arr_0")?;
            assert_rgba_px(&px, SZ, 48, 16, [0, 255, 0, 255], 2, "vp_arr_1")?;
            assert_rgba_px(&px, SZ, 16, 48, [0, 0, 255, 255], 2, "vp_arr_2")?;
            assert_rgba_px(&px, SZ, 48, 48, [255, 255, 0, 255], 2, "vp_arr_3")?;
            Ok(TestMetrics {
                crc32: Some(crc32(&px)),
                notes: "GS SV_ViewportArrayIndex 4 viewports exact".into(),
                ..Default::default()
            })
        },
    );

    // 54. dx11_pipe_msaa4x_alpha_to_coverage
    run_fx_outcome(
        fx,
        "dx11_pipe_msaa4x_alpha_to_coverage",
        cfg,
        wd,
        results,
        |fx, _, _| {
            let q = d3d11_check_multisample_quality_levels(&fx.dev, DXGI_FORMAT_R8G8B8A8_UNORM, 4)
                .unwrap_or(0);
            if q == 0 {
                return CaseOutcome::Skip("4x MSAA RGBA8 unsupported".into());
            }
            let mut run = || -> Result<TestMetrics, String> {
                const W: u32 = 96;
                const H: u32 = 32;
                let ms_tex = d3d11_create_texture2d(
                    &fx.dev,
                    &D3D11Texture2DDesc {
                        width: W,
                        height: H,
                        mip_levels: 1,
                        array_size: 1,
                        format: DXGI_FORMAT_R8G8B8A8_UNORM,
                        sample_desc: DxgiSampleDesc {
                            count: 4,
                            quality: 0,
                        },
                        usage: D3D11_USAGE_DEFAULT,
                        bind_flags: D3D11_BIND_RENDER_TARGET,
                        cpu_access_flags: 0,
                        misc_flags: 0,
                    },
                    None,
                )?;
                let ms_rtv = d3d11_create_rtv(
                    &fx.dev,
                    &ms_tex,
                    Some(&D3D11RtvDesc {
                        format: DXGI_FORMAT_R8G8B8A8_UNORM,
                        view_dimension: D3D11_RTV_DIMENSION_TEXTURE2DMS,
                        u: [0, 0, 0],
                    }),
                )?;
                let (res_tex, _) = fx.create_rt_tex(W, H, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;

                let bs = d3d11_create_blend_state(
                    &fx.dev,
                    &D3D11BlendDesc {
                        alpha_to_coverage_enable: 1,
                        ..Default::default()
                    },
                )?;
                let rs = d3d11_create_rasterizer_state(
                    &fx.dev,
                    &D3D11RasterizerDesc {
                        multisample_enable: 1,
                        ..Default::default()
                    },
                )?;
                let vs = fx.get_vs("adv_rect_vs", HLSL_RECT_VS, b"VSMain\0")?;
                let ps = fx.get_ps("adv_rect_ps", HLSL_RECT_VS, b"PSMain\0")?;
                let cb = fx.create_dyn_cb(48)?;

                ctx_clear_rtv(&fx.ctx, &ms_rtv, &[1.0, 0.0, 0.0, 1.0]);
                ctx_om_set_rtvs(&fx.ctx, &[&ms_rtv], None);
                ctx_om_set_blend_state(&fx.ctx, Some(&bs), &[0.0; 4], 0xFFFF_FFFF);
                ctx_rs_set_viewport(&fx.ctx, &make_vp(W, H));
                ctx_rs_set_state(&fx.ctx, Some(&rs));
                ctx_ia_set_input_layout(&fx.ctx, None);
                ctx_ia_set_topology(&fx.ctx, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
                ctx_vs_set_shader(&fx.ctx, Some(&vs));
                ctx_ps_set_shader(&fx.ctx, Some(&ps));

                // 3 bands: alpha=0.0 (left), alpha=0.5 (mid), alpha=1.0 (right)
                for (x0, x1, a) in [(-1.0f32, -0.34f32, 0.0f32), (-0.33, 0.33, 0.5), (0.34, 1.0, 1.0)] {
                    let data: [f32; 12] = [x0, -1.0, x1, 1.0, 0.0, 1.0, 0.0, a, 0.0, 0.0, 0.0, 0.0];
                    fx.write_dyn_buf(&cb, bytemuck::cast_slice(&data))?;
                    ctx_vs_set_cbs(&fx.ctx, 0, &[Some(&cb)]);
                    ctx_draw(&fx.ctx, 6, 0);
                }

                ctx_resolve_subresource(&fx.ctx, &res_tex, 0, &ms_tex, 0, DXGI_FORMAT_R8G8B8A8_UNORM);
                let px = fx.readback_tex2d(&res_tex, W, H, DXGI_FORMAT_R8G8B8A8_UNORM, 4)?;
                assert_rgba_px(&px, W, 16, 16, [255, 0, 0, 255], 2, "a2c_alpha0")?;
                assert_rgba_px(&px, W, 80, 16, [0, 255, 0, 255], 2, "a2c_alpha1")?;
                let m = ((16 * W + 48) * 4) as usize;
                let (mr, mg) = (px[m], px[m + 1]);
                if !(55..=200).contains(&mr) || !(55..=200).contains(&mg) {
                    return Err(format!(
                        "A2C alpha=0.5 expected partial coverage (both R,G in 55..200), got ({mr},{mg})"
                    ));
                }
                Ok(TestMetrics {
                    crc32: Some(crc32(&px)),
                    notes: format!("4x MSAA AlphaToCoverage: a=0 red, a=0.5 ({mr},{mg}), a=1 green"),
                    ..Default::default()
                })
            };
            match run() {
                Ok(m) => CaseOutcome::Pass(m),
                Err(e) => CaseOutcome::Fail {
                    error: e,
                    metrics: TestMetrics::default(),
                },
            }
        },
    );

    // 55. dx11_pipe_ps_is_front_face
    run_fx(
        fx,
        "dx11_pipe_ps_is_front_face",
        cfg,
        wd,
        results,
        |fx, _, _| {
            const SZ: u32 = 64;
            let (rt, rtv) = fx.create_rt_tex(SZ, SZ, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
            let vs = fx.get_vs("adv_ff_vs", HLSL_FRONT_FACE, b"VSMain\0")?;
            let ps = fx.get_ps("adv_ff_ps", HLSL_FRONT_FACE, b"PSMain\0")?;
            ctx_clear_rtv(&fx.ctx, &rtv, &[0.0, 0.0, 0.0, 1.0]);
            ctx_om_set_rtvs(&fx.ctx, &[&rtv], None);
            ctx_rs_set_viewport(&fx.ctx, &make_vp(SZ, SZ));
            ctx_rs_set_state(&fx.ctx, Some(&fx.rs_cull_none));
            ctx_ia_set_input_layout(&fx.ctx, None);
            ctx_ia_set_topology(&fx.ctx, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
            ctx_vs_set_shader(&fx.ctx, Some(&vs));
            ctx_ps_set_shader(&fx.ctx, Some(&ps));
            ctx_draw(&fx.ctx, 6, 0);

            let px = fx.readback_tex2d(&rt, SZ, SZ, DXGI_FORMAT_R8G8B8A8_UNORM, 4)?;
            assert_rgba_px(&px, SZ, 12, 16, [0, 255, 0, 255], 2, "front_face_cw")?;
            assert_rgba_px(&px, SZ, 44, 16, [0, 0, 255, 255], 2, "back_face_ccw")?;
            Ok(TestMetrics {
                crc32: Some(crc32(&px)),
                notes: "SV_IsFrontFace CW=green, CCW=blue exact".into(),
                ..Default::default()
            })
        },
    );

    // 56. dx11_pipe_shader_bitcast_asuint_asfloat
    run_fx(
        fx,
        "dx11_pipe_shader_bitcast_asuint_asfloat",
        cfg,
        wd,
        results,
        |fx, _, _| {
            let cs = fx.get_cs("adv_bitcast_cs", HLSL_BITCAST_CS, b"CSMain\0")?;
            let buf = d3d11_create_buffer(
                &fx.dev,
                &D3D11BufferDesc {
                    byte_width: 6 * 4,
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
                &buf,
                Some(&D3D11UavDesc {
                    format: DXGI_FORMAT_UNKNOWN,
                    view_dimension: D3D11_UAV_DIMENSION_BUFFER,
                    u: [0, 6, 0],
                }),
            )?;
            ctx_cs_set_shader(&fx.ctx, Some(&cs));
            ctx_cs_set_uavs(&fx.ctx, 0, &[Some(&uav)], None);
            ctx_dispatch(&fx.ctx, 1, 1, 1);
            ctx_cs_set_uavs(&fx.ctx, 0, &[None], None);

            let out = fx.readback_buffer_u32(&buf, 6)?;
            let exp = [
                0x4000_0000u32,
                0x3E00,
                0x3FC0_0000,
                16,
                20,
                0xC000_0001,
            ];
            if out != exp {
                return Err(format!("bitcast/bitops mismatch: got {out:#X?} exp {exp:#X?}"));
            }
            Ok(TestMetrics {
                crc32: Some(crc32(bytemuck::cast_slice(&out))),
                notes: "asuint/asfloat/f32tof16/f16tof32/countbits/firstbithigh/reversebits exact"
                    .into(),
                ..Default::default()
            })
        },
    );

    // 57. dx11_pipe_shader_discard_clip
    run_fx(
        fx,
        "dx11_pipe_shader_discard_clip",
        cfg,
        wd,
        results,
        |fx, _, _| {
            const SZ: u32 = 32;
            let (rt, rtv) = fx.create_rt_tex(SZ, SZ, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
            let vs = fx.fs_vs()?;
            let ps = fx.get_ps("adv_clip_ps", HLSL_CLIP_PS, b"PSMain\0")?;
            ctx_clear_rtv(&fx.ctx, &rtv, &[1.0, 0.0, 0.0, 1.0]);
            ctx_om_set_rtvs(&fx.ctx, &[&rtv], None);
            ctx_rs_set_viewport(&fx.ctx, &make_vp(SZ, SZ));
            ctx_rs_set_state(&fx.ctx, Some(&fx.rs_cull_none));
            ctx_ia_set_input_layout(&fx.ctx, None);
            ctx_ia_set_topology(&fx.ctx, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
            ctx_vs_set_shader(&fx.ctx, Some(&vs));
            ctx_ps_set_shader(&fx.ctx, Some(&ps));
            ctx_draw(&fx.ctx, 3, 0);

            let px = fx.readback_tex2d(&rt, SZ, SZ, DXGI_FORMAT_R8G8B8A8_UNORM, 4)?;
            assert_rgba_px(&px, SZ, 8, 16, [255, 0, 0, 255], 2, "clip_discarded_left")?;
            assert_rgba_px(&px, SZ, 24, 16, [0, 255, 0, 255], 2, "clip_kept_right")?;
            Ok(TestMetrics {
                crc32: Some(crc32(&px)),
                notes: "PS clip/discard exact left=red right=green".into(),
                ..Default::default()
            })
        },
    );

    // 58. dx11_pipe_shader_sv_depth_export
    run_fx(
        fx,
        "dx11_pipe_shader_sv_depth_export",
        cfg,
        wd,
        results,
        |fx, _, _| {
            const SZ: u32 = 32;
            let (rt, rtv) = fx.create_rt_tex(SZ, SZ, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
            let dtex = d3d11_create_texture2d(
                &fx.dev,
                &D3D11Texture2DDesc {
                    width: SZ,
                    height: SZ,
                    mip_levels: 1,
                    array_size: 1,
                    format: DXGI_FORMAT_D32_FLOAT,
                    sample_desc: DxgiSampleDesc {
                        count: 1,
                        quality: 0,
                    },
                    usage: D3D11_USAGE_DEFAULT,
                    bind_flags: D3D11_BIND_DEPTH_STENCIL,
                    cpu_access_flags: 0,
                    misc_flags: 0,
                },
                None,
            )?;
            let dsv = d3d11_create_dsv(&fx.dev, &dtex, None)?;
            let dss = d3d11_create_depth_stencil_state(&fx.dev, &D3D11DepthStencilDesc::default())?;
            let vs = fx.fs_vs()?;
            let ps_dep = fx.get_ps("adv_sv_depth_ps", HLSL_SV_DEPTH_PS, b"PSMain\0")?;

            ctx_clear_rtv(&fx.ctx, &rtv, &[0.0, 0.0, 0.0, 1.0]);
            ctx_clear_dsv(&fx.ctx, &dsv, D3D11_CLEAR_DEPTH, 1.0, 0);
            ctx_om_set_rtvs(&fx.ctx, &[&rtv], Some(&dsv));
            ctx_om_set_depth_stencil_state(&fx.ctx, Some(&dss), 0);
            ctx_rs_set_viewport(&fx.ctx, &make_vp(SZ, SZ));
            ctx_rs_set_state(&fx.ctx, Some(&fx.rs_cull_none));
            ctx_ia_set_input_layout(&fx.ctx, None);
            ctx_ia_set_topology(&fx.ctx, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
            ctx_vs_set_shader(&fx.ctx, Some(&vs));
            ctx_ps_set_shader(&fx.ctx, Some(&ps_dep));
            ctx_draw(&fx.ctx, 3, 0);

            // Second draw at z=0.5 in blue: fails on left (0.5 >= 0.2), passes on right (0.5 < 0.8)
            fx.draw_solid_fullscreen(&rtv, SZ, SZ, [0.0, 0.0, 1.0, 1.0], Some(&dsv), 0.5)?;
            let px = fx.readback_tex2d(&rt, SZ, SZ, DXGI_FORMAT_R8G8B8A8_UNORM, 4)?;
            assert_rgba_px(&px, SZ, 8, 16, [0, 255, 0, 255], 2, "sv_depth_near_left")?;
            assert_rgba_px(&px, SZ, 24, 16, [0, 0, 255, 255], 2, "sv_depth_far_right")?;
            Ok(TestMetrics {
                crc32: Some(crc32(&px)),
                notes: "PS SV_Depth export (0.2 left vs 0.8 right) exact".into(),
                ..Default::default()
            })
        },
    );

    // 59. dx11_pipe_gs_rt_array_index_4
    run_fx(
        fx,
        "dx11_pipe_gs_rt_array_index_4",
        cfg,
        wd,
        results,
        |fx, _, _| {
            const SZ: u32 = 16;
            let tex = d3d11_create_texture2d(
                &fx.dev,
                &D3D11Texture2DDesc {
                    width: SZ,
                    height: SZ,
                    mip_levels: 1,
                    array_size: 4,
                    format: DXGI_FORMAT_R8G8B8A8_UNORM,
                    sample_desc: DxgiSampleDesc {
                        count: 1,
                        quality: 0,
                    },
                    usage: D3D11_USAGE_DEFAULT,
                    bind_flags: D3D11_BIND_RENDER_TARGET,
                    cpu_access_flags: 0,
                    misc_flags: 0,
                },
                None,
            )?;
            let rtv = d3d11_create_rtv(
                &fx.dev,
                &tex,
                Some(&D3D11RtvDesc {
                    format: DXGI_FORMAT_R8G8B8A8_UNORM,
                    view_dimension: D3D11_RTV_DIMENSION_TEXTURE2DARRAY,
                    u: [0, 0, 4], // MipSlice=0, FirstArraySlice=0, ArraySize=4
                }),
            )?;
            let vs = fx.get_vs("adv_gs_rt_vs", HLSL_GS_RT_ARRAY, b"VSMain\0")?;
            let gs = fx.get_gs("adv_gs_rt_gs", HLSL_GS_RT_ARRAY, b"GSMain\0")?;
            let ps = fx.get_ps("adv_gs_rt_ps", HLSL_GS_RT_ARRAY, b"PSMain\0")?;

            ctx_clear_rtv(&fx.ctx, &rtv, &[0.0, 0.0, 0.0, 1.0]);
            ctx_om_set_rtvs(&fx.ctx, &[&rtv], None);
            ctx_rs_set_viewport(&fx.ctx, &make_vp(SZ, SZ));
            ctx_rs_set_state(&fx.ctx, Some(&fx.rs_cull_none));
            ctx_ia_set_input_layout(&fx.ctx, None);
            ctx_ia_set_topology(&fx.ctx, D3D_PRIMITIVE_TOPOLOGY_POINTLIST);
            ctx_vs_set_shader(&fx.ctx, Some(&vs));
            ctx_gs_set_shader(&fx.ctx, Some(&gs));
            ctx_ps_set_shader(&fx.ctx, Some(&ps));
            ctx_draw(&fx.ctx, 1, 0);

            let expected = [
                [255u8, 0, 0, 255],
                [0, 255, 0, 255],
                [0, 0, 255, 255],
                [255, 0, 255, 255],
            ];
            let mut acc_crc = 0u32;
            for (s, &exp) in expected.iter().enumerate() {
                let px = fx.readback_tex2d_subresource(
                    &tex,
                    s as u32,
                    SZ,
                    SZ,
                    DXGI_FORMAT_R8G8B8A8_UNORM,
                    4,
                )?;
                assert_rgba_px(&px, SZ, 8, 8, exp, 2, &format!("rt_arr_slice{s}"))?;
                acc_crc ^= crc32(&px);
            }
            Ok(TestMetrics {
                crc32: Some(acc_crc),
                notes: "GS SV_RenderTargetArrayIndex 4 slices exact".into(),
                ..Default::default()
            })
        },
    );

    // 60. dx11_pipe_rs_slope_scaled_depth_bias
    run_fx(
        fx,
        "dx11_pipe_rs_slope_scaled_depth_bias",
        cfg,
        wd,
        results,
        |fx, _, _| {
            const SZ: u32 = 32;
            let (rt, rtv) = fx.create_rt_tex(SZ, SZ, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
            let dtex = d3d11_create_texture2d(
                &fx.dev,
                &D3D11Texture2DDesc {
                    width: SZ,
                    height: SZ,
                    mip_levels: 1,
                    array_size: 1,
                    format: DXGI_FORMAT_D32_FLOAT,
                    sample_desc: DxgiSampleDesc {
                        count: 1,
                        quality: 0,
                    },
                    usage: D3D11_USAGE_DEFAULT,
                    bind_flags: D3D11_BIND_DEPTH_STENCIL,
                    cpu_access_flags: 0,
                    misc_flags: 0,
                },
                None,
            )?;
            let dsv = d3d11_create_dsv(&fx.dev, &dtex, None)?;
            let dss = d3d11_create_depth_stencil_state(&fx.dev, &D3D11DepthStencilDesc::default())?;
            let rs_neg = d3d11_create_rasterizer_state(
                &fx.dev,
                &D3D11RasterizerDesc {
                    slope_scaled_depth_bias: -4.0,
                    ..Default::default()
                },
            )?;
            let rs_pos = d3d11_create_rasterizer_state(
                &fx.dev,
                &D3D11RasterizerDesc {
                    slope_scaled_depth_bias: 4.0,
                    ..Default::default()
                },
            )?;
            let vs = fx.get_vs("adv_slope_vs", HLSL_SLOPE_QUAD, b"VSMain\0")?;
            let ps = fx.get_ps("adv_slope_ps", HLSL_SLOPE_QUAD, b"PSMain\0")?;
            let cb = fx.create_dyn_cb(16)?;

            ctx_clear_rtv(&fx.ctx, &rtv, &[0.0, 0.0, 0.0, 1.0]);
            ctx_clear_dsv(&fx.ctx, &dsv, D3D11_CLEAR_DEPTH, 1.0, 0);
            ctx_om_set_rtvs(&fx.ctx, &[&rtv], Some(&dsv));
            ctx_om_set_depth_stencil_state(&fx.ctx, Some(&dss), 0);
            ctx_rs_set_viewport(&fx.ctx, &make_vp(SZ, SZ));
            ctx_ia_set_input_layout(&fx.ctx, None);
            ctx_ia_set_topology(&fx.ctx, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
            ctx_vs_set_shader(&fx.ctx, Some(&vs));
            ctx_ps_set_shader(&fx.ctx, Some(&ps));
            ctx_ps_set_cbs(&fx.ctx, 0, &[Some(&cb)]);

            // 1. Base sloped quad in green (bias 0)
            ctx_rs_set_state(&fx.ctx, Some(&fx.rs_cull_none));
            fx.write_dyn_buf(&cb, bytemuck::cast_slice(&[0.0f32, 1.0, 0.0, 1.0]))?;
            ctx_draw(&fx.ctx, 6, 0);

            // 2. Same sloped quad in blue with negative slope bias -> pulled closer -> wins!
            ctx_rs_set_state(&fx.ctx, Some(&rs_neg));
            fx.write_dyn_buf(&cb, bytemuck::cast_slice(&[0.0f32, 0.0, 1.0, 1.0]))?;
            ctx_draw(&fx.ctx, 6, 0);

            // 3. Same sloped quad in yellow with positive slope bias -> pushed farther -> rejected!
            ctx_rs_set_state(&fx.ctx, Some(&rs_pos));
            fx.write_dyn_buf(&cb, bytemuck::cast_slice(&[1.0f32, 1.0, 0.0, 1.0]))?;
            ctx_draw(&fx.ctx, 6, 0);

            let px = fx.readback_tex2d(&rt, SZ, SZ, DXGI_FORMAT_R8G8B8A8_UNORM, 4)?;
            assert_rgba_px(&px, SZ, 16, 16, [0, 0, 255, 255], 2, "slope_bias_blue")?;
            Ok(TestMetrics {
                crc32: Some(crc32(&px)),
                notes: "SlopeScaledDepthBias (-4 wins, +4 rejected) exact".into(),
                ..Default::default()
            })
        },
    );

    // 61. dx11_pipe_rs_multi_scissor_4
    run_fx(
        fx,
        "dx11_pipe_rs_multi_scissor_4",
        cfg,
        wd,
        results,
        |fx, _, _| {
            const SZ: u32 = 64;
            let (rt, rtv) = fx.create_rt_tex(SZ, SZ, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
            let vs = fx.get_vs("adv_gs_vp_vs", HLSL_GS_VP_ARRAY, b"VSMain\0")?;
            let gs = fx.get_gs("adv_gs_vp_gs", HLSL_GS_VP_ARRAY, b"GSMain\0")?;
            let ps = fx.get_ps("adv_gs_vp_ps", HLSL_GS_VP_ARRAY, b"PSMain\0")?;
            let rs = d3d11_create_rasterizer_state(
                &fx.dev,
                &D3D11RasterizerDesc {
                    scissor_enable: 1,
                    ..Default::default()
                },
            )?;
            let vps = [
                D3D11Viewport { top_left_x: 0.0, top_left_y: 0.0, width: 32.0, height: 32.0, min_depth: 0.0, max_depth: 1.0 },
                D3D11Viewport { top_left_x: 32.0, top_left_y: 0.0, width: 32.0, height: 32.0, min_depth: 0.0, max_depth: 1.0 },
                D3D11Viewport { top_left_x: 0.0, top_left_y: 32.0, width: 32.0, height: 32.0, min_depth: 0.0, max_depth: 1.0 },
                D3D11Viewport { top_left_x: 32.0, top_left_y: 32.0, width: 32.0, height: 32.0, min_depth: 0.0, max_depth: 1.0 },
            ];
            let scissors = [
                D3D11Rect { left: 8, top: 8, right: 24, bottom: 24 },
                D3D11Rect { left: 40, top: 8, right: 56, bottom: 24 },
                D3D11Rect { left: 8, top: 40, right: 24, bottom: 56 },
                D3D11Rect { left: 40, top: 40, right: 56, bottom: 56 },
            ];

            ctx_clear_rtv(&fx.ctx, &rtv, &[0.0, 0.0, 0.0, 1.0]);
            ctx_om_set_rtvs(&fx.ctx, &[&rtv], None);
            ctx_rs_set_viewports(&fx.ctx, &vps);
            ctx_rs_set_scissor_rects(&fx.ctx, &scissors);
            ctx_rs_set_state(&fx.ctx, Some(&rs));
            ctx_ia_set_input_layout(&fx.ctx, None);
            ctx_ia_set_topology(&fx.ctx, D3D_PRIMITIVE_TOPOLOGY_POINTLIST);
            ctx_vs_set_shader(&fx.ctx, Some(&vs));
            ctx_gs_set_shader(&fx.ctx, Some(&gs));
            ctx_ps_set_shader(&fx.ctx, Some(&ps));
            ctx_draw(&fx.ctx, 1, 0);

            let px = fx.readback_tex2d(&rt, SZ, SZ, DXGI_FORMAT_R8G8B8A8_UNORM, 4)?;
            assert_rgba_px(&px, SZ, 16, 16, [255, 0, 0, 255], 2, "sc4_in0")?;
            assert_rgba_px(&px, SZ, 2, 2, [0, 0, 0, 255], 2, "sc4_out0")?;
            assert_rgba_px(&px, SZ, 48, 16, [0, 255, 0, 255], 2, "sc4_in1")?;
            assert_rgba_px(&px, SZ, 34, 2, [0, 0, 0, 255], 2, "sc4_out1")?;
            assert_rgba_px(&px, SZ, 16, 48, [0, 0, 255, 255], 2, "sc4_in2")?;
            assert_rgba_px(&px, SZ, 48, 48, [255, 255, 0, 255], 2, "sc4_in3")?;
            assert_rgba_px(&px, SZ, 62, 62, [0, 0, 0, 255], 2, "sc4_out3")?;
            Ok(TestMetrics {
                crc32: Some(crc32(&px)),
                notes: "4-viewport + 4-scissor-rect clipping exact".into(),
                ..Default::default()
            })
        },
    );

    // 62. dx11_pipe_blend_factor_dual
    run_fx(
        fx,
        "dx11_pipe_blend_factor_dual",
        cfg,
        wd,
        results,
        |fx, _, _| {
            const SZ: u32 = 16;
            let (rt, rtv) = fx.create_rt_tex(SZ, SZ, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
            let mut bd = D3D11BlendDesc::default();
            bd.render_target[0] = D3D11RenderTargetBlendDesc {
                blend_enable: 1,
                src_blend: D3D11_BLEND_BLEND_FACTOR,
                dest_blend: D3D11_BLEND_INV_BLEND_FACTOR,
                blend_op: D3D11_BLEND_OP_ADD,
                src_blend_alpha: D3D11_BLEND_ONE,
                dest_blend_alpha: D3D11_BLEND_ZERO,
                blend_op_alpha: D3D11_BLEND_OP_ADD,
                render_target_write_mask: D3D11_COLOR_WRITE_ENABLE_ALL,
            };
            let bs = d3d11_create_blend_state(&fx.dev, &bd)?;
            ctx_clear_rtv(&fx.ctx, &rtv, &[0.8, 0.8, 0.8, 1.0]);
            ctx_om_set_blend_state(&fx.ctx, Some(&bs), &[0.5, 0.25, 0.75, 1.0], 0xFFFF_FFFF);
            fx.draw_solid_fullscreen(&rtv, SZ, SZ, [0.2, 0.4, 0.6, 1.0], None, 0.0)?;

            let px = fx.readback_tex2d(&rt, SZ, SZ, DXGI_FORMAT_R8G8B8A8_UNORM, 4)?;
            // R=0.5*0.2+0.5*0.8=0.5(128), G=0.25*0.4+0.75*0.8=0.7(179), B=0.75*0.6+0.25*0.8=0.65(166)
            assert_rgba_px(&px, SZ, 8, 8, [128, 179, 166, 255], 3, "blend_factor")?;
            Ok(TestMetrics {
                crc32: Some(crc32(&px)),
                notes: "BLEND_FACTOR + INV_BLEND_FACTOR channel-wise blend exact".into(),
                ..Default::default()
            })
        },
    );

    // 63. dx11_pipe_sampler_aniso_16x
    run_fx(
        fx,
        "dx11_pipe_sampler_aniso_16x",
        cfg,
        wd,
        results,
        |fx, _, _| {
            const SZ: u32 = 64;
            let (_tex, srv) = create_4mip_rgba8_tex(fx)?;
            let (rt, rtv) = fx.create_rt_tex(SZ, SZ, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
            let samp = d3d11_create_sampler_state(
                &fx.dev,
                &D3D11SamplerDesc {
                    filter: D3D11_FILTER_ANISOTROPIC,
                    max_anisotropy: 16,
                    ..Default::default()
                },
            )?;
            let vs = fx.fs_vs()?;
            let ps = fx.get_ps("adv_sample_scale_ps", HLSL_SAMPLE_SCALE_PS, b"PSMain\0")?;
            let cb = fx.create_dyn_cb(16)?;
            fx.write_dyn_buf(&cb, bytemuck::cast_slice(&[1.0f32, 0.0, 0.0, 0.0]))?;

            ctx_om_set_rtvs(&fx.ctx, &[&rtv], None);
            ctx_rs_set_viewport(&fx.ctx, &make_vp(SZ, SZ));
            ctx_rs_set_state(&fx.ctx, Some(&fx.rs_cull_none));
            ctx_ia_set_input_layout(&fx.ctx, None);
            ctx_ia_set_topology(&fx.ctx, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
            ctx_vs_set_shader(&fx.ctx, Some(&vs));
            ctx_ps_set_shader(&fx.ctx, Some(&ps));
            ctx_ps_set_srvs(&fx.ctx, 0, &[Some(&srv)]);
            ctx_ps_set_samplers(&fx.ctx, 0, &[Some(&samp)]);
            ctx_ps_set_cbs(&fx.ctx, 0, &[Some(&cb)]);
            ctx_draw(&fx.ctx, 3, 0);

            let px = fx.readback_tex2d(&rt, SZ, SZ, DXGI_FORMAT_R8G8B8A8_UNORM, 4)?;
            assert_rgba_px(&px, SZ, 32, 32, [255, 0, 0, 255], 3, "aniso_16x")?;
            Ok(TestMetrics {
                crc32: Some(crc32(&px)),
                notes: "D3D11_FILTER_ANISOTROPIC (16x) exact".into(),
                ..Default::default()
            })
        },
    );

    // 64. dx11_pipe_vs_srv_vertex_fetch
    run_fx(
        fx,
        "dx11_pipe_vs_srv_vertex_fetch",
        cfg,
        wd,
        results,
        |fx, _, _| {
            const SZ: u32 = 32;
            let vdata: [[f32; 4]; 6] = [
                [-1.0, -1.0, 0.0, 1.0],
                [0.4, 0.2, 0.9, 1.0],
                [-1.0, 3.0, 0.0, 1.0],
                [0.4, 0.2, 0.9, 1.0],
                [3.0, -1.0, 0.0, 1.0],
                [0.4, 0.2, 0.9, 1.0],
            ];
            let buf = create_default_buf(
                &fx.dev,
                bytemuck::cast_slice(&vdata),
                D3D11_BIND_SHADER_RESOURCE,
                D3D11_RESOURCE_MISC_BUFFER_STRUCTURED,
                16,
            )?;
            let srv = d3d11_create_srv(
                &fx.dev,
                &buf,
                Some(&D3D11SrvDesc {
                    format: DXGI_FORMAT_UNKNOWN,
                    view_dimension: D3D11_SRV_DIMENSION_BUFFER,
                    u: [0, 6, 0, 0],
                }),
            )?;
            let (rt, rtv) = fx.create_rt_tex(SZ, SZ, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
            let vs = fx.get_vs("adv_vs_srv_vs", HLSL_VS_SRV_FETCH, b"VSMain\0")?;
            let ps = fx.get_ps("adv_vs_srv_ps", HLSL_VS_SRV_FETCH, b"PSMain\0")?;

            ctx_om_set_rtvs(&fx.ctx, &[&rtv], None);
            ctx_rs_set_viewport(&fx.ctx, &make_vp(SZ, SZ));
            ctx_rs_set_state(&fx.ctx, Some(&fx.rs_cull_none));
            ctx_ia_set_input_layout(&fx.ctx, None);
            ctx_ia_set_topology(&fx.ctx, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
            ctx_vs_set_shader(&fx.ctx, Some(&vs));
            ctx_ps_set_shader(&fx.ctx, Some(&ps));
            ctx_vs_set_srvs(&fx.ctx, 0, &[Some(&srv)]);
            ctx_draw(&fx.ctx, 3, 0);

            let px = fx.readback_tex2d(&rt, SZ, SZ, DXGI_FORMAT_R8G8B8A8_UNORM, 4)?;
            assert_rgba_px(&px, SZ, 16, 16, [102, 51, 230, 255], 3, "vs_srv_fetch")?;
            Ok(TestMetrics {
                crc32: Some(crc32(&px)),
                notes: "VSSetShaderResources StructuredBuffer vertex fetch exact".into(),
                ..Default::default()
            })
        },
    );

    // 65. dx11_pipe_ds_srv_displacement
    run_fx(
        fx,
        "dx11_pipe_ds_srv_displacement",
        cfg,
        wd,
        results,
        |fx, _, _| {
            const SZ: u32 = 32;
            let mut hmap = [0u8; 4 * 4 * 4];
            for px in hmap.as_chunks_mut::<4>().0 {
                px.copy_from_slice(&[180, 90, 220, 255]);
            }
            let htex = d3d11_create_texture2d(
                &fx.dev,
                &D3D11Texture2DDesc {
                    width: 4,
                    height: 4,
                    mip_levels: 1,
                    array_size: 1,
                    format: DXGI_FORMAT_R8G8B8A8_UNORM,
                    sample_desc: DxgiSampleDesc {
                        count: 1,
                        quality: 0,
                    },
                    usage: D3D11_USAGE_DEFAULT,
                    bind_flags: D3D11_BIND_SHADER_RESOURCE,
                    cpu_access_flags: 0,
                    misc_flags: 0,
                },
                Some(&[D3D11SubresourceData {
                    p_sys_mem: hmap.as_ptr().cast(),
                    sys_mem_pitch: 16,
                    sys_mem_slice_pitch: 0,
                }]),
            )?;
            let hsrv = d3d11_create_srv(&fx.dev, &htex, None)?;
            let samp = d3d11_create_sampler_state(&fx.dev, &D3D11SamplerDesc::default())?;
            let (rt, rtv) = fx.create_rt_tex(SZ, SZ, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
            let vs = fx.get_vs("adv_ds_srv_vs", HLSL_DS_SRV_DISP, b"VSMain\0")?;
            let hs = fx.get_hs("adv_ds_srv_hs", HLSL_DS_SRV_DISP, b"HSMain\0")?;
            let ds = fx.get_ds("adv_ds_srv_ds", HLSL_DS_SRV_DISP, b"DSMain\0")?;
            let ps = fx.get_ps("adv_ds_srv_ps", HLSL_DS_SRV_DISP, b"PSMain\0")?;

            ctx_clear_rtv(&fx.ctx, &rtv, &[0.0, 0.0, 0.0, 1.0]);
            ctx_om_set_rtvs(&fx.ctx, &[&rtv], None);
            ctx_rs_set_viewport(&fx.ctx, &make_vp(SZ, SZ));
            ctx_rs_set_state(&fx.ctx, Some(&fx.rs_cull_none));
            ctx_ia_set_input_layout(&fx.ctx, None);
            ctx_ia_set_topology(&fx.ctx, D3D_PRIMITIVE_TOPOLOGY_4_CONTROL_POINT_PATCHLIST);
            ctx_vs_set_shader(&fx.ctx, Some(&vs));
            ctx_hs_set_shader(&fx.ctx, Some(&hs));
            ctx_ds_set_shader(&fx.ctx, Some(&ds));
            ctx_ds_set_srvs(&fx.ctx, 0, &[Some(&hsrv)]);
            ctx_ds_set_samplers(&fx.ctx, 0, &[Some(&samp)]);
            ctx_ps_set_shader(&fx.ctx, Some(&ps));
            ctx_draw(&fx.ctx, 4, 0);

            let px = fx.readback_tex2d(&rt, SZ, SZ, DXGI_FORMAT_R8G8B8A8_UNORM, 4)?;
            assert_rgba_px(&px, SZ, 16, 16, [180, 90, 220, 255], 3, "ds_srv_sample")?;
            Ok(TestMetrics {
                crc32: Some(crc32(&px)),
                notes: "Domain Shader DSSetShaderResources SampleLevel exact".into(),
                ..Default::default()
            })
        },
    );

    // 66. dx11_pipe_shader_sample_level_cube
    run_fx(
        fx,
        "dx11_pipe_shader_sample_level_cube",
        cfg,
        wd,
        results,
        |fx, _, _| {
            let mip_cols: [[u8; 4]; 3] = [
                [255, 0, 0, 255], // mip 0 (16x16)
                [0, 255, 0, 255], // mip 1 (8x8)
                [0, 0, 255, 255], // mip 2 (4x4)
            ];
            let mut bufs = Vec::with_capacity(6 * 3);
            let mut pitches = Vec::with_capacity(6 * 3);
            for _face in 0..6 {
                for (lvl, &c) in mip_cols.iter().enumerate() {
                    let sz = 16usize >> lvl;
                    let mut b = Vec::with_capacity(sz * sz * 4);
                    for _ in 0..(sz * sz) {
                        b.extend_from_slice(&c);
                    }
                    pitches.push((sz * 4) as u32);
                    bufs.push(b);
                }
            }
            let init: Vec<D3D11SubresourceData> = bufs
                .iter()
                .zip(pitches.iter())
                .map(|(b, &p)| D3D11SubresourceData {
                    p_sys_mem: b.as_ptr().cast(),
                    sys_mem_pitch: p,
                    sys_mem_slice_pitch: 0,
                })
                .collect();
            let tex = d3d11_create_texture2d(
                &fx.dev,
                &D3D11Texture2DDesc {
                    width: 16,
                    height: 16,
                    mip_levels: 3,
                    array_size: 6,
                    format: DXGI_FORMAT_R8G8B8A8_UNORM,
                    sample_desc: DxgiSampleDesc {
                        count: 1,
                        quality: 0,
                    },
                    usage: D3D11_USAGE_DEFAULT,
                    bind_flags: D3D11_BIND_SHADER_RESOURCE,
                    cpu_access_flags: 0,
                    misc_flags: D3D11_RESOURCE_MISC_TEXTURECUBE,
                },
                Some(&init),
            )?;
            let srv = d3d11_create_srv(
                &fx.dev,
                &tex,
                Some(&D3D11SrvDesc {
                    format: DXGI_FORMAT_R8G8B8A8_UNORM,
                    view_dimension: D3D11_SRV_DIMENSION_TEXTURECUBE,
                    u: [0, 3, 0, 0],
                }),
            )?;
            let (rt, rtv) = fx.create_rt_tex(8, 8, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
            let samp = d3d11_create_sampler_state(&fx.dev, &D3D11SamplerDesc::default())?;
            let vs = fx.fs_vs()?;
            let ps = fx.get_ps("adv_cube_mip_ps", HLSL_CUBE_MIP_PS, b"PSMain\0")?;
            let cb = fx.create_dyn_cb(16)?;

            let mut acc_crc = 0u32;
            for (lvl, &exp) in mip_cols.iter().enumerate() {
                fx.write_dyn_buf(&cb, bytemuck::cast_slice(&[lvl as f32, 0.0, 0.0, 0.0]))?;
                ctx_om_set_rtvs(&fx.ctx, &[&rtv], None);
                ctx_rs_set_viewport(&fx.ctx, &make_vp(8, 8));
                ctx_rs_set_state(&fx.ctx, Some(&fx.rs_cull_none));
                ctx_ia_set_input_layout(&fx.ctx, None);
                ctx_ia_set_topology(&fx.ctx, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
                ctx_vs_set_shader(&fx.ctx, Some(&vs));
                ctx_ps_set_shader(&fx.ctx, Some(&ps));
                ctx_ps_set_srvs(&fx.ctx, 0, &[Some(&srv)]);
                ctx_ps_set_samplers(&fx.ctx, 0, &[Some(&samp)]);
                ctx_ps_set_cbs(&fx.ctx, 0, &[Some(&cb)]);
                ctx_draw(&fx.ctx, 3, 0);

                let px = fx.readback_tex2d(&rt, 8, 8, DXGI_FORMAT_R8G8B8A8_UNORM, 4)?;
                assert_rgba_px(&px, 8, 4, 4, exp, 2, &format!("cube_mip{lvl}"))?;
                acc_crc ^= crc32(&px);
            }
            Ok(TestMetrics {
                crc32: Some(acc_crc),
                notes: "TextureCube 3-mip SampleLevel exact".into(),
                ..Default::default()
            })
        },
    );

    // 67. dx11_pipe_shader_tex2d_load_ms
    run_fx_outcome(
        fx,
        "dx11_pipe_shader_tex2d_load_ms",
        cfg,
        wd,
        results,
        |fx, _, _| {
            let q = d3d11_check_multisample_quality_levels(&fx.dev, DXGI_FORMAT_R8G8B8A8_UNORM, 4)
                .unwrap_or(0);
            if q == 0 {
                return CaseOutcome::Skip("4x MSAA RGBA8 unsupported".into());
            }
            let mut run = || -> Result<TestMetrics, String> {
                const SZ: u32 = 32;
                let ms_tex = d3d11_create_texture2d(
                    &fx.dev,
                    &D3D11Texture2DDesc {
                        width: SZ,
                        height: SZ,
                        mip_levels: 1,
                        array_size: 1,
                        format: DXGI_FORMAT_R8G8B8A8_UNORM,
                        sample_desc: DxgiSampleDesc {
                            count: 4,
                            quality: 0,
                        },
                        usage: D3D11_USAGE_DEFAULT,
                        bind_flags: D3D11_BIND_RENDER_TARGET | D3D11_BIND_SHADER_RESOURCE,
                        cpu_access_flags: 0,
                        misc_flags: 0,
                    },
                    None,
                )?;
                let ms_rtv = d3d11_create_rtv(
                    &fx.dev,
                    &ms_tex,
                    Some(&D3D11RtvDesc {
                        format: DXGI_FORMAT_R8G8B8A8_UNORM,
                        view_dimension: D3D11_RTV_DIMENSION_TEXTURE2DMS,
                        u: [0, 0, 0],
                    }),
                )?;
                let ms_srv = d3d11_create_srv(
                    &fx.dev,
                    &ms_tex,
                    Some(&D3D11SrvDesc {
                        format: DXGI_FORMAT_R8G8B8A8_UNORM,
                        view_dimension: D3D11_SRV_DIMENSION_TEXTURE2DMS,
                        u: [0, 0, 0, 0],
                    }),
                )?;
                ctx_clear_rtv(&fx.ctx, &ms_rtv, &[0.2, 0.6, 0.9, 1.0]);

                let (rt, rtv) = fx.create_rt_tex(SZ, SZ, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
                let vs = fx.fs_vs()?;
                let ps = fx.get_ps("adv_ms_load_ps", HLSL_TEX2DMS_LOAD_PS, b"PSMain\0")?;
                ctx_om_set_rtvs(&fx.ctx, &[&rtv], None);
                ctx_rs_set_viewport(&fx.ctx, &make_vp(SZ, SZ));
                ctx_rs_set_state(&fx.ctx, Some(&fx.rs_cull_none));
                ctx_ia_set_input_layout(&fx.ctx, None);
                ctx_ia_set_topology(&fx.ctx, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
                ctx_vs_set_shader(&fx.ctx, Some(&vs));
                ctx_ps_set_shader(&fx.ctx, Some(&ps));
                ctx_ps_set_srvs(&fx.ctx, 0, &[Some(&ms_srv)]);
                ctx_draw(&fx.ctx, 3, 0);

                let px = fx.readback_tex2d(&rt, SZ, SZ, DXGI_FORMAT_R8G8B8A8_UNORM, 4)?;
                assert_rgba_px(&px, SZ, 16, 16, [51, 153, 230, 255], 3, "ms_load_avg")?;
                Ok(TestMetrics {
                    crc32: Some(crc32(&px)),
                    notes: "Texture2DMS<float4,4>::Load all 4 subsamples exact".into(),
                    ..Default::default()
                })
            };
            match run() {
                Ok(m) => CaseOutcome::Pass(m),
                Err(e) => CaseOutcome::Fail {
                    error: e,
                    metrics: TestMetrics::default(),
                },
            }
        },
    );

    // 68. dx11_stress_mixed_pipeline_100x
    run_fx(
        fx,
        "dx11_stress_mixed_pipeline_100x",
        cfg,
        wd,
        results,
        |fx, _, wd| {
            const SZ: u32 = 32;
            let bc3_blk = encode_bc3_block(240, 30, [0; 16], 0xF800, 0x07E0, [0; 16]);
            let (bc3_data, bc3_pitch) = tile_bc_blocks(&bc3_blk, SZ, SZ);
            let bc3_tex = d3d11_create_texture2d(
                &fx.dev,
                &D3D11Texture2DDesc {
                    width: SZ,
                    height: SZ,
                    mip_levels: 1,
                    array_size: 1,
                    format: DXGI_FORMAT_BC3_UNORM,
                    sample_desc: DxgiSampleDesc {
                        count: 1,
                        quality: 0,
                    },
                    usage: D3D11_USAGE_DEFAULT,
                    bind_flags: D3D11_BIND_SHADER_RESOURCE,
                    cpu_access_flags: 0,
                    misc_flags: 0,
                },
                Some(&[D3D11SubresourceData {
                    p_sys_mem: bc3_data.as_ptr().cast(),
                    sys_mem_pitch: bc3_pitch,
                    sys_mem_slice_pitch: 0,
                }]),
            )?;
            let bc3_srv = d3d11_create_srv(&fx.dev, &bc3_tex, None)?;
            let (rt0, rtv0) = fx.create_rt_tex(SZ, SZ, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
            let (rt1, rtv1) = fx.create_rt_tex(SZ, SZ, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
            let uav_buf = d3d11_create_buffer(
                &fx.dev,
                &D3D11BufferDesc {
                    byte_width: 256 * 4,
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
                &uav_buf,
                Some(&D3D11UavDesc {
                    format: DXGI_FORMAT_UNKNOWN,
                    view_dimension: D3D11_UAV_DIMENSION_BUFFER,
                    u: [0, 256, 0],
                }),
            )?;
            let samp = d3d11_create_sampler_state(&fx.dev, &D3D11SamplerDesc::default())?;
            let vs = fx.fs_vs()?;
            let ps_bc = fx.get_ps("adv_sample_scale_ps", HLSL_SAMPLE_SCALE_PS, b"PSMain\0")?;
            let ps_mrt = fx.get_ps("adv_gbuf_ps", HLSL_GBUFFER_PASS, b"PSMain\0")?;
            let cs = fx.get_cs("adv_cs_256", HLSL_CS_256, b"CSMain\0")?;
            let cb = fx.create_dyn_cb(16)?;
            fx.write_dyn_buf(&cb, bytemuck::cast_slice(&[1.0f32, 0.0, 0.0, 0.0]))?;

            for i in 0..100u32 {
                if i.is_multiple_of(20) {
                    wd.beat("dx11_mixed_100x", i as u64);
                }
                // 1) CS dispatch
                ctx_cs_set_shader(&fx.ctx, Some(&cs));
                ctx_cs_set_uavs(&fx.ctx, 0, &[Some(&uav)], None);
                ctx_dispatch(&fx.ctx, 4, 2, 1);
                ctx_cs_set_uavs(&fx.ctx, 0, &[None], None);

                // 2) MRT draw
                ctx_om_set_rtvs(&fx.ctx, &[&rtv0, &rtv1], None);
                ctx_rs_set_viewport(&fx.ctx, &make_vp(SZ, SZ));
                ctx_rs_set_state(&fx.ctx, Some(&fx.rs_cull_none));
                ctx_ia_set_input_layout(&fx.ctx, None);
                ctx_ia_set_topology(&fx.ctx, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
                ctx_vs_set_shader(&fx.ctx, Some(&vs));
                ctx_ps_set_shader(&fx.ctx, Some(&ps_mrt));
                ctx_draw(&fx.ctx, 3, 0);

                // 3) BC3 sample draw into rt0
                ctx_om_set_rtvs(&fx.ctx, &[&rtv0], None);
                ctx_ps_set_shader(&fx.ctx, Some(&ps_bc));
                ctx_ps_set_srvs(&fx.ctx, 0, &[Some(&bc3_srv)]);
                ctx_ps_set_samplers(&fx.ctx, 0, &[Some(&samp)]);
                ctx_ps_set_cbs(&fx.ctx, 0, &[Some(&cb)]);
                ctx_draw(&fx.ctx, 3, 0);
            }

            let px0 = fx.readback_tex2d(&rt0, SZ, SZ, DXGI_FORMAT_R8G8B8A8_UNORM, 4)?;
            let px1 = fx.readback_tex2d(&rt1, SZ, SZ, DXGI_FORMAT_R8G8B8A8_UNORM, 4)?;
            assert_rgba_px(&px0, SZ, 16, 16, [255, 0, 0, 240], 3, "mixed_bc3_rt0")?;
            assert_rgba_px(&px1, SZ, 8, 16, [0, 0, 255, 255], 3, "mixed_mrt_rt1")?;
            let cs_out = fx.readback_buffer_u32(&uav_buf, 256)?;
            if cs_out[255] != 256 {
                return Err(format!("mixed soak CS[255] got {} exp 256", cs_out[255]));
            }
            Ok(TestMetrics {
                frames: 100,
                crc32: Some(crc32(&px0) ^ crc32(&px1)),
                notes: "100x mixed CS + MRT + BC3 pipeline soak exact".into(),
                ..Default::default()
            })
        },
    );
}
