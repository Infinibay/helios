//! DX12 Memory, Heaps, Placed Resources, Copy Operations, Color/Depth/Stencil Formats,
//! MRT, Mipchains, Texture2DArray, Texture3D & MSAA Resolve (40 tests).

use super::ffi::*;
use super::fixture::*;
use super::{fill_deterministic_pattern, format_hresult};
use crate::backends::run_case;
use crate::crc::crc32;
use crate::report::{SuiteConfig, TestResult};
use crate::watchdog::WatchdogHandle;

const API: &str = "dx12";

pub const TEST_NAMES: &[&str] = &[
    // Memory & buffer copies & placed resources (14)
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
    // 12 DXGI Color formats clear+render+readback (12)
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
    // Depth/Stencil formats & ops (4)
    "dx12_fmt_depth_d32_float_less",
    "dx12_fmt_depth_d32_float_greater",
    "dx12_fmt_depth_d24_s8_stencil_replace",
    "dx12_fmt_depth_d24_s8_stencil_invert",
    // MRT, Mips, Arrays, 3D, MSAA (10)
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

    // Buffer size matrix (immediately drop allocations at end of each call!)
    for &(name, sz, seed) in &[
        ("dx12_mem_upload_default_readback_256b", 256usize, 0x1001u32),
        ("dx12_mem_upload_default_readback_4kb", 4 * 1024, 0x1002),
        ("dx12_mem_upload_default_readback_64kb", 64 * 1024, 0x1003),
        ("dx12_mem_upload_default_readback_1mb", 1024 * 1024, 0x1004),
        ("dx12_mem_upload_default_readback_4mb", 4 * 1024 * 1024, 0x1005),
        ("dx12_mem_upload_default_readback_16mb", 16 * 1024 * 1024, 0x1006),
        ("dx12_mem_upload_default_readback_32mb", 32 * 1024 * 1024, 0x1007),
    ] {
        if let Some(res) = run_case(API, name, cfg, wd, |_, w| {
            match test_buffer_roundtrip(fx, w, sz, seed) {
                Ok(notes) => fx.pass(notes),
                Err(err) => fx.fail(err),
            }
        }) {
            out.push(res);
        }
    }

    case!("dx12_mem_copy_buffer_region_8_offsets", test_copy_buffer_region_8_offsets);
    case!("dx12_mem_copy_resource_full_buffer", test_copy_resource_full_buffer);
    case!("dx12_mem_placed_4_buffers_nonoverlap", test_placed_4_buffers_nonoverlap);
    case!("dx12_mem_placed_aliased_2_buffers", test_placed_aliased_2_buffers);
    case!("dx12_mem_placed_texture2d_rtv", test_placed_texture2d_rtv);
    case!("dx12_mem_copy_tex_pitched_300x200", test_copy_tex_pitched_300x200);
    case!("dx12_mem_copy_tex_subrect_box", test_copy_tex_subrect_box);

    // 12 Color formats
    for &(name, fmt, label) in &[
        ("dx12_fmt_color_r8_unorm", DXGI_FORMAT_R8_UNORM, "R8_UNORM"),
        ("dx12_fmt_color_r8g8_unorm", DXGI_FORMAT_R8G8_UNORM, "R8G8_UNORM"),
        ("dx12_fmt_color_r8g8b8a8_unorm", DXGI_FORMAT_R8G8B8A8_UNORM, "R8G8B8A8_UNORM"),
        ("dx12_fmt_color_r8g8b8a8_unorm_srgb", DXGI_FORMAT_R8G8B8A8_UNORM_SRGB, "R8G8B8A8_UNORM_SRGB"),
        ("dx12_fmt_color_b8g8r8a8_unorm", DXGI_FORMAT_B8G8R8A8_UNORM, "B8G8R8A8_UNORM"),
        ("dx12_fmt_color_r16_float", DXGI_FORMAT_R16_FLOAT, "R16_FLOAT"),
        ("dx12_fmt_color_r16g16b16a16_float", DXGI_FORMAT_R16G16B16A16_FLOAT, "R16G16B16A16_FLOAT"),
        ("dx12_fmt_color_r32_float", DXGI_FORMAT_R32_FLOAT, "R32_FLOAT"),
        ("dx12_fmt_color_r32g32b32a32_float", DXGI_FORMAT_R32G32B32A32_FLOAT, "R32G32B32A32_FLOAT"),
        ("dx12_fmt_color_r32_uint", DXGI_FORMAT_R32_UINT, "R32_UINT"),
        ("dx12_fmt_color_r10g10b10a2_unorm", DXGI_FORMAT_R10G10B10A2_UNORM, "R10G10B10A2_UNORM"),
        ("dx12_fmt_color_r11g11b10_float", DXGI_FORMAT_R11G11B10_FLOAT, "R11G11B10_FLOAT"),
    ] {
        if let Some(res) = run_case(API, name, cfg, wd, |_, w| {
            match test_color_format(fx, w, fmt, label) {
                Ok(notes) => fx.pass(notes),
                Err(err) => fx.fail(err),
            }
        }) {
            out.push(res);
        }
    }

    case!("dx12_fmt_depth_d32_float_less", test_depth_d32_less);
    case!("dx12_fmt_depth_d32_float_greater", test_depth_d32_greater);
    case!("dx12_fmt_depth_d24_s8_stencil_replace", test_stencil_replace);
    case!("dx12_fmt_depth_d24_s8_stencil_invert", test_stencil_invert);

    case!("dx12_fmt_mrt_2_rtvs", test_mrt_2);
    case!("dx12_fmt_mrt_4_rtvs", test_mrt_4);
    case!("dx12_fmt_mipchain_4_levels", test_mipchain_4_levels);
    case!("dx12_fmt_tex2d_copy_mip_to_mip", test_tex2d_copy_mip_to_mip);
    case!("dx12_fmt_tex2d_array_4_slices", test_tex2d_array_4_slices);
    case!("dx12_fmt_tex2d_array_srv_sample", test_tex2d_array_srv_sample);
    case!("dx12_fmt_tex3d_16x16x8", test_tex3d_16x16x8);
    case!("dx12_fmt_tex3d_rtv_slices", test_tex3d_rtv_slices);
    case!("dx12_fmt_msaa_2x_resolve", test_msaa_2x_resolve);
    case!("dx12_fmt_msaa_4x_resolve", test_msaa_4x_resolve);
}

// ============================================================================
// 1. Memory, Copy & Placed Resources (14 tests)
// ============================================================================

fn test_buffer_roundtrip(
    fx: &Dx12Fixture,
    wd: &WatchdogHandle,
    size: usize,
    seed: u32,
) -> Result<String, String> {
    wd.beat("alloc_bufs", 0);
    let up = fx.create_buffer(D3D12_HEAP_TYPE_UPLOAD, size as u64, 0, D3D12_RESOURCE_STATE_GENERIC_READ)?;
    let gpu = fx.create_buffer(D3D12_HEAP_TYPE_DEFAULT, size as u64, 0, D3D12_RESOURCE_STATE_COPY_DEST)?;
    let rb = fx.create_buffer(D3D12_HEAP_TYPE_READBACK, size as u64, 0, D3D12_RESOURCE_STATE_COPY_DEST)?;

    wd.beat("fill_upload", 0);
    let zero = D3d12Range { begin: 0, end: 0 };
    let expected_crc = {
        let ptr = up.map(Some(&zero)).map_err(format_hresult)?;
        // SAFETY: Valid mapped UPLOAD buffer of `size` bytes.
        let slice = unsafe { std::slice::from_raw_parts_mut(ptr, size) };
        fill_deterministic_pattern(slice, seed);
        let c = crc32(slice);
        up.unmap(None);
        c
    };

    fx.reset_direct()?;
    fx.direct_list.copy_buffer_region(&gpu, 0, &up, 0, size as u64);
    fx.direct_list.resource_barrier_transition(&gpu, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE);
    fx.direct_list.copy_buffer_region(&rb, 0, &gpu, 0, size as u64);
    fx.close_and_exec_direct(wd, "buf_roundtrip")?;

    wd.beat("verify_crc", 0);
    let full = D3d12Range { begin: 0, end: size };
    let actual_crc = {
        let ptr = rb.map(Some(&full)).map_err(format_hresult)?;
        // SAFETY: Valid mapped READBACK buffer after fence wait.
        let slice = unsafe { std::slice::from_raw_parts(ptr, size) };
        let c = crc32(slice);
        rb.unmap(Some(&zero));
        c
    };

    if actual_crc != expected_crc {
        return Err(format!(
            "buffer {size}B CRC mismatch: expected=0x{expected_crc:08X} actual=0x{actual_crc:08X}"
        ));
    }
    Ok(format!("{size}B UPLOAD->DEFAULT->READBACK exact match (crc=0x{actual_crc:08X})"))
}

fn test_copy_buffer_region_8_offsets(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    const TOTAL: usize = 16384;
    let mut src_data = vec![0u8; TOTAL];
    fill_deterministic_pattern(&mut src_data, 0xC091_8888);
    let sentinel = vec![0xEEu8; TOTAL];

    let up_src = fx.create_upload_buffer_with_bytes(&src_data)?;
    let up_init = fx.create_upload_buffer_with_bytes(&sentinel)?;
    let dst = fx.create_buffer(D3D12_HEAP_TYPE_DEFAULT, TOTAL as u64, 0, D3D12_RESOURCE_STATE_COPY_DEST)?;
    let rb = fx.create_buffer(D3D12_HEAP_TYPE_READBACK, TOTAL as u64, 0, D3D12_RESOURCE_STATE_COPY_DEST)?;

    // 8 non-zero (src_off, dst_off, len) spans
    let regions: [(usize, usize, usize); 8] = [
        (16, 64, 240),
        (512, 400, 300),
        (1024, 1200, 512),
        (2048, 2500, 777),
        (4096, 4000, 1024),
        (6000, 6200, 999),
        (9000, 8800, 1500),
        (12000, 13000, 2048),
    ];

    let mut expected = sentinel;
    for &(so, doff, len) in &regions {
        expected[doff..doff + len].copy_from_slice(&src_data[so..so + len]);
    }

    fx.reset_direct()?;
    fx.direct_list.copy_buffer_region(&dst, 0, &up_init, 0, TOTAL as u64);
    for &(so, doff, len) in &regions {
        fx.direct_list.copy_buffer_region(&dst, doff as u64, &up_src, so as u64, len as u64);
    }
    fx.direct_list.resource_barrier_transition(&dst, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE);
    fx.direct_list.copy_buffer_region(&rb, 0, &dst, 0, TOTAL as u64);
    fx.close_and_exec_direct(wd, "copy_buf_8_offsets")?;

    let got = fx.read_readback_buffer(&rb, TOTAL)?;
    if got != expected {
        let first_diff = got.iter().zip(&expected).position(|(a, b)| a != b).unwrap_or(0);
        return Err(format!(
            "8-region offset copy mismatch at byte {first_diff}: expected=0x{:02X} got=0x{:02X}",
            expected[first_diff], got[first_diff]
        ));
    }
    Ok(format!("8 non-zero offset CopyBufferRegion spans verified (crc=0x{:08X})", crc32(&got)))
}

fn test_copy_resource_full_buffer(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    const SZ: usize = 32768;
    let mut pat = vec![0u8; SZ];
    fill_deterministic_pattern(&mut pat, 0xF011_B00F);
    let exp_crc = crc32(&pat);

    let up = fx.create_upload_buffer_with_bytes(&pat)?;
    let d1 = fx.create_buffer(D3D12_HEAP_TYPE_DEFAULT, SZ as u64, 0, D3D12_RESOURCE_STATE_COPY_DEST)?;
    let d2 = fx.create_buffer(D3D12_HEAP_TYPE_DEFAULT, SZ as u64, 0, D3D12_RESOURCE_STATE_COPY_DEST)?;
    let rb = fx.create_buffer(D3D12_HEAP_TYPE_READBACK, SZ as u64, 0, D3D12_RESOURCE_STATE_COPY_DEST)?;

    fx.reset_direct()?;
    fx.direct_list.copy_resource(&d1, &up);
    fx.direct_list.resource_barrier_transition(&d1, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE);
    fx.direct_list.copy_resource(&d2, &d1);
    fx.direct_list.resource_barrier_transition(&d2, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE);
    fx.direct_list.copy_resource(&rb, &d2);
    fx.close_and_exec_direct(wd, "copy_resource_buf")?;

    let got = crc32(&fx.read_readback_buffer(&rb, SZ)?);
    if got != exp_crc {
        return Err(format!("CopyResource buffer mismatch: expected=0x{exp_crc:08X} got=0x{got:08X}"));
    }
    Ok(format!("CopyResource 32KB double-hop exact match (crc=0x{got:08X})"))
}

fn test_placed_4_buffers_nonoverlap(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    const STRIDE: u64 = 65536;
    const DATA_SZ: usize = 4096;
    let heap = fx
        .device
        .create_heap(&D3d12HeapDesc {
            size_in_bytes: STRIDE * 4,
            properties: heap_props(D3D12_HEAP_TYPE_DEFAULT),
            alignment: D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT,
            flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
        })
        .map_err(|hr| format!("CreateHeap(256KB) failed: {}", format_hresult(hr)))?;

    let bdesc = buffer_desc(DATA_SZ as u64, 0);
    let mut placed = Vec::with_capacity(4);
    let mut uploads = Vec::with_capacity(4);
    let mut readbacks = Vec::with_capacity(4);
    let mut expected_crcs = [0u32; 4];

    for (i, exp_crc) in expected_crcs.iter_mut().enumerate() {
        let res = fx
            .device
            .create_placed_resource(&heap, (i as u64) * STRIDE, &bdesc, D3D12_RESOURCE_STATE_COPY_DEST, None)
            .map_err(|hr| format!("CreatePlacedResource({i}) failed: {}", format_hresult(hr)))?;
        let mut pat = vec![0u8; DATA_SZ];
        fill_deterministic_pattern(&mut pat, 0x91AC_0000 + i as u32);
        *exp_crc = crc32(&pat);
        uploads.push(fx.create_upload_buffer_with_bytes(&pat)?);
        readbacks.push(fx.create_buffer(D3D12_HEAP_TYPE_READBACK, DATA_SZ as u64, 0, D3D12_RESOURCE_STATE_COPY_DEST)?);
        placed.push(res);
    }

    fx.reset_direct()?;
    for i in 0..4 {
        fx.direct_list.copy_buffer_region(&placed[i], 0, &uploads[i], 0, DATA_SZ as u64);
    }
    for i in 0..4 {
        fx.direct_list.resource_barrier_transition(&placed[i], D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE);
        fx.direct_list.copy_buffer_region(&readbacks[i], 0, &placed[i], 0, DATA_SZ as u64);
    }
    fx.close_and_exec_direct(wd, "placed_4_bufs")?;

    for i in 0..4 {
        let got = crc32(&fx.read_readback_buffer(&readbacks[i], DATA_SZ)?);
        if got != expected_crcs[i] {
            return Err(format!("placed buffer[{i}] CRC mismatch: expected=0x{:08X} got=0x{got:08X}", expected_crcs[i]));
        }
    }
    Ok("4 CreatePlacedResource buffers at 64KB heap offsets verified non-overlapping".to_string())
}

fn test_placed_aliased_2_buffers(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    let heap = fx
        .device
        .create_heap(&D3d12HeapDesc {
            size_in_bytes: 65536,
            properties: heap_props(D3D12_HEAP_TYPE_DEFAULT),
            alignment: D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT,
            flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
        })
        .map_err(|hr| format!("CreateHeap failed: {}", format_hresult(hr)))?;

    let bdesc = buffer_desc(8192, 0);
    let a = fx.device.create_placed_resource(&heap, 0, &bdesc, D3D12_RESOURCE_STATE_COPY_DEST, None).map_err(format_hresult)?;
    let b = fx.device.create_placed_resource(&heap, 0, &bdesc, D3D12_RESOURCE_STATE_COPY_DEST, None).map_err(format_hresult)?;

    let mut pa = vec![0u8; 8192];
    let mut pb = vec![0u8; 8192];
    fill_deterministic_pattern(&mut pa, 0xA11A_5001);
    fill_deterministic_pattern(&mut pb, 0xA11A_5002);
    let up_a = fx.create_upload_buffer_with_bytes(&pa)?;
    let up_b = fx.create_upload_buffer_with_bytes(&pb)?;
    let rb_a = fx.create_buffer(D3D12_HEAP_TYPE_READBACK, 8192, 0, D3D12_RESOURCE_STATE_COPY_DEST)?;
    let rb_b = fx.create_buffer(D3D12_HEAP_TYPE_READBACK, 8192, 0, D3D12_RESOURCE_STATE_COPY_DEST)?;

    fx.reset_direct()?;
    fx.direct_list.copy_buffer_region(&a, 0, &up_a, 0, 8192);
    fx.direct_list.resource_barrier_transition(&a, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE);
    fx.direct_list.copy_buffer_region(&rb_a, 0, &a, 0, 8192);
    fx.direct_list.resource_barrier_aliasing(Some(&a), Some(&b));
    fx.direct_list.copy_buffer_region(&b, 0, &up_b, 0, 8192);
    fx.direct_list.resource_barrier_transition(&b, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE);
    fx.direct_list.copy_buffer_region(&rb_b, 0, &b, 0, 8192);
    fx.close_and_exec_direct(wd, "placed_aliased_2")?;

    if crc32(&fx.read_readback_buffer(&rb_a, 8192)?) != crc32(&pa)
        || crc32(&fx.read_readback_buffer(&rb_b, 8192)?) != crc32(&pb)
    {
        return Err("aliased placed buffers readback mismatch".to_string());
    }
    Ok("2 aliased placed buffers on 64KB heap verified cleanly".to_string())
}

fn test_placed_texture2d_rtv(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    let tdesc = tex2d_desc(64, 64, DXGI_FORMAT_R8G8B8A8_UNORM, 1, 1, 1, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
    let info = fx.device.get_resource_allocation_info(0, &[tdesc]);
    let heap = fx
        .device
        .create_heap(&D3d12HeapDesc {
            size_in_bytes: info.size_in_bytes.max(65536),
            properties: heap_props(D3D12_HEAP_TYPE_DEFAULT),
            alignment: info.alignment.max(65536),
            flags: D3D12_HEAP_FLAG_ALLOW_ONLY_RT_DS_TEXTURES,
        })
        .map_err(|hr| format!("CreateHeap(RT tex) failed: {}", format_hresult(hr)))?;

    let tex = fx
        .device
        .create_placed_resource(&heap, 0, &tdesc, D3D12_RESOURCE_STATE_RENDER_TARGET, None)
        .map_err(|hr| format!("CreatePlacedResource(tex) failed: {}", format_hresult(hr)))?;
    fx.device.create_render_target_view(&tex, None, fx.rtv_cpu(0));

    fx.reset_direct()?;
    fx.direct_list.clear_render_target_view(fx.rtv_cpu(0), &[0.2, 0.4, 0.8, 1.0], None);
    fx.close_and_exec_direct(wd, "placed_tex_rtv")?;

    let (pix, lay) = fx.readback_texture_subresource(&tex, &tdesc, 0, D3D12_RESOURCE_STATE_RENDER_TARGET, wd)?;
    let px = &pix[32 * lay.footprint.row_pitch as usize + 32 * 4..][..4];
    if (px[0] as i32 - 51).abs() > 2 || (px[1] as i32 - 102).abs() > 2 || (px[2] as i32 - 204).abs() > 2 {
        return Err(format!("placed Texture2D RTV mismatch: got={px:?}"));
    }
    Ok(format!("CreatePlacedResource Texture2D RTV clear+readback verified (alloc={}B, RGBA={px:?})", info.size_in_bytes))
}

fn test_copy_tex_pitched_300x200(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    // 300x200 BGRA8: active row = 1200 bytes -> D3D12 row pitch MUST be 256-aligned = 1280 bytes!
    const W: u32 = 300;
    const H: u32 = 200;
    let tdesc = tex2d_desc(W, H, DXGI_FORMAT_B8G8R8A8_UNORM, 1, 1, 1, D3D12_RESOURCE_FLAG_NONE);
    let (layout, num_rows, row_size, total_bytes) = fx.device.get_copyable_footprints(&tdesc);
    let pitch = layout.footprint.row_pitch as usize;
    if !pitch.is_multiple_of(256) || pitch < (W as usize * 4) || num_rows != H || row_size != (W as u64 * 4) {
        return Err(format!(
            "unexpected footprint for 300x200: pitch={pitch}, rows={num_rows}, row_size={row_size}"
        ));
    }

    let mut upload_bytes = vec![0xAAu8; total_bytes as usize];
    for y in 0..(H as usize) {
        for x in 0..(W as usize) {
            let off = y * pitch + x * 4;
            upload_bytes[off] = (x & 0xFF) as u8;
            upload_bytes[off + 1] = (y & 0xFF) as u8;
            upload_bytes[off + 2] = ((x ^ y) & 0xFF) as u8;
            upload_bytes[off + 3] = 255;
        }
    }

    let up = fx.create_upload_buffer_with_bytes(&upload_bytes)?;
    let tex = fx.create_tex2d(&tdesc, D3D12_RESOURCE_STATE_COPY_DEST, None)?;
    let rb = fx.create_buffer(D3D12_HEAP_TYPE_READBACK, total_bytes, 0, D3D12_RESOURCE_STATE_COPY_DEST)?;

    let buf_up_loc = D3d12TextureCopyLocation {
        resource: up.as_ptr(),
        copy_type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        u: D3d12TextureCopyLocationUnion { placed_footprint: layout },
    };
    let tex_loc = D3d12TextureCopyLocation {
        resource: tex.as_ptr(),
        copy_type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        u: D3d12TextureCopyLocationUnion { subresource_index: 0 },
    };
    let buf_rb_loc = D3d12TextureCopyLocation {
        resource: rb.as_ptr(),
        copy_type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        u: D3d12TextureCopyLocationUnion { placed_footprint: layout },
    };

    fx.reset_direct()?;
    fx.direct_list.copy_texture_region(&tex_loc, 0, 0, 0, &buf_up_loc, None);
    fx.direct_list.resource_barrier_transition(&tex, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE);
    fx.direct_list.copy_texture_region(&buf_rb_loc, 0, 0, 0, &tex_loc, None);
    fx.close_and_exec_direct(wd, "copy_tex_300x200")?;

    let out = fx.read_readback_buffer(&rb, total_bytes as usize)?;
    for y in 0..(H as usize) {
        let s = y * pitch;
        let active = (W as usize) * 4;
        if out[s..s + active] != upload_bytes[s..s + active] {
            return Err(format!("pitched 300x200 row {y} mismatch (pitch={pitch})"));
        }
    }
    Ok(format!("300x200 non-256-aligned CopyTextureRegion verified (row_pitch={pitch}B)"))
}

fn test_copy_tex_subrect_box(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    let tdesc = tex2d_desc(64, 64, DXGI_FORMAT_R8G8B8A8_UNORM, 1, 1, 1, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
    let src_tex = fx.create_tex2d(&tdesc, D3D12_RESOURCE_STATE_RENDER_TARGET, None)?;
    let dst_tex = fx.create_tex2d(&tdesc, D3D12_RESOURCE_STATE_RENDER_TARGET, None)?;
    fx.device.create_render_target_view(&src_tex, None, fx.rtv_cpu(0));
    fx.device.create_render_target_view(&dst_tex, None, fx.rtv_cpu(1));

    fx.reset_direct()?;
    // Clear src to green, dst to blue.
    fx.direct_list.clear_render_target_view(fx.rtv_cpu(0), &[0.0, 1.0, 0.0, 1.0], None);
    fx.direct_list.clear_render_target_view(fx.rtv_cpu(1), &[0.0, 0.0, 1.0, 1.0], None);
    fx.direct_list.resource_barrier_transition(&src_tex, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_COPY_SOURCE);
    fx.direct_list.resource_barrier_transition(&dst_tex, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_COPY_DEST);

    let dst_loc = D3d12TextureCopyLocation {
        resource: dst_tex.as_ptr(),
        copy_type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        u: D3d12TextureCopyLocationUnion { subresource_index: 0 },
    };
    let src_loc = D3d12TextureCopyLocation {
        resource: src_tex.as_ptr(),
        copy_type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        u: D3d12TextureCopyLocationUnion { subresource_index: 0 },
    };
    let sbox = D3d12Box {
        left: 8,
        top: 8,
        front: 0,
        right: 32,
        bottom: 32,
        back: 1,
    };
    // Copy 24x24 box from src[8..32, 8..32] into dst at (20, 20) -> covers [20..44, 20..44]
    fx.direct_list.copy_texture_region(&dst_loc, 20, 20, 0, &src_loc, Some(&sbox));
    fx.direct_list.resource_barrier_transition(&dst_tex, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_RENDER_TARGET);
    fx.close_and_exec_direct(wd, "copy_tex_subrect")?;

    let (pix, lay) = fx.readback_texture_subresource(&dst_tex, &tdesc, 0, D3D12_RESOURCE_STATE_RENDER_TARGET, wd)?;
    let pitch = lay.footprint.row_pitch as usize;
    let inside = &pix[32 * pitch + 32 * 4..][..4];
    let outside = &pix[5 * pitch + 5 * 4..][..4];
    let outside2 = &pix[50 * pitch + 50 * 4..][..4];
    if inside != [0, 255, 0, 255] || outside != [0, 0, 255, 255] || outside2 != [0, 0, 255, 255] {
        return Err(format!("subrect box copy mismatch: inside={inside:?} out1={outside:?} out2={outside2:?}"));
    }
    Ok("CopyTextureRegion with D3D12_BOX sub-rect (24x24 -> (20,20)) verified".to_string())
}

// ============================================================================
// 2. Color Format Clear + Render + Readback Matrix (12 formats)
// ============================================================================

fn linear_to_srgb_u8(c: f32) -> u8 {
    let s = if c <= 0.0031308 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    };
    (s.clamp(0.0, 1.0) * 255.0).round() as u8
}

fn test_color_format(
    fx: &Dx12Fixture,
    wd: &WatchdogHandle,
    format: u32,
    label: &str,
) -> Result<String, String> {
    if !fx.check_format_rtv_support(format) {
        return Err(format!("format {label} ({format}) reports no RTV support"));
    }

    const W: u32 = 32;
    const H: u32 = 32;
    let desc = tex2d_desc(W, H, format, 1, 1, 1, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
    let rt = fx.create_tex2d(&desc, D3D12_RESOURCE_STATE_RENDER_TARGET, None)?;
    fx.device.create_render_target_view(&rt, None, fx.rtv_cpu(0));

    let is_uint = format == DXGI_FORMAT_R32_UINT;
    let params = [root_param_constants(0, 12, D3D12_SHADER_VISIBILITY_ALL)];
    let rs = fx.create_root_signature(&params, &[], D3D12_ROOT_SIGNATURE_FLAG_NONE)?;
    let ps = if is_uint {
        fx.compile_hlsl("ps_uint_const", HLSL_PS_UINT_CONST, "main", "ps_5_0")?
    } else {
        fx.compile_hlsl("ps_color_in", HLSL_PS_COLOR_IN, "main", "ps_5_0")?
    };
    let vs = if is_uint {
        const HLSL_VS_CENTER_QUAD: &str = r#"
        float4 main(uint vid : SV_VertexID) : SV_Position {
            float2 pts[6] = {
                float2(-0.5, -0.5), float2(-0.5, 0.5), float2(0.5, 0.5),
                float2(-0.5, -0.5), float2(0.5, 0.5), float2(0.5, -0.5)
            };
            return float4(pts[vid], 0.5, 1.0);
        }
        "#;
        fx.compile_hlsl("vs_center_quad", HLSL_VS_CENTER_QUAD, "main", "vs_5_0")?
    } else {
        fx.compile_hlsl("vs_rect_const", HLSL_VS_RECT_CONST, "main", "vs_5_0")?
    };

    let pdesc = D3d12GraphicsPipelineStateDesc::for_shaders(&rs, &vs, &ps, format);
    let pso = fx.create_graphics_pso(&pdesc)?;

    let bg: [f32; 4] = [0.2, 0.4, 0.6, 1.0];
    let fg: [f32; 4] = [0.8, 0.25, 0.5, 1.0];

    fx.reset_direct()?;
    fx.direct_list.set_graphics_root_signature(&rs);
    fx.direct_list.set_pipeline_state(&pso);
    fx.direct_list.rs_set_viewports(&[viewport(W, H)]);
    fx.direct_list.rs_set_scissor_rects(&[scissor_rect(W, H)]);
    fx.direct_list.om_set_render_targets(&[fx.rtv_cpu(0)], None);
    fx.direct_list.ia_set_primitive_topology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);

    if is_uint {
        fx.direct_list.clear_render_target_view(fx.rtv_cpu(0), &[17.0, 0.0, 0.0, 0.0], None);
        let c: [u32; 4] = [0x00CA_FEBA, 0, 0, 0];
        fx.direct_list.set_graphics_root_32bit_constants(0, &c, 0);
        fx.direct_list.draw_instanced(6, 1, 0, 0);
    } else {
        fx.direct_list.clear_render_target_view(fx.rtv_cpu(0), &bg, None);
        let consts: [f32; 12] = [
            -0.5, -0.5, 0.5, 0.5,
            fg[0], fg[1], fg[2], fg[3],
            0.5, 0.0, 0.0, 0.0,
        ];
        fx.direct_list.set_graphics_root_32bit_constants(0, bytemuck::cast_slice(&consts), 0);
        fx.direct_list.draw_instanced(6, 1, 0, 0);
    }
    fx.close_and_exec_direct(wd, "fmt_color_render")?;

    let (pix, lay) = fx.readback_texture_subresource(&rt, &desc, 0, D3D12_RESOURCE_STATE_RENDER_TARGET, wd)?;
    let pitch = lay.footprint.row_pitch as usize;
    let bpp: usize = match format {
        DXGI_FORMAT_R8_UNORM => 1,
        DXGI_FORMAT_R8G8_UNORM | DXGI_FORMAT_R16_FLOAT => 2,
        DXGI_FORMAT_R8G8B8A8_UNORM
        | DXGI_FORMAT_R8G8B8A8_UNORM_SRGB
        | DXGI_FORMAT_B8G8R8A8_UNORM
        | DXGI_FORMAT_R32_FLOAT
        | DXGI_FORMAT_R32_UINT
        | DXGI_FORMAT_R10G10B10A2_UNORM
        | DXGI_FORMAT_R11G11B10_FLOAT => 4,
        DXGI_FORMAT_R16G16B16A16_FLOAT => 8,
        DXGI_FORMAT_R32G32B32A32_FLOAT => 16,
        _ => return Err(format!("unknown bpp for {label}")),
    };

    let corner = &pix[2 * pitch + 2 * bpp..][..bpp];
    let center = &pix[16 * pitch + 16 * bpp..][..bpp];

    let check_f = |name: &str, got: f32, exp: f32, tol: f32| -> Result<(), String> {
        if (got - exp).abs() > tol {
            Err(format!("{label} {name} mismatch: expected={exp:.4} got={got:.4}"))
        } else {
            Ok(())
        }
    };

    match format {
        DXGI_FORMAT_R8_UNORM => {
            check_f("bg.r", corner[0] as f32 / 255.0, bg[0], 0.02)?;
            check_f("fg.r", center[0] as f32 / 255.0, fg[0], 0.02)?;
        }
        DXGI_FORMAT_R8G8_UNORM => {
            check_f("bg.r", corner[0] as f32 / 255.0, bg[0], 0.02)?;
            check_f("bg.g", corner[1] as f32 / 255.0, bg[1], 0.02)?;
            check_f("fg.r", center[0] as f32 / 255.0, fg[0], 0.02)?;
            check_f("fg.g", center[1] as f32 / 255.0, fg[1], 0.02)?;
        }
        DXGI_FORMAT_R8G8B8A8_UNORM => {
            for c in 0..4 {
                check_f("bg", corner[c] as f32 / 255.0, bg[c], 0.02)?;
                check_f("fg", center[c] as f32 / 255.0, fg[c], 0.02)?;
            }
        }
        DXGI_FORMAT_R8G8B8A8_UNORM_SRGB => {
            for c in 0..3 {
                let eb = linear_to_srgb_u8(bg[c]);
                let ef = linear_to_srgb_u8(fg[c]);
                if (corner[c] as i32 - eb as i32).abs() > 4 {
                    return Err(format!("{label} bg[{c}] mismatch: expected={eb} got={}", corner[c]));
                }
                if (center[c] as i32 - ef as i32).abs() > 4 {
                    return Err(format!("{label} fg[{c}] mismatch: expected={ef} got={}", center[c]));
                }
            }
        }
        DXGI_FORMAT_B8G8R8A8_UNORM => {
            // BGRA byte order: [B, G, R, A]
            check_f("bg.b", corner[0] as f32 / 255.0, bg[2], 0.02)?;
            check_f("bg.g", corner[1] as f32 / 255.0, bg[1], 0.02)?;
            check_f("bg.r", corner[2] as f32 / 255.0, bg[0], 0.02)?;
            check_f("fg.b", center[0] as f32 / 255.0, fg[2], 0.02)?;
            check_f("fg.r", center[2] as f32 / 255.0, fg[0], 0.02)?;
        }
        DXGI_FORMAT_R16_FLOAT => {
            let vb = f16_to_f32(u16::from_le_bytes([corner[0], corner[1]]));
            let vf = f16_to_f32(u16::from_le_bytes([center[0], center[1]]));
            check_f("bg.r", vb, bg[0], 0.01)?;
            check_f("fg.r", vf, fg[0], 0.01)?;
        }
        DXGI_FORMAT_R16G16B16A16_FLOAT => {
            for c in 0..4 {
                let vb = f16_to_f32(u16::from_le_bytes([corner[c * 2], corner[c * 2 + 1]]));
                let vf = f16_to_f32(u16::from_le_bytes([center[c * 2], center[c * 2 + 1]]));
                check_f("bg", vb, bg[c], 0.01)?;
                check_f("fg", vf, fg[c], 0.01)?;
            }
        }
        DXGI_FORMAT_R32_FLOAT => {
            let vb = f32::from_le_bytes([corner[0], corner[1], corner[2], corner[3]]);
            let vf = f32::from_le_bytes([center[0], center[1], center[2], center[3]]);
            check_f("bg.r", vb, bg[0], 0.002)?;
            check_f("fg.r", vf, fg[0], 0.002)?;
        }
        DXGI_FORMAT_R32G32B32A32_FLOAT => {
            for c in 0..4 {
                let s = c * 4;
                let vb = f32::from_le_bytes([corner[s], corner[s + 1], corner[s + 2], corner[s + 3]]);
                let vf = f32::from_le_bytes([center[s], center[s + 1], center[s + 2], center[s + 3]]);
                check_f("bg", vb, bg[c], 0.002)?;
                check_f("fg", vf, fg[c], 0.002)?;
            }
        }
        DXGI_FORMAT_R32_UINT => {
            let vb = u32::from_le_bytes([corner[0], corner[1], corner[2], corner[3]]);
            let vf = u32::from_le_bytes([center[0], center[1], center[2], center[3]]);
            if vb != 17 || vf != 0x00CA_FEBA {
                return Err(format!("{label} uint mismatch: bg={vb} (exp 17), fg=0x{vf:08X} (exp 0x00CAFEBA)"));
            }
        }
        DXGI_FORMAT_R10G10B10A2_UNORM => {
            let pb = u32::from_le_bytes([corner[0], corner[1], corner[2], corner[3]]);
            let pf = u32::from_le_bytes([center[0], center[1], center[2], center[3]]);
            check_f("bg.r", (pb & 0x3FF) as f32 / 1023.0, bg[0], 0.01)?;
            check_f("bg.g", ((pb >> 10) & 0x3FF) as f32 / 1023.0, bg[1], 0.01)?;
            check_f("bg.b", ((pb >> 20) & 0x3FF) as f32 / 1023.0, bg[2], 0.01)?;
            check_f("fg.r", (pf & 0x3FF) as f32 / 1023.0, fg[0], 0.01)?;
            check_f("fg.g", ((pf >> 10) & 0x3FF) as f32 / 1023.0, fg[1], 0.01)?;
            check_f("fg.b", ((pf >> 20) & 0x3FF) as f32 / 1023.0, fg[2], 0.01)?;
        }
        DXGI_FORMAT_R11G11B10_FLOAT => {
            let vb = decode_r11g11b10_float(u32::from_le_bytes([corner[0], corner[1], corner[2], corner[3]]));
            let vf = decode_r11g11b10_float(u32::from_le_bytes([center[0], center[1], center[2], center[3]]));
            for c in 0..3 {
                check_f("bg", vb[c], bg[c], 0.02)?;
                check_f("fg", vf[c], fg[c], 0.02)?;
            }
        }
        _ => unreachable!(),
    }

    Ok(format!("{label} clear+render+readback verified ({W}x{H}, bpp={bpp})"))
}

// ============================================================================
// 3. Depth / Stencil Formats & Ops (4 tests)
// ============================================================================

fn test_depth_compare(
    fx: &Dx12Fixture,
    wd: &WatchdogHandle,
    depth_func: u32,
    clear_depth: f32,
    expected_rgba: [u8; 4],
    label: &str,
) -> Result<String, String> {
    let params = [root_param_constants(0, 12, D3D12_SHADER_VISIBILITY_ALL)];
    let rs = fx.create_root_signature(&params, &[], D3D12_ROOT_SIGNATURE_FLAG_NONE)?;
    let vs = fx.compile_hlsl("vs_rect_const", HLSL_VS_RECT_CONST, "main", "vs_5_0")?;
    let ps = fx.compile_hlsl("ps_color_in", HLSL_PS_COLOR_IN, "main", "ps_5_0")?;

    let mut pdesc = D3d12GraphicsPipelineStateDesc::for_shaders(&rs, &vs, &ps, DXGI_FORMAT_R8G8B8A8_UNORM);
    pdesc.dsv_format = DXGI_FORMAT_D32_FLOAT;
    pdesc.depth_stencil_state.depth_enable = 1;
    pdesc.depth_stencil_state.depth_write_mask = D3D12_DEPTH_WRITE_MASK_ALL;
    pdesc.depth_stencil_state.depth_func = depth_func;
    let pso = fx.create_graphics_pso(&pdesc)?;

    let rt_desc = tex2d_desc(32, 32, DXGI_FORMAT_R8G8B8A8_UNORM, 1, 1, 1, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
    let ds_desc = tex2d_desc(32, 32, DXGI_FORMAT_D32_FLOAT, 1, 1, 1, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL);
    let rt = fx.create_tex2d(&rt_desc, D3D12_RESOURCE_STATE_RENDER_TARGET, None)?;
    let dcv = clear_value_ds(DXGI_FORMAT_D32_FLOAT, clear_depth, 0);
    let ds = fx.create_tex2d(&ds_desc, D3D12_RESOURCE_STATE_DEPTH_WRITE, Some(&dcv))?;
    fx.device.create_render_target_view(&rt, None, fx.rtv_cpu(0));
    fx.device.create_depth_stencil_view(&ds, None, fx.dsv_cpu(0));

    let dsv = fx.dsv_cpu(0);
    fx.reset_direct()?;
    fx.direct_list.clear_render_target_view(fx.rtv_cpu(0), &[0.0, 0.0, 0.0, 1.0], None);
    fx.direct_list.clear_depth_stencil_view(dsv, D3D12_CLEAR_FLAG_DEPTH, clear_depth, 0);
    fx.direct_list.set_graphics_root_signature(&rs);
    fx.direct_list.set_pipeline_state(&pso);
    fx.direct_list.rs_set_viewports(&[viewport(32, 32)]);
    fx.direct_list.rs_set_scissor_rects(&[scissor_rect(32, 32)]);
    fx.direct_list.om_set_render_targets(&[fx.rtv_cpu(0)], Some(&dsv));
    fx.direct_list.ia_set_primitive_topology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);

    // Draw 1: Green at z = 0.7
    let c_far: [f32; 12] = [-1.0, -1.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.7, 0.0, 0.0, 0.0];
    fx.direct_list.set_graphics_root_32bit_constants(0, bytemuck::cast_slice(&c_far), 0);
    fx.direct_list.draw_instanced(6, 1, 0, 0);

    // Draw 2: Red at z = 0.3
    let c_near: [f32; 12] = [-1.0, -1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.3, 0.0, 0.0, 0.0];
    fx.direct_list.set_graphics_root_32bit_constants(0, bytemuck::cast_slice(&c_near), 0);
    fx.direct_list.draw_instanced(6, 1, 0, 0);
    fx.close_and_exec_direct(wd, label)?;

    let (pix, lay) = fx.readback_texture_subresource(&rt, &rt_desc, 0, D3D12_RESOURCE_STATE_RENDER_TARGET, wd)?;
    let px = &pix[16 * lay.footprint.row_pitch as usize + 16 * 4..][..4];
    if px != expected_rgba {
        return Err(format!("{label} depth test mismatch: expected={expected_rgba:?} got={px:?}"));
    }
    Ok(format!("D32_FLOAT {label} verified (winner RGBA={px:?})"))
}

fn test_depth_d32_less(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    // LESS: z=0.3 (Red) beats z=0.7 (Green)
    test_depth_compare(fx, wd, D3D12_COMPARISON_FUNC_LESS, 1.0, [255, 0, 0, 255], "depth_less")
}

fn test_depth_d32_greater(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    // GREATER: z=0.7 (Green) beats z=0.3 (Red)
    test_depth_compare(fx, wd, D3D12_COMPARISON_FUNC_GREATER, 0.0, [0, 255, 0, 255], "depth_greater")
}

fn test_stencil_op(
    fx: &Dx12Fixture,
    wd: &WatchdogHandle,
    pass1_op: u32,
    pass1_ref: u32,
    pass2_ref: u32,
    label: &str,
) -> Result<String, String> {
    let params = [root_param_constants(0, 12, D3D12_SHADER_VISIBILITY_ALL)];
    let rs = fx.create_root_signature(&params, &[], D3D12_ROOT_SIGNATURE_FLAG_NONE)?;
    let vs = fx.compile_hlsl("vs_rect_const", HLSL_VS_RECT_CONST, "main", "vs_5_0")?;
    let ps = fx.compile_hlsl("ps_color_in", HLSL_PS_COLOR_IN, "main", "ps_5_0")?;

    // PSO1: writes stencil on left half, color write disabled.
    let mut p1 = D3d12GraphicsPipelineStateDesc::for_shaders(&rs, &vs, &ps, DXGI_FORMAT_R8G8B8A8_UNORM);
    p1.dsv_format = DXGI_FORMAT_D24_UNORM_S8_UINT;
    p1.blend_state.render_target[0].render_target_write_mask = 0;
    p1.depth_stencil_state.stencil_enable = 1;
    p1.depth_stencil_state.front_face.stencil_func = D3D12_COMPARISON_FUNC_ALWAYS;
    p1.depth_stencil_state.front_face.stencil_pass_op = pass1_op;
    p1.depth_stencil_state.back_face = p1.depth_stencil_state.front_face;
    let pso1 = fx.create_graphics_pso(&p1)?;

    // PSO2: draws fullscreen green ONLY where stencil == pass2_ref
    let mut p2 = D3d12GraphicsPipelineStateDesc::for_shaders(&rs, &vs, &ps, DXGI_FORMAT_R8G8B8A8_UNORM);
    p2.dsv_format = DXGI_FORMAT_D24_UNORM_S8_UINT;
    p2.depth_stencil_state.stencil_enable = 1;
    p2.depth_stencil_state.front_face.stencil_func = D3D12_COMPARISON_FUNC_EQUAL;
    p2.depth_stencil_state.front_face.stencil_pass_op = D3D12_STENCIL_OP_KEEP;
    p2.depth_stencil_state.back_face = p2.depth_stencil_state.front_face;
    let pso2 = fx.create_graphics_pso(&p2)?;

    let rt_desc = tex2d_desc(32, 32, DXGI_FORMAT_R8G8B8A8_UNORM, 1, 1, 1, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
    let ds_desc = tex2d_desc(32, 32, DXGI_FORMAT_D24_UNORM_S8_UINT, 1, 1, 1, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL);
    let rt = fx.create_tex2d(&rt_desc, D3D12_RESOURCE_STATE_RENDER_TARGET, None)?;
    let dcv = clear_value_ds(DXGI_FORMAT_D24_UNORM_S8_UINT, 1.0, 0);
    let ds = fx.create_tex2d(&ds_desc, D3D12_RESOURCE_STATE_DEPTH_WRITE, Some(&dcv))?;
    fx.device.create_render_target_view(&rt, None, fx.rtv_cpu(0));
    fx.device.create_depth_stencil_view(&ds, None, fx.dsv_cpu(0));

    let dsv = fx.dsv_cpu(0);
    fx.reset_direct()?;
    fx.direct_list.clear_render_target_view(fx.rtv_cpu(0), &[0.0, 0.0, 1.0, 1.0], None);
    fx.direct_list.clear_depth_stencil_view(dsv, D3D12_CLEAR_FLAG_DEPTH | D3D12_CLEAR_FLAG_STENCIL, 1.0, 0);
    fx.direct_list.set_graphics_root_signature(&rs);
    fx.direct_list.rs_set_viewports(&[viewport(32, 32)]);
    fx.direct_list.rs_set_scissor_rects(&[scissor_rect(32, 32)]);
    fx.direct_list.om_set_render_targets(&[fx.rtv_cpu(0)], Some(&dsv));
    fx.direct_list.ia_set_primitive_topology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);

    // Pass 1: mask left half [-1..0, -1..1]
    fx.direct_list.set_pipeline_state(&pso1);
    fx.direct_list.om_set_stencil_ref(pass1_ref);
    let left_rect: [f32; 12] = [-1.0, -1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.5, 0.0, 0.0, 0.0];
    fx.direct_list.set_graphics_root_32bit_constants(0, bytemuck::cast_slice(&left_rect), 0);
    fx.direct_list.draw_instanced(6, 1, 0, 0);

    // Pass 2: fullscreen green where stencil == pass2_ref
    fx.direct_list.set_pipeline_state(&pso2);
    fx.direct_list.om_set_stencil_ref(pass2_ref);
    let full_rect: [f32; 12] = [-1.0, -1.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.5, 0.0, 0.0, 0.0];
    fx.direct_list.set_graphics_root_32bit_constants(0, bytemuck::cast_slice(&full_rect), 0);
    fx.direct_list.draw_instanced(6, 1, 0, 0);
    fx.close_and_exec_direct(wd, label)?;

    let (pix, lay) = fx.readback_texture_subresource(&rt, &rt_desc, 0, D3D12_RESOURCE_STATE_RENDER_TARGET, wd)?;
    let pitch = lay.footprint.row_pitch as usize;
    let left_px = &pix[16 * pitch + 8 * 4..][..4];
    let right_px = &pix[16 * pitch + 24 * 4..][..4];
    if left_px != [0, 255, 0, 255] || right_px != [0, 0, 255, 255] {
        return Err(format!("{label} stencil mismatch: left={left_px:?} right={right_px:?}"));
    }
    Ok(format!("D24_UNORM_S8_UINT {label} verified (left=green, right=blue)"))
}

fn test_stencil_replace(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    test_stencil_op(fx, wd, D3D12_STENCIL_OP_REPLACE, 0x5A, 0x5A, "stencil_replace")
}

fn test_stencil_invert(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    // Clear stencil=0, INVERT -> 0xFF
    test_stencil_op(fx, wd, D3D12_STENCIL_OP_INVERT, 0, 0xFF, "stencil_invert")
}

// ============================================================================
// 4. MRT, Mips, Texture2DArray, Texture3D & MSAA Resolve (10 tests)
// ============================================================================

fn test_mrt_2(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    const HLSL_PS_MRT2: &str = r#"
    struct Out {
        float4 c0 : SV_Target0;
        float4 c1 : SV_Target1;
    };
    Out main() {
        Out o;
        o.c0 = float4(1.0, 0.2, 0.4, 1.0);
        o.c1 = float4(0.25, 0.75, 1.5, 2.0);
        return o;
    }
    "#;
    let rs = fx.create_root_signature(&[], &[], D3D12_ROOT_SIGNATURE_FLAG_NONE)?;
    let vs = fx.compile_hlsl("vs_fullscreen", HLSL_VS_FULLSCREEN, "main", "vs_5_0")?;
    let ps = fx.compile_hlsl("ps_mrt2", HLSL_PS_MRT2, "main", "ps_5_0")?;
    let mut pdesc = D3d12GraphicsPipelineStateDesc::for_shaders(&rs, &vs, &ps, DXGI_FORMAT_R8G8B8A8_UNORM);
    pdesc.num_render_targets = 2;
    pdesc.rtv_formats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
    pdesc.rtv_formats[1] = DXGI_FORMAT_R16G16B16A16_FLOAT;
    let pso = fx.create_graphics_pso(&pdesc)?;

    let d0 = tex2d_desc(32, 32, DXGI_FORMAT_R8G8B8A8_UNORM, 1, 1, 1, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
    let d1 = tex2d_desc(32, 32, DXGI_FORMAT_R16G16B16A16_FLOAT, 1, 1, 1, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
    let rt0 = fx.create_tex2d(&d0, D3D12_RESOURCE_STATE_RENDER_TARGET, None)?;
    let rt1 = fx.create_tex2d(&d1, D3D12_RESOURCE_STATE_RENDER_TARGET, None)?;
    fx.device.create_render_target_view(&rt0, None, fx.rtv_cpu(0));
    fx.device.create_render_target_view(&rt1, None, fx.rtv_cpu(1));

    fx.reset_direct()?;
    fx.direct_list.set_graphics_root_signature(&rs);
    fx.direct_list.set_pipeline_state(&pso);
    fx.direct_list.rs_set_viewports(&[viewport(32, 32)]);
    fx.direct_list.rs_set_scissor_rects(&[scissor_rect(32, 32)]);
    fx.direct_list.om_set_render_targets(&[fx.rtv_cpu(0), fx.rtv_cpu(1)], None);
    fx.direct_list.ia_set_primitive_topology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    fx.direct_list.draw_instanced(3, 1, 0, 0);
    fx.close_and_exec_direct(wd, "mrt_2")?;

    let (p0, l0) = fx.readback_texture_subresource(&rt0, &d0, 0, D3D12_RESOURCE_STATE_RENDER_TARGET, wd)?;
    let (p1, l1) = fx.readback_texture_subresource(&rt1, &d1, 0, D3D12_RESOURCE_STATE_RENDER_TARGET, wd)?;
    let px0 = &p0[16 * l0.footprint.row_pitch as usize + 16 * 4..][..4];
    let px1 = &p1[16 * l1.footprint.row_pitch as usize + 16 * 8..][..8];
    let f1: [f32; 4] = [
        f16_to_f32(u16::from_le_bytes([px1[0], px1[1]])),
        f16_to_f32(u16::from_le_bytes([px1[2], px1[3]])),
        f16_to_f32(u16::from_le_bytes([px1[4], px1[5]])),
        f16_to_f32(u16::from_le_bytes([px1[6], px1[7]])),
    ];
    if (px0[0] as i32 - 255).abs() > 2 || (px0[1] as i32 - 51).abs() > 2 || (f1[2] - 1.5).abs() > 0.02 || (f1[3] - 2.0).abs() > 0.02 {
        return Err(format!("MRT-2 mismatch: rt0={px0:?} rt1={f1:?}"));
    }
    Ok(format!("MRT-2 (RGBA8 + RGBA16F HDR) verified (rt0={px0:?}, rt1={f1:?})"))
}

fn test_mrt_4(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    const HLSL_PS_MRT4: &str = r#"
    struct Out {
        float4 c0 : SV_Target0;
        float4 c1 : SV_Target1;
        float4 c2 : SV_Target2;
        float  c3 : SV_Target3;
    };
    Out main() {
        Out o;
        o.c0 = float4(1.0, 0.0, 0.0, 1.0);
        o.c1 = float4(0.0, 1.0, 0.0, 1.0);
        o.c2 = float4(0.5, 1.0, 2.0, 4.0);
        o.c3 = 3.25;
        return o;
    }
    "#;
    let rs = fx.create_root_signature(&[], &[], D3D12_ROOT_SIGNATURE_FLAG_NONE)?;
    let vs = fx.compile_hlsl("vs_fullscreen", HLSL_VS_FULLSCREEN, "main", "vs_5_0")?;
    let ps = fx.compile_hlsl("ps_mrt4", HLSL_PS_MRT4, "main", "ps_5_0")?;
    let mut pdesc = D3d12GraphicsPipelineStateDesc::for_shaders(&rs, &vs, &ps, DXGI_FORMAT_R8G8B8A8_UNORM);
    pdesc.num_render_targets = 4;
    pdesc.rtv_formats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
    pdesc.rtv_formats[1] = DXGI_FORMAT_B8G8R8A8_UNORM;
    pdesc.rtv_formats[2] = DXGI_FORMAT_R16G16B16A16_FLOAT;
    pdesc.rtv_formats[3] = DXGI_FORMAT_R32_FLOAT;
    let pso = fx.create_graphics_pso(&pdesc)?;

    let fmts = [
        DXGI_FORMAT_R8G8B8A8_UNORM,
        DXGI_FORMAT_B8G8R8A8_UNORM,
        DXGI_FORMAT_R16G16B16A16_FLOAT,
        DXGI_FORMAT_R32_FLOAT,
    ];
    let mut descs = Vec::with_capacity(4);
    let mut rts = Vec::with_capacity(4);
    for (i, &f) in fmts.iter().enumerate() {
        let d = tex2d_desc(32, 32, f, 1, 1, 1, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
        let r = fx.create_tex2d(&d, D3D12_RESOURCE_STATE_RENDER_TARGET, None)?;
        fx.device.create_render_target_view(&r, None, fx.rtv_cpu(i));
        descs.push(d);
        rts.push(r);
    }

    fx.reset_direct()?;
    fx.direct_list.set_graphics_root_signature(&rs);
    fx.direct_list.set_pipeline_state(&pso);
    fx.direct_list.rs_set_viewports(&[viewport(32, 32)]);
    fx.direct_list.rs_set_scissor_rects(&[scissor_rect(32, 32)]);
    fx.direct_list.om_set_render_targets(&[fx.rtv_cpu(0), fx.rtv_cpu(1), fx.rtv_cpu(2), fx.rtv_cpu(3)], None);
    fx.direct_list.ia_set_primitive_topology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    fx.direct_list.draw_instanced(3, 1, 0, 0);
    fx.close_and_exec_direct(wd, "mrt_4")?;

    let (p0, _) = fx.readback_texture_subresource(&rts[0], &descs[0], 0, D3D12_RESOURCE_STATE_RENDER_TARGET, wd)?;
    let (p1, _) = fx.readback_texture_subresource(&rts[1], &descs[1], 0, D3D12_RESOURCE_STATE_RENDER_TARGET, wd)?;
    let (p2, _) = fx.readback_texture_subresource(&rts[2], &descs[2], 0, D3D12_RESOURCE_STATE_RENDER_TARGET, wd)?;
    let (p3, _) = fx.readback_texture_subresource(&rts[3], &descs[3], 0, D3D12_RESOURCE_STATE_RENDER_TARGET, wd)?;

    let v2 = f16_to_f32(u16::from_le_bytes([p2[4], p2[5]]));
    let v3 = f32::from_le_bytes([p3[0], p3[1], p3[2], p3[3]]);
    if p0[..4] != [255, 0, 0, 255]
        || p1[..4] != [0, 255, 0, 255]
        || (v2 - 2.0).abs() > 0.02
        || (v3 - 3.25).abs() > 0.002
    {
        return Err(format!("MRT-4 mismatch: rt0={:?} rt1={:?} rt2.b={v2} rt3={v3}", &p0[..4], &p1[..4]));
    }
    Ok("MRT-4 (RGBA8 + BGRA8 + RGBA16F + R32F) simultaneous write verified".to_string())
}

fn test_mipchain_4_levels(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    let desc = tex2d_desc(64, 64, DXGI_FORMAT_R8G8B8A8_UNORM, 4, 1, 1, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
    let tex = fx.create_tex2d(&desc, D3D12_RESOURCE_STATE_RENDER_TARGET, None)?;
    let cols: [[f32; 4]; 4] = [
        [1.0, 0.0, 0.0, 1.0],
        [0.0, 1.0, 0.0, 1.0],
        [0.0, 0.0, 1.0, 1.0],
        [1.0, 1.0, 0.0, 1.0],
    ];
    let exps: [[u8; 4]; 4] = [
        [255, 0, 0, 255],
        [0, 255, 0, 255],
        [0, 0, 255, 255],
        [255, 255, 0, 255],
    ];

    for mip in 0..4u32 {
        let rtv = D3d12RenderTargetViewDesc {
            format: DXGI_FORMAT_R8G8B8A8_UNORM,
            view_dimension: D3D12_RTV_DIMENSION_TEXTURE2D,
            u: D3d12RtvUnion {
                texture2d: D3d12Tex2dRtv { mip_slice: mip, plane_slice: 0 },
            },
        };
        fx.device.create_render_target_view(&tex, Some(&rtv), fx.rtv_cpu(mip as usize));
    }

    fx.reset_direct()?;
    for (mip, col) in cols.iter().enumerate() {
        fx.direct_list.clear_render_target_view(fx.rtv_cpu(mip), col, None);
    }
    fx.close_and_exec_direct(wd, "mipchain_4")?;

    for mip in 0..4u32 {
        let (pix, lay) = fx.readback_texture_subresource(&tex, &desc, mip, D3D12_RESOURCE_STATE_RENDER_TARGET, wd)?;
        let expected_dim = 64u32 >> mip;
        if lay.footprint.width != expected_dim || lay.footprint.height != expected_dim {
            return Err(format!("mip {mip} wrong footprint dims {}x{}", lay.footprint.width, lay.footprint.height));
        }
        if pix[..4] != exps[mip as usize] {
            return Err(format!("mip {mip} color mismatch: expected={:?} got={:?}", exps[mip as usize], &pix[..4]));
        }
    }
    Ok("4-level mipchain (64/32/16/8) per-mip RTV clear + readback verified".to_string())
}

fn test_tex2d_copy_mip_to_mip(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    let src_desc = tex2d_desc(32, 32, DXGI_FORMAT_R8G8B8A8_UNORM, 2, 1, 1, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
    let dst_desc = tex2d_desc(16, 16, DXGI_FORMAT_R8G8B8A8_UNORM, 1, 1, 1, D3D12_RESOURCE_FLAG_NONE);
    let src = fx.create_tex2d(&src_desc, D3D12_RESOURCE_STATE_RENDER_TARGET, None)?;
    let dst = fx.create_tex2d(&dst_desc, D3D12_RESOURCE_STATE_COPY_DEST, None)?;

    let rtv1 = D3d12RenderTargetViewDesc {
        format: DXGI_FORMAT_R8G8B8A8_UNORM,
        view_dimension: D3D12_RTV_DIMENSION_TEXTURE2D,
        u: D3d12RtvUnion {
            texture2d: D3d12Tex2dRtv { mip_slice: 1, plane_slice: 0 },
        },
    };
    fx.device.create_render_target_view(&src, Some(&rtv1), fx.rtv_cpu(0));

    fx.reset_direct()?;
    fx.direct_list.clear_render_target_view(fx.rtv_cpu(0), &[0.0, 1.0, 1.0, 1.0], None);
    fx.direct_list.resource_barrier_transition_subresource(&src, 1, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_COPY_SOURCE);
    let dst_loc = D3d12TextureCopyLocation {
        resource: dst.as_ptr(),
        copy_type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        u: D3d12TextureCopyLocationUnion { subresource_index: 0 },
    };
    let src_loc = D3d12TextureCopyLocation {
        resource: src.as_ptr(),
        copy_type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        u: D3d12TextureCopyLocationUnion { subresource_index: 1 },
    };
    fx.direct_list.copy_texture_region(&dst_loc, 0, 0, 0, &src_loc, None);
    fx.close_and_exec_direct(wd, "copy_mip1_to_mip0")?;

    let (pix, _) = fx.readback_texture_subresource(&dst, &dst_desc, 0, D3D12_RESOURCE_STATE_COPY_DEST, wd)?;
    if pix[..4] != [0, 255, 255, 255] {
        return Err(format!("mip1->mip0 copy mismatch: got={:?}", &pix[..4]));
    }
    Ok("Texture2D mip 1 (16x16) -> Texture2D mip 0 CopyTextureRegion verified".to_string())
}

fn test_tex2d_array_4_slices(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    let desc = tex2d_desc(32, 32, DXGI_FORMAT_R8G8B8A8_UNORM, 1, 4, 1, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
    let tex = fx.create_tex2d(&desc, D3D12_RESOURCE_STATE_RENDER_TARGET, None)?;
    let cols: [[f32; 4]; 4] = [
        [1.0, 0.0, 0.0, 1.0],
        [0.0, 1.0, 0.0, 1.0],
        [0.0, 0.0, 1.0, 1.0],
        [1.0, 0.0, 1.0, 1.0],
    ];
    let exps: [[u8; 4]; 4] = [
        [255, 0, 0, 255],
        [0, 255, 0, 255],
        [0, 0, 255, 255],
        [255, 0, 255, 255],
    ];

    for slice in 0..4u32 {
        let rtv = D3d12RenderTargetViewDesc {
            format: DXGI_FORMAT_R8G8B8A8_UNORM,
            view_dimension: D3D12_RTV_DIMENSION_TEXTURE2DARRAY,
            u: D3d12RtvUnion {
                texture2d_array: D3d12Tex2dArrayRtv {
                    mip_slice: 0,
                    first_array_slice: slice,
                    array_size: 1,
                    plane_slice: 0,
                },
            },
        };
        fx.device.create_render_target_view(&tex, Some(&rtv), fx.rtv_cpu(slice as usize));
    }

    fx.reset_direct()?;
    for (slice, col) in cols.iter().enumerate() {
        fx.direct_list.clear_render_target_view(fx.rtv_cpu(slice), col, None);
    }
    fx.close_and_exec_direct(wd, "tex2d_array_4")?;

    for slice in 0..4u32 {
        let (pix, _) = fx.readback_texture_subresource(&tex, &desc, slice, D3D12_RESOURCE_STATE_RENDER_TARGET, wd)?;
        if pix[..4] != exps[slice as usize] {
            return Err(format!("Texture2DArray slice {slice} mismatch: expected={:?} got={:?}", exps[slice as usize], &pix[..4]));
        }
    }
    Ok("Texture2DArray 4 slices per-slice RTV clear + readback verified".to_string())
}

fn test_tex2d_array_srv_sample(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    const HLSL_PS_SAMPLE_ARRAY: &str = r#"
    Texture2DArray<float4> gArr : register(t0);
    SamplerState gSamp : register(s0);
    struct PSIn { float4 pos : SV_Position; float2 uv : TEXCOORD0; };
    float4 main(PSIn i) : SV_Target0 {
        uint qx = (i.uv.x >= 0.5) ? 1u : 0u;
        uint qy = (i.uv.y >= 0.5) ? 1u : 0u;
        float slice = (float)(qy * 2u + qx);
        return gArr.Sample(gSamp, float3(0.5, 0.5, slice));
    }
    "#;

    let arr_desc = tex2d_desc(16, 16, DXGI_FORMAT_R8G8B8A8_UNORM, 1, 4, 1, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
    let arr = fx.create_tex2d(&arr_desc, D3D12_RESOURCE_STATE_RENDER_TARGET, None)?;
    let cols: [[f32; 4]; 4] = [
        [1.0, 0.0, 0.0, 1.0],
        [0.0, 1.0, 0.0, 1.0],
        [0.0, 0.0, 1.0, 1.0],
        [1.0, 1.0, 0.0, 1.0],
    ];
    let exps: [[u8; 4]; 4] = [
        [255, 0, 0, 255],
        [0, 255, 0, 255],
        [0, 0, 255, 255],
        [255, 255, 0, 255],
    ];

    for s in 0..4u32 {
        let rtv = D3d12RenderTargetViewDesc {
            format: DXGI_FORMAT_R8G8B8A8_UNORM,
            view_dimension: D3D12_RTV_DIMENSION_TEXTURE2DARRAY,
            u: D3d12RtvUnion {
                texture2d_array: D3d12Tex2dArrayRtv { mip_slice: 0, first_array_slice: s, array_size: 1, plane_slice: 0 },
            },
        };
        fx.device.create_render_target_view(&arr, Some(&rtv), fx.rtv_cpu(s as usize));
    }

    let srv = D3d12ShaderResourceViewDesc {
        format: DXGI_FORMAT_R8G8B8A8_UNORM,
        view_dimension: D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
        shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        u: D3d12SrvUnion {
            texture2d_array: D3d12Tex2dArraySrv {
                most_detailed_mip: 0,
                mip_levels: 1,
                first_array_slice: 0,
                array_size: 4,
                plane_slice: 0,
                resource_min_lod_clamp: 0.0,
            },
        },
    };
    fx.device.create_shader_resource_view(&arr, Some(&srv), fx.csu_gpu_cpu(20));

    let range = [desc_range(D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 0)];
    let params = [root_param_table(&range, D3D12_SHADER_VISIBILITY_PIXEL)];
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
    let rs = fx.create_root_signature(&params, &samp, D3D12_ROOT_SIGNATURE_FLAG_NONE)?;
    let vs = fx.compile_hlsl("vs_fullscreen", HLSL_VS_FULLSCREEN, "main", "vs_5_0")?;
    let ps = fx.compile_hlsl("ps_sample_array", HLSL_PS_SAMPLE_ARRAY, "main", "ps_5_0")?;
    let pdesc = D3d12GraphicsPipelineStateDesc::for_shaders(&rs, &vs, &ps, DXGI_FORMAT_R8G8B8A8_UNORM);
    let pso = fx.create_graphics_pso(&pdesc)?;

    let out_desc = tex2d_desc(32, 32, DXGI_FORMAT_R8G8B8A8_UNORM, 1, 1, 1, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
    let out_rt = fx.create_tex2d(&out_desc, D3D12_RESOURCE_STATE_RENDER_TARGET, None)?;
    fx.device.create_render_target_view(&out_rt, None, fx.rtv_cpu(5));

    fx.reset_direct()?;
    for (s, col) in cols.iter().enumerate() {
        fx.direct_list.clear_render_target_view(fx.rtv_cpu(s), col, None);
    }
    fx.direct_list.resource_barrier_transition(&arr, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
    fx.direct_list.set_descriptor_heaps(&[&fx.csu_gpu_heap]);
    fx.direct_list.set_graphics_root_signature(&rs);
    fx.direct_list.set_pipeline_state(&pso);
    fx.direct_list.set_graphics_root_descriptor_table(0, fx.csu_gpu_gpu(20));
    fx.direct_list.rs_set_viewports(&[viewport(32, 32)]);
    fx.direct_list.rs_set_scissor_rects(&[scissor_rect(32, 32)]);
    fx.direct_list.om_set_render_targets(&[fx.rtv_cpu(5)], None);
    fx.direct_list.ia_set_primitive_topology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    fx.direct_list.draw_instanced(3, 1, 0, 0);
    fx.close_and_exec_direct(wd, "tex2d_array_srv")?;

    let (pix, lay) = fx.readback_texture_subresource(&out_rt, &out_desc, 0, D3D12_RESOURCE_STATE_RENDER_TARGET, wd)?;
    let pitch = lay.footprint.row_pitch as usize;
    let probes = [(8, 8, exps[0]), (24, 8, exps[1]), (8, 24, exps[2]), (24, 24, exps[3])];
    for (idx, (x, y, exp)) in probes.iter().enumerate() {
        let px = &pix[y * pitch + x * 4..][..4];
        if px != exp {
            return Err(format!("Texture2DArray SRV quadrant {idx} mismatch: expected={exp:?} got={px:?}"));
        }
    }
    Ok("Texture2DArray SRV sampling across all 4 slices verified".to_string())
}

fn test_tex3d_16x16x8(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    const W: u32 = 16;
    const H: u32 = 16;
    const D: u16 = 8;
    let desc = tex3d_desc(W, H, D, DXGI_FORMAT_R8G8B8A8_UNORM, 1, D3D12_RESOURCE_FLAG_NONE);
    let (layout, num_rows, _, total_bytes) = fx.device.get_copyable_footprints(&desc);
    let pitch = layout.footprint.row_pitch as usize;
    let slice_pitch = pitch * (num_rows as usize);

    let mut src_bytes = vec![0u8; total_bytes as usize];
    for z in 0..(D as usize) {
        for y in 0..(H as usize) {
            for x in 0..(W as usize) {
                let off = z * slice_pitch + y * pitch + x * 4;
                src_bytes[off] = (x * 16) as u8;
                src_bytes[off + 1] = (y * 16) as u8;
                src_bytes[off + 2] = (z * 32) as u8;
                src_bytes[off + 3] = 255;
            }
        }
    }

    let up = fx.create_upload_buffer_with_bytes(&src_bytes)?;
    let tex = fx.create_tex2d(&desc, D3D12_RESOURCE_STATE_COPY_DEST, None)?;
    let rb = fx.create_buffer(D3D12_HEAP_TYPE_READBACK, total_bytes, 0, D3D12_RESOURCE_STATE_COPY_DEST)?;

    let up_loc = D3d12TextureCopyLocation {
        resource: up.as_ptr(),
        copy_type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        u: D3d12TextureCopyLocationUnion { placed_footprint: layout },
    };
    let tex_loc = D3d12TextureCopyLocation {
        resource: tex.as_ptr(),
        copy_type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        u: D3d12TextureCopyLocationUnion { subresource_index: 0 },
    };
    let rb_loc = D3d12TextureCopyLocation {
        resource: rb.as_ptr(),
        copy_type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        u: D3d12TextureCopyLocationUnion { placed_footprint: layout },
    };

    fx.reset_direct()?;
    fx.direct_list.copy_texture_region(&tex_loc, 0, 0, 0, &up_loc, None);
    fx.direct_list.resource_barrier_transition(&tex, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE);
    fx.direct_list.copy_texture_region(&rb_loc, 0, 0, 0, &tex_loc, None);
    fx.close_and_exec_direct(wd, "tex3d_16x16x8")?;

    let out = fx.read_readback_buffer(&rb, total_bytes as usize)?;
    for z in 0..(D as usize) {
        for y in 0..(H as usize) {
            let s = z * slice_pitch + y * pitch;
            let active = (W as usize) * 4;
            if out[s..s + active] != src_bytes[s..s + active] {
                return Err(format!("Texture3D 16x16x8 mismatch at z={z} y={y}"));
            }
        }
    }
    Ok(format!("Texture3D 16x16x8 upload+copy+readback verified across all 8 slices (total={total_bytes}B)"))
}

fn test_tex3d_rtv_slices(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    let desc = tex3d_desc(16, 16, 4, DXGI_FORMAT_R8G8B8A8_UNORM, 1, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
    let tex = fx.create_tex2d(&desc, D3D12_RESOURCE_STATE_RENDER_TARGET, None)?;
    let cols: [[f32; 4]; 4] = [
        [1.0, 0.0, 0.0, 1.0],
        [0.0, 1.0, 0.0, 1.0],
        [0.0, 0.0, 1.0, 1.0],
        [1.0, 1.0, 1.0, 1.0],
    ];
    let exps: [[u8; 4]; 4] = [
        [255, 0, 0, 255],
        [0, 255, 0, 255],
        [0, 0, 255, 255],
        [255, 255, 255, 255],
    ];

    for z in 0..4u32 {
        let rtv = D3d12RenderTargetViewDesc {
            format: DXGI_FORMAT_R8G8B8A8_UNORM,
            view_dimension: D3D12_RTV_DIMENSION_TEXTURE3D,
            u: D3d12RtvUnion {
                texture3d: D3d12Tex3dRtv { mip_slice: 0, first_w_slice: z, w_size: 1 },
            },
        };
        fx.device.create_render_target_view(&tex, Some(&rtv), fx.rtv_cpu(z as usize));
    }

    fx.reset_direct()?;
    for (z, col) in cols.iter().enumerate() {
        fx.direct_list.clear_render_target_view(fx.rtv_cpu(z), col, None);
    }
    fx.close_and_exec_direct(wd, "tex3d_rtv")?;

    let (pix, lay) = fx.readback_texture_subresource(&tex, &desc, 0, D3D12_RESOURCE_STATE_RENDER_TARGET, wd)?;
    let slice_pitch = (lay.footprint.row_pitch as usize) * 16;
    for z in 0..4usize {
        let px = &pix[z * slice_pitch..][..4];
        if px != exps[z] {
            return Err(format!("Texture3D RTV slice z={z} mismatch: expected={:?} got={px:?}", exps[z]));
        }
    }
    Ok("Texture3D per-W-slice RTV clear + readback verified across 4 depth slices".to_string())
}

fn test_msaa_resolve(fx: &Dx12Fixture, wd: &WatchdogHandle, samples: u32) -> Result<String, String> {
    if !fx.check_msaa_support(DXGI_FORMAT_R8G8B8A8_UNORM, samples) {
        return Err(format!("RGBA8 MSAA {samples}x not supported by device"));
    }

    const HLSL_VS_DIAG_TRI: &str = r#"
    float4 main(uint vid : SV_VertexID) : SV_Position {
        float2 p[3] = { float2(-1.0, 1.0), float2(1.0, -1.0), float2(-1.0, -1.0) };
        return float4(p[vid], 0.5, 1.0);
    }
    "#;
    let params = [root_param_constants(0, 4, D3D12_SHADER_VISIBILITY_PIXEL)];
    let rs = fx.create_root_signature(&params, &[], D3D12_ROOT_SIGNATURE_FLAG_NONE)?;
    let vs = fx.compile_hlsl("vs_diag_tri", HLSL_VS_DIAG_TRI, "main", "vs_5_0")?;
    let ps = fx.compile_hlsl("ps_solid_const", HLSL_PS_SOLID_CONST, "main", "ps_5_0")?;

    let mut pdesc = D3d12GraphicsPipelineStateDesc::for_shaders(&rs, &vs, &ps, DXGI_FORMAT_R8G8B8A8_UNORM);
    pdesc.sample_desc = DxgiSampleDesc { count: samples, quality: 0 };
    pdesc.rasterizer_state.multisample_enable = 1;
    let pso = fx.create_graphics_pso(&pdesc)?;

    let ms_desc = tex2d_desc(32, 32, DXGI_FORMAT_R8G8B8A8_UNORM, 1, 1, samples, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
    let dst_desc = tex2d_desc(32, 32, DXGI_FORMAT_R8G8B8A8_UNORM, 1, 1, 1, D3D12_RESOURCE_FLAG_NONE);
    let ms_tex = fx.create_tex2d(&ms_desc, D3D12_RESOURCE_STATE_RENDER_TARGET, None)?;
    let dst_tex = fx.create_tex2d(&dst_desc, D3D12_RESOURCE_STATE_RESOLVE_DEST, None)?;
    fx.device.create_render_target_view(&ms_tex, None, fx.rtv_cpu(0));

    fx.reset_direct()?;
    fx.direct_list.clear_render_target_view(fx.rtv_cpu(0), &[0.0, 0.0, 0.0, 1.0], None);
    fx.direct_list.set_graphics_root_signature(&rs);
    fx.direct_list.set_pipeline_state(&pso);
    let white: [u32; 4] = [1.0f32.to_bits(), 1.0f32.to_bits(), 1.0f32.to_bits(), 1.0f32.to_bits()];
    fx.direct_list.set_graphics_root_32bit_constants(0, &white, 0);
    fx.direct_list.rs_set_viewports(&[viewport(32, 32)]);
    fx.direct_list.rs_set_scissor_rects(&[scissor_rect(32, 32)]);
    fx.direct_list.om_set_render_targets(&[fx.rtv_cpu(0)], None);
    fx.direct_list.ia_set_primitive_topology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    fx.direct_list.draw_instanced(3, 1, 0, 0);

    fx.direct_list.resource_barrier_transition(&ms_tex, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_RESOLVE_SOURCE);
    fx.direct_list.resolve_subresource(&dst_tex, 0, &ms_tex, 0, DXGI_FORMAT_R8G8B8A8_UNORM);
    fx.close_and_exec_direct(wd, "msaa_resolve")?;

    let (pix, lay) = fx.readback_texture_subresource(&dst_tex, &dst_desc, 0, D3D12_RESOURCE_STATE_RESOLVE_DEST, wd)?;
    let pitch = lay.footprint.row_pitch as usize;
    let inside = &pix[28 * pitch + 4 * 4..][..4];
    let outside = &pix[4 * pitch + 28 * 4..][..4];
    let diag = &pix[16 * pitch + 16 * 4..][..4];
    if inside[0] < 250 || outside[0] > 5 {
        return Err(format!("MSAA {samples}x resolve failed: inside={inside:?} outside={outside:?}"));
    }
    Ok(format!("MSAA {samples}x ResolveSubresource verified (inside={inside:?}, diag={diag:?}, outside={outside:?})"))
}

fn test_msaa_2x_resolve(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    test_msaa_resolve(fx, wd, 2)
}

fn test_msaa_4x_resolve(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    test_msaa_resolve(fx, wd, 4)
}
