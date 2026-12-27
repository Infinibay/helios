//! Shared DirectX 10 fixture, MinGW-verified COM vtable wrappers, SM4 shader cache,
//! and deterministic readback/query helpers.

#![cfg(windows)]
#![allow(dead_code)]

use crate::win32_window::TestWindow;
use std::ffi::{c_char, c_void};
use std::mem::{size_of, transmute_copy, MaybeUninit};
use std::ptr;
use std::sync::OnceLock;
use std::time::{Duration, Instant};

pub type Hmodule = *mut c_void;
pub type Hwnd = *mut c_void;
pub type Hresult = i32;

pub const S_OK: Hresult = 0;
pub const S_FALSE: Hresult = 1;
pub const DXGI_ERROR_NOT_FOUND: Hresult = 0x887A_0002u32 as i32;
pub const DXGI_ADAPTER_FLAG_SOFTWARE: u32 = 2;

// DXGI_FORMAT values verified against MinGW dxgiformat.h
pub const DXGI_FORMAT_UNKNOWN: u32 = 0;
pub const DXGI_FORMAT_R32G32B32A32_FLOAT: u32 = 2;
pub const DXGI_FORMAT_R32G32B32A32_SINT: u32 = 4;
pub const DXGI_FORMAT_R32G32B32_FLOAT: u32 = 6;
pub const DXGI_FORMAT_R16G16B16A16_FLOAT: u32 = 10;
pub const DXGI_FORMAT_R16G16B16A16_UNORM: u32 = 11;
pub const DXGI_FORMAT_R16G16B16A16_UINT: u32 = 12;
pub const DXGI_FORMAT_R32G32_FLOAT: u32 = 16;
pub const DXGI_FORMAT_R10G10B10A2_UNORM: u32 = 24;
pub const DXGI_FORMAT_R11G11B10_FLOAT: u32 = 26;
pub const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
pub const DXGI_FORMAT_R8G8B8A8_UNORM_SRGB: u32 = 29;
pub const DXGI_FORMAT_R8G8B8A8_SNORM: u32 = 31;
pub const DXGI_FORMAT_R16G16_FLOAT: u32 = 34;
pub const DXGI_FORMAT_R16G16_UNORM: u32 = 35;
pub const DXGI_FORMAT_R32_TYPELESS: u32 = 39;
pub const DXGI_FORMAT_D32_FLOAT: u32 = 40;
pub const DXGI_FORMAT_R32_FLOAT: u32 = 41;
pub const DXGI_FORMAT_R32_UINT: u32 = 42;
pub const DXGI_FORMAT_R32_SINT: u32 = 43;
pub const DXGI_FORMAT_R24G8_TYPELESS: u32 = 44;
pub const DXGI_FORMAT_D24_UNORM_S8_UINT: u32 = 45;
pub const DXGI_FORMAT_R24_UNORM_X8_TYPELESS: u32 = 46;
pub const DXGI_FORMAT_R8G8_UNORM: u32 = 49;
pub const DXGI_FORMAT_R16_FLOAT: u32 = 54;
pub const DXGI_FORMAT_D16_UNORM: u32 = 55;
pub const DXGI_FORMAT_R16_UNORM: u32 = 56;
pub const DXGI_FORMAT_R16_UINT: u32 = 57;
pub const DXGI_FORMAT_R8_UNORM: u32 = 61;
pub const DXGI_FORMAT_R8_SNORM: u32 = 63;
pub const DXGI_FORMAT_BC1_UNORM: u32 = 71;
pub const DXGI_FORMAT_BC1_UNORM_SRGB: u32 = 72;
pub const DXGI_FORMAT_BC2_UNORM: u32 = 74;
pub const DXGI_FORMAT_BC3_UNORM: u32 = 77;
pub const DXGI_FORMAT_BC3_UNORM_SRGB: u32 = 78;
pub const DXGI_FORMAT_BC4_UNORM: u32 = 80;
pub const DXGI_FORMAT_BC5_UNORM: u32 = 83;
pub const DXGI_FORMAT_B8G8R8A8_UNORM: u32 = 87;

pub const DXGI_USAGE_RENDER_TARGET_OUTPUT: u32 = 0x20;
pub const DXGI_SWAP_EFFECT_DISCARD: u32 = 0;
pub const DXGI_SWAP_EFFECT_FLIP_DISCARD: u32 = 4;

pub const D3D10_DRIVER_TYPE_HARDWARE: u32 = 0;
pub const D3D10_SDK_VERSION: u32 = 29;

pub const D3D10_USAGE_DEFAULT: u32 = 0;
pub const D3D10_USAGE_IMMUTABLE: u32 = 1;
pub const D3D10_USAGE_DYNAMIC: u32 = 2;
pub const D3D10_USAGE_STAGING: u32 = 3;

pub const D3D10_BIND_VERTEX_BUFFER: u32 = 0x1;
pub const D3D10_BIND_INDEX_BUFFER: u32 = 0x2;
pub const D3D10_BIND_CONSTANT_BUFFER: u32 = 0x4;
pub const D3D10_BIND_SHADER_RESOURCE: u32 = 0x8;
pub const D3D10_BIND_STREAM_OUTPUT: u32 = 0x10;
pub const D3D10_BIND_RENDER_TARGET: u32 = 0x20;
pub const D3D10_BIND_DEPTH_STENCIL: u32 = 0x40;

pub const D3D10_CPU_ACCESS_WRITE: u32 = 0x10000;
pub const D3D10_CPU_ACCESS_READ: u32 = 0x20000;

pub const D3D10_RESOURCE_MISC_GENERATE_MIPS: u32 = 0x1;
pub const D3D10_RESOURCE_MISC_TEXTURECUBE: u32 = 0x4;

pub const D3D10_MAP_READ: u32 = 1;
pub const D3D10_MAP_WRITE: u32 = 2;
pub const D3D10_MAP_READ_WRITE: u32 = 3;
pub const D3D10_MAP_WRITE_DISCARD: u32 = 4;
pub const D3D10_MAP_WRITE_NO_OVERWRITE: u32 = 5;

pub const D3D10_PRIMITIVE_TOPOLOGY_POINTLIST: u32 = 1;
pub const D3D10_PRIMITIVE_TOPOLOGY_TRIANGLELIST: u32 = 4;
pub const D3D10_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP: u32 = 5;

pub const D3D10_FILL_WIREFRAME: u32 = 2;
pub const D3D10_FILL_SOLID: u32 = 3;
pub const D3D10_CULL_NONE: u32 = 1;
pub const D3D10_CULL_FRONT: u32 = 2;
pub const D3D10_CULL_BACK: u32 = 3;

pub const D3D10_QUERY_EVENT: u32 = 0;
pub const D3D10_QUERY_OCCLUSION: u32 = 1;
pub const D3D10_QUERY_TIMESTAMP: u32 = 2;
pub const D3D10_QUERY_TIMESTAMP_DISJOINT: u32 = 3;
pub const D3D10_QUERY_PIPELINE_STATISTICS: u32 = 4;
pub const D3D10_QUERY_OCCLUSION_PREDICATE: u32 = 5;
pub const D3D10_QUERY_SO_STATISTICS: u32 = 6;

pub const D3D10_CLEAR_DEPTH: u32 = 0x1;
pub const D3D10_CLEAR_STENCIL: u32 = 0x2;

pub const D3D10_DEPTH_WRITE_MASK_ZERO: u32 = 0;
pub const D3D10_DEPTH_WRITE_MASK_ALL: u32 = 1;

pub const D3D10_COMPARISON_NEVER: u32 = 1;
pub const D3D10_COMPARISON_LESS: u32 = 2;
pub const D3D10_COMPARISON_EQUAL: u32 = 3;
pub const D3D10_COMPARISON_LESS_EQUAL: u32 = 4;
pub const D3D10_COMPARISON_GREATER: u32 = 5;
pub const D3D10_COMPARISON_NOT_EQUAL: u32 = 6;
pub const D3D10_COMPARISON_GREATER_EQUAL: u32 = 7;
pub const D3D10_COMPARISON_ALWAYS: u32 = 8;

pub const D3D10_STENCIL_OP_KEEP: u32 = 1;
pub const D3D10_STENCIL_OP_ZERO: u32 = 2;
pub const D3D10_STENCIL_OP_REPLACE: u32 = 3;
pub const D3D10_STENCIL_OP_INCR_SAT: u32 = 4;
pub const D3D10_STENCIL_OP_INVERT: u32 = 6;
pub const D3D10_STENCIL_OP_INCR: u32 = 7;

pub const D3D10_BLEND_ZERO: u32 = 1;
pub const D3D10_BLEND_ONE: u32 = 2;
pub const D3D10_BLEND_SRC_ALPHA: u32 = 5;
pub const D3D10_BLEND_INV_SRC_ALPHA: u32 = 6;

pub const D3D10_BLEND_OP_ADD: u32 = 1;
pub const D3D10_BLEND_OP_SUBTRACT: u32 = 2;
pub const D3D10_BLEND_OP_REV_SUBTRACT: u32 = 3;
pub const D3D10_BLEND_OP_MIN: u32 = 4;
pub const D3D10_BLEND_OP_MAX: u32 = 5;

pub const D3D10_COLOR_WRITE_ENABLE_RED: u8 = 1;
pub const D3D10_COLOR_WRITE_ENABLE_GREEN: u8 = 2;
pub const D3D10_COLOR_WRITE_ENABLE_BLUE: u8 = 4;
pub const D3D10_COLOR_WRITE_ENABLE_ALPHA: u8 = 8;
pub const D3D10_COLOR_WRITE_ENABLE_ALL: u8 = 0xF;

pub const D3D10_FILTER_MIN_MAG_MIP_POINT: u32 = 0x0;
pub const D3D10_FILTER_MIN_MAG_MIP_LINEAR: u32 = 0x15;
pub const D3D10_FILTER_COMPARISON_MIN_MAG_LINEAR_MIP_POINT: u32 = 0x94;

pub const D3D10_TEXTURE_ADDRESS_WRAP: u32 = 1;
pub const D3D10_TEXTURE_ADDRESS_MIRROR: u32 = 2;
pub const D3D10_TEXTURE_ADDRESS_CLAMP: u32 = 3;
pub const D3D10_TEXTURE_ADDRESS_BORDER: u32 = 4;

pub const D3D10_INPUT_PER_VERTEX_DATA: u32 = 0;
pub const D3D10_INPUT_PER_INSTANCE_DATA: u32 = 1;

pub const D3D10_SRV_DIMENSION_BUFFER: u32 = 1;
pub const D3D10_SRV_DIMENSION_TEXTURE2D: u32 = 4;
pub const D3D10_SRV_DIMENSION_TEXTURE2DARRAY: u32 = 5;
pub const D3D10_SRV_DIMENSION_TEXTURE3D: u32 = 8;
pub const D3D10_SRV_DIMENSION_TEXTURECUBE: u32 = 9;

pub const D3D10_RTV_DIMENSION_TEXTURE2D: u32 = 4;
pub const D3D10_RTV_DIMENSION_TEXTURE2DARRAY: u32 = 5;
pub const D3D10_RTV_DIMENSION_TEXTURE2DMS: u32 = 6;
pub const D3D10_RTV_DIMENSION_TEXTURE3D: u32 = 8;

pub const D3D10_DSV_DIMENSION_TEXTURE2D: u32 = 3;
pub const D3D10_DSV_DIMENSION_TEXTURE2DMS: u32 = 5;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Guid {
    pub data1: u32,
    pub data2: u16,
    pub data3: u16,
    pub data4: [u8; 8],
}

pub const IID_IDXGIFACTORY1: Guid = Guid {
    data1: 0x770a_ae78,
    data2: 0xf26f,
    data3: 0x4dba,
    data4: [0xa8, 0x29, 0x25, 0x3c, 0x83, 0xd1, 0xb3, 0x87],
};

pub const IID_ID3D10TEXTURE2D: Guid = Guid {
    data1: 0x9b7e_4c04,
    data2: 0x342c,
    data3: 0x4106,
    data4: [0xa1, 0x9f, 0x4f, 0x27, 0x04, 0xf6, 0x89, 0xf0],
};

#[repr(C)]
pub struct Luid {
    pub low_part: u32,
    pub high_part: i32,
}

#[repr(C)]
pub struct DxgiAdapterDesc1 {
    pub description: [u16; 128],
    pub vendor_id: u32,
    pub device_id: u32,
    pub sub_sys_id: u32,
    pub revision: u32,
    pub dedicated_video_memory: usize,
    pub dedicated_system_memory: usize,
    pub shared_system_memory: usize,
    pub adapter_luid: Luid,
    pub flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct DxgiRational {
    pub numerator: u32,
    pub denominator: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct DxgiModeDesc {
    pub width: u32,
    pub height: u32,
    pub refresh_rate: DxgiRational,
    pub format: u32,
    pub scanline_ordering: u32,
    pub scaling: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct DxgiSampleDesc {
    pub count: u32,
    pub quality: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct DxgiSwapChainDesc {
    pub buffer_desc: DxgiModeDesc,
    pub sample_desc: DxgiSampleDesc,
    pub buffer_usage: u32,
    pub buffer_count: u32,
    pub output_window: Hwnd,
    pub windowed: i32,
    pub swap_effect: u32,
    pub flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct D3D10BufferDesc {
    pub byte_width: u32,
    pub usage: u32,
    pub bind_flags: u32,
    pub cpu_access_flags: u32,
    pub misc_flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct D3D10Texture2DDesc {
    pub width: u32,
    pub height: u32,
    pub mip_levels: u32,
    pub array_size: u32,
    pub format: u32,
    pub sample_desc: DxgiSampleDesc,
    pub usage: u32,
    pub bind_flags: u32,
    pub cpu_access_flags: u32,
    pub misc_flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct D3D10Texture3DDesc {
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    pub mip_levels: u32,
    pub format: u32,
    pub usage: u32,
    pub bind_flags: u32,
    pub cpu_access_flags: u32,
    pub misc_flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct D3D10SubresourceData {
    pub p_sys_mem: *const c_void,
    pub sys_mem_pitch: u32,
    pub sys_mem_slice_pitch: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct D3D10MappedTexture2D {
    pub p_data: *mut c_void,
    pub row_pitch: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct D3D10MappedTexture3D {
    pub p_data: *mut c_void,
    pub row_pitch: u32,
    pub depth_pitch: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct D3D10Viewport {
    pub top_left_x: i32,
    pub top_left_y: i32,
    pub width: u32,
    pub height: u32,
    pub min_depth: f32,
    pub max_depth: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct D3D10Rect {
    pub left: i32,
    pub top: i32,
    pub right: i32,
    pub bottom: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct D3D10Box {
    pub left: u32,
    pub top: u32,
    pub front: u32,
    pub right: u32,
    pub bottom: u32,
    pub back: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct D3D10RasterizerDesc {
    pub fill_mode: u32,
    pub cull_mode: u32,
    pub front_counter_clockwise: i32,
    pub depth_bias: i32,
    pub depth_bias_clamp: f32,
    pub slope_scaled_depth_bias: f32,
    pub depth_clip_enable: i32,
    pub scissor_enable: i32,
    pub multisample_enable: i32,
    pub antialiased_line_enable: i32,
}

impl Default for D3D10RasterizerDesc {
    fn default() -> Self {
        Self {
            fill_mode: D3D10_FILL_SOLID,
            cull_mode: D3D10_CULL_NONE,
            front_counter_clockwise: 0,
            depth_bias: 0,
            depth_bias_clamp: 0.0,
            slope_scaled_depth_bias: 0.0,
            depth_clip_enable: 1,
            scissor_enable: 0,
            multisample_enable: 0,
            antialiased_line_enable: 0,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct D3D10BlendDesc {
    pub alpha_to_coverage_enable: i32,
    pub blend_enable: [i32; 8],
    pub src_blend: u32,
    pub dest_blend: u32,
    pub blend_op: u32,
    pub src_blend_alpha: u32,
    pub dest_blend_alpha: u32,
    pub blend_op_alpha: u32,
    pub render_target_write_mask: [u8; 8],
}

impl Default for D3D10BlendDesc {
    fn default() -> Self {
        Self {
            alpha_to_coverage_enable: 0,
            blend_enable: [0; 8],
            src_blend: D3D10_BLEND_ONE,
            dest_blend: D3D10_BLEND_ZERO,
            blend_op: D3D10_BLEND_OP_ADD,
            src_blend_alpha: D3D10_BLEND_ONE,
            dest_blend_alpha: D3D10_BLEND_ZERO,
            blend_op_alpha: D3D10_BLEND_OP_ADD,
            render_target_write_mask: [D3D10_COLOR_WRITE_ENABLE_ALL; 8],
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct D3D10DepthStencilOpDesc {
    pub stencil_fail_op: u32,
    pub stencil_depth_fail_op: u32,
    pub stencil_pass_op: u32,
    pub stencil_func: u32,
}

impl Default for D3D10DepthStencilOpDesc {
    fn default() -> Self {
        Self {
            stencil_fail_op: D3D10_STENCIL_OP_KEEP,
            stencil_depth_fail_op: D3D10_STENCIL_OP_KEEP,
            stencil_pass_op: D3D10_STENCIL_OP_KEEP,
            stencil_func: D3D10_COMPARISON_ALWAYS,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct D3D10DepthStencilDesc {
    pub depth_enable: i32,
    pub depth_write_mask: u32,
    pub depth_func: u32,
    pub stencil_enable: i32,
    pub stencil_read_mask: u8,
    pub stencil_write_mask: u8,
    pub front_face: D3D10DepthStencilOpDesc,
    pub back_face: D3D10DepthStencilOpDesc,
}

impl Default for D3D10DepthStencilDesc {
    fn default() -> Self {
        Self {
            depth_enable: 1,
            depth_write_mask: D3D10_DEPTH_WRITE_MASK_ALL,
            depth_func: D3D10_COMPARISON_LESS,
            stencil_enable: 0,
            stencil_read_mask: 0xFF,
            stencil_write_mask: 0xFF,
            front_face: D3D10DepthStencilOpDesc::default(),
            back_face: D3D10DepthStencilOpDesc::default(),
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct D3D10SamplerDesc {
    pub filter: u32,
    pub address_u: u32,
    pub address_v: u32,
    pub address_w: u32,
    pub mip_lod_bias: f32,
    pub max_anisotropy: u32,
    pub comparison_func: u32,
    pub border_color: [f32; 4],
    pub min_lod: f32,
    pub max_lod: f32,
}

impl Default for D3D10SamplerDesc {
    fn default() -> Self {
        Self {
            filter: D3D10_FILTER_MIN_MAG_MIP_POINT,
            address_u: D3D10_TEXTURE_ADDRESS_CLAMP,
            address_v: D3D10_TEXTURE_ADDRESS_CLAMP,
            address_w: D3D10_TEXTURE_ADDRESS_CLAMP,
            mip_lod_bias: 0.0,
            max_anisotropy: 1,
            comparison_func: D3D10_COMPARISON_NEVER,
            border_color: [0.0, 0.0, 0.0, 1.0],
            min_lod: 0.0,
            max_lod: f32::MAX,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct D3D10QueryDesc {
    pub query: u32,
    pub misc_flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct D3D10QueryDataTimestampDisjoint {
    pub frequency: u64,
    pub disjoint: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct D3D10QueryDataPipelineStatistics {
    pub ia_vertices: u64,
    pub ia_primitives: u64,
    pub vs_invocations: u64,
    pub gs_invocations: u64,
    pub gs_primitives: u64,
    pub c_invocations: u64,
    pub c_primitives: u64,
    pub ps_invocations: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct D3D10QueryDataSoStatistics {
    pub num_primitives_written: u64,
    pub primitives_storage_needed: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct D3D10InputElementDesc {
    pub semantic_name: *const c_char,
    pub semantic_index: u32,
    pub format: u32,
    pub input_slot: u32,
    pub aligned_byte_offset: u32,
    pub input_slot_class: u32,
    pub instance_data_step_rate: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct D3D10SoDeclarationEntry {
    pub semantic_name: *const c_char,
    pub semantic_index: u32,
    pub start_component: u8,
    pub component_count: u8,
    pub output_slot: u8,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct D3D10ShaderResourceViewDesc {
    pub format: u32,
    pub view_dimension: u32,
    pub u: [u32; 4],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct D3D10RenderTargetViewDesc {
    pub format: u32,
    pub view_dimension: u32,
    pub u: [u32; 3],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct D3D10DepthStencilViewDesc {
    pub format: u32,
    pub view_dimension: u32,
    pub u: [u32; 3],
}

const _: () = {
    assert!(size_of::<DxgiAdapterDesc1>() == 312);
    assert!(size_of::<DxgiSwapChainDesc>() == 72);
    assert!(size_of::<D3D10BufferDesc>() == 20);
    assert!(size_of::<D3D10Texture2DDesc>() == 44);
    assert!(size_of::<D3D10Texture3DDesc>() == 36);
    assert!(size_of::<D3D10SubresourceData>() == 16);
    assert!(size_of::<D3D10MappedTexture2D>() == 16);
    assert!(size_of::<D3D10MappedTexture3D>() == 16);
    assert!(size_of::<D3D10Viewport>() == 24);
    assert!(size_of::<D3D10Rect>() == 16);
    assert!(size_of::<D3D10Box>() == 24);
    assert!(size_of::<D3D10RasterizerDesc>() == 40);
    assert!(size_of::<D3D10BlendDesc>() == 68);
    assert!(size_of::<D3D10DepthStencilOpDesc>() == 16);
    assert!(size_of::<D3D10DepthStencilDesc>() == 52);
    assert!(size_of::<D3D10SamplerDesc>() == 52);
    assert!(size_of::<D3D10QueryDesc>() == 8);
    assert!(size_of::<D3D10QueryDataTimestampDisjoint>() == 16);
    assert!(size_of::<D3D10QueryDataPipelineStatistics>() == 64);
    assert!(size_of::<D3D10QueryDataSoStatistics>() == 16);
    assert!(size_of::<D3D10InputElementDesc>() == 32);
    assert!(size_of::<D3D10SoDeclarationEntry>() == 16);
    assert!(size_of::<D3D10ShaderResourceViewDesc>() == 24);
    assert!(size_of::<D3D10RenderTargetViewDesc>() == 20);
    assert!(size_of::<D3D10DepthStencilViewDesc>() == 20);
};

#[link(name = "kernel32")]
extern "system" {
    fn LoadLibraryA(lp_lib_file_name: *const c_char) -> Hmodule;
    fn GetProcAddress(h_module: Hmodule, lp_proc_name: *const c_char) -> *const c_void;
    fn GetLastError() -> u32;
}

pub type FnCreateDxgiFactory1 =
    unsafe extern "system" fn(riid: *const Guid, pp_factory: *mut *mut c_void) -> Hresult;

pub type FnD3D10CreateDevice = unsafe extern "system" fn(
    p_adapter: *mut c_void,
    driver_type: u32,
    software: Hmodule,
    flags: u32,
    sdk_version: u32,
    pp_device: *mut *mut c_void,
) -> Hresult;

pub type FnD3D10CreateDeviceAndSwapChain = unsafe extern "system" fn(
    p_adapter: *mut c_void,
    driver_type: u32,
    software: Hmodule,
    flags: u32,
    sdk_version: u32,
    p_swap_chain_desc: *mut DxgiSwapChainDesc,
    pp_swap_chain: *mut *mut c_void,
    pp_device: *mut *mut c_void,
) -> Hresult;

pub type FnD3DCompile = unsafe extern "system" fn(
    p_src_data: *const c_void,
    src_data_size: usize,
    p_source_name: *const c_char,
    p_defines: *const c_void,
    p_include: *const c_void,
    p_entrypoint: *const c_char,
    p_target: *const c_char,
    flags1: u32,
    flags2: u32,
    pp_code: *mut *mut c_void,
    pp_error_msgs: *mut *mut c_void,
) -> Hresult;

pub struct ComPtr {
    ptr: *mut c_void,
}

impl ComPtr {
    pub fn new(ptr: *mut c_void) -> Option<Self> {
        if ptr.is_null() {
            None
        } else {
            Some(Self { ptr })
        }
    }

    #[inline]
    pub fn as_ptr(&self) -> *mut c_void {
        self.ptr
    }
}

impl Drop for ComPtr {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            // SAFETY: `self.ptr` is a valid non-null COM object; slot 2 is `IUnknown::Release`.
            let release: unsafe extern "system" fn(*mut c_void) -> u32 =
                unsafe { vtbl_fn(self.ptr, 2) };
            // SAFETY: Releasing owned COM reference on drop.
            unsafe {
                release(self.ptr);
            }
        }
    }
}

/// # Safety
/// `this` must be a valid non-null COM object pointer and `F` must match slot `slot`.
#[inline]
pub unsafe fn vtbl_fn<F: Copy>(this: *mut c_void, slot: usize) -> F {
    const {
        assert!(size_of::<F>() == size_of::<*const c_void>());
    }
    // SAFETY: First word of COM object is vtable pointer.
    let vtbl = unsafe { *(this as *const *const *const c_void) };
    // SAFETY: Caller verified `slot` against MinGW `d3d10.h` / `dxgi.h`.
    let func_ptr = unsafe { *vtbl.add(slot) };
    // SAFETY: Caller guarantees `F` matches ABI signature.
    unsafe { transmute_copy(&func_ptr) }
}

fn load_dll(name_nul: &[u8]) -> Result<Hmodule, String> {
    let label = std::str::from_utf8(&name_nul[..name_nul.len().saturating_sub(1)])
        .unwrap_or("unknown.dll");
    // SAFETY: `name_nul` is NUL-terminated ASCII.
    let h = unsafe { LoadLibraryA(name_nul.as_ptr().cast()) };
    if h.is_null() {
        // SAFETY: `GetLastError` is always safe.
        let err = unsafe { GetLastError() };
        return Err(format!("LoadLibraryA({label}) failed (GetLastError={err})"));
    }
    Ok(h)
}

/// # Safety
/// `F` must match the exported symbol signature.
unsafe fn load_proc<F: Copy>(hmod: Hmodule, sym_nul: &[u8]) -> Result<F, String> {
    const {
        assert!(size_of::<F>() == size_of::<*const c_void>());
    }
    let label =
        std::str::from_utf8(&sym_nul[..sym_nul.len().saturating_sub(1)]).unwrap_or("unknown");
    // SAFETY: `hmod` is valid and `sym_nul` is NUL-terminated ASCII.
    let p = unsafe { GetProcAddress(hmod, sym_nul.as_ptr().cast()) };
    if p.is_null() {
        // SAFETY: `GetLastError` is always safe.
        let err = unsafe { GetLastError() };
        return Err(format!(
            "GetProcAddress({label}) failed (GetLastError={err})"
        ));
    }
    // SAFETY: Caller guarantees `F` matches exported signature.
    Ok(unsafe { transmute_copy(&p) })
}

pub fn fmt_hr(hr: Hresult) -> String {
    format!("0x{:08X}", hr as u32)
}

fn utf16_z_to_string(buf: &[u16]) -> String {
    let len = buf.iter().position(|&c| c == 0).unwrap_or(buf.len());
    String::from_utf16_lossy(&buf[..len])
}

#[derive(Clone, Copy)]
pub struct Dx10Libs {
    pub create_dxgi_factory1: FnCreateDxgiFactory1,
    pub d3d10_create_device: FnD3D10CreateDevice,
    pub d3d10_create_device_and_swap_chain: FnD3D10CreateDeviceAndSwapChain,
    pub d3d_compile: FnD3DCompile,
    pub d3d10core_loaded: bool,
}

static DX10_LIBS: OnceLock<Result<Dx10Libs, String>> = OnceLock::new();

impl Dx10Libs {
    pub fn get() -> Result<Self, String> {
        DX10_LIBS
            .get_or_init(Self::load)
            .clone()
    }

    fn load() -> Result<Self, String> {
        // Preload app-local DXVK modules (`dxgi.dll`, `d3d11.dll`, `d3d10core.dll`)
        // BEFORE loading `d3d10.dll` so Windows `d3d10.dll` binds to DXVK's `d3d10core.dll`.
        let dxgi = load_dll(b"dxgi.dll\0")?;
        let _ = load_dll(b"d3d11.dll\0");
        let d3d10core_loaded = load_dll(b"d3d10core.dll\0").is_ok();
        let d3d10 = load_dll(b"d3d10.dll\0")?;
        let d3dcompiler = load_dll(b"d3dcompiler_47.dll\0")?;

        // SAFETY: Export signatures match MinGW `dxgi.h`, `d3d10misc.h`, `d3dcompiler.h`.
        let create_dxgi_factory1 = unsafe { load_proc(dxgi, b"CreateDXGIFactory1\0") }?;
        let d3d10_create_device = unsafe { load_proc(d3d10, b"D3D10CreateDevice\0") }?;
        let d3d10_create_device_and_swap_chain =
            unsafe { load_proc(d3d10, b"D3D10CreateDeviceAndSwapChain\0") }?;
        let d3d_compile = unsafe { load_proc(d3dcompiler, b"D3DCompile\0") }?;

        Ok(Self {
            create_dxgi_factory1,
            d3d10_create_device,
            d3d10_create_device_and_swap_chain,
            d3d_compile,
            d3d10core_loaded,
        })
    }
}

pub struct AdapterInfo {
    pub adapter: ComPtr,
    pub name: String,
    pub vram_mb: f64,
}

pub fn enum_primary_adapter(libs: &Dx10Libs) -> Result<AdapterInfo, String> {
    let mut factory_raw: *mut c_void = ptr::null_mut();
    // SAFETY: Valid GUID and output pointer.
    let hr = unsafe { (libs.create_dxgi_factory1)(&IID_IDXGIFACTORY1, &mut factory_raw) };
    if hr < 0 {
        return Err(format!("CreateDXGIFactory1 failed: hr={}", fmt_hr(hr)));
    }
    let factory = ComPtr::new(factory_raw)
        .ok_or_else(|| "CreateDXGIFactory1 returned null".to_string())?;

    // IDXGIFactory1::EnumAdapters1 = slot 12
    // SAFETY: `factory` is an `IDXGIFactory1`.
    let enum_adapters1: unsafe extern "system" fn(*mut c_void, u32, *mut *mut c_void) -> Hresult =
        unsafe { vtbl_fn(factory.as_ptr(), 12) };

    let mut chosen: Option<AdapterInfo> = None;
    let mut fallback: Option<AdapterInfo> = None;

    for idx in 0..16u32 {
        let mut adapter_raw: *mut c_void = ptr::null_mut();
        // SAFETY: Valid COM call.
        let hr = unsafe { enum_adapters1(factory.as_ptr(), idx, &mut adapter_raw) };
        if hr == DXGI_ERROR_NOT_FOUND {
            break;
        }
        if hr < 0 {
            return Err(format!("EnumAdapters1({idx}) failed: hr={}", fmt_hr(hr)));
        }
        let Some(adapter) = ComPtr::new(adapter_raw) else {
            break;
        };

        // IDXGIAdapter1::GetDesc1 = slot 10
        // SAFETY: `adapter` is an `IDXGIAdapter1`.
        let get_desc1: unsafe extern "system" fn(*mut c_void, *mut DxgiAdapterDesc1) -> Hresult =
            unsafe { vtbl_fn(adapter.as_ptr(), 10) };
        let mut desc = MaybeUninit::<DxgiAdapterDesc1>::zeroed();
        // SAFETY: Valid output buffer for `GetDesc1`.
        if unsafe { get_desc1(adapter.as_ptr(), desc.as_mut_ptr()) } < 0 {
            continue;
        }
        // SAFETY: `GetDesc1` initialized `desc`.
        let desc = unsafe { desc.assume_init() };
        let info = AdapterInfo {
            adapter,
            name: utf16_z_to_string(&desc.description),
            vram_mb: (desc.dedicated_video_memory as f64) / (1024.0 * 1024.0),
        };
        let is_sw = (desc.flags & DXGI_ADAPTER_FLAG_SOFTWARE) != 0;
        if !is_sw && chosen.is_none() {
            chosen = Some(info);
        } else if fallback.is_none() {
            fallback = Some(info);
        }
    }

    chosen
        .or(fallback)
        .ok_or_else(|| "EnumAdapters1 returned zero DXGI adapters".to_string())
}

pub fn create_dx10_device(libs: &Dx10Libs, adapter: &ComPtr) -> Result<ComPtr, String> {
    let attempts: [*mut c_void; 2] = [adapter.as_ptr(), ptr::null_mut()];
    let mut last_hr = 0i32;
    for adp in attempts {
        let mut dev_raw: *mut c_void = ptr::null_mut();
        // SAFETY: Valid arguments for `D3D10CreateDevice`.
        let hr = unsafe {
            (libs.d3d10_create_device)(
                adp,
                D3D10_DRIVER_TYPE_HARDWARE,
                ptr::null_mut(),
                0,
                D3D10_SDK_VERSION,
                &mut dev_raw,
            )
        };
        if hr >= 0 {
            if let Some(dev) = ComPtr::new(dev_raw) {
                return Ok(dev);
            }
        }
        last_hr = hr;
    }
    Err(format!("D3D10CreateDevice failed: hr={}", fmt_hr(last_hr)))
}

pub fn create_dx10_device_and_swapchain(
    libs: &Dx10Libs,
    adapter: &ComPtr,
    hwnd: Hwnd,
    width: u32,
    height: u32,
) -> Result<(ComPtr, ComPtr, &'static str), String> {
    let make_desc = |swap_effect: u32| DxgiSwapChainDesc {
        buffer_desc: DxgiModeDesc {
            width,
            height,
            refresh_rate: DxgiRational {
                numerator: 60,
                denominator: 1,
            },
            format: DXGI_FORMAT_B8G8R8A8_UNORM,
            scanline_ordering: 0,
            scaling: 0,
        },
        sample_desc: DxgiSampleDesc {
            count: 1,
            quality: 0,
        },
        buffer_usage: DXGI_USAGE_RENDER_TARGET_OUTPUT,
        buffer_count: 3,
        output_window: hwnd,
        windowed: 1,
        swap_effect,
        flags: 0,
    };

    let attempts: [(*mut c_void, u32, &'static str); 4] = [
        (adapter.as_ptr(), DXGI_SWAP_EFFECT_FLIP_DISCARD, "FLIP_DISCARD"),
        (adapter.as_ptr(), DXGI_SWAP_EFFECT_DISCARD, "DISCARD"),
        (
            ptr::null_mut(),
            DXGI_SWAP_EFFECT_FLIP_DISCARD,
            "FLIP_DISCARD(default)",
        ),
        (ptr::null_mut(), DXGI_SWAP_EFFECT_DISCARD, "DISCARD(default)"),
    ];

    let mut last_hr = 0i32;
    for (adp, effect, label) in attempts {
        let mut desc = make_desc(effect);
        let mut sc_raw: *mut c_void = ptr::null_mut();
        let mut dev_raw: *mut c_void = ptr::null_mut();
        // SAFETY: Valid arguments for `D3D10CreateDeviceAndSwapChain`.
        let hr = unsafe {
            (libs.d3d10_create_device_and_swap_chain)(
                adp,
                D3D10_DRIVER_TYPE_HARDWARE,
                ptr::null_mut(),
                0,
                D3D10_SDK_VERSION,
                &mut desc,
                &mut sc_raw,
                &mut dev_raw,
            )
        };
        if hr >= 0 {
            let sc = ComPtr::new(sc_raw).ok_or_else(|| {
                "D3D10CreateDeviceAndSwapChain returned null swapchain".to_string()
            })?;
            let dev = ComPtr::new(dev_raw)
                .ok_or_else(|| "D3D10CreateDeviceAndSwapChain returned null device".to_string())?;
            return Ok((dev, sc, label));
        }
        last_hr = hr;
    }

    Err(format!(
        "D3D10CreateDeviceAndSwapChain failed: hr={}",
        fmt_hr(last_hr)
    ))
}

pub fn blob_bytes(blob: &ComPtr) -> &[u8] {
    // ID3D10Blob: GetBufferPointer = slot 3, GetBufferSize = slot 4
    // SAFETY: `blob` is a valid `ID3D10Blob`.
    let get_ptr: unsafe extern "system" fn(*mut c_void) -> *const c_void =
        unsafe { vtbl_fn(blob.as_ptr(), 3) };
    // SAFETY: `blob` is a valid `ID3D10Blob`.
    let get_size: unsafe extern "system" fn(*mut c_void) -> usize =
        unsafe { vtbl_fn(blob.as_ptr(), 4) };
    // SAFETY: Valid COM calls on owned blob.
    let p = unsafe { get_ptr(blob.as_ptr()) };
    let sz = unsafe { get_size(blob.as_ptr()) };
    if p.is_null() || sz == 0 {
        &[]
    } else {
        // SAFETY: Buffer is valid for `sz` bytes while `blob` is alive.
        unsafe { std::slice::from_raw_parts(p.cast::<u8>(), sz) }
    }
}

pub fn compile_hlsl(
    d3d_compile: FnD3DCompile,
    source: &str,
    entry_nul: &[u8],
    target_nul: &[u8],
) -> Result<ComPtr, String> {
    let mut code_raw: *mut c_void = ptr::null_mut();
    let mut err_raw: *mut c_void = ptr::null_mut();
    // SAFETY: Valid source bytes and NUL-terminated ASCII entry/target strings.
    let hr = unsafe {
        d3d_compile(
            source.as_ptr().cast(),
            source.len(),
            ptr::null(),
            ptr::null(),
            ptr::null(),
            entry_nul.as_ptr().cast(),
            target_nul.as_ptr().cast(),
            0,
            0,
            &mut code_raw,
            &mut err_raw,
        )
    };
    let err_blob = ComPtr::new(err_raw);
    if hr < 0 {
        let msg = err_blob
            .as_ref()
            .map(|b| String::from_utf8_lossy(blob_bytes(b)).trim().to_string())
            .unwrap_or_default();
        return Err(format!("D3DCompile failed: hr={} {}", fmt_hr(hr), msg));
    }
    ComPtr::new(code_raw).ok_or_else(|| "D3DCompile returned null blob".to_string())
}

// ============================================================================
// ID3D10Device COM wrappers (all slots verified against MinGW d3d10.h)
// ============================================================================

pub fn vs_set_cb(dev: &ComPtr, slot: u32, buf: Option<&ComPtr>) {
    // slot 3: VSSetConstantBuffers
    let f: unsafe extern "system" fn(*mut c_void, u32, u32, *const *mut c_void) =
        unsafe { vtbl_fn(dev.as_ptr(), 3) };
    let arr = [buf.map_or(ptr::null_mut(), ComPtr::as_ptr)];
    unsafe { f(dev.as_ptr(), slot, 1, arr.as_ptr()) };
}

pub fn ps_set_srvs(dev: &ComPtr, start: u32, srvs: &[Option<&ComPtr>]) {
    // slot 4: PSSetShaderResources
    let f: unsafe extern "system" fn(*mut c_void, u32, u32, *const *mut c_void) =
        unsafe { vtbl_fn(dev.as_ptr(), 4) };
    let ptrs: Vec<*mut c_void> = srvs
        .iter()
        .map(|s| s.map_or(ptr::null_mut(), ComPtr::as_ptr))
        .collect();
    unsafe { f(dev.as_ptr(), start, ptrs.len() as u32, ptrs.as_ptr()) };
}

pub fn ps_set_shader(dev: &ComPtr, ps: Option<&ComPtr>) {
    // slot 5: PSSetShader
    let f: unsafe extern "system" fn(*mut c_void, *mut c_void) =
        unsafe { vtbl_fn(dev.as_ptr(), 5) };
    unsafe { f(dev.as_ptr(), ps.map_or(ptr::null_mut(), ComPtr::as_ptr)) };
}

pub fn ps_set_sampler(dev: &ComPtr, slot: u32, sampler: Option<&ComPtr>) {
    // slot 6: PSSetSamplers
    let f: unsafe extern "system" fn(*mut c_void, u32, u32, *const *mut c_void) =
        unsafe { vtbl_fn(dev.as_ptr(), 6) };
    let arr = [sampler.map_or(ptr::null_mut(), ComPtr::as_ptr)];
    unsafe { f(dev.as_ptr(), slot, 1, arr.as_ptr()) };
}

pub fn vs_set_shader(dev: &ComPtr, vs: Option<&ComPtr>) {
    // slot 7: VSSetShader
    let f: unsafe extern "system" fn(*mut c_void, *mut c_void) =
        unsafe { vtbl_fn(dev.as_ptr(), 7) };
    unsafe { f(dev.as_ptr(), vs.map_or(ptr::null_mut(), ComPtr::as_ptr)) };
}

pub fn draw_indexed(dev: &ComPtr, index_count: u32, start_index: u32, base_vertex: i32) {
    // slot 8: DrawIndexed
    let f: unsafe extern "system" fn(*mut c_void, u32, u32, i32) =
        unsafe { vtbl_fn(dev.as_ptr(), 8) };
    unsafe { f(dev.as_ptr(), index_count, start_index, base_vertex) };
}

pub fn draw(dev: &ComPtr, vertex_count: u32, start_vertex: u32) {
    // slot 9: Draw
    let f: unsafe extern "system" fn(*mut c_void, u32, u32) = unsafe { vtbl_fn(dev.as_ptr(), 9) };
    unsafe { f(dev.as_ptr(), vertex_count, start_vertex) };
}

pub fn ps_set_cb(dev: &ComPtr, slot: u32, buf: Option<&ComPtr>) {
    // slot 10: PSSetConstantBuffers
    let f: unsafe extern "system" fn(*mut c_void, u32, u32, *const *mut c_void) =
        unsafe { vtbl_fn(dev.as_ptr(), 10) };
    let arr = [buf.map_or(ptr::null_mut(), ComPtr::as_ptr)];
    unsafe { f(dev.as_ptr(), slot, 1, arr.as_ptr()) };
}

pub fn ia_set_input_layout(dev: &ComPtr, il: Option<&ComPtr>) {
    // slot 11: IASetInputLayout
    let f: unsafe extern "system" fn(*mut c_void, *mut c_void) =
        unsafe { vtbl_fn(dev.as_ptr(), 11) };
    unsafe { f(dev.as_ptr(), il.map_or(ptr::null_mut(), ComPtr::as_ptr)) };
}

pub fn ia_set_vertex_buffers(
    dev: &ComPtr,
    start_slot: u32,
    buffers: &[Option<&ComPtr>],
    strides: &[u32],
    offsets: &[u32],
) {
    // slot 12: IASetVertexBuffers
    let f: unsafe extern "system" fn(
        *mut c_void,
        u32,
        u32,
        *const *mut c_void,
        *const u32,
        *const u32,
    ) = unsafe { vtbl_fn(dev.as_ptr(), 12) };
    let ptrs: Vec<*mut c_void> = buffers
        .iter()
        .map(|b| b.map_or(ptr::null_mut(), ComPtr::as_ptr))
        .collect();
    unsafe {
        f(
            dev.as_ptr(),
            start_slot,
            ptrs.len() as u32,
            ptrs.as_ptr(),
            strides.as_ptr(),
            offsets.as_ptr(),
        )
    };
}

pub fn ia_set_index_buffer(dev: &ComPtr, ib: Option<&ComPtr>, format: u32, offset: u32) {
    // slot 13: IASetIndexBuffer
    let f: unsafe extern "system" fn(*mut c_void, *mut c_void, u32, u32) =
        unsafe { vtbl_fn(dev.as_ptr(), 13) };
    unsafe {
        f(
            dev.as_ptr(),
            ib.map_or(ptr::null_mut(), ComPtr::as_ptr),
            format,
            offset,
        )
    };
}

pub fn draw_indexed_instanced(
    dev: &ComPtr,
    index_count_per_inst: u32,
    instance_count: u32,
    start_index: u32,
    base_vertex: i32,
    start_instance: u32,
) {
    // slot 14: DrawIndexedInstanced
    let f: unsafe extern "system" fn(*mut c_void, u32, u32, u32, i32, u32) =
        unsafe { vtbl_fn(dev.as_ptr(), 14) };
    unsafe {
        f(
            dev.as_ptr(),
            index_count_per_inst,
            instance_count,
            start_index,
            base_vertex,
            start_instance,
        )
    };
}

pub fn draw_instanced(
    dev: &ComPtr,
    vertex_count_per_inst: u32,
    instance_count: u32,
    start_vertex: u32,
    start_instance: u32,
) {
    // slot 15: DrawInstanced
    let f: unsafe extern "system" fn(*mut c_void, u32, u32, u32, u32) =
        unsafe { vtbl_fn(dev.as_ptr(), 15) };
    unsafe {
        f(
            dev.as_ptr(),
            vertex_count_per_inst,
            instance_count,
            start_vertex,
            start_instance,
        )
    };
}

pub fn gs_set_cb(dev: &ComPtr, slot: u32, buf: Option<&ComPtr>) {
    // slot 16: GSSetConstantBuffers
    let f: unsafe extern "system" fn(*mut c_void, u32, u32, *const *mut c_void) =
        unsafe { vtbl_fn(dev.as_ptr(), 16) };
    let arr = [buf.map_or(ptr::null_mut(), ComPtr::as_ptr)];
    unsafe { f(dev.as_ptr(), slot, 1, arr.as_ptr()) };
}

pub fn gs_set_shader(dev: &ComPtr, gs: Option<&ComPtr>) {
    // slot 17: GSSetShader
    let f: unsafe extern "system" fn(*mut c_void, *mut c_void) =
        unsafe { vtbl_fn(dev.as_ptr(), 17) };
    unsafe { f(dev.as_ptr(), gs.map_or(ptr::null_mut(), ComPtr::as_ptr)) };
}

pub fn ia_set_topology(dev: &ComPtr, topology: u32) {
    // slot 18: IASetPrimitiveTopology
    let f: unsafe extern "system" fn(*mut c_void, u32) = unsafe { vtbl_fn(dev.as_ptr(), 18) };
    unsafe { f(dev.as_ptr(), topology) };
}

pub fn set_predication(dev: &ComPtr, pred: Option<&ComPtr>, pred_value: bool) {
    // slot 21: SetPredication
    let f: unsafe extern "system" fn(*mut c_void, *mut c_void, i32) =
        unsafe { vtbl_fn(dev.as_ptr(), 21) };
    unsafe {
        f(
            dev.as_ptr(),
            pred.map_or(ptr::null_mut(), ComPtr::as_ptr),
            i32::from(pred_value),
        )
    };
}

pub fn om_set_render_targets(dev: &ComPtr, rtvs: &[&ComPtr], dsv: Option<&ComPtr>) {
    // slot 24: OMSetRenderTargets
    let f: unsafe extern "system" fn(*mut c_void, u32, *const *mut c_void, *mut c_void) =
        unsafe { vtbl_fn(dev.as_ptr(), 24) };
    let ptrs: Vec<*mut c_void> = rtvs.iter().map(|v| v.as_ptr()).collect();
    let p_rtv = if ptrs.is_empty() {
        ptr::null()
    } else {
        ptrs.as_ptr()
    };
    unsafe {
        f(
            dev.as_ptr(),
            ptrs.len() as u32,
            p_rtv,
            dsv.map_or(ptr::null_mut(), ComPtr::as_ptr),
        )
    };
}

pub fn om_set_blend_state(
    dev: &ComPtr,
    bs: Option<&ComPtr>,
    factor: &[f32; 4],
    sample_mask: u32,
) {
    // slot 25: OMSetBlendState
    let f: unsafe extern "system" fn(*mut c_void, *mut c_void, *const f32, u32) =
        unsafe { vtbl_fn(dev.as_ptr(), 25) };
    unsafe {
        f(
            dev.as_ptr(),
            bs.map_or(ptr::null_mut(), ComPtr::as_ptr),
            factor.as_ptr(),
            sample_mask,
        )
    };
}

pub fn om_set_depth_stencil_state(dev: &ComPtr, dss: Option<&ComPtr>, stencil_ref: u32) {
    // slot 26: OMSetDepthStencilState
    let f: unsafe extern "system" fn(*mut c_void, *mut c_void, u32) =
        unsafe { vtbl_fn(dev.as_ptr(), 26) };
    unsafe {
        f(
            dev.as_ptr(),
            dss.map_or(ptr::null_mut(), ComPtr::as_ptr),
            stencil_ref,
        )
    };
}

pub fn so_set_targets(dev: &ComPtr, targets: &[Option<&ComPtr>], offsets: &[u32]) {
    // slot 27: SOSetTargets
    let f: unsafe extern "system" fn(*mut c_void, u32, *const *mut c_void, *const u32) =
        unsafe { vtbl_fn(dev.as_ptr(), 27) };
    let ptrs: Vec<*mut c_void> = targets
        .iter()
        .map(|t| t.map_or(ptr::null_mut(), ComPtr::as_ptr))
        .collect();
    if ptrs.is_empty() {
        unsafe { f(dev.as_ptr(), 0, ptr::null(), ptr::null()) };
    } else {
        unsafe { f(dev.as_ptr(), ptrs.len() as u32, ptrs.as_ptr(), offsets.as_ptr()) };
    }
}

pub fn draw_auto(dev: &ComPtr) {
    // slot 28: DrawAuto
    let f: unsafe extern "system" fn(*mut c_void) = unsafe { vtbl_fn(dev.as_ptr(), 28) };
    unsafe { f(dev.as_ptr()) };
}

pub fn rs_set_state(dev: &ComPtr, state: Option<&ComPtr>) {
    // slot 29: RSSetState
    let f: unsafe extern "system" fn(*mut c_void, *mut c_void) =
        unsafe { vtbl_fn(dev.as_ptr(), 29) };
    unsafe { f(dev.as_ptr(), state.map_or(ptr::null_mut(), ComPtr::as_ptr)) };
}

pub fn rs_set_viewport(dev: &ComPtr, vp: &D3D10Viewport) {
    // slot 30: RSSetViewports
    let f: unsafe extern "system" fn(*mut c_void, u32, *const D3D10Viewport) =
        unsafe { vtbl_fn(dev.as_ptr(), 30) };
    unsafe { f(dev.as_ptr(), 1, vp) };
}

pub fn rs_set_viewports(dev: &ComPtr, vps: &[D3D10Viewport]) {
    // slot 30: RSSetViewports
    let f: unsafe extern "system" fn(*mut c_void, u32, *const D3D10Viewport) =
        unsafe { vtbl_fn(dev.as_ptr(), 30) };
    unsafe { f(dev.as_ptr(), vps.len() as u32, vps.as_ptr()) };
}

pub fn rs_set_scissor_rects(dev: &ComPtr, rects: &[D3D10Rect]) {
    // slot 31: RSSetScissorRects
    let f: unsafe extern "system" fn(*mut c_void, u32, *const D3D10Rect) =
        unsafe { vtbl_fn(dev.as_ptr(), 31) };
    let p = if rects.is_empty() {
        ptr::null()
    } else {
        rects.as_ptr()
    };
    unsafe { f(dev.as_ptr(), rects.len() as u32, p) };
}

#[allow(clippy::too_many_arguments)]
pub fn copy_subresource_region(
    dev: &ComPtr,
    dst: &ComPtr,
    dst_subresource: u32,
    dst_x: u32,
    dst_y: u32,
    dst_z: u32,
    src: &ComPtr,
    src_subresource: u32,
    src_box: Option<&D3D10Box>,
) {
    // slot 32: CopySubresourceRegion
    let f: unsafe extern "system" fn(
        *mut c_void,
        *mut c_void,
        u32,
        u32,
        u32,
        u32,
        *mut c_void,
        u32,
        *const D3D10Box,
    ) = unsafe { vtbl_fn(dev.as_ptr(), 32) };
    unsafe {
        f(
            dev.as_ptr(),
            dst.as_ptr(),
            dst_subresource,
            dst_x,
            dst_y,
            dst_z,
            src.as_ptr(),
            src_subresource,
            src_box.map_or(ptr::null(), |b| b as *const D3D10Box),
        )
    };
}

pub fn copy_resource(dev: &ComPtr, dst: &ComPtr, src: &ComPtr) {
    // slot 33: CopyResource
    let f: unsafe extern "system" fn(*mut c_void, *mut c_void, *mut c_void) =
        unsafe { vtbl_fn(dev.as_ptr(), 33) };
    unsafe { f(dev.as_ptr(), dst.as_ptr(), src.as_ptr()) };
}

pub fn update_subresource(
    dev: &ComPtr,
    dst: &ComPtr,
    dst_subresource: u32,
    dst_box: Option<&D3D10Box>,
    src_data: &[u8],
    src_row_pitch: u32,
    src_depth_pitch: u32,
) {
    // slot 34: UpdateSubresource
    let f: unsafe extern "system" fn(
        *mut c_void,
        *mut c_void,
        u32,
        *const D3D10Box,
        *const c_void,
        u32,
        u32,
    ) = unsafe { vtbl_fn(dev.as_ptr(), 34) };
    unsafe {
        f(
            dev.as_ptr(),
            dst.as_ptr(),
            dst_subresource,
            dst_box.map_or(ptr::null(), |b| b as *const D3D10Box),
            src_data.as_ptr().cast(),
            src_row_pitch,
            src_depth_pitch,
        )
    };
}

pub fn clear_rtv(dev: &ComPtr, rtv: &ComPtr, color: &[f32; 4]) {
    // slot 35: ClearRenderTargetView
    let f: unsafe extern "system" fn(*mut c_void, *mut c_void, *const f32) =
        unsafe { vtbl_fn(dev.as_ptr(), 35) };
    unsafe { f(dev.as_ptr(), rtv.as_ptr(), color.as_ptr()) };
}

pub fn clear_dsv(dev: &ComPtr, dsv: &ComPtr, flags: u32, depth: f32, stencil: u8) {
    // slot 36: ClearDepthStencilView
    let f: unsafe extern "system" fn(*mut c_void, *mut c_void, u32, f32, u8) =
        unsafe { vtbl_fn(dev.as_ptr(), 36) };
    unsafe { f(dev.as_ptr(), dsv.as_ptr(), flags, depth, stencil) };
}

pub fn generate_mips(dev: &ComPtr, srv: &ComPtr) {
    // slot 37: GenerateMips
    let f: unsafe extern "system" fn(*mut c_void, *mut c_void) =
        unsafe { vtbl_fn(dev.as_ptr(), 37) };
    unsafe { f(dev.as_ptr(), srv.as_ptr()) };
}

pub fn resolve_subresource(
    dev: &ComPtr,
    dst: &ComPtr,
    dst_sub: u32,
    src: &ComPtr,
    src_sub: u32,
    format: u32,
) {
    // slot 38: ResolveSubresource
    let f: unsafe extern "system" fn(*mut c_void, *mut c_void, u32, *mut c_void, u32, u32) =
        unsafe { vtbl_fn(dev.as_ptr(), 38) };
    unsafe { f(dev.as_ptr(), dst.as_ptr(), dst_sub, src.as_ptr(), src_sub, format) };
}

pub fn clear_state(dev: &ComPtr) {
    // slot 69: ClearState
    let f: unsafe extern "system" fn(*mut c_void) = unsafe { vtbl_fn(dev.as_ptr(), 69) };
    unsafe { f(dev.as_ptr()) };
}

pub fn flush(dev: &ComPtr) {
    // slot 70: Flush
    let f: unsafe extern "system" fn(*mut c_void) = unsafe { vtbl_fn(dev.as_ptr(), 70) };
    unsafe { f(dev.as_ptr()) };
}

pub fn create_buffer(
    dev: &ComPtr,
    desc: &D3D10BufferDesc,
    init: Option<&D3D10SubresourceData>,
) -> Result<ComPtr, String> {
    // slot 71: CreateBuffer
    let f: unsafe extern "system" fn(
        *mut c_void,
        *const D3D10BufferDesc,
        *const D3D10SubresourceData,
        *mut *mut c_void,
    ) -> Hresult = unsafe { vtbl_fn(dev.as_ptr(), 71) };
    let mut out: *mut c_void = ptr::null_mut();
    let hr = unsafe {
        f(
            dev.as_ptr(),
            desc,
            init.map_or(ptr::null(), |d| d as *const D3D10SubresourceData),
            &mut out,
        )
    };
    if hr < 0 {
        return Err(format!("CreateBuffer(len={}) failed: hr={}", desc.byte_width, fmt_hr(hr)));
    }
    ComPtr::new(out).ok_or_else(|| "CreateBuffer returned null".to_string())
}

pub fn create_texture2d(
    dev: &ComPtr,
    desc: &D3D10Texture2DDesc,
    init: Option<&[D3D10SubresourceData]>,
) -> Result<ComPtr, String> {
    // slot 73: CreateTexture2D
    let f: unsafe extern "system" fn(
        *mut c_void,
        *const D3D10Texture2DDesc,
        *const D3D10SubresourceData,
        *mut *mut c_void,
    ) -> Hresult = unsafe { vtbl_fn(dev.as_ptr(), 73) };
    let mut out: *mut c_void = ptr::null_mut();
    let p_init = init.map_or(ptr::null(), |s| s.as_ptr());
    let hr = unsafe { f(dev.as_ptr(), desc, p_init, &mut out) };
    if hr < 0 {
        return Err(format!(
            "CreateTexture2D({}x{} fmt={}) failed: hr={}",
            desc.width,
            desc.height,
            desc.format,
            fmt_hr(hr)
        ));
    }
    ComPtr::new(out).ok_or_else(|| "CreateTexture2D returned null".to_string())
}

pub fn create_texture3d(
    dev: &ComPtr,
    desc: &D3D10Texture3DDesc,
    init: Option<&D3D10SubresourceData>,
) -> Result<ComPtr, String> {
    // slot 74: CreateTexture3D
    let f: unsafe extern "system" fn(
        *mut c_void,
        *const D3D10Texture3DDesc,
        *const D3D10SubresourceData,
        *mut *mut c_void,
    ) -> Hresult = unsafe { vtbl_fn(dev.as_ptr(), 74) };
    let mut out: *mut c_void = ptr::null_mut();
    let hr = unsafe {
        f(
            dev.as_ptr(),
            desc,
            init.map_or(ptr::null(), |d| d as *const D3D10SubresourceData),
            &mut out,
        )
    };
    if hr < 0 {
        return Err(format!("CreateTexture3D failed: hr={}", fmt_hr(hr)));
    }
    ComPtr::new(out).ok_or_else(|| "CreateTexture3D returned null".to_string())
}

pub fn create_srv(
    dev: &ComPtr,
    res: &ComPtr,
    desc: Option<&D3D10ShaderResourceViewDesc>,
) -> Result<ComPtr, String> {
    // slot 75: CreateShaderResourceView
    let f: unsafe extern "system" fn(
        *mut c_void,
        *mut c_void,
        *const D3D10ShaderResourceViewDesc,
        *mut *mut c_void,
    ) -> Hresult = unsafe { vtbl_fn(dev.as_ptr(), 75) };
    let mut out: *mut c_void = ptr::null_mut();
    let hr = unsafe {
        f(
            dev.as_ptr(),
            res.as_ptr(),
            desc.map_or(ptr::null(), |d| d as *const D3D10ShaderResourceViewDesc),
            &mut out,
        )
    };
    if hr < 0 {
        return Err(format!("CreateShaderResourceView failed: hr={}", fmt_hr(hr)));
    }
    ComPtr::new(out).ok_or_else(|| "CreateShaderResourceView returned null".to_string())
}

pub fn create_rtv(
    dev: &ComPtr,
    res: &ComPtr,
    desc: Option<&D3D10RenderTargetViewDesc>,
) -> Result<ComPtr, String> {
    // slot 76: CreateRenderTargetView
    let f: unsafe extern "system" fn(
        *mut c_void,
        *mut c_void,
        *const D3D10RenderTargetViewDesc,
        *mut *mut c_void,
    ) -> Hresult = unsafe { vtbl_fn(dev.as_ptr(), 76) };
    let mut out: *mut c_void = ptr::null_mut();
    let hr = unsafe {
        f(
            dev.as_ptr(),
            res.as_ptr(),
            desc.map_or(ptr::null(), |d| d as *const D3D10RenderTargetViewDesc),
            &mut out,
        )
    };
    if hr < 0 {
        return Err(format!("CreateRenderTargetView failed: hr={}", fmt_hr(hr)));
    }
    ComPtr::new(out).ok_or_else(|| "CreateRenderTargetView returned null".to_string())
}

pub fn create_dsv(
    dev: &ComPtr,
    res: &ComPtr,
    desc: Option<&D3D10DepthStencilViewDesc>,
) -> Result<ComPtr, String> {
    // slot 77: CreateDepthStencilView
    let f: unsafe extern "system" fn(
        *mut c_void,
        *mut c_void,
        *const D3D10DepthStencilViewDesc,
        *mut *mut c_void,
    ) -> Hresult = unsafe { vtbl_fn(dev.as_ptr(), 77) };
    let mut out: *mut c_void = ptr::null_mut();
    let hr = unsafe {
        f(
            dev.as_ptr(),
            res.as_ptr(),
            desc.map_or(ptr::null(), |d| d as *const D3D10DepthStencilViewDesc),
            &mut out,
        )
    };
    if hr < 0 {
        return Err(format!("CreateDepthStencilView failed: hr={}", fmt_hr(hr)));
    }
    ComPtr::new(out).ok_or_else(|| "CreateDepthStencilView returned null".to_string())
}

pub fn create_input_layout(
    dev: &ComPtr,
    elems: &[D3D10InputElementDesc],
    vs_bytecode: &[u8],
) -> Result<ComPtr, String> {
    // slot 78: CreateInputLayout
    let f: unsafe extern "system" fn(
        *mut c_void,
        *const D3D10InputElementDesc,
        u32,
        *const c_void,
        usize,
        *mut *mut c_void,
    ) -> Hresult = unsafe { vtbl_fn(dev.as_ptr(), 78) };
    let mut out: *mut c_void = ptr::null_mut();
    let hr = unsafe {
        f(
            dev.as_ptr(),
            elems.as_ptr(),
            elems.len() as u32,
            vs_bytecode.as_ptr().cast(),
            vs_bytecode.len(),
            &mut out,
        )
    };
    if hr < 0 {
        return Err(format!("CreateInputLayout failed: hr={}", fmt_hr(hr)));
    }
    ComPtr::new(out).ok_or_else(|| "CreateInputLayout returned null".to_string())
}

pub fn create_vs(dev: &ComPtr, bytecode: &[u8]) -> Result<ComPtr, String> {
    // slot 79: CreateVertexShader
    let f: unsafe extern "system" fn(*mut c_void, *const c_void, usize, *mut *mut c_void) -> Hresult =
        unsafe { vtbl_fn(dev.as_ptr(), 79) };
    let mut out: *mut c_void = ptr::null_mut();
    let hr = unsafe { f(dev.as_ptr(), bytecode.as_ptr().cast(), bytecode.len(), &mut out) };
    if hr < 0 {
        return Err(format!("CreateVertexShader failed: hr={}", fmt_hr(hr)));
    }
    ComPtr::new(out).ok_or_else(|| "CreateVertexShader returned null".to_string())
}

pub fn create_gs(dev: &ComPtr, bytecode: &[u8]) -> Result<ComPtr, String> {
    // slot 80: CreateGeometryShader
    let f: unsafe extern "system" fn(*mut c_void, *const c_void, usize, *mut *mut c_void) -> Hresult =
        unsafe { vtbl_fn(dev.as_ptr(), 80) };
    let mut out: *mut c_void = ptr::null_mut();
    let hr = unsafe { f(dev.as_ptr(), bytecode.as_ptr().cast(), bytecode.len(), &mut out) };
    if hr < 0 {
        return Err(format!("CreateGeometryShader failed: hr={}", fmt_hr(hr)));
    }
    ComPtr::new(out).ok_or_else(|| "CreateGeometryShader returned null".to_string())
}

pub fn create_gs_with_so(
    dev: &ComPtr,
    bytecode: &[u8],
    decls: &[D3D10SoDeclarationEntry],
    output_stride: u32,
) -> Result<ComPtr, String> {
    // slot 81: CreateGeometryShaderWithStreamOutput
    let f: unsafe extern "system" fn(
        *mut c_void,
        *const c_void,
        usize,
        *const D3D10SoDeclarationEntry,
        u32,
        u32,
        *mut *mut c_void,
    ) -> Hresult = unsafe { vtbl_fn(dev.as_ptr(), 81) };
    let mut out: *mut c_void = ptr::null_mut();
    let hr = unsafe {
        f(
            dev.as_ptr(),
            bytecode.as_ptr().cast(),
            bytecode.len(),
            decls.as_ptr(),
            decls.len() as u32,
            output_stride,
            &mut out,
        )
    };
    if hr < 0 {
        return Err(format!(
            "CreateGeometryShaderWithStreamOutput failed: hr={}",
            fmt_hr(hr)
        ));
    }
    ComPtr::new(out)
        .ok_or_else(|| "CreateGeometryShaderWithStreamOutput returned null".to_string())
}

pub fn create_ps(dev: &ComPtr, bytecode: &[u8]) -> Result<ComPtr, String> {
    // slot 82: CreatePixelShader
    let f: unsafe extern "system" fn(*mut c_void, *const c_void, usize, *mut *mut c_void) -> Hresult =
        unsafe { vtbl_fn(dev.as_ptr(), 82) };
    let mut out: *mut c_void = ptr::null_mut();
    let hr = unsafe { f(dev.as_ptr(), bytecode.as_ptr().cast(), bytecode.len(), &mut out) };
    if hr < 0 {
        return Err(format!("CreatePixelShader failed: hr={}", fmt_hr(hr)));
    }
    ComPtr::new(out).ok_or_else(|| "CreatePixelShader returned null".to_string())
}

pub fn create_blend_state(dev: &ComPtr, desc: &D3D10BlendDesc) -> Result<ComPtr, String> {
    // slot 83: CreateBlendState
    let f: unsafe extern "system" fn(*mut c_void, *const D3D10BlendDesc, *mut *mut c_void) -> Hresult =
        unsafe { vtbl_fn(dev.as_ptr(), 83) };
    let mut out: *mut c_void = ptr::null_mut();
    let hr = unsafe { f(dev.as_ptr(), desc, &mut out) };
    if hr < 0 {
        return Err(format!("CreateBlendState failed: hr={}", fmt_hr(hr)));
    }
    ComPtr::new(out).ok_or_else(|| "CreateBlendState returned null".to_string())
}

pub fn create_depth_stencil_state(
    dev: &ComPtr,
    desc: &D3D10DepthStencilDesc,
) -> Result<ComPtr, String> {
    // slot 84: CreateDepthStencilState
    let f: unsafe extern "system" fn(
        *mut c_void,
        *const D3D10DepthStencilDesc,
        *mut *mut c_void,
    ) -> Hresult = unsafe { vtbl_fn(dev.as_ptr(), 84) };
    let mut out: *mut c_void = ptr::null_mut();
    let hr = unsafe { f(dev.as_ptr(), desc, &mut out) };
    if hr < 0 {
        return Err(format!("CreateDepthStencilState failed: hr={}", fmt_hr(hr)));
    }
    ComPtr::new(out).ok_or_else(|| "CreateDepthStencilState returned null".to_string())
}

pub fn create_rasterizer_state(dev: &ComPtr, desc: &D3D10RasterizerDesc) -> Result<ComPtr, String> {
    // slot 85: CreateRasterizerState
    let f: unsafe extern "system" fn(
        *mut c_void,
        *const D3D10RasterizerDesc,
        *mut *mut c_void,
    ) -> Hresult = unsafe { vtbl_fn(dev.as_ptr(), 85) };
    let mut out: *mut c_void = ptr::null_mut();
    let hr = unsafe { f(dev.as_ptr(), desc, &mut out) };
    if hr < 0 {
        return Err(format!("CreateRasterizerState failed: hr={}", fmt_hr(hr)));
    }
    ComPtr::new(out).ok_or_else(|| "CreateRasterizerState returned null".to_string())
}

pub fn create_sampler_state(dev: &ComPtr, desc: &D3D10SamplerDesc) -> Result<ComPtr, String> {
    // slot 86: CreateSamplerState
    let f: unsafe extern "system" fn(*mut c_void, *const D3D10SamplerDesc, *mut *mut c_void) -> Hresult =
        unsafe { vtbl_fn(dev.as_ptr(), 86) };
    let mut out: *mut c_void = ptr::null_mut();
    let hr = unsafe { f(dev.as_ptr(), desc, &mut out) };
    if hr < 0 {
        return Err(format!("CreateSamplerState failed: hr={}", fmt_hr(hr)));
    }
    ComPtr::new(out).ok_or_else(|| "CreateSamplerState returned null".to_string())
}

pub fn create_query(dev: &ComPtr, query_type: u32) -> Result<ComPtr, String> {
    // slot 87: CreateQuery
    let f: unsafe extern "system" fn(*mut c_void, *const D3D10QueryDesc, *mut *mut c_void) -> Hresult =
        unsafe { vtbl_fn(dev.as_ptr(), 87) };
    let desc = D3D10QueryDesc {
        query: query_type,
        misc_flags: 0,
    };
    let mut out: *mut c_void = ptr::null_mut();
    let hr = unsafe { f(dev.as_ptr(), &desc, &mut out) };
    if hr < 0 {
        return Err(format!("CreateQuery({query_type}) failed: hr={}", fmt_hr(hr)));
    }
    ComPtr::new(out).ok_or_else(|| "CreateQuery returned null".to_string())
}

pub fn create_predicate(dev: &ComPtr, query_type: u32) -> Result<ComPtr, String> {
    // slot 88: CreatePredicate
    let f: unsafe extern "system" fn(*mut c_void, *const D3D10QueryDesc, *mut *mut c_void) -> Hresult =
        unsafe { vtbl_fn(dev.as_ptr(), 88) };
    let desc = D3D10QueryDesc {
        query: query_type,
        misc_flags: 0,
    };
    let mut out: *mut c_void = ptr::null_mut();
    let hr = unsafe { f(dev.as_ptr(), &desc, &mut out) };
    if hr < 0 {
        return Err(format!(
            "CreatePredicate({query_type}) failed: hr={}",
            fmt_hr(hr)
        ));
    }
    ComPtr::new(out).ok_or_else(|| "CreatePredicate returned null".to_string())
}

pub fn check_multisample_quality_levels(
    dev: &ComPtr,
    format: u32,
    sample_count: u32,
) -> Result<u32, String> {
    // slot 91: CheckMultisampleQualityLevels
    let f: unsafe extern "system" fn(*mut c_void, u32, u32, *mut u32) -> Hresult =
        unsafe { vtbl_fn(dev.as_ptr(), 91) };
    let mut levels = 0u32;
    let hr = unsafe { f(dev.as_ptr(), format, sample_count, &mut levels) };
    if hr < 0 {
        return Err(format!(
            "CheckMultisampleQualityLevels failed: hr={}",
            fmt_hr(hr)
        ));
    }
    Ok(levels)
}

// ---- Query wrappers (ID3D10Query: Begin=7, End=8, GetData=9) ----

pub fn query_begin(q: &ComPtr) {
    let f: unsafe extern "system" fn(*mut c_void) = unsafe { vtbl_fn(q.as_ptr(), 7) };
    unsafe { f(q.as_ptr()) };
}

pub fn query_end(q: &ComPtr) {
    let f: unsafe extern "system" fn(*mut c_void) = unsafe { vtbl_fn(q.as_ptr(), 8) };
    unsafe { f(q.as_ptr()) };
}

pub fn query_get_data_blocking<T: Copy + Default>(
    dev: &ComPtr,
    q: &ComPtr,
    timeout: Duration,
) -> Result<T, String> {
    let f: unsafe extern "system" fn(*mut c_void, *mut c_void, u32, u32) -> Hresult =
        unsafe { vtbl_fn(q.as_ptr(), 9) };
    flush(dev);
    let mut val = T::default();
    let start = Instant::now();
    loop {
        let hr = unsafe {
            f(
                q.as_ptr(),
                (&mut val as *mut T).cast::<c_void>(),
                size_of::<T>() as u32,
                0,
            )
        };
        if hr == S_OK {
            return Ok(val);
        }
        if hr < 0 {
            return Err(format!("ID3D10Query::GetData failed: hr={}", fmt_hr(hr)));
        }
        if start.elapsed() > timeout {
            return Err(format!(
                "ID3D10Query::GetData timed out after {} ms (hr={})",
                timeout.as_millis(),
                fmt_hr(hr)
            ));
        }
        std::thread::yield_now();
    }
}

// ---- Buffer & Texture Map/Unmap wrappers ----

pub fn buffer_map(buf: &ComPtr, map_type: u32) -> Result<*mut u8, String> {
    // ID3D10Buffer::Map = slot 10
    let f: unsafe extern "system" fn(*mut c_void, u32, u32, *mut *mut c_void) -> Hresult =
        unsafe { vtbl_fn(buf.as_ptr(), 10) };
    let mut p: *mut c_void = ptr::null_mut();
    let hr = unsafe { f(buf.as_ptr(), map_type, 0, &mut p) };
    if hr < 0 || p.is_null() {
        return Err(format!(
            "ID3D10Buffer::Map(type={map_type}) failed: hr={}",
            fmt_hr(hr)
        ));
    }
    Ok(p.cast::<u8>())
}

pub fn buffer_unmap(buf: &ComPtr) {
    // ID3D10Buffer::Unmap = slot 11
    let f: unsafe extern "system" fn(*mut c_void) = unsafe { vtbl_fn(buf.as_ptr(), 11) };
    unsafe { f(buf.as_ptr()) };
}

pub fn buffer_write_discard(buf: &ComPtr, bytes: &[u8]) -> Result<(), String> {
    let dst = buffer_map(buf, D3D10_MAP_WRITE_DISCARD)?;
    // SAFETY: Mapped dynamic buffer is writable for `bytes.len()` bytes.
    unsafe {
        ptr::copy_nonoverlapping(bytes.as_ptr(), dst, bytes.len());
    }
    buffer_unmap(buf);
    Ok(())
}

pub fn buffer_read_staging(buf: &ComPtr, len: usize) -> Result<Vec<u8>, String> {
    let src = buffer_map(buf, D3D10_MAP_READ)?;
    let mut out = vec![0u8; len];
    // SAFETY: Staging buffer is readable for `len` bytes while mapped.
    unsafe {
        ptr::copy_nonoverlapping(src, out.as_mut_ptr(), len);
    }
    buffer_unmap(buf);
    Ok(out)
}

pub fn tex2d_map(tex: &ComPtr, subresource: u32, map_type: u32) -> Result<D3D10MappedTexture2D, String> {
    // ID3D10Texture2D::Map = slot 10
    let f: unsafe extern "system" fn(
        *mut c_void,
        u32,
        u32,
        u32,
        *mut D3D10MappedTexture2D,
    ) -> Hresult = unsafe { vtbl_fn(tex.as_ptr(), 10) };
    let mut mapped = D3D10MappedTexture2D {
        p_data: ptr::null_mut(),
        row_pitch: 0,
    };
    let hr = unsafe { f(tex.as_ptr(), subresource, map_type, 0, &mut mapped) };
    if hr < 0 || mapped.p_data.is_null() {
        return Err(format!(
            "ID3D10Texture2D::Map(sub={subresource}) failed: hr={}",
            fmt_hr(hr)
        ));
    }
    Ok(mapped)
}

pub fn tex2d_unmap(tex: &ComPtr, subresource: u32) {
    // ID3D10Texture2D::Unmap = slot 11
    let f: unsafe extern "system" fn(*mut c_void, u32) = unsafe { vtbl_fn(tex.as_ptr(), 11) };
    unsafe { f(tex.as_ptr(), subresource) };
}

// ---- SwapChain wrappers ----

pub fn sc_present(sc: &ComPtr, sync_interval: u32, flags: u32) -> Hresult {
    // IDXGISwapChain::Present = slot 8
    let f: unsafe extern "system" fn(*mut c_void, u32, u32) -> Hresult =
        unsafe { vtbl_fn(sc.as_ptr(), 8) };
    unsafe { f(sc.as_ptr(), sync_interval, flags) }
}

pub fn sc_get_buffer(sc: &ComPtr, index: u32) -> Result<ComPtr, String> {
    // IDXGISwapChain::GetBuffer = slot 9
    let f: unsafe extern "system" fn(*mut c_void, u32, *const Guid, *mut *mut c_void) -> Hresult =
        unsafe { vtbl_fn(sc.as_ptr(), 9) };
    let mut bb_raw: *mut c_void = ptr::null_mut();
    let hr = unsafe { f(sc.as_ptr(), index, &IID_ID3D10TEXTURE2D, &mut bb_raw) };
    if hr < 0 {
        return Err(format!("IDXGISwapChain::GetBuffer failed: hr={}", fmt_hr(hr)));
    }
    ComPtr::new(bb_raw).ok_or_else(|| "GetBuffer returned null ID3D10Texture2D".to_string())
}

pub fn sc_resize_buffers(
    sc: &ComPtr,
    count: u32,
    width: u32,
    height: u32,
    format: u32,
    flags: u32,
) -> Result<(), String> {
    // IDXGISwapChain::ResizeBuffers = slot 13
    let f: unsafe extern "system" fn(*mut c_void, u32, u32, u32, u32, u32) -> Hresult =
        unsafe { vtbl_fn(sc.as_ptr(), 13) };
    let hr = unsafe { f(sc.as_ptr(), count, width, height, format, flags) };
    if hr < 0 {
        return Err(format!(
            "IDXGISwapChain::ResizeBuffers({width}x{height}) failed: hr={}",
            fmt_hr(hr)
        ));
    }
    Ok(())
}

// ============================================================================
// Common SM4 HLSL shaders cached once on Dx10Fixture
// ============================================================================

/// Fullscreen quad VS (4 vertices, TRIANGLESTRIP) with z and XY rect from b0.
/// c0 = (x0, y0, x1, y1) in NDC, c1 = (z, 0, 0, 0)
const HLSL_QUAD_SM4: &str = r#"
cbuffer QuadCB : register(b0) {
    float4 u_rect;
    float4 u_color;
    float4 u_extra;
};
struct VSOut {
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};
VSOut VSMain(uint vid : SV_VertexID) {
    VSOut o;
    float2 uvs[4] = { float2(0, 1), float2(0, 0), float2(1, 1), float2(1, 0) };
    float2 t = uvs[vid & 3];
    float x = lerp(u_rect.x, u_rect.z, t.x);
    float y = lerp(u_rect.w, u_rect.y, t.y);
    o.pos = float4(x, y, u_extra.x, 1.0);
    o.uv = t;
    return o;
}
float4 PSSolid(VSOut inp) : SV_Target {
    return u_color;
}
uint PSUInt(VSOut inp) : SV_Target {
    return asuint(u_color.x);
}
"#;

const HLSL_TEX_SAMPLE_SM4: &str = r#"
Texture2D g_tex : register(t0);
SamplerState g_samp : register(s0);
cbuffer SampleCB : register(b0) {
    float4 u_uv_scale_bias; // xy = scale, zw = bias
    float4 u_add;
};
struct VSOut {
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};
float4 PSSampleAdd(VSOut inp) : SV_Target {
    float2 uv = inp.uv * u_uv_scale_bias.xy + u_uv_scale_bias.zw;
    return g_tex.Sample(g_samp, uv) + u_add;
}
"#;

const HLSL_TRIANGLE_SM4: &str = r#"
cbuffer FrameCB : register(b0) {
    float4 u_params;
};
struct VSOut {
    float4 pos : SV_Position;
    float3 col : COLOR0;
};
VSOut VSMain(uint vid : SV_VertexID) {
    VSOut o;
    float p = u_params.x;
    float shift = u_params.z;
    if (vid == 0) {
        o.pos = float4(-0.85 + shift, -0.85, 0.0, 1.0);
        o.col = float3(1.0, p, 0.2);
    } else if (vid == 1) {
        o.pos = float4(shift * 0.5, 0.85, 0.0, 1.0);
        o.col = float3(0.2, 1.0, p);
    } else {
        o.pos = float4(0.85 + shift, -0.85, 0.0, 1.0);
        o.col = float3(p, 0.2, 1.0);
    }
    return o;
}
float4 PSMain(VSOut inp) : SV_Target {
    float g = frac((inp.pos.x + inp.pos.y) * 0.005 + u_params.w);
    return float4(saturate(inp.col * 0.8 + g * 0.2), 1.0);
}
"#;

const HLSL_POS_COL_SM4: &str = r#"
struct VSIn {
    float3 pos : POSITION;
    float4 col : COLOR0;
};
struct VSOut {
    float4 pos : SV_Position;
    float4 col : COLOR0;
};
VSOut VSMain(VSIn inp) {
    VSOut o;
    o.pos = float4(inp.pos, 1.0);
    o.col = inp.col;
    return o;
}
float4 PSMain(VSOut inp) : SV_Target {
    return inp.col;
}
"#;

const HLSL_MRT_SM4: &str = r#"
struct VSOut {
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};
struct PSOut2 {
    float4 c0 : SV_Target0;
    float4 c1 : SV_Target1;
};
struct PSOut4 {
    float4 c0 : SV_Target0;
    float4 c1 : SV_Target1;
    float4 c2 : SV_Target2;
    float4 c3 : SV_Target3;
};
struct PSOut8 {
    float4 c0 : SV_Target0;
    float4 c1 : SV_Target1;
    float4 c2 : SV_Target2;
    float4 c3 : SV_Target3;
    float4 c4 : SV_Target4;
    float4 c5 : SV_Target5;
    float4 c6 : SV_Target6;
    float4 c7 : SV_Target7;
};
PSOut2 PSMrt2(VSOut inp) {
    PSOut2 o;
    o.c0 = float4(0.25, 0.50, 0.75, 1.0);
    o.c1 = float4(0.80, 0.20, 0.40, 1.0);
    return o;
}
PSOut4 PSMrt4(VSOut inp) {
    PSOut4 o;
    o.c0 = float4(1.0, 0.0, 0.0, 1.0);
    o.c1 = float4(0.0, 1.0, 0.0, 1.0);
    o.c2 = float4(0.0, 0.0, 1.0, 1.0);
    o.c3 = float4(1.0, 1.0, 0.0, 1.0);
    return o;
}
PSOut8 PSMrt8(VSOut inp) {
    PSOut8 o;
    o.c0 = float4(0.125, 0.1, 0.2, 1.0);
    o.c1 = float4(0.250, 0.2, 0.3, 1.0);
    o.c2 = float4(0.375, 0.3, 0.4, 1.0);
    o.c3 = float4(0.500, 0.4, 0.5, 1.0);
    o.c4 = float4(0.625, 0.5, 0.6, 1.0);
    o.c5 = float4(0.750, 0.6, 0.7, 1.0);
    o.c6 = float4(0.875, 0.7, 0.8, 1.0);
    o.c7 = float4(1.000, 0.8, 0.9, 1.0);
    return o;
}
"#;

const HLSL_TEX_ARRAY_CUBE_3D_SM4: &str = r#"
Texture2DArray g_arr : register(t0);
TextureCube g_cube : register(t0);
Texture3D g_tex3d : register(t0);
SamplerState g_samp : register(s0);
cbuffer SliceCB : register(b0) {
    float4 u_dir_or_slice;
};
struct VSOut {
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};
float4 PSSampleArray(VSOut inp) : SV_Target {
    return g_arr.Sample(g_samp, float3(inp.uv, u_dir_or_slice.x));
}
float4 PSSampleCube(VSOut inp) : SV_Target {
    return g_cube.Sample(g_samp, u_dir_or_slice.xyz);
}
float4 PSSample3D(VSOut inp) : SV_Target {
    return g_tex3d.Sample(g_samp, float3(inp.uv, u_dir_or_slice.x));
}
"#;

pub struct Dx10Fixture {
    pub libs: Dx10Libs,
    pub adapter_name: String,
    pub vram_mb: f64,
    pub dev: ComPtr,
    // Cached SM4 shaders & standard states
    pub quad_vs: ComPtr,
    pub solid_ps: ComPtr,
    pub uint_ps: ComPtr,
    pub sample_add_ps: ComPtr,
    pub tri_vs: ComPtr,
    pub tri_ps: ComPtr,
    pub pos_col_vs: ComPtr,
    pub pos_col_vs_blob: ComPtr,
    pub pos_col_ps: ComPtr,
    pub pos_col_il: ComPtr,
    pub mrt2_ps: ComPtr,
    pub mrt4_ps: ComPtr,
    pub mrt8_ps: ComPtr,
    pub sample_array_ps: ComPtr,
    pub sample_cube_ps: ComPtr,
    pub sample_3d_ps: ComPtr,
    pub rs_cull_none: ComPtr,
    pub samp_point_clamp: ComPtr,
    pub quad_cb: ComPtr,
}

impl Dx10Fixture {
    pub fn new() -> Result<Self, String> {
        let libs = Dx10Libs::get()?;
        let info = enum_primary_adapter(&libs)?;
        let dev = create_dx10_device(&libs, &info.adapter)?;

        let quad_vs_b = compile_hlsl(libs.d3d_compile, HLSL_QUAD_SM4, b"VSMain\0", b"vs_4_0\0")?;
        let solid_ps_b = compile_hlsl(libs.d3d_compile, HLSL_QUAD_SM4, b"PSSolid\0", b"ps_4_0\0")?;
        let uint_ps_b = compile_hlsl(libs.d3d_compile, HLSL_QUAD_SM4, b"PSUInt\0", b"ps_4_0\0")?;
        let sample_add_b = compile_hlsl(
            libs.d3d_compile,
            HLSL_TEX_SAMPLE_SM4,
            b"PSSampleAdd\0",
            b"ps_4_0\0",
        )?;
        let tri_vs_b = compile_hlsl(libs.d3d_compile, HLSL_TRIANGLE_SM4, b"VSMain\0", b"vs_4_0\0")?;
        let tri_ps_b = compile_hlsl(libs.d3d_compile, HLSL_TRIANGLE_SM4, b"PSMain\0", b"ps_4_0\0")?;
        let pos_col_vs_blob =
            compile_hlsl(libs.d3d_compile, HLSL_POS_COL_SM4, b"VSMain\0", b"vs_4_0\0")?;
        let pos_col_ps_b =
            compile_hlsl(libs.d3d_compile, HLSL_POS_COL_SM4, b"PSMain\0", b"ps_4_0\0")?;
        let mrt2_b = compile_hlsl(libs.d3d_compile, HLSL_MRT_SM4, b"PSMrt2\0", b"ps_4_0\0")?;
        let mrt4_b = compile_hlsl(libs.d3d_compile, HLSL_MRT_SM4, b"PSMrt4\0", b"ps_4_0\0")?;
        let mrt8_b = compile_hlsl(libs.d3d_compile, HLSL_MRT_SM4, b"PSMrt8\0", b"ps_4_0\0")?;
        let arr_b = compile_hlsl(
            libs.d3d_compile,
            HLSL_TEX_ARRAY_CUBE_3D_SM4,
            b"PSSampleArray\0",
            b"ps_4_0\0",
        )?;
        let cube_b = compile_hlsl(
            libs.d3d_compile,
            HLSL_TEX_ARRAY_CUBE_3D_SM4,
            b"PSSampleCube\0",
            b"ps_4_0\0",
        )?;
        let t3d_b = compile_hlsl(
            libs.d3d_compile,
            HLSL_TEX_ARRAY_CUBE_3D_SM4,
            b"PSSample3D\0",
            b"ps_4_0\0",
        )?;

        let quad_vs = create_vs(&dev, blob_bytes(&quad_vs_b))?;
        let solid_ps = create_ps(&dev, blob_bytes(&solid_ps_b))?;
        let uint_ps = create_ps(&dev, blob_bytes(&uint_ps_b))?;
        let sample_add_ps = create_ps(&dev, blob_bytes(&sample_add_b))?;
        let tri_vs = create_vs(&dev, blob_bytes(&tri_vs_b))?;
        let tri_ps = create_ps(&dev, blob_bytes(&tri_ps_b))?;
        let pos_col_vs = create_vs(&dev, blob_bytes(&pos_col_vs_blob))?;
        let pos_col_ps = create_ps(&dev, blob_bytes(&pos_col_ps_b))?;
        let mrt2_ps = create_ps(&dev, blob_bytes(&mrt2_b))?;
        let mrt4_ps = create_ps(&dev, blob_bytes(&mrt4_b))?;
        let mrt8_ps = create_ps(&dev, blob_bytes(&mrt8_b))?;
        let sample_array_ps = create_ps(&dev, blob_bytes(&arr_b))?;
        let sample_cube_ps = create_ps(&dev, blob_bytes(&cube_b))?;
        let sample_3d_ps = create_ps(&dev, blob_bytes(&t3d_b))?;

        let pos_col_elems = [
            D3D10InputElementDesc {
                semantic_name: c"POSITION".as_ptr(),
                semantic_index: 0,
                format: DXGI_FORMAT_R32G32B32_FLOAT,
                input_slot: 0,
                aligned_byte_offset: 0,
                input_slot_class: D3D10_INPUT_PER_VERTEX_DATA,
                instance_data_step_rate: 0,
            },
            D3D10InputElementDesc {
                semantic_name: c"COLOR".as_ptr(),
                semantic_index: 0,
                format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                input_slot: 0,
                aligned_byte_offset: 12,
                input_slot_class: D3D10_INPUT_PER_VERTEX_DATA,
                instance_data_step_rate: 0,
            },
        ];
        let pos_col_il = create_input_layout(&dev, &pos_col_elems, blob_bytes(&pos_col_vs_blob))?;

        let rs_cull_none = create_rasterizer_state(&dev, &D3D10RasterizerDesc::default())?;
        let samp_point_clamp = create_sampler_state(&dev, &D3D10SamplerDesc::default())?;

        let quad_cb = create_buffer(
            &dev,
            &D3D10BufferDesc {
                byte_width: 48,
                usage: D3D10_USAGE_DYNAMIC,
                bind_flags: D3D10_BIND_CONSTANT_BUFFER,
                cpu_access_flags: D3D10_CPU_ACCESS_WRITE,
                misc_flags: 0,
            },
            None,
        )?;

        Ok(Self {
            libs,
            adapter_name: info.name,
            vram_mb: info.vram_mb,
            dev,
            quad_vs,
            solid_ps,
            uint_ps,
            sample_add_ps,
            tri_vs,
            tri_ps,
            pos_col_vs,
            pos_col_vs_blob,
            pos_col_ps,
            pos_col_il,
            mrt2_ps,
            mrt4_ps,
            mrt8_ps,
            sample_array_ps,
            sample_cube_ps,
            sample_3d_ps,
            rs_cull_none,
            samp_point_clamp,
            quad_cb,
        })
    }

    /// Reset pipeline state cleanly between tests so no state leaks.
    pub fn reset_state(&self) {
        clear_state(&self.dev);
        rs_set_state(&self.dev, Some(&self.rs_cull_none));
    }

    /// Draw a solid colored NDC rect `[x0, y0, x1, y1]` at depth `z` into currently bound RTV/DSV.
    pub fn draw_quad(&self, rect: [f32; 4], color: [f32; 4], z: f32) -> Result<(), String> {
        let cb_data: [f32; 12] = [
            rect[0], rect[1], rect[2], rect[3], color[0], color[1], color[2], color[3], z, 0.0,
            0.0, 0.0,
        ];
        buffer_write_discard(&self.quad_cb, bytemuck::cast_slice(&cb_data))?;
        ia_set_input_layout(&self.dev, None);
        ia_set_topology(&self.dev, D3D10_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP);
        vs_set_shader(&self.dev, Some(&self.quad_vs));
        gs_set_shader(&self.dev, None);
        ps_set_shader(&self.dev, Some(&self.solid_ps));
        vs_set_cb(&self.dev, 0, Some(&self.quad_cb));
        ps_set_cb(&self.dev, 0, Some(&self.quad_cb));
        draw(&self.dev, 4, 0);
        Ok(())
    }

    /// Create a default RT texture + RTV + matching staging texture.
    pub fn make_rt_and_staging(
        &self,
        w: u32,
        h: u32,
        format: u32,
        extra_bind: u32,
    ) -> Result<(ComPtr, ComPtr, ComPtr), String> {
        let rt_desc = D3D10Texture2DDesc {
            width: w,
            height: h,
            mip_levels: 1,
            array_size: 1,
            format,
            sample_desc: DxgiSampleDesc {
                count: 1,
                quality: 0,
            },
            usage: D3D10_USAGE_DEFAULT,
            bind_flags: D3D10_BIND_RENDER_TARGET | extra_bind,
            cpu_access_flags: 0,
            misc_flags: 0,
        };
        let st_desc = D3D10Texture2DDesc {
            usage: D3D10_USAGE_STAGING,
            bind_flags: 0,
            cpu_access_flags: D3D10_CPU_ACCESS_READ,
            ..rt_desc
        };
        let rt = create_texture2d(&self.dev, &rt_desc, None)?;
        let rtv = create_rtv(&self.dev, &rt, None)?;
        let st = create_texture2d(&self.dev, &st_desc, None)?;
        Ok((rt, rtv, st))
    }

    /// Copy `src_tex` to `staging` and read back tightly packed bytes (row pitch stripped).
    pub fn readback_tex2d(
        &self,
        src_tex: &ComPtr,
        staging: &ComPtr,
        subresource: u32,
        w: u32,
        h: u32,
        bpp: usize,
    ) -> Result<Vec<u8>, String> {
        copy_resource(&self.dev, staging, src_tex);
        let mapped = tex2d_map(staging, subresource, D3D10_MAP_READ)?;
        let row_bytes = (w as usize) * bpp;
        let pitch = (mapped.row_pitch as usize).max(row_bytes);
        let mut out = vec![0u8; row_bytes * (h as usize)];
        // SAFETY: Staging subresource is mapped for CPU read with `h` rows of `pitch` bytes.
        unsafe {
            let base = mapped.p_data.cast::<u8>();
            for y in 0..(h as usize) {
                ptr::copy_nonoverlapping(
                    base.add(y * pitch),
                    out.as_mut_ptr().add(y * row_bytes),
                    row_bytes,
                );
            }
        }
        tex2d_unmap(staging, subresource);
        Ok(out)
    }

    pub fn viewport(w: u32, h: u32) -> D3D10Viewport {
        D3D10Viewport {
            top_left_x: 0,
            top_left_y: 0,
            width: w,
            height: h,
            min_depth: 0.0,
            max_depth: 1.0,
        }
    }

    pub fn open_swapchain(
        &self,
        title: &str,
        w: u32,
        h: u32,
        fullscreen: bool,
    ) -> Result<(TestWindow, ComPtr, ComPtr, &'static str), String> {
        let info = enum_primary_adapter(&self.libs)?;
        let win = TestWindow::new(title, w, h, fullscreen)?;
        let (dev, sc, effect) = create_dx10_device_and_swapchain(
            &self.libs,
            &info.adapter,
            win.hwnd(),
            win.width(),
            win.height(),
        )?;
        Ok((win, dev, sc, effect))
    }
}

/// Convert IEEE 754 binary16 (f16) bits to `f32`.
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) as u32) << 31;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let frac = (bits & 0x03FF) as u32;
    let f32_bits = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            // subnormal
            let mut e = 127 - 14;
            let mut f = frac;
            while (f & 0x0400) == 0 {
                f <<= 1;
                e -= 1;
            }
            f &= 0x03FF;
            sign | (e << 23) | (f << 13)
        }
    } else if exp == 31 {
        sign | (0xFF << 23) | (frac << 13)
    } else {
        sign | ((exp + (127 - 15)) << 23) | (frac << 13)
    };
    f32::from_bits(f32_bits)
}

/// Deterministic pseudo-random byte pattern generator.
pub fn gen_pattern_bytes(len: usize, seed: u32) -> Vec<u8> {
    let mut out = vec![0u8; len];
    let mut x = seed.wrapping_add(0x9E37_79B9);
    for (i, b) in out.iter_mut().enumerate() {
        x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223) ^ (i as u32);
        *b = (x >> 16) as u8;
    }
    out
}

/// Helper to check an RGBA8 pixel at `(x, y)` within a tolerance per channel.
pub fn check_rgba8_px(
    data: &[u8],
    w: u32,
    x: u32,
    y: u32,
    expected: [u8; 4],
    tol: u8,
    label: &str,
) -> Result<(), String> {
    let idx = ((y * w + x) as usize) * 4;
    if idx + 4 > data.len() {
        return Err(format!("{label}: pixel ({x},{y}) out of bounds"));
    }
    let got = [data[idx], data[idx + 1], data[idx + 2], data[idx + 3]];
    for c in 0..4 {
        if got[c].abs_diff(expected[c]) > tol {
            return Err(format!(
                "{label}: pixel ({x},{y}) got={got:?} expected={expected:?} (tol={tol})"
            ));
        }
    }
    Ok(())
}
