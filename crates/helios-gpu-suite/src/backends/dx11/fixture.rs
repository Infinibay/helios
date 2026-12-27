//! Shared DirectX 11 fixture, COM vtable FFI wrappers, HLSL SM5 shader cache, and readback helpers.
//!
//! All struct sizes and vtable slot indices are verified against MinGW-w64 `d3d11.h` and `dxgi.h`.

use crate::backends::{run_case, CaseOutcome};
use crate::report::{SuiteConfig, TestMetrics, TestResult};
use crate::watchdog::WatchdogHandle;
use std::collections::HashMap;
use std::ffi::{c_char, c_void};
use std::mem::{size_of, transmute_copy, MaybeUninit};
use std::ptr;
use std::time::{Duration, Instant};

pub type Hmodule = *mut c_void;
pub type Hwnd = *mut c_void;
pub type Hresult = i32;

pub const API: &str = "dx11";

pub const S_OK: Hresult = 0;
pub const DXGI_ERROR_NOT_FOUND: Hresult = 0x887A_0002u32 as i32;
pub const DXGI_ADAPTER_FLAG_SOFTWARE: u32 = 2;
pub const DXGI_MWA_NO_ALT_ENTER: u32 = 2;

// ---- DXGI Formats ----
pub const DXGI_FORMAT_UNKNOWN: u32 = 0;
pub const DXGI_FORMAT_R32G32B32A32_FLOAT: u32 = 2;
pub const DXGI_FORMAT_R32G32B32A32_SINT: u32 = 4;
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
pub const DXGI_FORMAT_B5G6R5_UNORM: u32 = 85;
pub const DXGI_FORMAT_B8G8R8A8_UNORM: u32 = 87;
pub const DXGI_FORMAT_B8G8R8A8_UNORM_SRGB: u32 = 91;
pub const DXGI_FORMAT_BC6H_UF16: u32 = 95;
pub const DXGI_FORMAT_BC7_UNORM: u32 = 98;
pub const DXGI_FORMAT_BC7_UNORM_SRGB: u32 = 99;

// ---- DXGI SwapChain ----
pub const DXGI_USAGE_RENDER_TARGET_OUTPUT: u32 = 0x20;
pub const DXGI_SWAP_EFFECT_DISCARD: u32 = 0;
pub const DXGI_SWAP_EFFECT_SEQUENTIAL: u32 = 1;
pub const DXGI_SWAP_EFFECT_FLIP_SEQUENTIAL: u32 = 3;
pub const DXGI_SWAP_EFFECT_FLIP_DISCARD: u32 = 4;

// ---- D3D11 Device / Feature Levels ----
pub const D3D_DRIVER_TYPE_UNKNOWN: u32 = 0;
pub const D3D_DRIVER_TYPE_HARDWARE: u32 = 1;
pub const D3D_FEATURE_LEVEL_11_1: u32 = 0xB100;
pub const D3D_FEATURE_LEVEL_11_0: u32 = 0xB000;
pub const D3D_FEATURE_LEVEL_10_1: u32 = 0xA100;
pub const D3D_FEATURE_LEVEL_10_0: u32 = 0xA000;
pub const D3D11_SDK_VERSION: u32 = 7;

// ---- Usage / Bind / CPU / Misc / Map ----
pub const D3D11_USAGE_DEFAULT: u32 = 0;
pub const D3D11_USAGE_DYNAMIC: u32 = 2;
pub const D3D11_USAGE_STAGING: u32 = 3;

pub const D3D11_BIND_VERTEX_BUFFER: u32 = 0x1;
pub const D3D11_BIND_INDEX_BUFFER: u32 = 0x2;
pub const D3D11_BIND_CONSTANT_BUFFER: u32 = 0x4;
pub const D3D11_BIND_SHADER_RESOURCE: u32 = 0x8;
pub const D3D11_BIND_STREAM_OUTPUT: u32 = 0x10;
pub const D3D11_BIND_RENDER_TARGET: u32 = 0x20;
pub const D3D11_BIND_DEPTH_STENCIL: u32 = 0x40;
pub const D3D11_BIND_UNORDERED_ACCESS: u32 = 0x80;

pub const D3D11_SO_NO_RASTERIZED_STREAM: u32 = 0xFFFF_FFFF;
pub const D3D11_DSV_READ_ONLY_DEPTH: u32 = 0x1;

pub const D3D11_FORMAT_SUPPORT_TEXTURE2D: u32 = 0x20;
pub const D3D11_FORMAT_SUPPORT_SHADER_SAMPLE: u32 = 0x200;

pub const D3D11_CPU_ACCESS_WRITE: u32 = 0x10000;
pub const D3D11_CPU_ACCESS_READ: u32 = 0x20000;

pub const D3D11_RESOURCE_MISC_GENERATE_MIPS: u32 = 0x1;
pub const D3D11_RESOURCE_MISC_TEXTURECUBE: u32 = 0x4;
pub const D3D11_RESOURCE_MISC_DRAWINDIRECT_ARGS: u32 = 0x10;
pub const D3D11_RESOURCE_MISC_BUFFER_ALLOW_RAW_VIEWS: u32 = 0x20;
pub const D3D11_RESOURCE_MISC_BUFFER_STRUCTURED: u32 = 0x40;

pub const D3D11_MAP_READ: u32 = 1;
pub const D3D11_MAP_WRITE: u32 = 2;
pub const D3D11_MAP_WRITE_DISCARD: u32 = 4;
pub const D3D11_MAP_WRITE_NO_OVERWRITE: u32 = 5;

pub const D3D11_BUFFER_UAV_FLAG_RAW: u32 = 1;
pub const D3D11_BUFFER_UAV_FLAG_APPEND: u32 = 2;
pub const D3D11_BUFFER_UAV_FLAG_COUNTER: u32 = 4;

pub const D3D11_CLEAR_DEPTH: u32 = 1;
pub const D3D11_CLEAR_STENCIL: u32 = 2;

// ---- Queries ----
pub const D3D11_QUERY_EVENT: u32 = 0;
pub const D3D11_QUERY_OCCLUSION: u32 = 1;
pub const D3D11_QUERY_TIMESTAMP: u32 = 2;
pub const D3D11_QUERY_TIMESTAMP_DISJOINT: u32 = 3;
pub const D3D11_QUERY_PIPELINE_STATISTICS: u32 = 4;
pub const D3D11_QUERY_OCCLUSION_PREDICATE: u32 = 5;
pub const D3D11_QUERY_SO_STATISTICS: u32 = 6;

// ---- Topologies ----
pub const D3D_PRIMITIVE_TOPOLOGY_POINTLIST: u32 = 1;
pub const D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST: u32 = 4;
pub const D3D_PRIMITIVE_TOPOLOGY_3_CONTROL_POINT_PATCHLIST: u32 = 35;
pub const D3D_PRIMITIVE_TOPOLOGY_4_CONTROL_POINT_PATCHLIST: u32 = 36;

// ---- View Dimensions ----
pub const D3D11_SRV_DIMENSION_BUFFER: u32 = 1;
pub const D3D11_SRV_DIMENSION_TEXTURE2D: u32 = 4;
pub const D3D11_SRV_DIMENSION_TEXTURE2DARRAY: u32 = 5;
pub const D3D11_SRV_DIMENSION_TEXTURE2DMS: u32 = 6;
pub const D3D11_SRV_DIMENSION_TEXTURE3D: u32 = 8;
pub const D3D11_SRV_DIMENSION_TEXTURECUBE: u32 = 9;
pub const D3D11_SRV_DIMENSION_TEXTURECUBEARRAY: u32 = 10;

pub const D3D11_UAV_DIMENSION_BUFFER: u32 = 1;
pub const D3D11_UAV_DIMENSION_TEXTURE2D: u32 = 4;
pub const D3D11_UAV_DIMENSION_TEXTURE3D: u32 = 8;

pub const D3D11_RTV_DIMENSION_TEXTURE2D: u32 = 4;
pub const D3D11_RTV_DIMENSION_TEXTURE2DARRAY: u32 = 5;
pub const D3D11_RTV_DIMENSION_TEXTURE2DMS: u32 = 6;

pub const D3D11_DSV_DIMENSION_TEXTURE2D: u32 = 3;
pub const D3D11_DSV_DIMENSION_TEXTURE2DMS: u32 = 5;

// ---- Blend / Depth / Stencil / Rasterizer / Sampler / Input ----
pub const D3D11_BLEND_ZERO: u32 = 1;
pub const D3D11_BLEND_ONE: u32 = 2;
pub const D3D11_BLEND_SRC_ALPHA: u32 = 5;
pub const D3D11_BLEND_INV_SRC_ALPHA: u32 = 6;
pub const D3D11_BLEND_BLEND_FACTOR: u32 = 14;
pub const D3D11_BLEND_INV_BLEND_FACTOR: u32 = 15;

pub const D3D11_BLEND_OP_ADD: u32 = 1;
pub const D3D11_BLEND_OP_REV_SUBTRACT: u32 = 3;
pub const D3D11_BLEND_OP_MIN: u32 = 4;
pub const D3D11_BLEND_OP_MAX: u32 = 5;

pub const D3D11_COLOR_WRITE_ENABLE_GREEN: u8 = 0x2;
pub const D3D11_COLOR_WRITE_ENABLE_ALL: u8 = 0xF;

pub const D3D11_DEPTH_WRITE_MASK_ZERO: u32 = 0;
pub const D3D11_DEPTH_WRITE_MASK_ALL: u32 = 1;

pub const D3D11_COMPARISON_LESS: u32 = 2;
pub const D3D11_COMPARISON_EQUAL: u32 = 3;
pub const D3D11_COMPARISON_LESS_EQUAL: u32 = 4;
pub const D3D11_COMPARISON_GREATER: u32 = 5;
pub const D3D11_COMPARISON_GREATER_EQUAL: u32 = 7;
pub const D3D11_COMPARISON_ALWAYS: u32 = 8;

pub const D3D11_STENCIL_OP_KEEP: u32 = 1;
pub const D3D11_STENCIL_OP_REPLACE: u32 = 3;
pub const D3D11_STENCIL_OP_INCR_SAT: u32 = 4;
pub const D3D11_STENCIL_OP_INVERT: u32 = 6;

pub const D3D11_FILL_WIREFRAME: u32 = 2;
pub const D3D11_FILL_SOLID: u32 = 3;
pub const D3D11_CULL_NONE: u32 = 1;
pub const D3D11_CULL_FRONT: u32 = 2;
pub const D3D11_CULL_BACK: u32 = 3;

pub const D3D11_FILTER_MIN_MAG_MIP_POINT: u32 = 0;
pub const D3D11_FILTER_MIN_MAG_MIP_LINEAR: u32 = 21;
pub const D3D11_FILTER_ANISOTROPIC: u32 = 0x55;
pub const D3D11_FILTER_COMPARISON_MIN_MAG_LINEAR_MIP_POINT: u32 = 0x94;

pub const D3D11_TEXTURE_ADDRESS_WRAP: u32 = 1;
pub const D3D11_TEXTURE_ADDRESS_MIRROR: u32 = 2;
pub const D3D11_TEXTURE_ADDRESS_CLAMP: u32 = 3;
pub const D3D11_TEXTURE_ADDRESS_BORDER: u32 = 4;

pub const D3D11_INPUT_PER_VERTEX_DATA: u32 = 0;
pub const D3D11_INPUT_PER_INSTANCE_DATA: u32 = 1;

// ---- GUIDs ----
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

pub const IID_ID3D11TEXTURE2D: Guid = Guid {
    data1: 0x6f15_aaf2,
    data2: 0xd208,
    data3: 0x4e89,
    data4: [0x9a, 0xb4, 0x48, 0x95, 0x35, 0xd3, 0x4f, 0x9c],
};

pub const IID_ID3D11DEVICECONTEXT1: Guid = Guid {
    data1: 0xbb2c_6faa,
    data2: 0xb5fb,
    data3: 0x4082,
    data4: [0x8e, 0x6b, 0x38, 0x8b, 0x8c, 0xfa, 0x90, 0xe1],
};

// ---- ABI Structs ----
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
pub struct D3D11BufferDesc {
    pub byte_width: u32,
    pub usage: u32,
    pub bind_flags: u32,
    pub cpu_access_flags: u32,
    pub misc_flags: u32,
    pub structure_byte_stride: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct D3D11Texture2DDesc {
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
pub struct D3D11Texture3DDesc {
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
pub struct D3D11SubresourceData {
    pub p_sys_mem: *const c_void,
    pub sys_mem_pitch: u32,
    pub sys_mem_slice_pitch: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct D3D11MappedSubresource {
    pub p_data: *mut c_void,
    pub row_pitch: u32,
    pub depth_pitch: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct D3D11Viewport {
    pub top_left_x: f32,
    pub top_left_y: f32,
    pub width: f32,
    pub height: f32,
    pub min_depth: f32,
    pub max_depth: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct D3D11Rect {
    pub left: i32,
    pub top: i32,
    pub right: i32,
    pub bottom: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct D3D11Box {
    pub left: u32,
    pub top: u32,
    pub front: u32,
    pub right: u32,
    pub bottom: u32,
    pub back: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct D3D11InputElementDesc {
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
pub struct D3D11SrvDesc {
    pub format: u32,
    pub view_dimension: u32,
    pub u: [u32; 4],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct D3D11UavDesc {
    pub format: u32,
    pub view_dimension: u32,
    pub u: [u32; 3],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct D3D11RtvDesc {
    pub format: u32,
    pub view_dimension: u32,
    pub u: [u32; 3],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct D3D11DsvDesc {
    pub format: u32,
    pub view_dimension: u32,
    pub flags: u32,
    pub u: [u32; 3],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct D3D11RenderTargetBlendDesc {
    pub blend_enable: i32,
    pub src_blend: u32,
    pub dest_blend: u32,
    pub blend_op: u32,
    pub src_blend_alpha: u32,
    pub dest_blend_alpha: u32,
    pub blend_op_alpha: u32,
    pub render_target_write_mask: u8,
}

impl Default for D3D11RenderTargetBlendDesc {
    fn default() -> Self {
        Self {
            blend_enable: 0,
            src_blend: D3D11_BLEND_ONE,
            dest_blend: D3D11_BLEND_ZERO,
            blend_op: D3D11_BLEND_OP_ADD,
            src_blend_alpha: D3D11_BLEND_ONE,
            dest_blend_alpha: D3D11_BLEND_ZERO,
            blend_op_alpha: D3D11_BLEND_OP_ADD,
            render_target_write_mask: D3D11_COLOR_WRITE_ENABLE_ALL,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct D3D11BlendDesc {
    pub alpha_to_coverage_enable: i32,
    pub independent_blend_enable: i32,
    pub render_target: [D3D11RenderTargetBlendDesc; 8],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct D3D11DepthStencilOpDesc {
    pub stencil_fail_op: u32,
    pub stencil_depth_fail_op: u32,
    pub stencil_pass_op: u32,
    pub stencil_func: u32,
}

impl Default for D3D11DepthStencilOpDesc {
    fn default() -> Self {
        Self {
            stencil_fail_op: D3D11_STENCIL_OP_KEEP,
            stencil_depth_fail_op: D3D11_STENCIL_OP_KEEP,
            stencil_pass_op: D3D11_STENCIL_OP_KEEP,
            stencil_func: D3D11_COMPARISON_ALWAYS,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct D3D11DepthStencilDesc {
    pub depth_enable: i32,
    pub depth_write_mask: u32,
    pub depth_func: u32,
    pub stencil_enable: i32,
    pub stencil_read_mask: u8,
    pub stencil_write_mask: u8,
    pub front_face: D3D11DepthStencilOpDesc,
    pub back_face: D3D11DepthStencilOpDesc,
}

impl Default for D3D11DepthStencilDesc {
    fn default() -> Self {
        Self {
            depth_enable: 1,
            depth_write_mask: D3D11_DEPTH_WRITE_MASK_ALL,
            depth_func: D3D11_COMPARISON_LESS,
            stencil_enable: 0,
            stencil_read_mask: 0xFF,
            stencil_write_mask: 0xFF,
            front_face: D3D11DepthStencilOpDesc::default(),
            back_face: D3D11DepthStencilOpDesc::default(),
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct D3D11RasterizerDesc {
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

impl Default for D3D11RasterizerDesc {
    fn default() -> Self {
        Self {
            fill_mode: D3D11_FILL_SOLID,
            cull_mode: D3D11_CULL_NONE,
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
pub struct D3D11SamplerDesc {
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

impl Default for D3D11SamplerDesc {
    fn default() -> Self {
        Self {
            filter: D3D11_FILTER_MIN_MAG_MIP_POINT,
            address_u: D3D11_TEXTURE_ADDRESS_CLAMP,
            address_v: D3D11_TEXTURE_ADDRESS_CLAMP,
            address_w: D3D11_TEXTURE_ADDRESS_CLAMP,
            mip_lod_bias: 0.0,
            max_anisotropy: 1,
            comparison_func: D3D11_COMPARISON_ALWAYS,
            border_color: [0.0, 0.0, 0.0, 1.0],
            min_lod: 0.0,
            max_lod: f32::MAX,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct D3D11QueryDesc {
    pub query: u32,
    pub misc_flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct D3D11QueryDataTimestampDisjoint {
    pub frequency: u64,
    pub disjoint: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct D3D11SoDeclarationEntry {
    pub stream: u32,
    pub semantic_name: *const c_char,
    pub semantic_index: u32,
    pub start_component: u8,
    pub component_count: u8,
    pub output_slot: u8,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct D3D11QueryDataPipelineStatistics {
    pub ia_vertices: u64,
    pub ia_primitives: u64,
    pub vs_invocations: u64,
    pub gs_invocations: u64,
    pub gs_primitives: u64,
    pub c_invocations: u64,
    pub c_primitives: u64,
    pub ps_invocations: u64,
    pub hs_invocations: u64,
    pub ds_invocations: u64,
    pub cs_invocations: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct D3D11QueryDataSoStatistics {
    pub num_primitives_written: u64,
    pub primitives_storage_needed: u64,
}

const _: () = {
    assert!(size_of::<DxgiAdapterDesc1>() == 312);
    assert!(size_of::<DxgiSwapChainDesc>() == 72);
    assert!(size_of::<D3D11BufferDesc>() == 24);
    assert!(size_of::<D3D11Texture2DDesc>() == 44);
    assert!(size_of::<D3D11Texture3DDesc>() == 36);
    assert!(size_of::<D3D11SubresourceData>() == 16);
    assert!(size_of::<D3D11MappedSubresource>() == 16);
    assert!(size_of::<D3D11Viewport>() == 24);
    assert!(size_of::<D3D11Rect>() == 16);
    assert!(size_of::<D3D11Box>() == 24);
    assert!(size_of::<D3D11InputElementDesc>() == 32);
    assert!(size_of::<D3D11SrvDesc>() == 24);
    assert!(size_of::<D3D11UavDesc>() == 20);
    assert!(size_of::<D3D11RtvDesc>() == 20);
    assert!(size_of::<D3D11DsvDesc>() == 24);
    assert!(size_of::<D3D11RenderTargetBlendDesc>() == 32);
    assert!(size_of::<D3D11BlendDesc>() == 264);
    assert!(size_of::<D3D11DepthStencilOpDesc>() == 16);
    assert!(size_of::<D3D11DepthStencilDesc>() == 52);
    assert!(size_of::<D3D11RasterizerDesc>() == 40);
    assert!(size_of::<D3D11SamplerDesc>() == 52);
    assert!(size_of::<D3D11QueryDesc>() == 8);
    assert!(size_of::<D3D11QueryDataTimestampDisjoint>() == 16);
    assert!(size_of::<D3D11SoDeclarationEntry>() == 24);
    assert!(size_of::<D3D11QueryDataPipelineStatistics>() == 88);
    assert!(size_of::<D3D11QueryDataSoStatistics>() == 16);
};

// ---- Kernel32 + Export Function Pointers ----
#[link(name = "kernel32")]
extern "system" {
    fn LoadLibraryA(lp_lib_file_name: *const c_char) -> Hmodule;
    fn GetProcAddress(h_module: Hmodule, lp_proc_name: *const c_char) -> *const c_void;
    fn GetLastError() -> u32;
}

pub type FnCreateDxgiFactory1 =
    unsafe extern "system" fn(riid: *const Guid, pp_factory: *mut *mut c_void) -> Hresult;

pub type FnD3D11CreateDevice = unsafe extern "system" fn(
    p_adapter: *mut c_void,
    driver_type: u32,
    software: Hmodule,
    flags: u32,
    p_feature_levels: *const u32,
    feature_levels: u32,
    sdk_version: u32,
    pp_device: *mut *mut c_void,
    p_feature_level: *mut u32,
    pp_immediate_context: *mut *mut c_void,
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

// ---- COM Smart Pointer ----
/// RAII COM pointer calling `IUnknown::AddRef` on `Clone` and `IUnknown::Release` on `Drop`.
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

    /// Call `IUnknown::QueryInterface` (slot 0) to obtain another COM interface.
    pub fn query_interface(&self, iid: &Guid) -> Result<ComPtr, Hresult> {
        // SAFETY: `self.ptr` is a valid COM object; slot 0 is `IUnknown::QueryInterface`.
        let qi: unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> Hresult =
            unsafe { vtbl_fn(self.ptr, 0) };
        let mut out: *mut c_void = ptr::null_mut();
        // SAFETY: Valid COM pointer, IID, and output pointer.
        let hr = unsafe { qi(self.ptr, iid, &mut out) };
        if hr < 0 {
            return Err(hr);
        }
        ComPtr::new(out).ok_or(-1)
    }
}

impl Clone for ComPtr {
    fn clone(&self) -> Self {
        // SAFETY: `self.ptr` is a valid COM object; slot 1 is `IUnknown::AddRef`.
        let add_ref: unsafe extern "system" fn(*mut c_void) -> u32 =
            unsafe { vtbl_fn(self.ptr, 1) };
        // SAFETY: Calling `AddRef` on a valid COM pointer before duplicating ownership.
        unsafe {
            add_ref(self.ptr);
        }
        Self { ptr: self.ptr }
    }
}

impl Drop for ComPtr {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            // SAFETY: `self.ptr` is a valid non-null COM object; slot 2 is `IUnknown::Release`.
            let release: unsafe extern "system" fn(*mut c_void) -> u32 =
                unsafe { vtbl_fn(self.ptr, 2) };
            // SAFETY: Calling `IUnknown::Release` once on owned COM pointer during Drop.
            unsafe {
                release(self.ptr);
            }
        }
    }
}

/// Wrapper marking an owned D3D11 free-threaded / thread-confined COM object as `Send`.
/// Used strictly for moving deferred contexts, command lists, and thread-safe device child objects
/// across worker threads.
pub struct SendComPtr(pub ComPtr);

impl SendComPtr {
    #[inline]
    pub fn as_com(&self) -> &ComPtr {
        &self.0
    }
}

// SAFETY: D3D11 device child objects (views, shaders, buffers, states, command lists) are
// free-threaded; deferred contexts are exclusively owned by a single thread at a time.
unsafe impl Send for SendComPtr {}

/// Load a function pointer from a COM object's vtable at `slot`.
///
/// # Safety
/// `this` must be a valid non-null COM object pointer and `F` must match the exact
/// `unsafe extern "system" fn` ABI signature at `slot`.
#[inline]
pub unsafe fn vtbl_fn<F: Copy>(this: *mut c_void, slot: usize) -> F {
    const {
        assert!(size_of::<F>() == size_of::<*const c_void>());
    }
    // SAFETY: First pointer-sized word of any COM object is its vtable pointer.
    let vtbl = unsafe { *(this as *const *const *const c_void) };
    // SAFETY: Caller guarantees `slot` is within the interface vtable bounds.
    let func_ptr = unsafe { *vtbl.add(slot) };
    // SAFETY: Caller guarantees `F` matches the exact function pointer type.
    unsafe { transmute_copy(&func_ptr) }
}

pub fn load_dll(name_nul: &[u8]) -> Result<Hmodule, String> {
    let label = std::str::from_utf8(&name_nul[..name_nul.len().saturating_sub(1)])
        .unwrap_or("unknown.dll");
    // SAFETY: `name_nul` is a static NUL-terminated ASCII DLL name.
    let h = unsafe { LoadLibraryA(name_nul.as_ptr().cast()) };
    if h.is_null() {
        // SAFETY: `GetLastError` is always safe to call.
        let err = unsafe { GetLastError() };
        return Err(format!("LoadLibraryA({label}) failed (GetLastError={err})"));
    }
    Ok(h)
}

/// # Safety
/// `F` must match the exact `unsafe extern "system" fn` signature of `sym_nul`.
pub unsafe fn load_proc<F: Copy>(hmod: Hmodule, sym_nul: &[u8]) -> Result<F, String> {
    const {
        assert!(size_of::<F>() == size_of::<*const c_void>());
    }
    let label =
        std::str::from_utf8(&sym_nul[..sym_nul.len().saturating_sub(1)]).unwrap_or("unknown");
    // SAFETY: `hmod` is a valid HMODULE and `sym_nul` is NUL-terminated ASCII.
    let p = unsafe { GetProcAddress(hmod, sym_nul.as_ptr().cast()) };
    if p.is_null() {
        // SAFETY: `GetLastError` is always safe to call.
        let err = unsafe { GetLastError() };
        return Err(format!("GetProcAddress({label}) failed (GetLastError={err})"));
    }
    // SAFETY: Caller guarantees `F` matches the exported symbol's signature.
    Ok(unsafe { transmute_copy(&p) })
}

pub fn fmt_hr(hr: Hresult) -> String {
    format!("0x{:08X}", hr as u32)
}

pub fn feature_level_name(fl: u32) -> &'static str {
    match fl {
        D3D_FEATURE_LEVEL_11_1 => "11_1",
        D3D_FEATURE_LEVEL_11_0 => "11_0",
        D3D_FEATURE_LEVEL_10_1 => "10_1",
        D3D_FEATURE_LEVEL_10_0 => "10_0",
        _ => "other",
    }
}

fn utf16_z_to_string(buf: &[u16]) -> String {
    let len = buf.iter().position(|&c| c == 0).unwrap_or(buf.len());
    String::from_utf16_lossy(&buf[..len])
}

#[derive(Clone, Copy)]
pub struct Dx11Libs {
    pub create_dxgi_factory1: FnCreateDxgiFactory1,
    pub d3d11_create_device: FnD3D11CreateDevice,
}

impl Dx11Libs {
    pub fn load() -> Result<Self, String> {
        let dxgi = load_dll(b"dxgi.dll\0")?;
        let d3d11 = load_dll(b"d3d11.dll\0")?;
        // SAFETY: Export signatures match MinGW `dxgi.h` and `d3d11.h`.
        let create_dxgi_factory1 = unsafe { load_proc(dxgi, b"CreateDXGIFactory1\0") }?;
        // SAFETY: Export signature matches MinGW `d3d11.h`.
        let d3d11_create_device = unsafe { load_proc(d3d11, b"D3D11CreateDevice\0") }?;
        Ok(Self {
            create_dxgi_factory1,
            d3d11_create_device,
        })
    }
}

pub fn load_d3dcompiler() -> Result<FnD3DCompile, String> {
    let h = load_dll(b"d3dcompiler_47.dll\0")?;
    // SAFETY: Export signature matches MinGW `d3dcompiler.h`.
    unsafe { load_proc(h, b"D3DCompile\0") }
}

pub struct AdapterInfo {
    pub adapter: ComPtr,
    pub name: String,
    pub vendor_id: u32,
    pub device_id: u32,
    pub vram_mb: f64,
    pub adapter_count: usize,
}

pub fn create_factory_and_adapter(libs: &Dx11Libs) -> Result<(ComPtr, AdapterInfo), String> {
    let mut factory_raw: *mut c_void = ptr::null_mut();
    // SAFETY: Valid GUID and output pointer for `CreateDXGIFactory1`.
    let hr = unsafe { (libs.create_dxgi_factory1)(&IID_IDXGIFACTORY1, &mut factory_raw) };
    if hr < 0 {
        return Err(format!("CreateDXGIFactory1 failed: hr={}", fmt_hr(hr)));
    }
    let factory = ComPtr::new(factory_raw)
        .ok_or_else(|| "CreateDXGIFactory1 returned null factory".to_string())?;

    // IDXGIFactory1::EnumAdapters1 = slot 12
    // SAFETY: `factory` is an `IDXGIFactory1`.
    let enum_adapters1: unsafe extern "system" fn(*mut c_void, u32, *mut *mut c_void) -> Hresult =
        unsafe { vtbl_fn(factory.as_ptr(), 12) };

    let mut chosen: Option<AdapterInfo> = None;
    let mut fallback: Option<AdapterInfo> = None;
    let mut count = 0usize;

    for idx in 0..16u32 {
        let mut adapter_raw: *mut c_void = ptr::null_mut();
        // SAFETY: Valid COM call on `IDXGIFactory1`.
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
        count += 1;

        // IDXGIAdapter1::GetDesc1 = slot 10
        // SAFETY: `adapter` is an `IDXGIAdapter1`.
        let get_desc1: unsafe extern "system" fn(*mut c_void, *mut DxgiAdapterDesc1) -> Hresult =
            unsafe { vtbl_fn(adapter.as_ptr(), 10) };
        let mut desc = MaybeUninit::<DxgiAdapterDesc1>::zeroed();
        // SAFETY: Writing into `MaybeUninit<DxgiAdapterDesc1>`.
        let dhr = unsafe { get_desc1(adapter.as_ptr(), desc.as_mut_ptr()) };
        if dhr < 0 {
            continue;
        }
        // SAFETY: `GetDesc1` succeeded and initialized `desc`.
        let desc = unsafe { desc.assume_init() };
        let name = utf16_z_to_string(&desc.description);
        let vram_mb = (desc.dedicated_video_memory as f64) / (1024.0 * 1024.0);
        let is_sw = (desc.flags & DXGI_ADAPTER_FLAG_SOFTWARE) != 0;

        let info = AdapterInfo {
            adapter,
            name,
            vendor_id: desc.vendor_id,
            device_id: desc.device_id,
            vram_mb,
            adapter_count: 0,
        };

        if !is_sw && chosen.is_none() {
            chosen = Some(info);
        } else if fallback.is_none() {
            fallback = Some(info);
        }
    }

    let mut info = chosen
        .or(fallback)
        .ok_or_else(|| "EnumAdapters1 returned zero DXGI adapters".to_string())?;
    info.adapter_count = count;
    Ok((factory, info))
}

pub fn create_d3d11_device(
    libs: &Dx11Libs,
    adapter: Option<&ComPtr>,
) -> Result<(ComPtr, ComPtr, u32), String> {
    let levels_11_1 = [
        D3D_FEATURE_LEVEL_11_1,
        D3D_FEATURE_LEVEL_11_0,
        D3D_FEATURE_LEVEL_10_1,
        D3D_FEATURE_LEVEL_10_0,
    ];
    let levels_11_0 = [
        D3D_FEATURE_LEVEL_11_0,
        D3D_FEATURE_LEVEL_10_1,
        D3D_FEATURE_LEVEL_10_0,
    ];

    let (adapter_ptr, driver_type) = match adapter {
        Some(a) => (a.as_ptr(), D3D_DRIVER_TYPE_UNKNOWN),
        None => (ptr::null_mut(), D3D_DRIVER_TYPE_HARDWARE),
    };

    let mut last_hr = S_OK;
    for levels in [&levels_11_1[..], &levels_11_0[..]] {
        let mut dev_raw: *mut c_void = ptr::null_mut();
        let mut ctx_raw: *mut c_void = ptr::null_mut();
        let mut fl: u32 = 0;
        // SAFETY: All pointers and slice lengths are valid for `D3D11CreateDevice`.
        let hr = unsafe {
            (libs.d3d11_create_device)(
                adapter_ptr,
                driver_type,
                ptr::null_mut(),
                0,
                levels.as_ptr(),
                levels.len() as u32,
                D3D11_SDK_VERSION,
                &mut dev_raw,
                &mut fl,
                &mut ctx_raw,
            )
        };
        if hr >= 0 {
            let dev = ComPtr::new(dev_raw)
                .ok_or_else(|| "D3D11CreateDevice returned null device".to_string())?;
            let ctx = ComPtr::new(ctx_raw)
                .ok_or_else(|| "D3D11CreateDevice returned null context".to_string())?;
            return Ok((dev, ctx, fl));
        }
        last_hr = hr;
    }

    Err(format!("D3D11CreateDevice failed: hr={}", fmt_hr(last_hr)))
}

pub fn blob_bytes(blob: &ComPtr) -> &[u8] {
    // ID3D10Blob::GetBufferPointer = slot 3, GetBufferSize = slot 4
    // SAFETY: `blob` is a valid `ID3DBlob`.
    let get_ptr: unsafe extern "system" fn(*mut c_void) -> *const c_void =
        unsafe { vtbl_fn(blob.as_ptr(), 3) };
    // SAFETY: `blob` is a valid `ID3DBlob`.
    let get_size: unsafe extern "system" fn(*mut c_void) -> usize =
        unsafe { vtbl_fn(blob.as_ptr(), 4) };
    // SAFETY: Calling `ID3DBlob` methods on valid owned COM pointer.
    let p = unsafe { get_ptr(blob.as_ptr()) };
    // SAFETY: Calling `ID3DBlob` methods on valid owned COM pointer.
    let sz = unsafe { get_size(blob.as_ptr()) };
    if p.is_null() || sz == 0 {
        &[]
    } else {
        // SAFETY: Blob buffer is valid for `sz` bytes while `blob` is alive.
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
    // SAFETY: `source` slice and NUL-terminated ASCII entry/target names are valid.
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
    ComPtr::new(code_raw).ok_or_else(|| "D3DCompile returned null bytecode blob".to_string())
}

// =============================================================================
// ID3D11Device thin safe wrappers (all vtable slots verified against MinGW d3d11.h)
// =============================================================================

pub fn d3d11_create_buffer(
    dev: &ComPtr,
    desc: &D3D11BufferDesc,
    init: Option<&D3D11SubresourceData>,
) -> Result<ComPtr, String> {
    // slot 3: CreateBuffer
    let f: unsafe extern "system" fn(
        *mut c_void,
        *const D3D11BufferDesc,
        *const D3D11SubresourceData,
        *mut *mut c_void,
    ) -> Hresult = unsafe { vtbl_fn(dev.as_ptr(), 3) };
    let mut out: *mut c_void = ptr::null_mut();
    let init_ptr = init.map_or(ptr::null(), |d| d as *const D3D11SubresourceData);
    let hr = unsafe { f(dev.as_ptr(), desc, init_ptr, &mut out) };
    if hr < 0 {
        return Err(format!("CreateBuffer failed: hr={}", fmt_hr(hr)));
    }
    ComPtr::new(out).ok_or_else(|| "CreateBuffer returned null".to_string())
}

pub fn d3d11_create_texture2d(
    dev: &ComPtr,
    desc: &D3D11Texture2DDesc,
    init: Option<&[D3D11SubresourceData]>,
) -> Result<ComPtr, String> {
    // slot 5: CreateTexture2D
    let f: unsafe extern "system" fn(
        *mut c_void,
        *const D3D11Texture2DDesc,
        *const D3D11SubresourceData,
        *mut *mut c_void,
    ) -> Hresult = unsafe { vtbl_fn(dev.as_ptr(), 5) };
    let mut out: *mut c_void = ptr::null_mut();
    let init_ptr = init.map_or(ptr::null(), |s| s.as_ptr());
    let hr = unsafe { f(dev.as_ptr(), desc, init_ptr, &mut out) };
    if hr < 0 {
        return Err(format!("CreateTexture2D failed: hr={}", fmt_hr(hr)));
    }
    ComPtr::new(out).ok_or_else(|| "CreateTexture2D returned null".to_string())
}

pub fn d3d11_create_texture3d(
    dev: &ComPtr,
    desc: &D3D11Texture3DDesc,
    init: Option<&D3D11SubresourceData>,
) -> Result<ComPtr, String> {
    // slot 6: CreateTexture3D
    let f: unsafe extern "system" fn(
        *mut c_void,
        *const D3D11Texture3DDesc,
        *const D3D11SubresourceData,
        *mut *mut c_void,
    ) -> Hresult = unsafe { vtbl_fn(dev.as_ptr(), 6) };
    let mut out: *mut c_void = ptr::null_mut();
    let init_ptr = init.map_or(ptr::null(), |d| d as *const D3D11SubresourceData);
    let hr = unsafe { f(dev.as_ptr(), desc, init_ptr, &mut out) };
    if hr < 0 {
        return Err(format!("CreateTexture3D failed: hr={}", fmt_hr(hr)));
    }
    ComPtr::new(out).ok_or_else(|| "CreateTexture3D returned null".to_string())
}

pub fn d3d11_create_srv(
    dev: &ComPtr,
    resource: &ComPtr,
    desc: Option<&D3D11SrvDesc>,
) -> Result<ComPtr, String> {
    // slot 7: CreateShaderResourceView
    let f: unsafe extern "system" fn(
        *mut c_void,
        *mut c_void,
        *const D3D11SrvDesc,
        *mut *mut c_void,
    ) -> Hresult = unsafe { vtbl_fn(dev.as_ptr(), 7) };
    let mut out: *mut c_void = ptr::null_mut();
    let desc_ptr = desc.map_or(ptr::null(), |d| d as *const D3D11SrvDesc);
    let hr = unsafe { f(dev.as_ptr(), resource.as_ptr(), desc_ptr, &mut out) };
    if hr < 0 {
        return Err(format!("CreateShaderResourceView failed: hr={}", fmt_hr(hr)));
    }
    ComPtr::new(out).ok_or_else(|| "CreateShaderResourceView returned null".to_string())
}

pub fn d3d11_create_uav(
    dev: &ComPtr,
    resource: &ComPtr,
    desc: Option<&D3D11UavDesc>,
) -> Result<ComPtr, String> {
    // slot 8: CreateUnorderedAccessView
    let f: unsafe extern "system" fn(
        *mut c_void,
        *mut c_void,
        *const D3D11UavDesc,
        *mut *mut c_void,
    ) -> Hresult = unsafe { vtbl_fn(dev.as_ptr(), 8) };
    let mut out: *mut c_void = ptr::null_mut();
    let desc_ptr = desc.map_or(ptr::null(), |d| d as *const D3D11UavDesc);
    let hr = unsafe { f(dev.as_ptr(), resource.as_ptr(), desc_ptr, &mut out) };
    if hr < 0 {
        return Err(format!("CreateUnorderedAccessView failed: hr={}", fmt_hr(hr)));
    }
    ComPtr::new(out).ok_or_else(|| "CreateUnorderedAccessView returned null".to_string())
}

pub fn d3d11_create_rtv(
    dev: &ComPtr,
    resource: &ComPtr,
    desc: Option<&D3D11RtvDesc>,
) -> Result<ComPtr, String> {
    // slot 9: CreateRenderTargetView
    let f: unsafe extern "system" fn(
        *mut c_void,
        *mut c_void,
        *const D3D11RtvDesc,
        *mut *mut c_void,
    ) -> Hresult = unsafe { vtbl_fn(dev.as_ptr(), 9) };
    let mut out: *mut c_void = ptr::null_mut();
    let desc_ptr = desc.map_or(ptr::null(), |d| d as *const D3D11RtvDesc);
    let hr = unsafe { f(dev.as_ptr(), resource.as_ptr(), desc_ptr, &mut out) };
    if hr < 0 {
        return Err(format!("CreateRenderTargetView failed: hr={}", fmt_hr(hr)));
    }
    ComPtr::new(out).ok_or_else(|| "CreateRenderTargetView returned null".to_string())
}

pub fn d3d11_create_dsv(
    dev: &ComPtr,
    resource: &ComPtr,
    desc: Option<&D3D11DsvDesc>,
) -> Result<ComPtr, String> {
    // slot 10: CreateDepthStencilView
    let f: unsafe extern "system" fn(
        *mut c_void,
        *mut c_void,
        *const D3D11DsvDesc,
        *mut *mut c_void,
    ) -> Hresult = unsafe { vtbl_fn(dev.as_ptr(), 10) };
    let mut out: *mut c_void = ptr::null_mut();
    let desc_ptr = desc.map_or(ptr::null(), |d| d as *const D3D11DsvDesc);
    let hr = unsafe { f(dev.as_ptr(), resource.as_ptr(), desc_ptr, &mut out) };
    if hr < 0 {
        return Err(format!("CreateDepthStencilView failed: hr={}", fmt_hr(hr)));
    }
    ComPtr::new(out).ok_or_else(|| "CreateDepthStencilView returned null".to_string())
}

pub fn d3d11_create_input_layout(
    dev: &ComPtr,
    elems: &[D3D11InputElementDesc],
    vs_bytecode: &[u8],
) -> Result<ComPtr, String> {
    // slot 11: CreateInputLayout
    let f: unsafe extern "system" fn(
        *mut c_void,
        *const D3D11InputElementDesc,
        u32,
        *const c_void,
        usize,
        *mut *mut c_void,
    ) -> Hresult = unsafe { vtbl_fn(dev.as_ptr(), 11) };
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

pub fn d3d11_create_vs(dev: &ComPtr, bytecode: &[u8]) -> Result<ComPtr, String> {
    // slot 12: CreateVertexShader
    let f: unsafe extern "system" fn(
        *mut c_void,
        *const c_void,
        usize,
        *mut c_void,
        *mut *mut c_void,
    ) -> Hresult = unsafe { vtbl_fn(dev.as_ptr(), 12) };
    let mut out: *mut c_void = ptr::null_mut();
    let hr = unsafe {
        f(
            dev.as_ptr(),
            bytecode.as_ptr().cast(),
            bytecode.len(),
            ptr::null_mut(),
            &mut out,
        )
    };
    if hr < 0 {
        return Err(format!("CreateVertexShader failed: hr={}", fmt_hr(hr)));
    }
    ComPtr::new(out).ok_or_else(|| "CreateVertexShader returned null".to_string())
}

pub fn d3d11_create_gs(dev: &ComPtr, bytecode: &[u8]) -> Result<ComPtr, String> {
    // slot 13: CreateGeometryShader
    let f: unsafe extern "system" fn(
        *mut c_void,
        *const c_void,
        usize,
        *mut c_void,
        *mut *mut c_void,
    ) -> Hresult = unsafe { vtbl_fn(dev.as_ptr(), 13) };
    let mut out: *mut c_void = ptr::null_mut();
    let hr = unsafe {
        f(
            dev.as_ptr(),
            bytecode.as_ptr().cast(),
            bytecode.len(),
            ptr::null_mut(),
            &mut out,
        )
    };
    if hr < 0 {
        return Err(format!("CreateGeometryShader failed: hr={}", fmt_hr(hr)));
    }
    ComPtr::new(out).ok_or_else(|| "CreateGeometryShader returned null".to_string())
}

pub fn d3d11_create_gs_with_so(
    dev: &ComPtr,
    bytecode: &[u8],
    decls: &[D3D11SoDeclarationEntry],
    strides: &[u32],
    rasterized_stream: u32,
) -> Result<ComPtr, String> {
    // slot 14: CreateGeometryShaderWithStreamOutput
    let f: unsafe extern "system" fn(
        *mut c_void,
        *const c_void,
        usize,
        *const D3D11SoDeclarationEntry,
        u32,
        *const u32,
        u32,
        u32,
        *mut c_void,
        *mut *mut c_void,
    ) -> Hresult = unsafe { vtbl_fn(dev.as_ptr(), 14) };
    let mut out: *mut c_void = ptr::null_mut();
    let hr = unsafe {
        f(
            dev.as_ptr(),
            bytecode.as_ptr().cast(),
            bytecode.len(),
            decls.as_ptr(),
            decls.len() as u32,
            strides.as_ptr(),
            strides.len() as u32,
            rasterized_stream,
            ptr::null_mut(),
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

pub fn d3d11_create_ps(dev: &ComPtr, bytecode: &[u8]) -> Result<ComPtr, String> {
    // slot 15: CreatePixelShader
    let f: unsafe extern "system" fn(
        *mut c_void,
        *const c_void,
        usize,
        *mut c_void,
        *mut *mut c_void,
    ) -> Hresult = unsafe { vtbl_fn(dev.as_ptr(), 15) };
    let mut out: *mut c_void = ptr::null_mut();
    let hr = unsafe {
        f(
            dev.as_ptr(),
            bytecode.as_ptr().cast(),
            bytecode.len(),
            ptr::null_mut(),
            &mut out,
        )
    };
    if hr < 0 {
        return Err(format!("CreatePixelShader failed: hr={}", fmt_hr(hr)));
    }
    ComPtr::new(out).ok_or_else(|| "CreatePixelShader returned null".to_string())
}

pub fn d3d11_create_hs(dev: &ComPtr, bytecode: &[u8]) -> Result<ComPtr, String> {
    // slot 16: CreateHullShader
    let f: unsafe extern "system" fn(
        *mut c_void,
        *const c_void,
        usize,
        *mut c_void,
        *mut *mut c_void,
    ) -> Hresult = unsafe { vtbl_fn(dev.as_ptr(), 16) };
    let mut out: *mut c_void = ptr::null_mut();
    let hr = unsafe {
        f(
            dev.as_ptr(),
            bytecode.as_ptr().cast(),
            bytecode.len(),
            ptr::null_mut(),
            &mut out,
        )
    };
    if hr < 0 {
        return Err(format!("CreateHullShader failed: hr={}", fmt_hr(hr)));
    }
    ComPtr::new(out).ok_or_else(|| "CreateHullShader returned null".to_string())
}

pub fn d3d11_create_ds(dev: &ComPtr, bytecode: &[u8]) -> Result<ComPtr, String> {
    // slot 17: CreateDomainShader
    let f: unsafe extern "system" fn(
        *mut c_void,
        *const c_void,
        usize,
        *mut c_void,
        *mut *mut c_void,
    ) -> Hresult = unsafe { vtbl_fn(dev.as_ptr(), 17) };
    let mut out: *mut c_void = ptr::null_mut();
    let hr = unsafe {
        f(
            dev.as_ptr(),
            bytecode.as_ptr().cast(),
            bytecode.len(),
            ptr::null_mut(),
            &mut out,
        )
    };
    if hr < 0 {
        return Err(format!("CreateDomainShader failed: hr={}", fmt_hr(hr)));
    }
    ComPtr::new(out).ok_or_else(|| "CreateDomainShader returned null".to_string())
}

pub fn d3d11_create_cs(dev: &ComPtr, bytecode: &[u8]) -> Result<ComPtr, String> {
    // slot 18: CreateComputeShader
    let f: unsafe extern "system" fn(
        *mut c_void,
        *const c_void,
        usize,
        *mut c_void,
        *mut *mut c_void,
    ) -> Hresult = unsafe { vtbl_fn(dev.as_ptr(), 18) };
    let mut out: *mut c_void = ptr::null_mut();
    let hr = unsafe {
        f(
            dev.as_ptr(),
            bytecode.as_ptr().cast(),
            bytecode.len(),
            ptr::null_mut(),
            &mut out,
        )
    };
    if hr < 0 {
        return Err(format!("CreateComputeShader failed: hr={}", fmt_hr(hr)));
    }
    ComPtr::new(out).ok_or_else(|| "CreateComputeShader returned null".to_string())
}

pub fn d3d11_create_blend_state(dev: &ComPtr, desc: &D3D11BlendDesc) -> Result<ComPtr, String> {
    // slot 20: CreateBlendState
    let f: unsafe extern "system" fn(
        *mut c_void,
        *const D3D11BlendDesc,
        *mut *mut c_void,
    ) -> Hresult = unsafe { vtbl_fn(dev.as_ptr(), 20) };
    let mut out: *mut c_void = ptr::null_mut();
    let hr = unsafe { f(dev.as_ptr(), desc, &mut out) };
    if hr < 0 {
        return Err(format!("CreateBlendState failed: hr={}", fmt_hr(hr)));
    }
    ComPtr::new(out).ok_or_else(|| "CreateBlendState returned null".to_string())
}

pub fn d3d11_create_depth_stencil_state(
    dev: &ComPtr,
    desc: &D3D11DepthStencilDesc,
) -> Result<ComPtr, String> {
    // slot 21: CreateDepthStencilState
    let f: unsafe extern "system" fn(
        *mut c_void,
        *const D3D11DepthStencilDesc,
        *mut *mut c_void,
    ) -> Hresult = unsafe { vtbl_fn(dev.as_ptr(), 21) };
    let mut out: *mut c_void = ptr::null_mut();
    let hr = unsafe { f(dev.as_ptr(), desc, &mut out) };
    if hr < 0 {
        return Err(format!("CreateDepthStencilState failed: hr={}", fmt_hr(hr)));
    }
    ComPtr::new(out).ok_or_else(|| "CreateDepthStencilState returned null".to_string())
}

pub fn d3d11_create_rasterizer_state(
    dev: &ComPtr,
    desc: &D3D11RasterizerDesc,
) -> Result<ComPtr, String> {
    // slot 22: CreateRasterizerState
    let f: unsafe extern "system" fn(
        *mut c_void,
        *const D3D11RasterizerDesc,
        *mut *mut c_void,
    ) -> Hresult = unsafe { vtbl_fn(dev.as_ptr(), 22) };
    let mut out: *mut c_void = ptr::null_mut();
    let hr = unsafe { f(dev.as_ptr(), desc, &mut out) };
    if hr < 0 {
        return Err(format!("CreateRasterizerState failed: hr={}", fmt_hr(hr)));
    }
    ComPtr::new(out).ok_or_else(|| "CreateRasterizerState returned null".to_string())
}

pub fn d3d11_create_sampler_state(dev: &ComPtr, desc: &D3D11SamplerDesc) -> Result<ComPtr, String> {
    // slot 23: CreateSamplerState
    let f: unsafe extern "system" fn(
        *mut c_void,
        *const D3D11SamplerDesc,
        *mut *mut c_void,
    ) -> Hresult = unsafe { vtbl_fn(dev.as_ptr(), 23) };
    let mut out: *mut c_void = ptr::null_mut();
    let hr = unsafe { f(dev.as_ptr(), desc, &mut out) };
    if hr < 0 {
        return Err(format!("CreateSamplerState failed: hr={}", fmt_hr(hr)));
    }
    ComPtr::new(out).ok_or_else(|| "CreateSamplerState returned null".to_string())
}

pub fn d3d11_create_query(dev: &ComPtr, query_type: u32) -> Result<ComPtr, String> {
    // slot 24: CreateQuery
    let f: unsafe extern "system" fn(
        *mut c_void,
        *const D3D11QueryDesc,
        *mut *mut c_void,
    ) -> Hresult = unsafe { vtbl_fn(dev.as_ptr(), 24) };
    let desc = D3D11QueryDesc {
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

pub fn d3d11_create_predicate(dev: &ComPtr, query_type: u32) -> Result<ComPtr, String> {
    // slot 25: CreatePredicate
    let f: unsafe extern "system" fn(
        *mut c_void,
        *const D3D11QueryDesc,
        *mut *mut c_void,
    ) -> Hresult = unsafe { vtbl_fn(dev.as_ptr(), 25) };
    let desc = D3D11QueryDesc {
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

pub fn d3d11_create_deferred_context(dev: &ComPtr) -> Result<ComPtr, String> {
    // slot 27: CreateDeferredContext
    let f: unsafe extern "system" fn(*mut c_void, u32, *mut *mut c_void) -> Hresult =
        unsafe { vtbl_fn(dev.as_ptr(), 27) };
    let mut out: *mut c_void = ptr::null_mut();
    let hr = unsafe { f(dev.as_ptr(), 0, &mut out) };
    if hr < 0 {
        return Err(format!("CreateDeferredContext failed: hr={}", fmt_hr(hr)));
    }
    ComPtr::new(out).ok_or_else(|| "CreateDeferredContext returned null".to_string())
}

pub fn d3d11_check_format_support(dev: &ComPtr, format: u32) -> Result<u32, String> {
    // slot 29: CheckFormatSupport
    let f: unsafe extern "system" fn(*mut c_void, u32, *mut u32) -> Hresult =
        unsafe { vtbl_fn(dev.as_ptr(), 29) };
    let mut support = 0u32;
    let hr = unsafe { f(dev.as_ptr(), format, &mut support) };
    if hr < 0 {
        return Err(format!("CheckFormatSupport({format}) failed: hr={}", fmt_hr(hr)));
    }
    Ok(support)
}

pub fn d3d11_check_multisample_quality_levels(
    dev: &ComPtr,
    format: u32,
    sample_count: u32,
) -> Result<u32, String> {
    // slot 30: CheckMultisampleQualityLevels
    let f: unsafe extern "system" fn(*mut c_void, u32, u32, *mut u32) -> Hresult =
        unsafe { vtbl_fn(dev.as_ptr(), 30) };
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

// =============================================================================
// ID3D11DeviceContext thin safe wrappers
// =============================================================================

pub fn ctx_vs_set_cbs(ctx: &ComPtr, start_slot: u32, bufs: &[Option<&ComPtr>]) {
    // slot 7: VSSetConstantBuffers
    let f: unsafe extern "system" fn(*mut c_void, u32, u32, *const *mut c_void) =
        unsafe { vtbl_fn(ctx.as_ptr(), 7) };
    let ptrs: Vec<*mut c_void> = bufs
        .iter()
        .map(|b| b.map_or(ptr::null_mut(), ComPtr::as_ptr))
        .collect();
    unsafe { f(ctx.as_ptr(), start_slot, ptrs.len() as u32, ptrs.as_ptr()) };
}

pub fn ctx_ps_set_srvs(ctx: &ComPtr, start_slot: u32, srvs: &[Option<&ComPtr>]) {
    // slot 8: PSSetShaderResources
    let f: unsafe extern "system" fn(*mut c_void, u32, u32, *const *mut c_void) =
        unsafe { vtbl_fn(ctx.as_ptr(), 8) };
    let ptrs: Vec<*mut c_void> = srvs
        .iter()
        .map(|s| s.map_or(ptr::null_mut(), ComPtr::as_ptr))
        .collect();
    unsafe { f(ctx.as_ptr(), start_slot, ptrs.len() as u32, ptrs.as_ptr()) };
}

pub fn ctx_ps_set_shader(ctx: &ComPtr, ps: Option<&ComPtr>) {
    // slot 9: PSSetShader
    let f: unsafe extern "system" fn(*mut c_void, *mut c_void, *const *mut c_void, u32) =
        unsafe { vtbl_fn(ctx.as_ptr(), 9) };
    unsafe {
        f(
            ctx.as_ptr(),
            ps.map_or(ptr::null_mut(), ComPtr::as_ptr),
            ptr::null(),
            0,
        )
    };
}

pub fn ctx_ps_set_samplers(ctx: &ComPtr, start_slot: u32, samps: &[Option<&ComPtr>]) {
    // slot 10: PSSetSamplers
    let f: unsafe extern "system" fn(*mut c_void, u32, u32, *const *mut c_void) =
        unsafe { vtbl_fn(ctx.as_ptr(), 10) };
    let ptrs: Vec<*mut c_void> = samps
        .iter()
        .map(|s| s.map_or(ptr::null_mut(), ComPtr::as_ptr))
        .collect();
    unsafe { f(ctx.as_ptr(), start_slot, ptrs.len() as u32, ptrs.as_ptr()) };
}

pub fn ctx_vs_set_shader(ctx: &ComPtr, vs: Option<&ComPtr>) {
    // slot 11: VSSetShader
    let f: unsafe extern "system" fn(*mut c_void, *mut c_void, *const *mut c_void, u32) =
        unsafe { vtbl_fn(ctx.as_ptr(), 11) };
    unsafe {
        f(
            ctx.as_ptr(),
            vs.map_or(ptr::null_mut(), ComPtr::as_ptr),
            ptr::null(),
            0,
        )
    };
}

pub fn ctx_draw_indexed(
    ctx: &ComPtr,
    index_count: u32,
    start_index: u32,
    base_vertex: i32,
) {
    // slot 12: DrawIndexed
    let f: unsafe extern "system" fn(*mut c_void, u32, u32, i32) =
        unsafe { vtbl_fn(ctx.as_ptr(), 12) };
    unsafe { f(ctx.as_ptr(), index_count, start_index, base_vertex) };
}

pub fn ctx_draw(ctx: &ComPtr, vertex_count: u32, start_vertex: u32) {
    // slot 13: Draw
    let f: unsafe extern "system" fn(*mut c_void, u32, u32) =
        unsafe { vtbl_fn(ctx.as_ptr(), 13) };
    unsafe { f(ctx.as_ptr(), vertex_count, start_vertex) };
}

pub fn ctx_map(
    ctx: &ComPtr,
    res: &ComPtr,
    subresource: u32,
    map_type: u32,
) -> Result<D3D11MappedSubresource, String> {
    // slot 14: Map
    let f: unsafe extern "system" fn(
        *mut c_void,
        *mut c_void,
        u32,
        u32,
        u32,
        *mut D3D11MappedSubresource,
    ) -> Hresult = unsafe { vtbl_fn(ctx.as_ptr(), 14) };
    let mut mapped = D3D11MappedSubresource {
        p_data: ptr::null_mut(),
        row_pitch: 0,
        depth_pitch: 0,
    };
    let hr = unsafe { f(ctx.as_ptr(), res.as_ptr(), subresource, map_type, 0, &mut mapped) };
    if hr < 0 {
        return Err(format!("ID3D11DeviceContext::Map failed: hr={}", fmt_hr(hr)));
    }
    if mapped.p_data.is_null() {
        return Err("ID3D11DeviceContext::Map returned null pData".to_string());
    }
    Ok(mapped)
}

pub fn ctx_unmap(ctx: &ComPtr, res: &ComPtr, subresource: u32) {
    // slot 15: Unmap
    let f: unsafe extern "system" fn(*mut c_void, *mut c_void, u32) =
        unsafe { vtbl_fn(ctx.as_ptr(), 15) };
    unsafe { f(ctx.as_ptr(), res.as_ptr(), subresource) };
}

pub fn ctx_ps_set_cbs(ctx: &ComPtr, start_slot: u32, bufs: &[Option<&ComPtr>]) {
    // slot 16: PSSetConstantBuffers
    let f: unsafe extern "system" fn(*mut c_void, u32, u32, *const *mut c_void) =
        unsafe { vtbl_fn(ctx.as_ptr(), 16) };
    let ptrs: Vec<*mut c_void> = bufs
        .iter()
        .map(|b| b.map_or(ptr::null_mut(), ComPtr::as_ptr))
        .collect();
    unsafe { f(ctx.as_ptr(), start_slot, ptrs.len() as u32, ptrs.as_ptr()) };
}

pub fn ctx_ia_set_input_layout(ctx: &ComPtr, layout: Option<&ComPtr>) {
    // slot 17: IASetInputLayout
    let f: unsafe extern "system" fn(*mut c_void, *mut c_void) =
        unsafe { vtbl_fn(ctx.as_ptr(), 17) };
    unsafe { f(ctx.as_ptr(), layout.map_or(ptr::null_mut(), ComPtr::as_ptr)) };
}

pub fn ctx_ia_set_vbs(
    ctx: &ComPtr,
    start_slot: u32,
    vbs: &[Option<&ComPtr>],
    strides: &[u32],
    offsets: &[u32],
) {
    // slot 18: IASetVertexBuffers
    let f: unsafe extern "system" fn(
        *mut c_void,
        u32,
        u32,
        *const *mut c_void,
        *const u32,
        *const u32,
    ) = unsafe { vtbl_fn(ctx.as_ptr(), 18) };
    let ptrs: Vec<*mut c_void> = vbs
        .iter()
        .map(|b| b.map_or(ptr::null_mut(), ComPtr::as_ptr))
        .collect();
    unsafe {
        f(
            ctx.as_ptr(),
            start_slot,
            ptrs.len() as u32,
            ptrs.as_ptr(),
            strides.as_ptr(),
            offsets.as_ptr(),
        )
    };
}

pub fn ctx_ia_set_ib(ctx: &ComPtr, ib: Option<&ComPtr>, format: u32, offset: u32) {
    // slot 19: IASetIndexBuffer
    let f: unsafe extern "system" fn(*mut c_void, *mut c_void, u32, u32) =
        unsafe { vtbl_fn(ctx.as_ptr(), 19) };
    unsafe {
        f(
            ctx.as_ptr(),
            ib.map_or(ptr::null_mut(), ComPtr::as_ptr),
            format,
            offset,
        )
    };
}

pub fn ctx_draw_indexed_instanced(
    ctx: &ComPtr,
    index_count_per_inst: u32,
    instance_count: u32,
    start_index: u32,
    base_vertex: i32,
    start_instance: u32,
) {
    // slot 20: DrawIndexedInstanced
    let f: unsafe extern "system" fn(*mut c_void, u32, u32, u32, i32, u32) =
        unsafe { vtbl_fn(ctx.as_ptr(), 20) };
    unsafe {
        f(
            ctx.as_ptr(),
            index_count_per_inst,
            instance_count,
            start_index,
            base_vertex,
            start_instance,
        )
    };
}

pub fn ctx_draw_instanced(
    ctx: &ComPtr,
    vertex_count_per_inst: u32,
    instance_count: u32,
    start_vertex: u32,
    start_instance: u32,
) {
    // slot 21: DrawInstanced
    let f: unsafe extern "system" fn(*mut c_void, u32, u32, u32, u32) =
        unsafe { vtbl_fn(ctx.as_ptr(), 21) };
    unsafe {
        f(
            ctx.as_ptr(),
            vertex_count_per_inst,
            instance_count,
            start_vertex,
            start_instance,
        )
    };
}

pub fn ctx_gs_set_shader(ctx: &ComPtr, gs: Option<&ComPtr>) {
    // slot 23: GSSetShader
    let f: unsafe extern "system" fn(*mut c_void, *mut c_void, *const *mut c_void, u32) =
        unsafe { vtbl_fn(ctx.as_ptr(), 23) };
    unsafe {
        f(
            ctx.as_ptr(),
            gs.map_or(ptr::null_mut(), ComPtr::as_ptr),
            ptr::null(),
            0,
        )
    };
}

pub fn ctx_ia_set_topology(ctx: &ComPtr, topology: u32) {
    // slot 24: IASetPrimitiveTopology
    let f: unsafe extern "system" fn(*mut c_void, u32) = unsafe { vtbl_fn(ctx.as_ptr(), 24) };
    unsafe { f(ctx.as_ptr(), topology) };
}

pub fn ctx_vs_set_srvs(ctx: &ComPtr, start_slot: u32, srvs: &[Option<&ComPtr>]) {
    // slot 25: VSSetShaderResources
    let f: unsafe extern "system" fn(*mut c_void, u32, u32, *const *mut c_void) =
        unsafe { vtbl_fn(ctx.as_ptr(), 25) };
    let ptrs: Vec<*mut c_void> = srvs
        .iter()
        .map(|s| s.map_or(ptr::null_mut(), ComPtr::as_ptr))
        .collect();
    unsafe { f(ctx.as_ptr(), start_slot, ptrs.len() as u32, ptrs.as_ptr()) };
}

pub fn ctx_begin(ctx: &ComPtr, query: &ComPtr) {
    // slot 27: Begin
    let f: unsafe extern "system" fn(*mut c_void, *mut c_void) =
        unsafe { vtbl_fn(ctx.as_ptr(), 27) };
    unsafe { f(ctx.as_ptr(), query.as_ptr()) };
}

pub fn ctx_end(ctx: &ComPtr, query: &ComPtr) {
    // slot 28: End
    let f: unsafe extern "system" fn(*mut c_void, *mut c_void) =
        unsafe { vtbl_fn(ctx.as_ptr(), 28) };
    unsafe { f(ctx.as_ptr(), query.as_ptr()) };
}

pub fn ctx_get_data_raw(
    ctx: &ComPtr,
    query: &ComPtr,
    data: *mut c_void,
    data_size: u32,
    flags: u32,
) -> Hresult {
    // slot 29: GetData
    let f: unsafe extern "system" fn(*mut c_void, *mut c_void, *mut c_void, u32, u32) -> Hresult =
        unsafe { vtbl_fn(ctx.as_ptr(), 29) };
    unsafe { f(ctx.as_ptr(), query.as_ptr(), data, data_size, flags) }
}

pub fn ctx_set_predication(ctx: &ComPtr, pred: Option<&ComPtr>, pred_value: bool) {
    // slot 30: SetPredication
    let f: unsafe extern "system" fn(*mut c_void, *mut c_void, i32) =
        unsafe { vtbl_fn(ctx.as_ptr(), 30) };
    unsafe {
        f(
            ctx.as_ptr(),
            pred.map_or(ptr::null_mut(), ComPtr::as_ptr),
            i32::from(pred_value),
        )
    };
}

pub fn ctx_om_set_rtvs(ctx: &ComPtr, rtvs: &[&ComPtr], dsv: Option<&ComPtr>) {
    // slot 33: OMSetRenderTargets
    let f: unsafe extern "system" fn(*mut c_void, u32, *const *mut c_void, *mut c_void) =
        unsafe { vtbl_fn(ctx.as_ptr(), 33) };
    let dsv_ptr = dsv.map_or(ptr::null_mut(), ComPtr::as_ptr);
    if rtvs.is_empty() {
        unsafe { f(ctx.as_ptr(), 0, ptr::null(), dsv_ptr) };
    } else {
        let ptrs: Vec<*mut c_void> = rtvs.iter().map(|r| r.as_ptr()).collect();
        unsafe { f(ctx.as_ptr(), ptrs.len() as u32, ptrs.as_ptr(), dsv_ptr) };
    }
}

pub fn ctx_om_set_rtvs_and_uavs(
    ctx: &ComPtr,
    rtvs: &[&ComPtr],
    dsv: Option<&ComPtr>,
    uav_start_slot: u32,
    uavs: &[Option<&ComPtr>],
    initial_counts: Option<&[u32]>,
) {
    // slot 34: OMSetRenderTargetsAndUnorderedAccessViews
    let f: unsafe extern "system" fn(
        *mut c_void,
        u32,
        *const *mut c_void,
        *mut c_void,
        u32,
        u32,
        *const *mut c_void,
        *const u32,
    ) = unsafe { vtbl_fn(ctx.as_ptr(), 34) };
    let rtv_ptrs: Vec<*mut c_void> = rtvs.iter().map(|r| r.as_ptr()).collect();
    let rtv_ptr = if rtv_ptrs.is_empty() {
        ptr::null()
    } else {
        rtv_ptrs.as_ptr()
    };
    let uav_ptrs: Vec<*mut c_void> = uavs
        .iter()
        .map(|u| u.map_or(ptr::null_mut(), ComPtr::as_ptr))
        .collect();
    let uav_ptr = if uav_ptrs.is_empty() {
        ptr::null()
    } else {
        uav_ptrs.as_ptr()
    };
    let counts_ptr = initial_counts.map_or(ptr::null(), |c| c.as_ptr());
    unsafe {
        f(
            ctx.as_ptr(),
            rtv_ptrs.len() as u32,
            rtv_ptr,
            dsv.map_or(ptr::null_mut(), ComPtr::as_ptr),
            uav_start_slot,
            uav_ptrs.len() as u32,
            uav_ptr,
            counts_ptr,
        )
    };
}

pub fn ctx_om_set_blend_state(
    ctx: &ComPtr,
    state: Option<&ComPtr>,
    blend_factor: &[f32; 4],
    sample_mask: u32,
) {
    // slot 35: OMSetBlendState
    let f: unsafe extern "system" fn(*mut c_void, *mut c_void, *const f32, u32) =
        unsafe { vtbl_fn(ctx.as_ptr(), 35) };
    unsafe {
        f(
            ctx.as_ptr(),
            state.map_or(ptr::null_mut(), ComPtr::as_ptr),
            blend_factor.as_ptr(),
            sample_mask,
        )
    };
}

pub fn ctx_om_set_depth_stencil_state(ctx: &ComPtr, state: Option<&ComPtr>, stencil_ref: u32) {
    // slot 36: OMSetDepthStencilState
    let f: unsafe extern "system" fn(*mut c_void, *mut c_void, u32) =
        unsafe { vtbl_fn(ctx.as_ptr(), 36) };
    unsafe {
        f(
            ctx.as_ptr(),
            state.map_or(ptr::null_mut(), ComPtr::as_ptr),
            stencil_ref,
        )
    };
}

pub fn ctx_so_set_targets(ctx: &ComPtr, targets: &[Option<&ComPtr>], offsets: &[u32]) {
    // slot 37: SOSetTargets
    let f: unsafe extern "system" fn(*mut c_void, u32, *const *mut c_void, *const u32) =
        unsafe { vtbl_fn(ctx.as_ptr(), 37) };
    if targets.is_empty() {
        unsafe { f(ctx.as_ptr(), 0, ptr::null(), ptr::null()) };
    } else {
        let ptrs: Vec<*mut c_void> = targets
            .iter()
            .map(|t| t.map_or(ptr::null_mut(), ComPtr::as_ptr))
            .collect();
        unsafe { f(ctx.as_ptr(), ptrs.len() as u32, ptrs.as_ptr(), offsets.as_ptr()) };
    }
}

pub fn ctx_draw_auto(ctx: &ComPtr) {
    // slot 38: DrawAuto
    let f: unsafe extern "system" fn(*mut c_void) = unsafe { vtbl_fn(ctx.as_ptr(), 38) };
    unsafe { f(ctx.as_ptr()) };
}

pub fn ctx_draw_indexed_instanced_indirect(
    ctx: &ComPtr,
    args_buf: &ComPtr,
    aligned_byte_offset: u32,
) {
    // slot 39: DrawIndexedInstancedIndirect
    let f: unsafe extern "system" fn(*mut c_void, *mut c_void, u32) =
        unsafe { vtbl_fn(ctx.as_ptr(), 39) };
    unsafe { f(ctx.as_ptr(), args_buf.as_ptr(), aligned_byte_offset) };
}

pub fn ctx_draw_instanced_indirect(ctx: &ComPtr, args_buf: &ComPtr, aligned_byte_offset: u32) {
    // slot 40: DrawInstancedIndirect
    let f: unsafe extern "system" fn(*mut c_void, *mut c_void, u32) =
        unsafe { vtbl_fn(ctx.as_ptr(), 40) };
    unsafe { f(ctx.as_ptr(), args_buf.as_ptr(), aligned_byte_offset) };
}

pub fn ctx_dispatch(ctx: &ComPtr, gx: u32, gy: u32, gz: u32) {
    // slot 41: Dispatch
    let f: unsafe extern "system" fn(*mut c_void, u32, u32, u32) =
        unsafe { vtbl_fn(ctx.as_ptr(), 41) };
    unsafe { f(ctx.as_ptr(), gx, gy, gz) };
}

pub fn ctx_dispatch_indirect(ctx: &ComPtr, args_buf: &ComPtr, aligned_byte_offset: u32) {
    // slot 42: DispatchIndirect
    let f: unsafe extern "system" fn(*mut c_void, *mut c_void, u32) =
        unsafe { vtbl_fn(ctx.as_ptr(), 42) };
    unsafe { f(ctx.as_ptr(), args_buf.as_ptr(), aligned_byte_offset) };
}

pub fn ctx_rs_set_state(ctx: &ComPtr, state: Option<&ComPtr>) {
    // slot 43: RSSetState
    let f: unsafe extern "system" fn(*mut c_void, *mut c_void) =
        unsafe { vtbl_fn(ctx.as_ptr(), 43) };
    unsafe { f(ctx.as_ptr(), state.map_or(ptr::null_mut(), ComPtr::as_ptr)) };
}

pub fn ctx_rs_set_viewport(ctx: &ComPtr, vp: &D3D11Viewport) {
    // slot 44: RSSetViewports
    let f: unsafe extern "system" fn(*mut c_void, u32, *const D3D11Viewport) =
        unsafe { vtbl_fn(ctx.as_ptr(), 44) };
    unsafe { f(ctx.as_ptr(), 1, vp) };
}

pub fn ctx_rs_set_viewports(ctx: &ComPtr, vps: &[D3D11Viewport]) {
    // slot 44: RSSetViewports
    let f: unsafe extern "system" fn(*mut c_void, u32, *const D3D11Viewport) =
        unsafe { vtbl_fn(ctx.as_ptr(), 44) };
    unsafe { f(ctx.as_ptr(), vps.len() as u32, vps.as_ptr()) };
}

pub fn ctx_rs_set_scissor_rects(ctx: &ComPtr, rects: &[D3D11Rect]) {
    // slot 45: RSSetScissorRects
    let f: unsafe extern "system" fn(*mut c_void, u32, *const D3D11Rect) =
        unsafe { vtbl_fn(ctx.as_ptr(), 45) };
    unsafe { f(ctx.as_ptr(), rects.len() as u32, rects.as_ptr()) };
}

#[allow(clippy::too_many_arguments)]
pub fn ctx_copy_subresource_region(
    ctx: &ComPtr,
    dst: &ComPtr,
    dst_subresource: u32,
    dst_x: u32,
    dst_y: u32,
    dst_z: u32,
    src: &ComPtr,
    src_subresource: u32,
    src_box: Option<&D3D11Box>,
) {
    // slot 46: CopySubresourceRegion
    let f: unsafe extern "system" fn(
        *mut c_void,
        *mut c_void,
        u32,
        u32,
        u32,
        u32,
        *mut c_void,
        u32,
        *const D3D11Box,
    ) = unsafe { vtbl_fn(ctx.as_ptr(), 46) };
    let box_ptr = src_box.map_or(ptr::null(), |b| b as *const D3D11Box);
    unsafe {
        f(
            ctx.as_ptr(),
            dst.as_ptr(),
            dst_subresource,
            dst_x,
            dst_y,
            dst_z,
            src.as_ptr(),
            src_subresource,
            box_ptr,
        )
    };
}

pub fn ctx_copy_resource(ctx: &ComPtr, dst: &ComPtr, src: &ComPtr) {
    // slot 47: CopyResource
    let f: unsafe extern "system" fn(*mut c_void, *mut c_void, *mut c_void) =
        unsafe { vtbl_fn(ctx.as_ptr(), 47) };
    unsafe { f(ctx.as_ptr(), dst.as_ptr(), src.as_ptr()) };
}

pub fn ctx_update_subresource(
    ctx: &ComPtr,
    dst: &ComPtr,
    dst_subresource: u32,
    dst_box: Option<&D3D11Box>,
    src_data: *const c_void,
    src_row_pitch: u32,
    src_depth_pitch: u32,
) {
    // slot 48: UpdateSubresource
    let f: unsafe extern "system" fn(
        *mut c_void,
        *mut c_void,
        u32,
        *const D3D11Box,
        *const c_void,
        u32,
        u32,
    ) = unsafe { vtbl_fn(ctx.as_ptr(), 48) };
    let box_ptr = dst_box.map_or(ptr::null(), |b| b as *const D3D11Box);
    unsafe {
        f(
            ctx.as_ptr(),
            dst.as_ptr(),
            dst_subresource,
            box_ptr,
            src_data,
            src_row_pitch,
            src_depth_pitch,
        )
    };
}

pub fn ctx_copy_structure_count(
    ctx: &ComPtr,
    dst_buf: &ComPtr,
    dst_aligned_byte_offset: u32,
    src_uav: &ComPtr,
) {
    // slot 49: CopyStructureCount
    let f: unsafe extern "system" fn(*mut c_void, *mut c_void, u32, *mut c_void) =
        unsafe { vtbl_fn(ctx.as_ptr(), 49) };
    unsafe {
        f(
            ctx.as_ptr(),
            dst_buf.as_ptr(),
            dst_aligned_byte_offset,
            src_uav.as_ptr(),
        )
    };
}

pub fn ctx_clear_rtv(ctx: &ComPtr, rtv: &ComPtr, color: &[f32; 4]) {
    // slot 50: ClearRenderTargetView
    let f: unsafe extern "system" fn(*mut c_void, *mut c_void, *const f32) =
        unsafe { vtbl_fn(ctx.as_ptr(), 50) };
    unsafe { f(ctx.as_ptr(), rtv.as_ptr(), color.as_ptr()) };
}

pub fn ctx_clear_uav_uint(ctx: &ComPtr, uav: &ComPtr, values: &[u32; 4]) {
    // slot 51: ClearUnorderedAccessViewUint
    let f: unsafe extern "system" fn(*mut c_void, *mut c_void, *const u32) =
        unsafe { vtbl_fn(ctx.as_ptr(), 51) };
    unsafe { f(ctx.as_ptr(), uav.as_ptr(), values.as_ptr()) };
}

pub fn ctx_clear_uav_float(ctx: &ComPtr, uav: &ComPtr, values: &[f32; 4]) {
    // slot 52: ClearUnorderedAccessViewFloat
    let f: unsafe extern "system" fn(*mut c_void, *mut c_void, *const f32) =
        unsafe { vtbl_fn(ctx.as_ptr(), 52) };
    unsafe { f(ctx.as_ptr(), uav.as_ptr(), values.as_ptr()) };
}

pub fn ctx_clear_dsv(ctx: &ComPtr, dsv: &ComPtr, flags: u32, depth: f32, stencil: u8) {
    // slot 53: ClearDepthStencilView
    let f: unsafe extern "system" fn(*mut c_void, *mut c_void, u32, f32, u8) =
        unsafe { vtbl_fn(ctx.as_ptr(), 53) };
    unsafe { f(ctx.as_ptr(), dsv.as_ptr(), flags, depth, stencil) };
}

pub fn ctx_generate_mips(ctx: &ComPtr, srv: &ComPtr) {
    // slot 54: GenerateMips
    let f: unsafe extern "system" fn(*mut c_void, *mut c_void) =
        unsafe { vtbl_fn(ctx.as_ptr(), 54) };
    unsafe { f(ctx.as_ptr(), srv.as_ptr()) };
}

pub fn ctx_resolve_subresource(
    ctx: &ComPtr,
    dst: &ComPtr,
    dst_sub: u32,
    src: &ComPtr,
    src_sub: u32,
    format: u32,
) {
    // slot 57: ResolveSubresource
    let f: unsafe extern "system" fn(*mut c_void, *mut c_void, u32, *mut c_void, u32, u32) =
        unsafe { vtbl_fn(ctx.as_ptr(), 57) };
    unsafe {
        f(
            ctx.as_ptr(),
            dst.as_ptr(),
            dst_sub,
            src.as_ptr(),
            src_sub,
            format,
        )
    };
}

pub fn ctx_execute_command_list(ctx: &ComPtr, cmd_list: &ComPtr, restore_context_state: bool) {
    // slot 58: ExecuteCommandList
    let f: unsafe extern "system" fn(*mut c_void, *mut c_void, i32) =
        unsafe { vtbl_fn(ctx.as_ptr(), 58) };
    unsafe {
        f(
            ctx.as_ptr(),
            cmd_list.as_ptr(),
            i32::from(restore_context_state),
        )
    };
}

pub fn ctx_hs_set_shader(ctx: &ComPtr, hs: Option<&ComPtr>) {
    // slot 60: HSSetShader
    let f: unsafe extern "system" fn(*mut c_void, *mut c_void, *const *mut c_void, u32) =
        unsafe { vtbl_fn(ctx.as_ptr(), 60) };
    unsafe {
        f(
            ctx.as_ptr(),
            hs.map_or(ptr::null_mut(), ComPtr::as_ptr),
            ptr::null(),
            0,
        )
    };
}

pub fn ctx_ds_set_srvs(ctx: &ComPtr, start_slot: u32, srvs: &[Option<&ComPtr>]) {
    // slot 63: DSSetShaderResources
    let f: unsafe extern "system" fn(*mut c_void, u32, u32, *const *mut c_void) =
        unsafe { vtbl_fn(ctx.as_ptr(), 63) };
    let ptrs: Vec<*mut c_void> = srvs
        .iter()
        .map(|s| s.map_or(ptr::null_mut(), ComPtr::as_ptr))
        .collect();
    unsafe { f(ctx.as_ptr(), start_slot, ptrs.len() as u32, ptrs.as_ptr()) };
}

pub fn ctx_ds_set_shader(ctx: &ComPtr, ds: Option<&ComPtr>) {
    // slot 64: DSSetShader
    let f: unsafe extern "system" fn(*mut c_void, *mut c_void, *const *mut c_void, u32) =
        unsafe { vtbl_fn(ctx.as_ptr(), 64) };
    unsafe {
        f(
            ctx.as_ptr(),
            ds.map_or(ptr::null_mut(), ComPtr::as_ptr),
            ptr::null(),
            0,
        )
    };
}

pub fn ctx_ds_set_samplers(ctx: &ComPtr, start_slot: u32, samps: &[Option<&ComPtr>]) {
    // slot 65: DSSetSamplers
    let f: unsafe extern "system" fn(*mut c_void, u32, u32, *const *mut c_void) =
        unsafe { vtbl_fn(ctx.as_ptr(), 65) };
    let ptrs: Vec<*mut c_void> = samps
        .iter()
        .map(|s| s.map_or(ptr::null_mut(), ComPtr::as_ptr))
        .collect();
    unsafe { f(ctx.as_ptr(), start_slot, ptrs.len() as u32, ptrs.as_ptr()) };
}

pub fn ctx_cs_set_srvs(ctx: &ComPtr, start_slot: u32, srvs: &[Option<&ComPtr>]) {
    // slot 67: CSSetShaderResources
    let f: unsafe extern "system" fn(*mut c_void, u32, u32, *const *mut c_void) =
        unsafe { vtbl_fn(ctx.as_ptr(), 67) };
    let ptrs: Vec<*mut c_void> = srvs
        .iter()
        .map(|s| s.map_or(ptr::null_mut(), ComPtr::as_ptr))
        .collect();
    unsafe { f(ctx.as_ptr(), start_slot, ptrs.len() as u32, ptrs.as_ptr()) };
}

pub fn ctx_cs_set_uavs(
    ctx: &ComPtr,
    start_slot: u32,
    uavs: &[Option<&ComPtr>],
    initial_counts: Option<&[u32]>,
) {
    // slot 68: CSSetUnorderedAccessViews
    let f: unsafe extern "system" fn(*mut c_void, u32, u32, *const *mut c_void, *const u32) =
        unsafe { vtbl_fn(ctx.as_ptr(), 68) };
    let ptrs: Vec<*mut c_void> = uavs
        .iter()
        .map(|u| u.map_or(ptr::null_mut(), ComPtr::as_ptr))
        .collect();
    let counts_ptr = initial_counts.map_or(ptr::null(), |c| c.as_ptr());
    unsafe {
        f(
            ctx.as_ptr(),
            start_slot,
            ptrs.len() as u32,
            ptrs.as_ptr(),
            counts_ptr,
        )
    };
}

pub fn ctx_cs_set_shader(ctx: &ComPtr, cs: Option<&ComPtr>) {
    // slot 69: CSSetShader
    let f: unsafe extern "system" fn(*mut c_void, *mut c_void, *const *mut c_void, u32) =
        unsafe { vtbl_fn(ctx.as_ptr(), 69) };
    unsafe {
        f(
            ctx.as_ptr(),
            cs.map_or(ptr::null_mut(), ComPtr::as_ptr),
            ptr::null(),
            0,
        )
    };
}

pub fn ctx_cs_set_cbs(ctx: &ComPtr, start_slot: u32, bufs: &[Option<&ComPtr>]) {
    // slot 71: CSSetConstantBuffers
    let f: unsafe extern "system" fn(*mut c_void, u32, u32, *const *mut c_void) =
        unsafe { vtbl_fn(ctx.as_ptr(), 71) };
    let ptrs: Vec<*mut c_void> = bufs
        .iter()
        .map(|b| b.map_or(ptr::null_mut(), ComPtr::as_ptr))
        .collect();
    unsafe { f(ctx.as_ptr(), start_slot, ptrs.len() as u32, ptrs.as_ptr()) };
}

pub fn ctx_clear_state(ctx: &ComPtr) {
    // slot 110: ClearState
    let f: unsafe extern "system" fn(*mut c_void) = unsafe { vtbl_fn(ctx.as_ptr(), 110) };
    unsafe { f(ctx.as_ptr()) };
}

pub fn ctx_flush(ctx: &ComPtr) {
    // slot 111: Flush
    let f: unsafe extern "system" fn(*mut c_void) = unsafe { vtbl_fn(ctx.as_ptr(), 111) };
    unsafe { f(ctx.as_ptr()) };
}

pub fn ctx_finish_command_list(
    ctx: &ComPtr,
    restore_deferred_state: bool,
) -> Result<ComPtr, String> {
    // slot 114: FinishCommandList
    let f: unsafe extern "system" fn(*mut c_void, i32, *mut *mut c_void) -> Hresult =
        unsafe { vtbl_fn(ctx.as_ptr(), 114) };
    let mut out: *mut c_void = ptr::null_mut();
    let hr = unsafe { f(ctx.as_ptr(), i32::from(restore_deferred_state), &mut out) };
    if hr < 0 {
        return Err(format!("FinishCommandList failed: hr={}", fmt_hr(hr)));
    }
    ComPtr::new(out).ok_or_else(|| "FinishCommandList returned null".to_string())
}

// =============================================================================
// ID3D11DeviceContext1 wrappers (verified against MinGW d3d11_1.h)
// =============================================================================

pub fn ctx1_vs_set_cbs1(
    ctx1: &ComPtr,
    start_slot: u32,
    bufs: &[Option<&ComPtr>],
    first_constants: &[u32],
    num_constants: &[u32],
) {
    // slot 119: VSSetConstantBuffers1
    let f: unsafe extern "system" fn(
        *mut c_void,
        u32,
        u32,
        *const *mut c_void,
        *const u32,
        *const u32,
    ) = unsafe { vtbl_fn(ctx1.as_ptr(), 119) };
    let ptrs: Vec<*mut c_void> = bufs
        .iter()
        .map(|b| b.map_or(ptr::null_mut(), ComPtr::as_ptr))
        .collect();
    unsafe {
        f(
            ctx1.as_ptr(),
            start_slot,
            ptrs.len() as u32,
            ptrs.as_ptr(),
            first_constants.as_ptr(),
            num_constants.as_ptr(),
        )
    };
}

pub fn ctx1_ps_set_cbs1(
    ctx1: &ComPtr,
    start_slot: u32,
    bufs: &[Option<&ComPtr>],
    first_constants: &[u32],
    num_constants: &[u32],
) {
    // slot 123: PSSetConstantBuffers1
    let f: unsafe extern "system" fn(
        *mut c_void,
        u32,
        u32,
        *const *mut c_void,
        *const u32,
        *const u32,
    ) = unsafe { vtbl_fn(ctx1.as_ptr(), 123) };
    let ptrs: Vec<*mut c_void> = bufs
        .iter()
        .map(|b| b.map_or(ptr::null_mut(), ComPtr::as_ptr))
        .collect();
    unsafe {
        f(
            ctx1.as_ptr(),
            start_slot,
            ptrs.len() as u32,
            ptrs.as_ptr(),
            first_constants.as_ptr(),
            num_constants.as_ptr(),
        )
    };
}

// =============================================================================
// Shared Fixture (created ONCE per `run_tests` for high-speed execution)
// =============================================================================

pub struct Dx11Fixture {
    pub libs: Dx11Libs,
    pub d3d_compile: FnD3DCompile,
    pub factory: ComPtr,
    pub info: AdapterInfo,
    pub dev: ComPtr,
    pub ctx: ComPtr,
    pub feature_level: u32,
    pub rs_cull_none: ComPtr,
    blobs: HashMap<(&'static str, &'static str), ComPtr>,
    vs_cache: HashMap<&'static str, ComPtr>,
    ps_cache: HashMap<&'static str, ComPtr>,
    gs_cache: HashMap<&'static str, ComPtr>,
    hs_cache: HashMap<&'static str, ComPtr>,
    ds_cache: HashMap<&'static str, ComPtr>,
    cs_cache: HashMap<&'static str, ComPtr>,
}

impl Dx11Fixture {
    pub fn new() -> Result<Self, String> {
        let libs = Dx11Libs::load()?;
        let d3d_compile = load_d3dcompiler()?;
        let (factory, info) = create_factory_and_adapter(&libs)?;
        let (dev, ctx, feature_level) = create_d3d11_device(&libs, Some(&info.adapter))?;
        let rs_cull_none = d3d11_create_rasterizer_state(&dev, &D3D11RasterizerDesc::default())?;
        Ok(Self {
            libs,
            d3d_compile,
            factory,
            info,
            dev,
            ctx,
            feature_level,
            rs_cull_none,
            blobs: HashMap::new(),
            vs_cache: HashMap::new(),
            ps_cache: HashMap::new(),
            gs_cache: HashMap::new(),
            hs_cache: HashMap::new(),
            ds_cache: HashMap::new(),
            cs_cache: HashMap::new(),
        })
    }

    pub fn reset_state(&self) {
        ctx_clear_state(&self.ctx);
    }

    pub fn get_blob(
        &mut self,
        key: &'static str,
        target: &'static str,
        source: &str,
        entry_nul: &[u8],
        target_nul: &[u8],
    ) -> Result<ComPtr, String> {
        if let Some(b) = self.blobs.get(&(key, target)) {
            return Ok(b.clone());
        }
        let blob = compile_hlsl(self.d3d_compile, source, entry_nul, target_nul)?;
        self.blobs.insert((key, target), blob.clone());
        Ok(blob)
    }

    pub fn get_vs(
        &mut self,
        key: &'static str,
        source: &str,
        entry_nul: &[u8],
    ) -> Result<ComPtr, String> {
        if let Some(s) = self.vs_cache.get(key) {
            return Ok(s.clone());
        }
        let blob = self.get_blob(key, "vs_5_0", source, entry_nul, b"vs_5_0\0")?;
        let vs = d3d11_create_vs(&self.dev, blob_bytes(&blob))?;
        self.vs_cache.insert(key, vs.clone());
        Ok(vs)
    }

    pub fn get_ps(
        &mut self,
        key: &'static str,
        source: &str,
        entry_nul: &[u8],
    ) -> Result<ComPtr, String> {
        if let Some(s) = self.ps_cache.get(key) {
            return Ok(s.clone());
        }
        let blob = self.get_blob(key, "ps_5_0", source, entry_nul, b"ps_5_0\0")?;
        let ps = d3d11_create_ps(&self.dev, blob_bytes(&blob))?;
        self.ps_cache.insert(key, ps.clone());
        Ok(ps)
    }

    pub fn get_gs(
        &mut self,
        key: &'static str,
        source: &str,
        entry_nul: &[u8],
    ) -> Result<ComPtr, String> {
        if let Some(s) = self.gs_cache.get(key) {
            return Ok(s.clone());
        }
        let blob = self.get_blob(key, "gs_5_0", source, entry_nul, b"gs_5_0\0")?;
        let gs = d3d11_create_gs(&self.dev, blob_bytes(&blob))?;
        self.gs_cache.insert(key, gs.clone());
        Ok(gs)
    }

    pub fn get_hs(
        &mut self,
        key: &'static str,
        source: &str,
        entry_nul: &[u8],
    ) -> Result<ComPtr, String> {
        if let Some(s) = self.hs_cache.get(key) {
            return Ok(s.clone());
        }
        let blob = self.get_blob(key, "hs_5_0", source, entry_nul, b"hs_5_0\0")?;
        let hs = d3d11_create_hs(&self.dev, blob_bytes(&blob))?;
        self.hs_cache.insert(key, hs.clone());
        Ok(hs)
    }

    pub fn get_ds(
        &mut self,
        key: &'static str,
        source: &str,
        entry_nul: &[u8],
    ) -> Result<ComPtr, String> {
        if let Some(s) = self.ds_cache.get(key) {
            return Ok(s.clone());
        }
        let blob = self.get_blob(key, "ds_5_0", source, entry_nul, b"ds_5_0\0")?;
        let ds = d3d11_create_ds(&self.dev, blob_bytes(&blob))?;
        self.ds_cache.insert(key, ds.clone());
        Ok(ds)
    }

    pub fn get_cs(
        &mut self,
        key: &'static str,
        source: &str,
        entry_nul: &[u8],
    ) -> Result<ComPtr, String> {
        if let Some(s) = self.cs_cache.get(key) {
            return Ok(s.clone());
        }
        let blob = self.get_blob(key, "cs_5_0", source, entry_nul, b"cs_5_0\0")?;
        let cs = d3d11_create_cs(&self.dev, blob_bytes(&blob))?;
        self.cs_cache.insert(key, cs.clone());
        Ok(cs)
    }

    pub fn create_dyn_cb(&self, byte_width: u32) -> Result<ComPtr, String> {
        let desc = D3D11BufferDesc {
            byte_width,
            usage: D3D11_USAGE_DYNAMIC,
            bind_flags: D3D11_BIND_CONSTANT_BUFFER,
            cpu_access_flags: D3D11_CPU_ACCESS_WRITE,
            misc_flags: 0,
            structure_byte_stride: 0,
        };
        d3d11_create_buffer(&self.dev, &desc, None)
    }

    pub fn write_dyn_buf(&self, buf: &ComPtr, data: &[u8]) -> Result<(), String> {
        let m = ctx_map(&self.ctx, buf, 0, D3D11_MAP_WRITE_DISCARD)?;
        // SAFETY: Caller guarantees `buf` is at least `data.len()` bytes and mapped for write.
        unsafe {
            ptr::copy_nonoverlapping(data.as_ptr(), m.p_data.cast::<u8>(), data.len());
        }
        ctx_unmap(&self.ctx, buf, 0);
        Ok(())
    }

    pub fn create_rt_tex(
        &self,
        w: u32,
        h: u32,
        format: u32,
        extra_bind: u32,
    ) -> Result<(ComPtr, ComPtr), String> {
        let desc = D3D11Texture2DDesc {
            width: w,
            height: h,
            mip_levels: 1,
            array_size: 1,
            format,
            sample_desc: DxgiSampleDesc {
                count: 1,
                quality: 0,
            },
            usage: D3D11_USAGE_DEFAULT,
            bind_flags: D3D11_BIND_RENDER_TARGET | extra_bind,
            cpu_access_flags: 0,
            misc_flags: 0,
        };
        let tex = d3d11_create_texture2d(&self.dev, &desc, None)?;
        let rtv = d3d11_create_rtv(&self.dev, &tex, None)?;
        Ok((tex, rtv))
    }

    pub fn readback_buffer(&self, src: &ComPtr, byte_width: u32) -> Result<Vec<u8>, String> {
        let st_desc = D3D11BufferDesc {
            byte_width,
            usage: D3D11_USAGE_STAGING,
            bind_flags: 0,
            cpu_access_flags: D3D11_CPU_ACCESS_READ,
            misc_flags: 0,
            structure_byte_stride: 0,
        };
        let st = d3d11_create_buffer(&self.dev, &st_desc, None)?;
        let src_box = D3D11Box {
            left: 0,
            top: 0,
            front: 0,
            right: byte_width,
            bottom: 1,
            back: 1,
        };
        ctx_copy_subresource_region(&self.ctx, &st, 0, 0, 0, 0, src, 0, Some(&src_box));
        let m = ctx_map(&self.ctx, &st, 0, D3D11_MAP_READ)?;
        // SAFETY: `st` has `byte_width` bytes and is mapped for read.
        let slice = unsafe { std::slice::from_raw_parts(m.p_data.cast::<u8>(), byte_width as usize) };
        let out = slice.to_vec();
        ctx_unmap(&self.ctx, &st, 0);
        Ok(out)
    }

    pub fn readback_buffer_u32(&self, src: &ComPtr, count: u32) -> Result<Vec<u32>, String> {
        let bytes = self.readback_buffer(src, count * 4)?;
        let mut out = Vec::with_capacity(count as usize);
        for chunk in bytes.as_chunks::<4>().0 {
            out.push(u32::from_le_bytes(*chunk));
        }
        Ok(out)
    }

    pub fn readback_tex2d(
        &self,
        src: &ComPtr,
        w: u32,
        h: u32,
        format: u32,
        bpp: usize,
    ) -> Result<Vec<u8>, String> {
        let st_desc = D3D11Texture2DDesc {
            width: w,
            height: h,
            mip_levels: 1,
            array_size: 1,
            format,
            sample_desc: DxgiSampleDesc {
                count: 1,
                quality: 0,
            },
            usage: D3D11_USAGE_STAGING,
            bind_flags: 0,
            cpu_access_flags: D3D11_CPU_ACCESS_READ,
            misc_flags: 0,
        };
        let st = d3d11_create_texture2d(&self.dev, &st_desc, None)?;
        ctx_copy_resource(&self.ctx, &st, src);
        let m = ctx_map(&self.ctx, &st, 0, D3D11_MAP_READ)?;
        let row_bytes = (w as usize) * bpp;
        let pitch = (m.row_pitch as usize).max(row_bytes);
        let total = pitch * (h as usize);
        // SAFETY: `st` has `h` rows of `row_pitch` bytes mapped for read.
        let raw = unsafe { std::slice::from_raw_parts(m.p_data.cast::<u8>(), total) };
        let mut out = vec![0u8; row_bytes * (h as usize)];
        for y in 0..(h as usize) {
            out[y * row_bytes..(y + 1) * row_bytes]
                .copy_from_slice(&raw[y * pitch..y * pitch + row_bytes]);
        }
        ctx_unmap(&self.ctx, &st, 0);
        Ok(out)
    }

    pub fn readback_tex2d_subresource(
        &self,
        src: &ComPtr,
        subresource: u32,
        w: u32,
        h: u32,
        format: u32,
        bpp: usize,
    ) -> Result<Vec<u8>, String> {
        let st_desc = D3D11Texture2DDesc {
            width: w,
            height: h,
            mip_levels: 1,
            array_size: 1,
            format,
            sample_desc: DxgiSampleDesc {
                count: 1,
                quality: 0,
            },
            usage: D3D11_USAGE_STAGING,
            bind_flags: 0,
            cpu_access_flags: D3D11_CPU_ACCESS_READ,
            misc_flags: 0,
        };
        let st = d3d11_create_texture2d(&self.dev, &st_desc, None)?;
        ctx_copy_subresource_region(&self.ctx, &st, 0, 0, 0, 0, src, subresource, None);
        let m = ctx_map(&self.ctx, &st, 0, D3D11_MAP_READ)?;
        let row_bytes = (w as usize) * bpp;
        let pitch = (m.row_pitch as usize).max(row_bytes);
        let total = pitch * (h as usize);
        // SAFETY: `st` has `h` rows of `row_pitch` bytes mapped for read.
        let raw = unsafe { std::slice::from_raw_parts(m.p_data.cast::<u8>(), total) };
        let mut out = vec![0u8; row_bytes * (h as usize)];
        for y in 0..(h as usize) {
            out[y * row_bytes..(y + 1) * row_bytes]
                .copy_from_slice(&raw[y * pitch..y * pitch + row_bytes]);
        }
        ctx_unmap(&self.ctx, &st, 0);
        Ok(out)
    }

    pub fn wait_query_data<T: Copy + Default>(
        &self,
        query: &ComPtr,
        wd: &WatchdogHandle,
        stage: &str,
    ) -> Result<T, String> {
        ctx_flush(&self.ctx);
        let mut val = T::default();
        let deadline = Instant::now() + Duration::from_secs(5);
        let mut spins = 0u64;
        loop {
            let hr = ctx_get_data_raw(
                &self.ctx,
                query,
                (&mut val as *mut T).cast(),
                size_of::<T>() as u32,
                0,
            );
            if hr == S_OK {
                return Ok(val);
            }
            if hr < 0 {
                return Err(format!("GetData({stage}) failed: hr={}", fmt_hr(hr)));
            }
            if Instant::now() > deadline {
                return Err(format!("GetData({stage}) timed out (last hr={})", fmt_hr(hr)));
            }
            spins += 1;
            if spins.is_multiple_of(64) {
                wd.beat(stage, spins);
                std::thread::sleep(Duration::from_millis(1));
            } else {
                std::thread::yield_now();
            }
        }
    }

    /// Standard fullscreen triangle VS (3 vertices, `SV_VertexID`) covering `[-1, 1] x [-1, 1]`.
    pub fn fs_vs(&mut self) -> Result<ComPtr, String> {
        self.get_vs("fs_tri_vs", HLSL_FS_VS, b"VSMain\0")
    }

    /// Solid color PS reading `float4 u_col` from `b0`.
    pub fn solid_ps(&mut self) -> Result<ComPtr, String> {
        self.get_ps("solid_ps", HLSL_SOLID_PS, b"PSMain\0")
    }

    /// Draw a fullscreen triangle with a constant RGBA color into `rtv` of size `w x h`.
    pub fn draw_solid_fullscreen(
        &mut self,
        rtv: &ComPtr,
        w: u32,
        h: u32,
        color: [f32; 4],
        dsv: Option<&ComPtr>,
        z: f32,
    ) -> Result<(), String> {
        let vs = self.get_vs("fs_z_vs", HLSL_FS_Z_VS, b"VSMain\0")?;
        let ps = self.solid_ps()?;
        let cb = self.create_dyn_cb(32)?;
        let cb_data: [f32; 8] = [color[0], color[1], color[2], color[3], z, 0.0, 0.0, 0.0];
        self.write_dyn_buf(&cb, bytemuck::cast_slice(&cb_data))?;

        let vp = D3D11Viewport {
            top_left_x: 0.0,
            top_left_y: 0.0,
            width: w as f32,
            height: h as f32,
            min_depth: 0.0,
            max_depth: 1.0,
        };
        ctx_om_set_rtvs(&self.ctx, &[rtv], dsv);
        ctx_rs_set_viewport(&self.ctx, &vp);
        ctx_rs_set_state(&self.ctx, Some(&self.rs_cull_none));
        ctx_ia_set_input_layout(&self.ctx, None);
        ctx_ia_set_topology(&self.ctx, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        ctx_vs_set_shader(&self.ctx, Some(&vs));
        ctx_ps_set_shader(&self.ctx, Some(&ps));
        ctx_vs_set_cbs(&self.ctx, 0, &[Some(&cb)]);
        ctx_ps_set_cbs(&self.ctx, 0, &[Some(&cb)]);
        ctx_draw(&self.ctx, 3, 0);
        Ok(())
    }
}

/// Run a test case with automatic fixture state reset before and after execution.
pub fn run_fx<F>(
    fx: &mut Dx11Fixture,
    name: &str,
    cfg: &SuiteConfig,
    wd: &WatchdogHandle,
    results: &mut Vec<TestResult>,
    f: F,
) where
    F: FnOnce(&mut Dx11Fixture, &SuiteConfig, &WatchdogHandle) -> Result<TestMetrics, String>,
{
    if let Some(r) = run_case(API, name, cfg, wd, |c, w| {
        fx.reset_state();
        let out = match f(fx, c, w) {
            Ok(m) => CaseOutcome::Pass(m),
            Err(e) => CaseOutcome::Fail {
                error: e,
                metrics: TestMetrics::default(),
            },
        };
        fx.reset_state();
        out
    }) {
        results.push(r);
    }
}

/// Run a test case that can explicitly return `CaseOutcome` (e.g. `Skip` for unsupported optional modes).
pub fn run_fx_outcome<F>(
    fx: &mut Dx11Fixture,
    name: &str,
    cfg: &SuiteConfig,
    wd: &WatchdogHandle,
    results: &mut Vec<TestResult>,
    f: F,
) where
    F: FnOnce(&mut Dx11Fixture, &SuiteConfig, &WatchdogHandle) -> CaseOutcome,
{
    if let Some(r) = run_case(API, name, cfg, wd, |c, w| {
        fx.reset_state();
        let out = f(fx, c, w);
        fx.reset_state();
        out
    }) {
        results.push(r);
    }
}

/// Decode IEEE-754 binary16 (half float) to `f32` for format verification.
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) as u32) << 31;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let mant = (bits & 0x3FF) as u32;
    let f_bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e = 127 - 14;
            while (m & 0x400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x3FF;
            sign | (e << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | (0xFF << 23) | (mant << 13)
    } else {
        sign | ((exp + (127 - 15)) << 23) | (mant << 13)
    };
    f32::from_bits(f_bits)
}

/// Check that RGBA8 pixel at `(x, y)` matches expected `[r, g, b, a]` within `tol`.
pub fn assert_rgba_px(
    pixels: &[u8],
    w: u32,
    x: u32,
    y: u32,
    expected: [u8; 4],
    tol: u8,
    label: &str,
) -> Result<(), String> {
    let idx = ((y * w + x) * 4) as usize;
    if idx + 4 > pixels.len() {
        return Err(format!("{label}: pixel ({x},{y}) out of bounds"));
    }
    let got = [pixels[idx], pixels[idx + 1], pixels[idx + 2], pixels[idx + 3]];
    for c in 0..4 {
        if got[c].abs_diff(expected[c]) > tol {
            return Err(format!(
                "{label} at ({x},{y}): expected {:?} (tol {tol}), got {:?}",
                expected, got
            ));
        }
    }
    Ok(())
}

// =============================================================================
// Shared HLSL SM5 Shaders
// =============================================================================

pub const HLSL_FS_VS: &str = r#"
struct VSOut {
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};
VSOut VSMain(uint vid : SV_VertexID) {
    VSOut o;
    float2 uv = float2((vid << 1) & 2, vid & 2);
    o.uv = uv;
    o.pos = float4(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.0, 1.0);
    return o;
}
"#;

pub const HLSL_FS_Z_VS: &str = r#"
cbuffer CB0 : register(b0) {
    float4 u_col;
    float4 u_extra; // x = depth z
};
struct VSOut {
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};
VSOut VSMain(uint vid : SV_VertexID) {
    VSOut o;
    float2 uv = float2((vid << 1) & 2, vid & 2);
    o.uv = uv;
    o.pos = float4(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, u_extra.x, 1.0);
    return o;
}
"#;

pub const HLSL_SOLID_PS: &str = r#"
cbuffer CB0 : register(b0) {
    float4 u_col;
};
float4 PSMain() : SV_Target {
    return u_col;
}
"#;

pub const HLSL_RECT_VS: &str = r#"
cbuffer RectCB : register(b0) {
    float4 u_rect; // (x0, y0, x1, y1) in NDC
    float4 u_col;
    float4 u_z;    // x = depth z
};
struct VSOut {
    float4 pos : SV_Position;
    float4 col : COLOR0;
};
VSOut VSMain(uint vid : SV_VertexID) {
    VSOut o;
    float2 p;
    if (vid == 0) p = float2(u_rect.x, u_rect.y);
    else if (vid == 1) p = float2(u_rect.x, u_rect.w);
    else if (vid == 2) p = float2(u_rect.z, u_rect.w);
    else if (vid == 3) p = float2(u_rect.x, u_rect.y);
    else if (vid == 4) p = float2(u_rect.z, u_rect.w);
    else p = float2(u_rect.z, u_rect.y);
    o.pos = float4(p, u_z.x, 1.0);
    o.col = u_col;
    return o;
}
float4 PSMain(VSOut inp) : SV_Target {
    return inp.col;
}
"#;

pub const HLSL_TRIANGLE_SM5: &str = r#"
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
        o.col = float3(1.0, p, 0.25);
    } else if (vid == 1) {
        o.pos = float4(shift * 0.5, 0.85, 0.0, 1.0);
        o.col = float3(0.25, 1.0, p);
    } else {
        o.pos = float4(0.85 + shift, -0.85, 0.0, 1.0);
        o.col = float3(p, 0.25, 1.0);
    }
    return o;
}
float4 PSMain(VSOut inp) : SV_Target {
    float g = frac((inp.pos.x + inp.pos.y) * 0.005 + u_params.w);
    return float4(saturate(inp.col * 0.8 + g * 0.2), 1.0);
}
"#;
