//! Low-level DirectX 12 / DXGI / D3DCompiler COM vtable FFI for `x86_64-pc-windows-gnu`.
//!
//! Every struct size, field offset, enum constant, IID, and COM vtable slot in this module
//! is verified against MinGW-w64 `d3d12.h`, `dxgi1_4.h`, and `d3dcompiler.h` with
//! compile-time `size_of` / `offset_of` proofs on 64-bit targets.

#![allow(dead_code)]

use std::ffi::{c_char, c_void};
use std::marker::PhantomData;
use std::mem::{offset_of, size_of, transmute_copy};
use std::ptr::{self, NonNull};
use std::sync::OnceLock;

pub type Hresult = i32;
pub type Handle = *mut c_void;
pub type Hmodule = *mut c_void;
pub type Hwnd = *mut c_void;

pub const WAIT_OBJECT_0: u32 = 0x0000_0000;
pub const WAIT_TIMEOUT: u32 = 0x0000_0102;

pub const DXGI_ERROR_NOT_FOUND: Hresult = 0x887A_0002u32 as i32;
pub const DXGI_ERROR_DEVICE_REMOVED: Hresult = 0x887A_0005u32 as i32;
pub const DXGI_ERROR_DEVICE_RESET: Hresult = 0x887A_0007u32 as i32;

pub const DXGI_ADAPTER_FLAG_SOFTWARE: u32 = 2;
pub const DXGI_MWA_NO_ALT_ENTER: u32 = 2;
pub const DXGI_USAGE_RENDER_TARGET_OUTPUT: u32 = 32;
pub const DXGI_SCALING_STRETCH: u32 = 0;
pub const DXGI_SWAP_EFFECT_FLIP_DISCARD: u32 = 4;
pub const DXGI_ALPHA_MODE_UNSPECIFIED: u32 = 0;
pub const DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT: u32 = 64;

// DXGI Formats
pub const DXGI_FORMAT_UNKNOWN: u32 = 0;
pub const DXGI_FORMAT_R32G32B32A32_FLOAT: u32 = 2;
pub const DXGI_FORMAT_R32G32B32A32_UINT: u32 = 3;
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
pub const DXGI_FORMAT_BC6H_UF16: u32 = 95;
pub const DXGI_FORMAT_BC7_UNORM: u32 = 98;
pub const DXGI_FORMAT_BC7_UNORM_SRGB: u32 = 99;

pub const D3D_FEATURE_LEVEL_11_0: u32 = 0xB000;
pub const D3D_FEATURE_LEVEL_12_0: u32 = 0xC000;

// Command list / queue
pub const D3D12_COMMAND_LIST_TYPE_DIRECT: u32 = 0;
pub const D3D12_COMMAND_LIST_TYPE_BUNDLE: u32 = 1;
pub const D3D12_COMMAND_LIST_TYPE_COMPUTE: u32 = 2;
pub const D3D12_COMMAND_LIST_TYPE_COPY: u32 = 3;
pub const D3D12_COMMAND_QUEUE_PRIORITY_NORMAL: i32 = 0;
pub const D3D12_COMMAND_QUEUE_FLAG_NONE: u32 = 0;
pub const D3D12_TEXTURE_DATA_PITCH_ALIGNMENT: u32 = 256;
pub const D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT: u32 = 512;

// Descriptor heaps
pub const D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV: u32 = 0;
pub const D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER: u32 = 1;
pub const D3D12_DESCRIPTOR_HEAP_TYPE_RTV: u32 = 2;
pub const D3D12_DESCRIPTOR_HEAP_TYPE_DSV: u32 = 3;
pub const D3D12_DESCRIPTOR_HEAP_FLAG_NONE: u32 = 0;
pub const D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE: u32 = 1;

// Heaps & Resources
pub const D3D12_HEAP_TYPE_DEFAULT: u32 = 1;
pub const D3D12_HEAP_TYPE_UPLOAD: u32 = 2;
pub const D3D12_HEAP_TYPE_READBACK: u32 = 3;
pub const D3D12_CPU_PAGE_PROPERTY_UNKNOWN: u32 = 0;
pub const D3D12_MEMORY_POOL_UNKNOWN: u32 = 0;
pub const D3D12_HEAP_FLAG_NONE: u32 = 0;
pub const D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS: u32 = 192;
pub const D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES: u32 = 68;
pub const D3D12_HEAP_FLAG_ALLOW_ONLY_RT_DS_TEXTURES: u32 = 132;
pub const D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT: u64 = 65536;

pub const D3D12_RESOURCE_DIMENSION_BUFFER: u32 = 1;
pub const D3D12_RESOURCE_DIMENSION_TEXTURE2D: u32 = 3;
pub const D3D12_RESOURCE_DIMENSION_TEXTURE3D: u32 = 4;
pub const D3D12_TEXTURE_LAYOUT_UNKNOWN: u32 = 0;
pub const D3D12_TEXTURE_LAYOUT_ROW_MAJOR: u32 = 1;
pub const D3D12_RESOURCE_FLAG_NONE: u32 = 0;
pub const D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET: u32 = 1;
pub const D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL: u32 = 2;
pub const D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS: u32 = 4;

// Resource states
pub const D3D12_RESOURCE_STATE_COMMON: u32 = 0;
pub const D3D12_RESOURCE_STATE_PRESENT: u32 = 0;
pub const D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER: u32 = 1;
pub const D3D12_RESOURCE_STATE_INDEX_BUFFER: u32 = 2;
pub const D3D12_RESOURCE_STATE_RENDER_TARGET: u32 = 4;
pub const D3D12_RESOURCE_STATE_UNORDERED_ACCESS: u32 = 8;
pub const D3D12_RESOURCE_STATE_DEPTH_WRITE: u32 = 16;
pub const D3D12_RESOURCE_STATE_DEPTH_READ: u32 = 32;
pub const D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE: u32 = 64;
pub const D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE: u32 = 128;
pub const D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT: u32 = 512;
pub const D3D12_RESOURCE_STATE_PREDICATION: u32 = 512;
pub const D3D12_RESOURCE_STATE_COPY_DEST: u32 = 1024;
pub const D3D12_RESOURCE_STATE_COPY_SOURCE: u32 = 2048;
pub const D3D12_RESOURCE_STATE_GENERIC_READ: u32 = 2755;
pub const D3D12_RESOURCE_STATE_RESOLVE_DEST: u32 = 4096;
pub const D3D12_RESOURCE_STATE_RESOLVE_SOURCE: u32 = 8192;

// Barriers & Predication
pub const D3D12_RESOURCE_BARRIER_TYPE_TRANSITION: u32 = 0;
pub const D3D12_RESOURCE_BARRIER_TYPE_ALIASING: u32 = 1;
pub const D3D12_RESOURCE_BARRIER_TYPE_UAV: u32 = 2;
pub const D3D12_RESOURCE_BARRIER_FLAG_NONE: u32 = 0;
pub const D3D12_RESOURCE_BARRIER_FLAG_BEGIN_ONLY: u32 = 1;
pub const D3D12_RESOURCE_BARRIER_FLAG_END_ONLY: u32 = 2;
pub const D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES: u32 = 0xFFFF_FFFF;
pub const D3D12_PREDICATION_OP_EQUAL_ZERO: u32 = 0;
pub const D3D12_PREDICATION_OP_NOT_EQUAL_ZERO: u32 = 1;

pub const D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX: u32 = 0;
pub const D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT: u32 = 1;
pub const D3D12_FENCE_FLAG_NONE: u32 = 0;

// Root signatures
pub const D3D_ROOT_SIGNATURE_VERSION_1: u32 = 1;
pub const D3D_ROOT_SIGNATURE_VERSION_1_0: u32 = 1;
pub const D3D_ROOT_SIGNATURE_VERSION_1_1: u32 = 2;
pub const D3D12_ROOT_SIGNATURE_FLAG_NONE: u32 = 0;
pub const D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT: u32 = 1;
pub const D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE: u32 = 0;
pub const D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS: u32 = 1;
pub const D3D12_ROOT_PARAMETER_TYPE_CBV: u32 = 2;
pub const D3D12_ROOT_PARAMETER_TYPE_SRV: u32 = 3;
pub const D3D12_ROOT_PARAMETER_TYPE_UAV: u32 = 4;
pub const D3D12_DESCRIPTOR_RANGE_TYPE_SRV: u32 = 0;
pub const D3D12_DESCRIPTOR_RANGE_TYPE_UAV: u32 = 1;
pub const D3D12_DESCRIPTOR_RANGE_TYPE_CBV: u32 = 2;
pub const D3D12_DESCRIPTOR_RANGE_TYPE_SAMPLER: u32 = 3;
pub const D3D12_DESCRIPTOR_RANGE_FLAG_NONE: u32 = 0;
pub const D3D12_DESCRIPTOR_RANGE_FLAG_DESCRIPTORS_VOLATILE: u32 = 1;
pub const D3D12_DESCRIPTOR_RANGE_FLAG_DATA_VOLATILE: u32 = 2;
pub const D3D12_DESCRIPTOR_RANGE_FLAG_DATA_STATIC_WHILE_SET_AT_EXECUTE: u32 = 4;
pub const D3D12_DESCRIPTOR_RANGE_FLAG_DATA_STATIC: u32 = 8;
pub const D3D12_ROOT_DESCRIPTOR_FLAG_NONE: u32 = 0;
pub const D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE: u32 = 2;
pub const D3D12_ROOT_DESCRIPTOR_FLAG_DATA_STATIC_WHILE_SET_AT_EXECUTE: u32 = 4;
pub const D3D12_ROOT_DESCRIPTOR_FLAG_DATA_STATIC: u32 = 8;
pub const D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND: u32 = 0xFFFF_FFFF;
pub const D3D12_SHADER_VISIBILITY_ALL: u32 = 0;
pub const D3D12_SHADER_VISIBILITY_VERTEX: u32 = 1;
pub const D3D12_SHADER_VISIBILITY_HULL: u32 = 2;
pub const D3D12_SHADER_VISIBILITY_DOMAIN: u32 = 3;
pub const D3D12_SHADER_VISIBILITY_GEOMETRY: u32 = 4;
pub const D3D12_SHADER_VISIBILITY_PIXEL: u32 = 5;

// Views
pub const D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING: u32 = 5768;
pub const D3D12_SRV_DIMENSION_BUFFER: u32 = 1;
pub const D3D12_SRV_DIMENSION_TEXTURE2D: u32 = 4;
pub const D3D12_SRV_DIMENSION_TEXTURE2DARRAY: u32 = 5;
pub const D3D12_SRV_DIMENSION_TEXTURE3D: u32 = 8;
pub const D3D12_SRV_DIMENSION_TEXTURECUBE: u32 = 9;
pub const D3D12_SRV_DIMENSION_TEXTURECUBEARRAY: u32 = 10;
pub const D3D12_BUFFER_SRV_FLAG_NONE: u32 = 0;
pub const D3D12_BUFFER_SRV_FLAG_RAW: u32 = 1;
pub const D3D12_UAV_DIMENSION_BUFFER: u32 = 1;
pub const D3D12_UAV_DIMENSION_TEXTURE2D: u32 = 4;
pub const D3D12_UAV_DIMENSION_TEXTURE3D: u32 = 8;
pub const D3D12_BUFFER_UAV_FLAG_NONE: u32 = 0;
pub const D3D12_BUFFER_UAV_FLAG_RAW: u32 = 1;
pub const D3D12_RTV_DIMENSION_TEXTURE2D: u32 = 4;
pub const D3D12_RTV_DIMENSION_TEXTURE2DARRAY: u32 = 5;
pub const D3D12_RTV_DIMENSION_TEXTURE2DMS: u32 = 6;
pub const D3D12_RTV_DIMENSION_TEXTURE3D: u32 = 8;
pub const D3D12_DSV_DIMENSION_TEXTURE2D: u32 = 3;
pub const D3D12_DSV_DIMENSION_TEXTURE2DMS: u32 = 5;
pub const D3D12_DSV_FLAG_NONE: u32 = 0;
pub const D3D12_DSV_FLAG_READ_ONLY_DEPTH: u32 = 1;
pub const D3D12_DSV_FLAG_READ_ONLY_STENCIL: u32 = 2;
pub const D3D12_CLEAR_FLAG_DEPTH: u32 = 1;
pub const D3D12_CLEAR_FLAG_STENCIL: u32 = 2;

// Pipeline states
pub const D3D12_BLEND_ZERO: u32 = 1;
pub const D3D12_BLEND_ONE: u32 = 2;
pub const D3D12_BLEND_SRC_ALPHA: u32 = 5;
pub const D3D12_BLEND_INV_SRC_ALPHA: u32 = 6;
pub const D3D12_BLEND_BLEND_FACTOR: u32 = 14;
pub const D3D12_BLEND_INV_BLEND_FACTOR: u32 = 15;
pub const D3D12_BLEND_SRC1_COLOR: u32 = 16;
pub const D3D12_BLEND_INV_SRC1_COLOR: u32 = 17;
pub const D3D12_BLEND_SRC1_ALPHA: u32 = 18;
pub const D3D12_BLEND_INV_SRC1_ALPHA: u32 = 19;
pub const D3D12_BLEND_OP_ADD: u32 = 1;
pub const D3D12_BLEND_OP_SUBTRACT: u32 = 2;
pub const D3D12_BLEND_OP_REV_SUBTRACT: u32 = 3;
pub const D3D12_BLEND_OP_MIN: u32 = 4;
pub const D3D12_BLEND_OP_MAX: u32 = 5;
pub const D3D12_COLOR_WRITE_ENABLE_ALL: u8 = 15;
pub const D3D12_FILL_MODE_SOLID: u32 = 3;
pub const D3D12_CULL_MODE_NONE: u32 = 1;
pub const D3D12_CULL_MODE_FRONT: u32 = 2;
pub const D3D12_CULL_MODE_BACK: u32 = 3;
pub const D3D12_COMPARISON_FUNC_NEVER: u32 = 1;
pub const D3D12_COMPARISON_FUNC_LESS: u32 = 2;
pub const D3D12_COMPARISON_FUNC_EQUAL: u32 = 3;
pub const D3D12_COMPARISON_FUNC_LESS_EQUAL: u32 = 4;
pub const D3D12_COMPARISON_FUNC_GREATER: u32 = 5;
pub const D3D12_COMPARISON_FUNC_NOT_EQUAL: u32 = 6;
pub const D3D12_COMPARISON_FUNC_GREATER_EQUAL: u32 = 7;
pub const D3D12_COMPARISON_FUNC_ALWAYS: u32 = 8;
pub const D3D12_STENCIL_OP_KEEP: u32 = 1;
pub const D3D12_STENCIL_OP_ZERO: u32 = 2;
pub const D3D12_STENCIL_OP_REPLACE: u32 = 3;
pub const D3D12_STENCIL_OP_INCR_SAT: u32 = 4;
pub const D3D12_STENCIL_OP_INVERT: u32 = 6;
pub const D3D12_DEPTH_WRITE_MASK_ZERO: u32 = 0;
pub const D3D12_DEPTH_WRITE_MASK_ALL: u32 = 1;
pub const D3D12_PRIMITIVE_TOPOLOGY_TYPE_POINT: u32 = 1;
pub const D3D12_PRIMITIVE_TOPOLOGY_TYPE_LINE: u32 = 2;
pub const D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE: u32 = 3;
pub const D3D12_PRIMITIVE_TOPOLOGY_TYPE_PATCH: u32 = 4;
pub const D3D_PRIMITIVE_TOPOLOGY_POINTLIST: u32 = 1;
pub const D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST: u32 = 4;
pub const D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP: u32 = 5;
pub const D3D_PRIMITIVE_TOPOLOGY_3_CONTROL_POINT_PATCHLIST: u32 = 35;
pub const D3D_PRIMITIVE_TOPOLOGY_4_CONTROL_POINT_PATCHLIST: u32 = 36;
pub const D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA: u32 = 0;
pub const D3D12_INPUT_CLASSIFICATION_PER_INSTANCE_DATA: u32 = 1;

// Samplers
pub const D3D12_FILTER_MIN_MAG_MIP_POINT: u32 = 0;
pub const D3D12_FILTER_MIN_MAG_MIP_LINEAR: u32 = 21;
pub const D3D12_FILTER_COMPARISON_MIN_MAG_MIP_POINT: u32 = 0x80;
pub const D3D12_FILTER_COMPARISON_MIN_MAG_LINEAR_MIP_POINT: u32 = 0x94;
pub const D3D12_FILTER_COMPARISON_MIN_MAG_MIP_LINEAR: u32 = 0x95;
pub const D3D12_TEXTURE_ADDRESS_MODE_WRAP: u32 = 1;
pub const D3D12_TEXTURE_ADDRESS_MODE_MIRROR: u32 = 2;
pub const D3D12_TEXTURE_ADDRESS_MODE_CLAMP: u32 = 3;
pub const D3D12_TEXTURE_ADDRESS_MODE_BORDER: u32 = 4;
pub const D3D12_STATIC_BORDER_COLOR_OPAQUE_BLACK: u32 = 1;
pub const D3D12_STATIC_BORDER_COLOR_OPAQUE_WHITE: u32 = 2;

// Queries, Indirect, Feature checks
pub const D3D12_QUERY_HEAP_TYPE_OCCLUSION: u32 = 0;
pub const D3D12_QUERY_HEAP_TYPE_TIMESTAMP: u32 = 1;
pub const D3D12_QUERY_HEAP_TYPE_PIPELINE_STATISTICS: u32 = 2;
pub const D3D12_QUERY_TYPE_OCCLUSION: u32 = 0;
pub const D3D12_QUERY_TYPE_TIMESTAMP: u32 = 2;
pub const D3D12_QUERY_TYPE_PIPELINE_STATISTICS: u32 = 3;
pub const D3D12_INDIRECT_ARGUMENT_TYPE_DRAW: u32 = 0;
pub const D3D12_INDIRECT_ARGUMENT_TYPE_DRAW_INDEXED: u32 = 1;
pub const D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH: u32 = 2;
pub const D3D12_FEATURE_FORMAT_SUPPORT: u32 = 3;
pub const D3D12_FEATURE_MULTISAMPLE_QUALITY_LEVELS: u32 = 4;
pub const D3D12_FORMAT_SUPPORT1_SHADER_SAMPLE: u32 = 0x200;
pub const D3D12_FORMAT_SUPPORT1_RENDER_TARGET: u32 = 16384;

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
pub const IID_IDXGIFACTORY2: Guid = Guid {
    data1: 0x50c8_3a1c,
    data2: 0xe072,
    data3: 0x4c48,
    data4: [0x87, 0xb0, 0x36, 0x30, 0xfa, 0x36, 0xa6, 0xd0],
};
pub const IID_IDXGIFACTORY4: Guid = Guid {
    data1: 0x1bc6_ea02,
    data2: 0xef36,
    data3: 0x464f,
    data4: [0xbf, 0x0c, 0x21, 0xca, 0x39, 0xe5, 0x16, 0x8a],
};
pub const IID_IDXGISWAPCHAIN3: Guid = Guid {
    data1: 0x94d9_9bdb,
    data2: 0xf1f8,
    data3: 0x4ab0,
    data4: [0xb2, 0x36, 0x7d, 0xa0, 0x17, 0x0e, 0xda, 0xb1],
};
pub const IID_ID3D12DEVICE: Guid = Guid {
    data1: 0x1898_19f1,
    data2: 0x1db6,
    data3: 0x4b57,
    data4: [0xbe, 0x54, 0x18, 0x21, 0x33, 0x9b, 0x85, 0xf7],
};
pub const IID_ID3D12COMMANDQUEUE: Guid = Guid {
    data1: 0x0ec8_70a6,
    data2: 0x5d7e,
    data3: 0x4c22,
    data4: [0x8c, 0xfc, 0x5b, 0xaa, 0xe0, 0x76, 0x16, 0xed],
};
pub const IID_ID3D12COMMANDALLOCATOR: Guid = Guid {
    data1: 0x6102_dee4,
    data2: 0xaf59,
    data3: 0x4b09,
    data4: [0xb9, 0x99, 0xb4, 0x4d, 0x73, 0xf0, 0x9b, 0x24],
};
pub const IID_ID3D12GRAPHICSCOMMANDLIST: Guid = Guid {
    data1: 0x5b16_0d0f,
    data2: 0xac1b,
    data3: 0x4185,
    data4: [0x8b, 0xa8, 0xb3, 0xae, 0x42, 0xa5, 0xa4, 0x55],
};
pub const IID_ID3D12FENCE: Guid = Guid {
    data1: 0x0a75_3dcf,
    data2: 0xc4d8,
    data3: 0x4b91,
    data4: [0xad, 0xf6, 0xbe, 0x5a, 0x60, 0xd9, 0x5a, 0x76],
};
pub const IID_ID3D12DESCRIPTORHEAP: Guid = Guid {
    data1: 0x8efb_471d,
    data2: 0x616c,
    data3: 0x4f49,
    data4: [0x90, 0xf7, 0x12, 0x7b, 0xb7, 0x63, 0xfa, 0x51],
};
pub const IID_ID3D12RESOURCE: Guid = Guid {
    data1: 0x6964_42be,
    data2: 0xa72e,
    data3: 0x4059,
    data4: [0xbc, 0x79, 0x5b, 0x5c, 0x98, 0x04, 0x0f, 0xad],
};
pub const IID_ID3D12HEAP: Guid = Guid {
    data1: 0x6b3b_2502,
    data2: 0x6e51,
    data3: 0x45b3,
    data4: [0x90, 0xee, 0x98, 0x84, 0x26, 0x5e, 0x8d, 0xf3],
};
pub const IID_ID3D12ROOTSIGNATURE: Guid = Guid {
    data1: 0xc54a_6b66,
    data2: 0x72df,
    data3: 0x4ee8,
    data4: [0x8b, 0xe5, 0xa9, 0x46, 0xa1, 0x42, 0x92, 0x14],
};
pub const IID_ID3D12PIPELINESTATE: Guid = Guid {
    data1: 0x765a_30f3,
    data2: 0xf624,
    data3: 0x4c6f,
    data4: [0xa8, 0x28, 0xac, 0xe9, 0x48, 0x62, 0x24, 0x45],
};
pub const IID_ID3D12COMMANDSIGNATURE: Guid = Guid {
    data1: 0xc36a_797c,
    data2: 0xec80,
    data3: 0x4f0a,
    data4: [0x89, 0x85, 0xa7, 0xb2, 0x47, 0x50, 0x82, 0xd1],
};
pub const IID_ID3D12QUERYHEAP: Guid = Guid {
    data1: 0x0d96_58ae,
    data2: 0xed45,
    data3: 0x469e,
    data4: [0xa6, 0x1d, 0x97, 0x0e, 0xc5, 0x83, 0xca, 0xb4],
};

// ---- ABI Structs ----

#[repr(C)]
#[derive(Clone, Copy)]
pub struct DxgiSampleDesc {
    pub count: u32,
    pub quality: u32,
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
    pub adapter_luid_low: u32,
    pub adapter_luid_high: i32,
    pub flags: u32,
}

impl Default for DxgiAdapterDesc1 {
    fn default() -> Self {
        Self {
            description: [0; 128],
            vendor_id: 0,
            device_id: 0,
            sub_sys_id: 0,
            revision: 0,
            dedicated_video_memory: 0,
            dedicated_system_memory: 0,
            shared_system_memory: 0,
            adapter_luid_low: 0,
            adapter_luid_high: 0,
            flags: 0,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct DxgiSwapChainDesc1 {
    pub width: u32,
    pub height: u32,
    pub format: u32,
    pub stereo: i32,
    pub sample_desc: DxgiSampleDesc,
    pub buffer_usage: u32,
    pub buffer_count: u32,
    pub scaling: u32,
    pub swap_effect: u32,
    pub alpha_mode: u32,
    pub flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct D3d12CommandQueueDesc {
    pub queue_type: u32,
    pub priority: i32,
    pub flags: u32,
    pub node_mask: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct D3d12DescriptorHeapDesc {
    pub heap_type: u32,
    pub num_descriptors: u32,
    pub flags: u32,
    pub node_mask: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct D3d12HeapProperties {
    pub heap_type: u32,
    pub cpu_page_property: u32,
    pub memory_pool_preference: u32,
    pub creation_node_mask: u32,
    pub visible_node_mask: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct D3d12HeapDesc {
    pub size_in_bytes: u64,
    pub properties: D3d12HeapProperties,
    pub alignment: u64,
    pub flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct D3d12ResourceAllocationInfo {
    pub size_in_bytes: u64,
    pub alignment: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct D3d12ResourceDesc {
    pub dimension: u32,
    pub alignment: u64,
    pub width: u64,
    pub height: u32,
    pub depth_or_array_size: u16,
    pub mip_levels: u16,
    pub format: u32,
    pub sample_desc: DxgiSampleDesc,
    pub layout: u32,
    pub flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct D3d12DepthStencilValue {
    pub depth: f32,
    pub stencil: u8,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub union D3d12ClearValueUnion {
    pub color: [f32; 4],
    pub depth_stencil: D3d12DepthStencilValue,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct D3d12ClearValue {
    pub format: u32,
    pub u: D3d12ClearValueUnion,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct D3d12Range {
    pub begin: usize,
    pub end: usize,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct D3d12ResourceTransitionBarrier {
    pub resource: *mut c_void,
    pub subresource: u32,
    pub state_before: u32,
    pub state_after: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct D3d12ResourceAliasingBarrier {
    pub resource_before: *mut c_void,
    pub resource_after: *mut c_void,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct D3d12ResourceUavBarrier {
    pub resource: *mut c_void,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub union D3d12ResourceBarrierUnion {
    pub transition: D3d12ResourceTransitionBarrier,
    pub aliasing: D3d12ResourceAliasingBarrier,
    pub uav: D3d12ResourceUavBarrier,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct D3d12ResourceBarrier {
    pub barrier_type: u32,
    pub flags: u32,
    pub u: D3d12ResourceBarrierUnion,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct D3d12SubresourceFootprint {
    pub format: u32,
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    pub row_pitch: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct D3d12PlacedSubresourceFootprint {
    pub offset: u64,
    pub footprint: D3d12SubresourceFootprint,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub union D3d12TextureCopyLocationUnion {
    pub placed_footprint: D3d12PlacedSubresourceFootprint,
    pub subresource_index: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct D3d12TextureCopyLocation {
    pub resource: *mut c_void,
    pub copy_type: u32,
    pub u: D3d12TextureCopyLocationUnion,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct D3d12Box {
    pub left: u32,
    pub top: u32,
    pub front: u32,
    pub right: u32,
    pub bottom: u32,
    pub back: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct D3d12CpuDescriptorHandle {
    pub ptr: usize,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct D3d12GpuDescriptorHandle {
    pub ptr: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct D3d12Rect {
    pub left: i32,
    pub top: i32,
    pub right: i32,
    pub bottom: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct D3d12Viewport {
    pub top_left_x: f32,
    pub top_left_y: f32,
    pub width: f32,
    pub height: f32,
    pub min_depth: f32,
    pub max_depth: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct D3d12VertexBufferView {
    pub buffer_location: u64,
    pub size_in_bytes: u32,
    pub stride_in_bytes: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct D3d12IndexBufferView {
    pub buffer_location: u64,
    pub size_in_bytes: u32,
    pub format: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct D3d12ShaderBytecode {
    pub shader_bytecode: *const c_void,
    pub bytecode_length: usize,
}

impl Default for D3d12ShaderBytecode {
    fn default() -> Self {
        Self {
            shader_bytecode: ptr::null(),
            bytecode_length: 0,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct D3d12StreamOutputDesc {
    pub so_declaration: *const c_void,
    pub num_entries: u32,
    pub buffer_strides: *const u32,
    pub num_strides: u32,
    pub rasterized_stream: u32,
}

impl Default for D3d12StreamOutputDesc {
    fn default() -> Self {
        Self {
            so_declaration: ptr::null(),
            num_entries: 0,
            buffer_strides: ptr::null(),
            num_strides: 0,
            rasterized_stream: 0,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct D3d12RenderTargetBlendDesc {
    pub blend_enable: i32,
    pub logic_op_enable: i32,
    pub src_blend: u32,
    pub dest_blend: u32,
    pub blend_op: u32,
    pub src_blend_alpha: u32,
    pub dest_blend_alpha: u32,
    pub blend_op_alpha: u32,
    pub logic_op: u32,
    pub render_target_write_mask: u8,
}

impl Default for D3d12RenderTargetBlendDesc {
    fn default() -> Self {
        Self {
            blend_enable: 0,
            logic_op_enable: 0,
            src_blend: D3D12_BLEND_ONE,
            dest_blend: D3D12_BLEND_ZERO,
            blend_op: D3D12_BLEND_OP_ADD,
            src_blend_alpha: D3D12_BLEND_ONE,
            dest_blend_alpha: D3D12_BLEND_ZERO,
            blend_op_alpha: D3D12_BLEND_OP_ADD,
            logic_op: 4, // D3D12_LOGIC_OP_NOOP
            render_target_write_mask: D3D12_COLOR_WRITE_ENABLE_ALL,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct D3d12BlendDesc {
    pub alpha_to_coverage_enable: i32,
    pub independent_blend_enable: i32,
    pub render_target: [D3d12RenderTargetBlendDesc; 8],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct D3d12RasterizerDesc {
    pub fill_mode: u32,
    pub cull_mode: u32,
    pub front_counter_clockwise: i32,
    pub depth_bias: i32,
    pub depth_bias_clamp: f32,
    pub slope_scaled_depth_bias: f32,
    pub depth_clip_enable: i32,
    pub multisample_enable: i32,
    pub antialiased_line_enable: i32,
    pub forced_sample_count: u32,
    pub conservative_raster: u32,
}

impl Default for D3d12RasterizerDesc {
    fn default() -> Self {
        Self {
            fill_mode: D3D12_FILL_MODE_SOLID,
            cull_mode: D3D12_CULL_MODE_NONE,
            front_counter_clockwise: 0,
            depth_bias: 0,
            depth_bias_clamp: 0.0,
            slope_scaled_depth_bias: 0.0,
            depth_clip_enable: 1,
            multisample_enable: 0,
            antialiased_line_enable: 0,
            forced_sample_count: 0,
            conservative_raster: 0,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct D3d12DepthStencilOpDesc {
    pub stencil_fail_op: u32,
    pub stencil_depth_fail_op: u32,
    pub stencil_pass_op: u32,
    pub stencil_func: u32,
}

impl Default for D3d12DepthStencilOpDesc {
    fn default() -> Self {
        Self {
            stencil_fail_op: D3D12_STENCIL_OP_KEEP,
            stencil_depth_fail_op: D3D12_STENCIL_OP_KEEP,
            stencil_pass_op: D3D12_STENCIL_OP_KEEP,
            stencil_func: D3D12_COMPARISON_FUNC_ALWAYS,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct D3d12DepthStencilDesc {
    pub depth_enable: i32,
    pub depth_write_mask: u32,
    pub depth_func: u32,
    pub stencil_enable: i32,
    pub stencil_read_mask: u8,
    pub stencil_write_mask: u8,
    pub front_face: D3d12DepthStencilOpDesc,
    pub back_face: D3d12DepthStencilOpDesc,
}

impl Default for D3d12DepthStencilDesc {
    fn default() -> Self {
        Self {
            depth_enable: 0,
            depth_write_mask: D3D12_DEPTH_WRITE_MASK_ALL,
            depth_func: D3D12_COMPARISON_FUNC_LESS,
            stencil_enable: 0,
            stencil_read_mask: 0xFF,
            stencil_write_mask: 0xFF,
            front_face: D3d12DepthStencilOpDesc::default(),
            back_face: D3d12DepthStencilOpDesc::default(),
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct D3d12InputElementDesc {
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
pub struct D3d12InputLayoutDesc {
    pub input_element_descs: *const D3d12InputElementDesc,
    pub num_elements: u32,
}

impl Default for D3d12InputLayoutDesc {
    fn default() -> Self {
        Self {
            input_element_descs: ptr::null(),
            num_elements: 0,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct D3d12CachedPipelineState {
    pub cached_blob: *const c_void,
    pub cached_blob_size_in_bytes: usize,
}

impl Default for D3d12CachedPipelineState {
    fn default() -> Self {
        Self {
            cached_blob: ptr::null(),
            cached_blob_size_in_bytes: 0,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct D3d12GraphicsPipelineStateDesc {
    pub root_signature: *mut c_void,
    pub vs: D3d12ShaderBytecode,
    pub ps: D3d12ShaderBytecode,
    pub ds: D3d12ShaderBytecode,
    pub hs: D3d12ShaderBytecode,
    pub gs: D3d12ShaderBytecode,
    pub stream_output: D3d12StreamOutputDesc,
    pub blend_state: D3d12BlendDesc,
    pub sample_mask: u32,
    pub rasterizer_state: D3d12RasterizerDesc,
    pub depth_stencil_state: D3d12DepthStencilDesc,
    pub input_layout: D3d12InputLayoutDesc,
    pub ib_strip_cut_value: u32,
    pub primitive_topology_type: u32,
    pub num_render_targets: u32,
    pub rtv_formats: [u32; 8],
    pub dsv_format: u32,
    pub sample_desc: DxgiSampleDesc,
    pub node_mask: u32,
    pub cached_pso: D3d12CachedPipelineState,
    pub flags: u32,
}

impl D3d12GraphicsPipelineStateDesc {
    pub fn for_shaders(
        rs: &ComPtr<TagD3d12RootSignature>,
        vs: &ComPtr<TagD3dBlob>,
        ps: &ComPtr<TagD3dBlob>,
        rtv_format: u32,
    ) -> Self {
        let mut rtv_formats = [DXGI_FORMAT_UNKNOWN; 8];
        rtv_formats[0] = rtv_format;
        Self {
            root_signature: rs.as_ptr(),
            vs: vs.bytecode(),
            ps: ps.bytecode(),
            num_render_targets: 1,
            rtv_formats,
            ..Self::default()
        }
    }
}

impl Default for D3d12GraphicsPipelineStateDesc {
    fn default() -> Self {
        Self {
            root_signature: ptr::null_mut(),
            vs: D3d12ShaderBytecode::default(),
            ps: D3d12ShaderBytecode::default(),
            ds: D3d12ShaderBytecode::default(),
            hs: D3d12ShaderBytecode::default(),
            gs: D3d12ShaderBytecode::default(),
            stream_output: D3d12StreamOutputDesc::default(),
            blend_state: D3d12BlendDesc::default(),
            sample_mask: u32::MAX,
            rasterizer_state: D3d12RasterizerDesc::default(),
            depth_stencil_state: D3d12DepthStencilDesc::default(),
            input_layout: D3d12InputLayoutDesc::default(),
            ib_strip_cut_value: 0,
            primitive_topology_type: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
            num_render_targets: 1,
            rtv_formats: [DXGI_FORMAT_UNKNOWN; 8],
            dsv_format: DXGI_FORMAT_UNKNOWN,
            sample_desc: DxgiSampleDesc {
                count: 1,
                quality: 0,
            },
            node_mask: 0,
            cached_pso: D3d12CachedPipelineState::default(),
            flags: 0,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct D3d12ComputePipelineStateDesc {
    pub root_signature: *mut c_void,
    pub cs: D3d12ShaderBytecode,
    pub node_mask: u32,
    pub cached_pso: D3d12CachedPipelineState,
    pub flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct D3d12DescriptorRange {
    pub range_type: u32,
    pub num_descriptors: u32,
    pub base_shader_register: u32,
    pub register_space: u32,
    pub offset_in_descriptors_from_table_start: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct D3d12RootDescriptorTable {
    pub num_descriptor_ranges: u32,
    pub descriptor_ranges: *const D3d12DescriptorRange,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct D3d12RootConstants {
    pub shader_register: u32,
    pub register_space: u32,
    pub num_32bit_values: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct D3d12RootDescriptor {
    pub shader_register: u32,
    pub register_space: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub union D3d12RootParameterUnion {
    pub descriptor_table: D3d12RootDescriptorTable,
    pub constants: D3d12RootConstants,
    pub descriptor: D3d12RootDescriptor,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct D3d12RootParameter {
    pub parameter_type: u32,
    pub u: D3d12RootParameterUnion,
    pub shader_visibility: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct D3d12StaticSamplerDesc {
    pub filter: u32,
    pub address_u: u32,
    pub address_v: u32,
    pub address_w: u32,
    pub mip_lod_bias: f32,
    pub max_anisotropy: u32,
    pub comparison_func: u32,
    pub border_color: u32,
    pub min_lod: f32,
    pub max_lod: f32,
    pub shader_register: u32,
    pub register_space: u32,
    pub shader_visibility: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct D3d12RootSignatureDesc {
    pub num_parameters: u32,
    pub parameters: *const D3d12RootParameter,
    pub num_static_samplers: u32,
    pub static_samplers: *const D3d12StaticSamplerDesc,
    pub flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct D3d12DescriptorRange1 {
    pub range_type: u32,
    pub num_descriptors: u32,
    pub base_shader_register: u32,
    pub register_space: u32,
    pub flags: u32,
    pub offset_in_descriptors_from_table_start: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct D3d12RootDescriptorTable1 {
    pub num_descriptor_ranges: u32,
    pub descriptor_ranges: *const D3d12DescriptorRange1,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct D3d12RootDescriptor1 {
    pub shader_register: u32,
    pub register_space: u32,
    pub flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub union D3d12RootParameter1Union {
    pub descriptor_table: D3d12RootDescriptorTable1,
    pub constants: D3d12RootConstants,
    pub descriptor: D3d12RootDescriptor1,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct D3d12RootParameter1 {
    pub parameter_type: u32,
    pub u: D3d12RootParameter1Union,
    pub shader_visibility: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct D3d12RootSignatureDesc1 {
    pub num_parameters: u32,
    pub parameters: *const D3d12RootParameter1,
    pub num_static_samplers: u32,
    pub static_samplers: *const D3d12StaticSamplerDesc,
    pub flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub union D3d12VersionedRootSignatureUnion {
    pub desc_1_0: D3d12RootSignatureDesc,
    pub desc_1_1: D3d12RootSignatureDesc1,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct D3d12VersionedRootSignatureDesc {
    pub version: u32,
    pub u: D3d12VersionedRootSignatureUnion,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct D3d12ConstantBufferViewDesc {
    pub buffer_location: u64,
    pub size_in_bytes: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct D3d12BufferSrv {
    pub first_element: u64,
    pub num_elements: u32,
    pub structure_byte_stride: u32,
    pub flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct D3d12Tex2dSrv {
    pub most_detailed_mip: u32,
    pub mip_levels: u32,
    pub plane_slice: u32,
    pub resource_min_lod_clamp: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct D3d12Tex2dArraySrv {
    pub most_detailed_mip: u32,
    pub mip_levels: u32,
    pub first_array_slice: u32,
    pub array_size: u32,
    pub plane_slice: u32,
    pub resource_min_lod_clamp: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct D3d12Tex3dSrv {
    pub most_detailed_mip: u32,
    pub mip_levels: u32,
    pub resource_min_lod_clamp: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct D3d12TexCubeSrv {
    pub most_detailed_mip: u32,
    pub mip_levels: u32,
    pub resource_min_lod_clamp: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct D3d12TexCubeArraySrv {
    pub most_detailed_mip: u32,
    pub mip_levels: u32,
    pub first_2d_array_face: u32,
    pub num_cubes: u32,
    pub resource_min_lod_clamp: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub union D3d12SrvUnion {
    pub buffer: D3d12BufferSrv,
    pub texture2d: D3d12Tex2dSrv,
    pub texture2d_array: D3d12Tex2dArraySrv,
    pub texture3d: D3d12Tex3dSrv,
    pub texture_cube: D3d12TexCubeSrv,
    pub texture_cube_array: D3d12TexCubeArraySrv,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct D3d12ShaderResourceViewDesc {
    pub format: u32,
    pub view_dimension: u32,
    pub shader_4_component_mapping: u32,
    pub u: D3d12SrvUnion,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct D3d12BufferUav {
    pub first_element: u64,
    pub num_elements: u32,
    pub structure_byte_stride: u32,
    pub counter_offset_in_bytes: u64,
    pub flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct D3d12Tex2dUav {
    pub mip_slice: u32,
    pub plane_slice: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct D3d12Tex3dUav {
    pub mip_slice: u32,
    pub first_w_slice: u32,
    pub w_size: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub union D3d12UavUnion {
    pub buffer: D3d12BufferUav,
    pub texture2d: D3d12Tex2dUav,
    pub texture3d: D3d12Tex3dUav,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct D3d12UnorderedAccessViewDesc {
    pub format: u32,
    pub view_dimension: u32,
    pub u: D3d12UavUnion,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct D3d12BufferRtv {
    pub first_element: u64,
    pub num_elements: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct D3d12Tex2dRtv {
    pub mip_slice: u32,
    pub plane_slice: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct D3d12Tex2dArrayRtv {
    pub mip_slice: u32,
    pub first_array_slice: u32,
    pub array_size: u32,
    pub plane_slice: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct D3d12Tex3dRtv {
    pub mip_slice: u32,
    pub first_w_slice: u32,
    pub w_size: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub union D3d12RtvUnion {
    pub buffer: D3d12BufferRtv,
    pub texture2d: D3d12Tex2dRtv,
    pub texture2d_array: D3d12Tex2dArrayRtv,
    pub texture3d: D3d12Tex3dRtv,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct D3d12RenderTargetViewDesc {
    pub format: u32,
    pub view_dimension: u32,
    pub u: D3d12RtvUnion,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct D3d12Tex2dDsv {
    pub mip_slice: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct D3d12Tex2dArrayDsv {
    pub mip_slice: u32,
    pub first_array_slice: u32,
    pub array_size: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub union D3d12DsvUnion {
    pub texture2d: D3d12Tex2dDsv,
    pub texture2d_array: D3d12Tex2dArrayDsv,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct D3d12DepthStencilViewDesc {
    pub format: u32,
    pub view_dimension: u32,
    pub flags: u32,
    pub u: D3d12DsvUnion,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct D3d12SamplerDesc {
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

#[repr(C)]
#[derive(Clone, Copy)]
pub struct D3d12QueryHeapDesc {
    pub heap_type: u32,
    pub count: u32,
    pub node_mask: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct D3d12IndirectArgumentDesc {
    pub arg_type: u32,
    pub data: [u32; 3],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct D3d12CommandSignatureDesc {
    pub byte_stride: u32,
    pub num_argument_descs: u32,
    pub argument_descs: *const D3d12IndirectArgumentDesc,
    pub node_mask: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct D3d12DrawArguments {
    pub vertex_count_per_instance: u32,
    pub instance_count: u32,
    pub start_vertex_location: u32,
    pub start_instance_location: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct D3d12DrawIndexedArguments {
    pub index_count_per_instance: u32,
    pub instance_count: u32,
    pub start_index_location: u32,
    pub base_vertex_location: i32,
    pub start_instance_location: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct D3d12DispatchArguments {
    pub thread_group_count_x: u32,
    pub thread_group_count_y: u32,
    pub thread_group_count_z: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct D3d12QueryDataPipelineStatistics {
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
#[derive(Clone, Copy)]
pub struct D3d12FeatureDataFormatSupport {
    pub format: u32,
    pub support1: u32,
    pub support2: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct D3d12FeatureDataMultisampleQualityLevels {
    pub format: u32,
    pub sample_count: u32,
    pub flags: u32,
    pub num_quality_levels: u32,
}

// Compile-time ABI layout proofs against MinGW-w64 d3d12.h / dxgi1_4.h (x86_64).
#[cfg(target_pointer_width = "64")]
const _: () = {
    assert!(size_of::<DxgiAdapterDesc1>() == 312);
    assert!(offset_of!(DxgiAdapterDesc1, dedicated_video_memory) == 272);
    assert!(offset_of!(DxgiAdapterDesc1, flags) == 304);
    assert!(size_of::<DxgiSwapChainDesc1>() == 48);
    assert!(offset_of!(DxgiSwapChainDesc1, swap_effect) == 36);
    assert!(offset_of!(DxgiSwapChainDesc1, flags) == 44);
    assert!(size_of::<D3d12CommandQueueDesc>() == 16);
    assert!(size_of::<D3d12DescriptorHeapDesc>() == 16);
    assert!(size_of::<D3d12HeapProperties>() == 20);
    assert!(size_of::<D3d12HeapDesc>() == 48);
    assert!(offset_of!(D3d12HeapDesc, properties) == 8);
    assert!(offset_of!(D3d12HeapDesc, alignment) == 32);
    assert!(offset_of!(D3d12HeapDesc, flags) == 40);
    assert!(size_of::<D3d12ResourceAllocationInfo>() == 16);
    assert!(size_of::<D3d12ResourceDesc>() == 56);
    assert!(offset_of!(D3d12ResourceDesc, width) == 16);
    assert!(offset_of!(D3d12ResourceDesc, height) == 24);
    assert!(offset_of!(D3d12ResourceDesc, format) == 32);
    assert!(offset_of!(D3d12ResourceDesc, layout) == 44);
    assert!(offset_of!(D3d12ResourceDesc, flags) == 48);
    assert!(size_of::<D3d12ClearValue>() == 20);
    assert!(size_of::<D3d12Range>() == 16);
    assert!(size_of::<D3d12ResourceTransitionBarrier>() == 24);
    assert!(size_of::<D3d12ResourceAliasingBarrier>() == 16);
    assert!(size_of::<D3d12ResourceUavBarrier>() == 8);
    assert!(size_of::<D3d12ResourceBarrier>() == 32);
    assert!(offset_of!(D3d12ResourceBarrier, u) == 8);
    assert!(size_of::<D3d12SubresourceFootprint>() == 20);
    assert!(size_of::<D3d12PlacedSubresourceFootprint>() == 32);
    assert!(size_of::<D3d12TextureCopyLocation>() == 48);
    assert!(offset_of!(D3d12TextureCopyLocation, copy_type) == 8);
    assert!(offset_of!(D3d12TextureCopyLocation, u) == 16);
    assert!(size_of::<D3d12Box>() == 24);
    assert!(size_of::<D3d12CpuDescriptorHandle>() == 8);
    assert!(size_of::<D3d12GpuDescriptorHandle>() == 8);
    assert!(size_of::<D3d12Rect>() == 16);
    assert!(size_of::<D3d12Viewport>() == 24);
    assert!(size_of::<D3d12VertexBufferView>() == 16);
    assert!(size_of::<D3d12IndexBufferView>() == 16);
    assert!(size_of::<D3d12ShaderBytecode>() == 16);
    assert!(size_of::<D3d12StreamOutputDesc>() == 32);
    assert!(size_of::<D3d12RenderTargetBlendDesc>() == 40);
    assert!(size_of::<D3d12BlendDesc>() == 328);
    assert!(size_of::<D3d12RasterizerDesc>() == 44);
    assert!(size_of::<D3d12DepthStencilOpDesc>() == 16);
    assert!(size_of::<D3d12DepthStencilDesc>() == 52);
    assert!(size_of::<D3d12InputElementDesc>() == 32);
    assert!(size_of::<D3d12InputLayoutDesc>() == 16);
    assert!(size_of::<D3d12CachedPipelineState>() == 16);
    assert!(size_of::<D3d12GraphicsPipelineStateDesc>() == 656);
    assert!(offset_of!(D3d12GraphicsPipelineStateDesc, stream_output) == 88);
    assert!(offset_of!(D3d12GraphicsPipelineStateDesc, blend_state) == 120);
    assert!(offset_of!(D3d12GraphicsPipelineStateDesc, sample_mask) == 448);
    assert!(offset_of!(D3d12GraphicsPipelineStateDesc, rasterizer_state) == 452);
    assert!(offset_of!(D3d12GraphicsPipelineStateDesc, depth_stencil_state) == 496);
    assert!(offset_of!(D3d12GraphicsPipelineStateDesc, input_layout) == 552);
    assert!(offset_of!(D3d12GraphicsPipelineStateDesc, ib_strip_cut_value) == 568);
    assert!(offset_of!(D3d12GraphicsPipelineStateDesc, primitive_topology_type) == 572);
    assert!(offset_of!(D3d12GraphicsPipelineStateDesc, num_render_targets) == 576);
    assert!(offset_of!(D3d12GraphicsPipelineStateDesc, rtv_formats) == 580);
    assert!(offset_of!(D3d12GraphicsPipelineStateDesc, dsv_format) == 612);
    assert!(offset_of!(D3d12GraphicsPipelineStateDesc, sample_desc) == 616);
    assert!(offset_of!(D3d12GraphicsPipelineStateDesc, node_mask) == 624);
    assert!(offset_of!(D3d12GraphicsPipelineStateDesc, cached_pso) == 632);
    assert!(offset_of!(D3d12GraphicsPipelineStateDesc, flags) == 648);
    assert!(size_of::<D3d12ComputePipelineStateDesc>() == 56);
    assert!(offset_of!(D3d12ComputePipelineStateDesc, cs) == 8);
    assert!(offset_of!(D3d12ComputePipelineStateDesc, node_mask) == 24);
    assert!(offset_of!(D3d12ComputePipelineStateDesc, cached_pso) == 32);
    assert!(offset_of!(D3d12ComputePipelineStateDesc, flags) == 48);
    assert!(size_of::<D3d12DescriptorRange>() == 20);
    assert!(size_of::<D3d12RootDescriptorTable>() == 16);
    assert!(size_of::<D3d12RootConstants>() == 12);
    assert!(size_of::<D3d12RootDescriptor>() == 8);
    assert!(size_of::<D3d12RootParameter>() == 32);
    assert!(offset_of!(D3d12RootParameter, u) == 8);
    assert!(offset_of!(D3d12RootParameter, shader_visibility) == 24);
    assert!(size_of::<D3d12StaticSamplerDesc>() == 52);
    assert!(size_of::<D3d12RootSignatureDesc>() == 40);
    assert!(offset_of!(D3d12RootSignatureDesc, parameters) == 8);
    assert!(offset_of!(D3d12RootSignatureDesc, num_static_samplers) == 16);
    assert!(offset_of!(D3d12RootSignatureDesc, static_samplers) == 24);
    assert!(offset_of!(D3d12RootSignatureDesc, flags) == 32);
    assert!(size_of::<D3d12ConstantBufferViewDesc>() == 16);
    assert!(size_of::<D3d12ShaderResourceViewDesc>() == 40);
    assert!(offset_of!(D3d12ShaderResourceViewDesc, shader_4_component_mapping) == 8);
    assert!(offset_of!(D3d12ShaderResourceViewDesc, u) == 16);
    assert!(size_of::<D3d12UnorderedAccessViewDesc>() == 40);
    assert!(offset_of!(D3d12UnorderedAccessViewDesc, u) == 8);
    assert!(size_of::<D3d12RenderTargetViewDesc>() == 24);
    assert!(size_of::<D3d12DepthStencilViewDesc>() == 24);
    assert!(size_of::<D3d12SamplerDesc>() == 52);
    assert!(size_of::<D3d12QueryHeapDesc>() == 12);
    assert!(size_of::<D3d12IndirectArgumentDesc>() == 16);
    assert!(size_of::<D3d12CommandSignatureDesc>() == 24);
    assert!(offset_of!(D3d12CommandSignatureDesc, argument_descs) == 8);
    assert!(offset_of!(D3d12CommandSignatureDesc, node_mask) == 16);
    assert!(size_of::<D3d12DrawArguments>() == 16);
    assert!(size_of::<D3d12DrawIndexedArguments>() == 20);
    assert!(size_of::<D3d12DispatchArguments>() == 12);
    assert!(size_of::<D3d12QueryDataPipelineStatistics>() == 88);
    assert!(offset_of!(D3d12QueryDataPipelineStatistics, ps_invocations) == 56);
    assert!(offset_of!(D3d12QueryDataPipelineStatistics, cs_invocations) == 80);
    assert!(size_of::<D3d12TexCubeSrv>() == 12);
    assert!(size_of::<D3d12TexCubeArraySrv>() == 20);
    assert!(size_of::<D3d12Tex3dUav>() == 12);
    assert!(size_of::<D3d12DescriptorRange1>() == 24);
    assert!(offset_of!(D3d12DescriptorRange1, flags) == 16);
    assert!(offset_of!(D3d12DescriptorRange1, offset_in_descriptors_from_table_start) == 20);
    assert!(size_of::<D3d12RootDescriptorTable1>() == 16);
    assert!(offset_of!(D3d12RootDescriptorTable1, descriptor_ranges) == 8);
    assert!(size_of::<D3d12RootDescriptor1>() == 12);
    assert!(size_of::<D3d12RootParameter1>() == 32);
    assert!(offset_of!(D3d12RootParameter1, u) == 8);
    assert!(offset_of!(D3d12RootParameter1, shader_visibility) == 24);
    assert!(size_of::<D3d12RootSignatureDesc1>() == 40);
    assert!(offset_of!(D3d12RootSignatureDesc1, parameters) == 8);
    assert!(offset_of!(D3d12RootSignatureDesc1, num_static_samplers) == 16);
    assert!(offset_of!(D3d12RootSignatureDesc1, static_samplers) == 24);
    assert!(offset_of!(D3d12RootSignatureDesc1, flags) == 32);
    assert!(size_of::<D3d12VersionedRootSignatureDesc>() == 48);
    assert!(offset_of!(D3d12VersionedRootSignatureDesc, u) == 8);
    assert!(size_of::<D3d12FeatureDataFormatSupport>() == 12);
    assert!(size_of::<D3d12FeatureDataMultisampleQualityLevels>() == 16);
};

// ---- Win32 Kernel32 FFI ----

#[link(name = "kernel32")]
extern "system" {
    pub fn LoadLibraryA(lp_lib_file_name: *const c_char) -> Hmodule;
    pub fn GetProcAddress(h_module: Hmodule, lp_proc_name: *const c_char) -> *const c_void;
    pub fn GetModuleFileNameA(h_module: Hmodule, lp_filename: *mut c_char, n_size: u32) -> u32;
    pub fn CreateEventW(
        lp_event_attributes: *mut c_void,
        b_manual_reset: i32,
        b_initial_state: i32,
        lp_name: *const u16,
    ) -> Handle;
    pub fn WaitForSingleObject(h_handle: Handle, dw_milliseconds: u32) -> u32;
    pub fn CloseHandle(h_object: Handle) -> i32;
    pub fn GetLastError() -> u32;
}

pub type FnCreateDxgiFactory1 =
    unsafe extern "system" fn(riid: *const Guid, pp_factory: *mut *mut c_void) -> Hresult;
pub type FnCreateDxgiFactory2 = unsafe extern "system" fn(
    flags: u32,
    riid: *const Guid,
    pp_factory: *mut *mut c_void,
) -> Hresult;
pub type FnD3d12CreateDevice = unsafe extern "system" fn(
    p_adapter: *mut c_void,
    minimum_feature_level: u32,
    riid: *const Guid,
    pp_device: *mut *mut c_void,
) -> Hresult;
pub type FnD3d12SerializeRootSignature = unsafe extern "system" fn(
    p_root_signature: *const D3d12RootSignatureDesc,
    version: u32,
    pp_blob: *mut *mut c_void,
    pp_error_blob: *mut *mut c_void,
) -> Hresult;
pub type FnD3d12SerializeVersionedRootSignature = unsafe extern "system" fn(
    p_root_signature: *const D3d12VersionedRootSignatureDesc,
    pp_blob: *mut *mut c_void,
    pp_error_blob: *mut *mut c_void,
) -> Hresult;
pub type FnD3dCompile = unsafe extern "system" fn(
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

/// Process-lifetime handles to `dxgi.dll`, `d3d12.dll`, and `d3dcompiler_47.dll`.
/// Never `FreeLibrary`ed so VKD3D-Proton / DXVK background worker threads stay safe across tests.
pub struct Dx12Libs {
    pub create_dxgi_factory1: Option<FnCreateDxgiFactory1>,
    pub create_dxgi_factory2: Option<FnCreateDxgiFactory2>,
    pub d3d12_create_device: FnD3d12CreateDevice,
    pub d3d12_serialize_root_signature: FnD3d12SerializeRootSignature,
    pub d3d12_serialize_versioned_root_signature: Option<FnD3d12SerializeVersionedRootSignature>,
    pub d3d_compile: FnD3dCompile,
    pub dxgi_path: String,
    pub d3d12_path: String,
}

// SAFETY: Function pointers and immutable path Strings from loaded OS DLLs are thread-safe.
unsafe impl Send for Dx12Libs {}
// SAFETY: Function pointers and immutable path Strings from loaded OS DLLs are thread-safe.
unsafe impl Sync for Dx12Libs {}

static DX12_LIBS: OnceLock<Result<Dx12Libs, String>> = OnceLock::new();

fn module_path(hmod: Hmodule) -> String {
    let mut buf = [0u8; 512];
    // SAFETY: `hmod` is a valid loaded HMODULE and `buf` is a valid writable byte buffer.
    let len = unsafe {
        GetModuleFileNameA(hmod, buf.as_mut_ptr().cast::<c_char>(), buf.len() as u32)
    };
    if len == 0 {
        return "<unknown>".to_string();
    }
    let n = (len as usize).min(buf.len());
    String::from_utf8_lossy(&buf[..n]).into_owned()
}

pub fn load_dx12_libs() -> Result<&'static Dx12Libs, String> {
    let res = DX12_LIBS.get_or_init(|| {
        // SAFETY: NUL-terminated ASCII DLL name passed to Win32 LoadLibraryA.
        let h_dxgi = unsafe { LoadLibraryA(c"dxgi.dll".as_ptr()) };
        if h_dxgi.is_null() {
            // SAFETY: GetLastError has no preconditions.
            let err = unsafe { GetLastError() };
            return Err(format!("dxgi.dll not available (GetLastError={err})"));
        }
        let dxgi_path = module_path(h_dxgi);

        // SAFETY: `h_dxgi` is non-null; NUL-terminated ASCII symbol names.
        let p_factory1 = unsafe { GetProcAddress(h_dxgi, c"CreateDXGIFactory1".as_ptr()) };
        // SAFETY: `h_dxgi` is non-null; NUL-terminated ASCII symbol names.
        let p_factory2 = unsafe { GetProcAddress(h_dxgi, c"CreateDXGIFactory2".as_ptr()) };
        if p_factory1.is_null() && p_factory2.is_null() {
            return Err(format!(
                "dxgi.dll ({dxgi_path}) exports neither CreateDXGIFactory2 nor CreateDXGIFactory1"
            ));
        }
        // SAFETY: Verified non-null Win32 exports matching the signatures.
        let create_dxgi_factory1 = if p_factory1.is_null() {
            None
        } else {
            Some(unsafe { transmute_copy::<*const c_void, FnCreateDxgiFactory1>(&p_factory1) })
        };
        // SAFETY: Verified non-null Win32 export matching FnCreateDxgiFactory2.
        let create_dxgi_factory2 = if p_factory2.is_null() {
            None
        } else {
            Some(unsafe { transmute_copy::<*const c_void, FnCreateDxgiFactory2>(&p_factory2) })
        };

        // SAFETY: NUL-terminated ASCII DLL name passed to Win32 LoadLibraryA.
        let h_d3d12 = unsafe { LoadLibraryA(c"d3d12.dll".as_ptr()) };
        if h_d3d12.is_null() {
            // SAFETY: GetLastError has no preconditions.
            let err = unsafe { GetLastError() };
            return Err(format!(
                "d3d12.dll not available (GetLastError={err}); stage vkd3d-proton d3d12.dll + d3d12core.dll"
            ));
        }
        let d3d12_path = module_path(h_d3d12);

        // SAFETY: `h_d3d12` is non-null; NUL-terminated ASCII export names.
        let p_create_dev = unsafe { GetProcAddress(h_d3d12, c"D3D12CreateDevice".as_ptr()) };
        if p_create_dev.is_null() {
            return Err(format!(
                "d3d12.dll ({d3d12_path}) does not export D3D12CreateDevice"
            ));
        }
        // SAFETY: Verified D3D12CreateDevice export.
        let d3d12_create_device =
            unsafe { transmute_copy::<*const c_void, FnD3d12CreateDevice>(&p_create_dev) };

        // SAFETY: `h_d3d12` is non-null; NUL-terminated ASCII export name.
        let p_ser_rs = unsafe { GetProcAddress(h_d3d12, c"D3D12SerializeRootSignature".as_ptr()) };
        if p_ser_rs.is_null() {
            return Err(format!(
                "d3d12.dll ({d3d12_path}) does not export D3D12SerializeRootSignature"
            ));
        }
        // SAFETY: Verified D3D12SerializeRootSignature export.
        let d3d12_serialize_root_signature =
            unsafe { transmute_copy::<*const c_void, FnD3d12SerializeRootSignature>(&p_ser_rs) };

        // SAFETY: `h_d3d12` is non-null; optional v1.1 root signature export.
        let p_ser_vrs =
            unsafe { GetProcAddress(h_d3d12, c"D3D12SerializeVersionedRootSignature".as_ptr()) };
        let d3d12_serialize_versioned_root_signature = if p_ser_vrs.is_null() {
            None
        } else {
            // SAFETY: Verified non-null D3D12SerializeVersionedRootSignature export.
            Some(unsafe {
                transmute_copy::<*const c_void, FnD3d12SerializeVersionedRootSignature>(&p_ser_vrs)
            })
        };

        // SAFETY: NUL-terminated ASCII DLL name passed to Win32 LoadLibraryA.
        let h_comp = unsafe { LoadLibraryA(c"d3dcompiler_47.dll".as_ptr()) };
        if h_comp.is_null() {
            // SAFETY: GetLastError has no preconditions.
            let err = unsafe { GetLastError() };
            return Err(format!(
                "d3dcompiler_47.dll not available (GetLastError={err})"
            ));
        }
        // SAFETY: `h_comp` is non-null; NUL-terminated ASCII export name.
        let p_compile = unsafe { GetProcAddress(h_comp, c"D3DCompile".as_ptr()) };
        if p_compile.is_null() {
            return Err("d3dcompiler_47.dll does not export D3DCompile".to_string());
        }
        // SAFETY: Verified D3DCompile export.
        let d3d_compile = unsafe { transmute_copy::<*const c_void, FnD3dCompile>(&p_compile) };

        Ok(Dx12Libs {
            create_dxgi_factory1,
            create_dxgi_factory2,
            d3d12_create_device,
            d3d12_serialize_root_signature,
            d3d12_serialize_versioned_root_signature,
            d3d_compile,
            dxgi_path,
            d3d12_path,
        })
    });
    match res {
        Ok(libs) => Ok(libs),
        Err(e) => Err(e.clone()),
    }
}

// ---- Zero-sized COM interface marker tags ----

pub struct TagDxgiFactory;
pub struct TagDxgiAdapter1;
pub struct TagDxgiSwapChain1;
pub struct TagDxgiSwapChain3;
pub struct TagD3d12Device;
pub struct TagD3d12CommandQueue;
pub struct TagD3d12CommandAllocator;
pub struct TagD3d12GraphicsCommandList;
pub struct TagD3d12Fence;
pub struct TagD3d12DescriptorHeap;
pub struct TagD3d12Resource;
pub struct TagD3d12Heap;
pub struct TagD3d12RootSignature;
pub struct TagD3d12PipelineState;
pub struct TagD3d12CommandSignature;
pub struct TagD3d12QueryHeap;
pub struct TagD3dBlob;

/// Minimal RAII COM smart pointer that calls `IUnknown::Release` (vtable slot 2) on drop.
pub struct ComPtr<T> {
    ptr: NonNull<c_void>,
    _marker: PhantomData<T>,
}

impl<T> ComPtr<T> {
    /// # Safety
    /// `raw` must be a valid COM interface pointer whose reference count is owned by the caller.
    pub unsafe fn from_raw(raw: *mut c_void) -> Option<Self> {
        NonNull::new(raw).map(|ptr| Self {
            ptr,
            _marker: PhantomData,
        })
    }

    #[inline]
    pub fn as_ptr(&self) -> *mut c_void {
        self.ptr.as_ptr()
    }

    /// Increment refcount (`IUnknown::AddRef`, slot 1) and return a new owned `ComPtr<T>`.
    pub fn clone_ref(&self) -> Self {
        type FnAddRef = unsafe extern "system" fn(*mut c_void) -> u32;
        // SAFETY: Slot 1 is `IUnknown::AddRef` on every COM interface.
        unsafe {
            let f: FnAddRef = self.vtbl_fn(1);
            let _ = f(self.as_ptr());
        }
        Self {
            ptr: self.ptr,
            _marker: PhantomData,
        }
    }

    /// Fetch the function pointer at COM vtable `slot`.
    ///
    /// # Safety
    /// `slot` must be a valid slot index for interface `T` and `F` must match its exact ABI.
    #[inline]
    pub unsafe fn vtbl_fn<F: Copy>(&self, slot: usize) -> F {
        // SAFETY: Caller guarantees `self.ptr` points to a valid COM object whose first
        // pointer-sized field is its vtable pointer, and `slot` is in bounds for `T`.
        unsafe {
            let vtbl = *(self.ptr.as_ptr() as *const *const *const c_void);
            let fptr = *vtbl.add(slot);
            transmute_copy::<*const c_void, F>(&fptr)
        }
    }

    pub fn query_interface<U>(&self, iid: &Guid) -> Result<ComPtr<U>, Hresult> {
        type FnQi =
            unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> Hresult;
        let mut out: *mut c_void = ptr::null_mut();
        // SAFETY: Slot 0 is `IUnknown::QueryInterface` on every COM interface.
        let hr = unsafe {
            let f: FnQi = self.vtbl_fn(0);
            f(self.as_ptr(), iid, &mut out)
        };
        if hr < 0 {
            return Err(hr);
        }
        // SAFETY: `QueryInterface` succeeded with S_OK and returned an AddRef'd interface pointer.
        unsafe { ComPtr::from_raw(out) }.ok_or(0x8000_4003u32 as i32)
    }
}

impl<T> Drop for ComPtr<T> {
    fn drop(&mut self) {
        type FnRelease = unsafe extern "system" fn(*mut c_void) -> u32;
        // SAFETY: Slot 2 is `IUnknown::Release` on every COM interface and we own 1 ref.
        unsafe {
            let f: FnRelease = self.vtbl_fn(2);
            let _ = f(self.as_ptr());
        }
    }
}

/// Thread-transferable wrapper for D3D12 COM objects whose methods are free-threaded per D3D12 spec
/// (`ID3D12Device`, `ID3D12Resource`, `ID3D12PipelineState`, `ID3D12RootSignature`,
/// `ID3D12CommandAllocator`, `ID3D12GraphicsCommandList`, `ID3D12Fence`, `ID3D12DescriptorHeap`).
pub struct SendComPtr<T>(pub ComPtr<T>);

// SAFETY: Only used with D3D12 interfaces explicitly specified as free-threaded or uniquely owned per thread.
unsafe impl<T> Send for SendComPtr<T> {}
// SAFETY: Shared references are only used for free-threaded D3D12 methods (device creation, GPU VA, etc.).
unsafe impl<T> Sync for SendComPtr<T> {}

/// RAII wrapper for a Win32 event or waitable handle closed via `CloseHandle`.
pub struct Win32Event(Handle);

// SAFETY: Win32 HANDLEs can be sent across threads.
unsafe impl Send for Win32Event {}

impl Win32Event {
    pub fn new() -> Result<Self, String> {
        // SAFETY: Null security attributes, auto-reset (0), non-signaled (0), unnamed (null).
        let h = unsafe { CreateEventW(ptr::null_mut(), 0, 0, ptr::null()) };
        if h.is_null() {
            // SAFETY: GetLastError has no preconditions.
            let err = unsafe { GetLastError() };
            return Err(format!("CreateEventW failed (GetLastError={err})"));
        }
        Ok(Self(h))
    }

    /// Wrap an already-created Win32 handle (e.g. from `GetFrameLatencyWaitableObject`).
    ///
    /// # Safety
    /// `handle` must be a valid owned Win32 HANDLE that should be closed with `CloseHandle`.
    pub unsafe fn from_handle(handle: Handle) -> Option<Self> {
        if handle.is_null() {
            None
        } else {
            Some(Self(handle))
        }
    }

    pub fn handle(&self) -> Handle {
        self.0
    }
}

impl Drop for Win32Event {
    fn drop(&mut self) {
        if !self.0.is_null() {
            // SAFETY: `self.0` is a valid Win32 handle owned by this wrapper.
            unsafe {
                CloseHandle(self.0);
            }
        }
    }
}

// ---- Typed COM method wrappers (verified against MinGW-w64 d3d12.h / dxgi1_4.h) ----

impl ComPtr<TagD3dBlob> {
    pub fn as_bytes(&self) -> &[u8] {
        type FnPtr = unsafe extern "system" fn(*mut c_void) -> *const c_void;
        type FnSize = unsafe extern "system" fn(*mut c_void) -> usize;
        // SAFETY: ID3D10Blob::GetBufferPointer is slot 3, GetBufferSize is slot 4.
        unsafe {
            let f_ptr: FnPtr = self.vtbl_fn(3);
            let f_sz: FnSize = self.vtbl_fn(4);
            let p = f_ptr(self.as_ptr());
            let sz = f_sz(self.as_ptr());
            if p.is_null() || sz == 0 {
                &[]
            } else {
                std::slice::from_raw_parts(p.cast::<u8>(), sz)
            }
        }
    }

    pub fn bytecode(&self) -> D3d12ShaderBytecode {
        let b = self.as_bytes();
        D3d12ShaderBytecode {
            shader_bytecode: b.as_ptr().cast(),
            bytecode_length: b.len(),
        }
    }
}

impl ComPtr<TagDxgiFactory> {
    pub fn make_window_association(&self, hwnd: Hwnd, flags: u32) -> Hresult {
        type FnMwa = unsafe extern "system" fn(*mut c_void, Hwnd, u32) -> Hresult;
        // SAFETY: IDXGIFactory::MakeWindowAssociation is slot 8.
        unsafe {
            let f: FnMwa = self.vtbl_fn(8);
            f(self.as_ptr(), hwnd, flags)
        }
    }

    pub fn enum_adapters1(&self, index: u32) -> Result<ComPtr<TagDxgiAdapter1>, Hresult> {
        type FnEnum = unsafe extern "system" fn(*mut c_void, u32, *mut *mut c_void) -> Hresult;
        let mut out: *mut c_void = ptr::null_mut();
        // SAFETY: IDXGIFactory1::EnumAdapters1 is slot 12.
        let hr = unsafe {
            let f: FnEnum = self.vtbl_fn(12);
            f(self.as_ptr(), index, &mut out)
        };
        if hr < 0 {
            return Err(hr);
        }
        // SAFETY: S_OK guarantees a valid AddRef'd IDXGIAdapter1 pointer.
        unsafe { ComPtr::from_raw(out) }.ok_or(DXGI_ERROR_NOT_FOUND)
    }

    pub fn create_swap_chain_for_hwnd(
        &self,
        queue: &ComPtr<TagD3d12CommandQueue>,
        hwnd: Hwnd,
        desc: &DxgiSwapChainDesc1,
    ) -> Result<ComPtr<TagDxgiSwapChain1>, Hresult> {
        type FnCreateSc = unsafe extern "system" fn(
            *mut c_void,
            *mut c_void,
            Hwnd,
            *const DxgiSwapChainDesc1,
            *const c_void,
            *mut c_void,
            *mut *mut c_void,
        ) -> Hresult;
        let mut out: *mut c_void = ptr::null_mut();
        // SAFETY: IDXGIFactory2::CreateSwapChainForHwnd is slot 15.
        let hr = unsafe {
            let f: FnCreateSc = self.vtbl_fn(15);
            f(
                self.as_ptr(),
                queue.as_ptr(),
                hwnd,
                desc,
                ptr::null(),
                ptr::null_mut(),
                &mut out,
            )
        };
        if hr < 0 {
            return Err(hr);
        }
        // SAFETY: S_OK guarantees a valid AddRef'd IDXGISwapChain1 pointer.
        unsafe { ComPtr::from_raw(out) }.ok_or(0x8000_4005u32 as i32)
    }
}

impl ComPtr<TagDxgiAdapter1> {
    pub fn get_desc1(&self) -> Result<DxgiAdapterDesc1, Hresult> {
        type FnGetDesc1 =
            unsafe extern "system" fn(*mut c_void, *mut DxgiAdapterDesc1) -> Hresult;
        let mut desc = DxgiAdapterDesc1::default();
        // SAFETY: IDXGIAdapter1::GetDesc1 is slot 10.
        let hr = unsafe {
            let f: FnGetDesc1 = self.vtbl_fn(10);
            f(self.as_ptr(), &mut desc)
        };
        if hr < 0 {
            return Err(hr);
        }
        Ok(desc)
    }
}

impl ComPtr<TagDxgiSwapChain3> {
    pub fn present(&self, sync_interval: u32, flags: u32) -> Hresult {
        type FnPresent = unsafe extern "system" fn(*mut c_void, u32, u32) -> Hresult;
        // SAFETY: IDXGISwapChain::Present is slot 8.
        unsafe {
            let f: FnPresent = self.vtbl_fn(8);
            f(self.as_ptr(), sync_interval, flags)
        }
    }

    pub fn get_buffer(&self, index: u32) -> Result<ComPtr<TagD3d12Resource>, Hresult> {
        type FnGetBuf =
            unsafe extern "system" fn(*mut c_void, u32, *const Guid, *mut *mut c_void) -> Hresult;
        let mut out: *mut c_void = ptr::null_mut();
        // SAFETY: IDXGISwapChain::GetBuffer is slot 9.
        let hr = unsafe {
            let f: FnGetBuf = self.vtbl_fn(9);
            f(self.as_ptr(), index, &IID_ID3D12RESOURCE, &mut out)
        };
        if hr < 0 {
            return Err(hr);
        }
        // SAFETY: S_OK guarantees a valid AddRef'd ID3D12Resource pointer.
        unsafe { ComPtr::from_raw(out) }.ok_or(0x8000_4005u32 as i32)
    }

    pub fn resize_buffers(
        &self,
        buffer_count: u32,
        width: u32,
        height: u32,
        format: u32,
        flags: u32,
    ) -> Hresult {
        type FnResize =
            unsafe extern "system" fn(*mut c_void, u32, u32, u32, u32, u32) -> Hresult;
        // SAFETY: IDXGISwapChain::ResizeBuffers is slot 13.
        unsafe {
            let f: FnResize = self.vtbl_fn(13);
            f(self.as_ptr(), buffer_count, width, height, format, flags)
        }
    }

    pub fn set_maximum_frame_latency(&self, max_latency: u32) -> Hresult {
        type FnSetLat = unsafe extern "system" fn(*mut c_void, u32) -> Hresult;
        // SAFETY: IDXGISwapChain2::SetMaximumFrameLatency is slot 31.
        unsafe {
            let f: FnSetLat = self.vtbl_fn(31);
            f(self.as_ptr(), max_latency)
        }
    }

    pub fn get_frame_latency_waitable_object(&self) -> Option<Win32Event> {
        type FnGetWait = unsafe extern "system" fn(*mut c_void) -> Handle;
        // SAFETY: IDXGISwapChain2::GetFrameLatencyWaitableObject is slot 33.
        let h = unsafe {
            let f: FnGetWait = self.vtbl_fn(33);
            f(self.as_ptr())
        };
        // SAFETY: Returned handle is owned by caller and closed via CloseHandle on drop.
        unsafe { Win32Event::from_handle(h) }
    }

    pub fn get_current_back_buffer_index(&self) -> u32 {
        type FnIdx = unsafe extern "system" fn(*mut c_void) -> u32;
        // SAFETY: IDXGISwapChain3::GetCurrentBackBufferIndex is slot 36.
        unsafe {
            let f: FnIdx = self.vtbl_fn(36);
            f(self.as_ptr())
        }
    }
}

impl ComPtr<TagD3d12Device> {
    pub fn create_command_queue(
        &self,
        desc: &D3d12CommandQueueDesc,
    ) -> Result<ComPtr<TagD3d12CommandQueue>, Hresult> {
        type FnCreate = unsafe extern "system" fn(
            *mut c_void,
            *const D3d12CommandQueueDesc,
            *const Guid,
            *mut *mut c_void,
        ) -> Hresult;
        let mut out: *mut c_void = ptr::null_mut();
        // SAFETY: ID3D12Device::CreateCommandQueue is slot 8.
        let hr = unsafe {
            let f: FnCreate = self.vtbl_fn(8);
            f(self.as_ptr(), desc, &IID_ID3D12COMMANDQUEUE, &mut out)
        };
        if hr < 0 {
            return Err(hr);
        }
        // SAFETY: S_OK guarantees a valid AddRef'd ID3D12CommandQueue pointer.
        unsafe { ComPtr::from_raw(out) }.ok_or(0x8000_4005u32 as i32)
    }

    pub fn create_command_allocator(
        &self,
        list_type: u32,
    ) -> Result<ComPtr<TagD3d12CommandAllocator>, Hresult> {
        type FnCreate =
            unsafe extern "system" fn(*mut c_void, u32, *const Guid, *mut *mut c_void) -> Hresult;
        let mut out: *mut c_void = ptr::null_mut();
        // SAFETY: ID3D12Device::CreateCommandAllocator is slot 9.
        let hr = unsafe {
            let f: FnCreate = self.vtbl_fn(9);
            f(
                self.as_ptr(),
                list_type,
                &IID_ID3D12COMMANDALLOCATOR,
                &mut out,
            )
        };
        if hr < 0 {
            return Err(hr);
        }
        // SAFETY: S_OK guarantees a valid AddRef'd pointer.
        unsafe { ComPtr::from_raw(out) }.ok_or(0x8000_4005u32 as i32)
    }

    pub fn create_graphics_pipeline_state(
        &self,
        desc: &D3d12GraphicsPipelineStateDesc,
    ) -> Result<ComPtr<TagD3d12PipelineState>, Hresult> {
        type FnCreate = unsafe extern "system" fn(
            *mut c_void,
            *const D3d12GraphicsPipelineStateDesc,
            *const Guid,
            *mut *mut c_void,
        ) -> Hresult;
        let mut out: *mut c_void = ptr::null_mut();
        // SAFETY: ID3D12Device::CreateGraphicsPipelineState is slot 10.
        let hr = unsafe {
            let f: FnCreate = self.vtbl_fn(10);
            f(self.as_ptr(), desc, &IID_ID3D12PIPELINESTATE, &mut out)
        };
        if hr < 0 {
            return Err(hr);
        }
        // SAFETY: S_OK guarantees a valid AddRef'd pointer.
        unsafe { ComPtr::from_raw(out) }.ok_or(0x8000_4005u32 as i32)
    }

    pub fn create_compute_pipeline_state(
        &self,
        desc: &D3d12ComputePipelineStateDesc,
    ) -> Result<ComPtr<TagD3d12PipelineState>, Hresult> {
        type FnCreate = unsafe extern "system" fn(
            *mut c_void,
            *const D3d12ComputePipelineStateDesc,
            *const Guid,
            *mut *mut c_void,
        ) -> Hresult;
        let mut out: *mut c_void = ptr::null_mut();
        // SAFETY: ID3D12Device::CreateComputePipelineState is slot 11.
        let hr = unsafe {
            let f: FnCreate = self.vtbl_fn(11);
            f(self.as_ptr(), desc, &IID_ID3D12PIPELINESTATE, &mut out)
        };
        if hr < 0 {
            return Err(hr);
        }
        // SAFETY: S_OK guarantees a valid AddRef'd pointer.
        unsafe { ComPtr::from_raw(out) }.ok_or(0x8000_4005u32 as i32)
    }

    pub fn create_command_list(
        &self,
        node_mask: u32,
        list_type: u32,
        allocator: &ComPtr<TagD3d12CommandAllocator>,
    ) -> Result<ComPtr<TagD3d12GraphicsCommandList>, Hresult> {
        type FnCreate = unsafe extern "system" fn(
            *mut c_void,
            u32,
            u32,
            *mut c_void,
            *mut c_void,
            *const Guid,
            *mut *mut c_void,
        ) -> Hresult;
        let mut out: *mut c_void = ptr::null_mut();
        // SAFETY: ID3D12Device::CreateCommandList is slot 12.
        let hr = unsafe {
            let f: FnCreate = self.vtbl_fn(12);
            f(
                self.as_ptr(),
                node_mask,
                list_type,
                allocator.as_ptr(),
                ptr::null_mut(),
                &IID_ID3D12GRAPHICSCOMMANDLIST,
                &mut out,
            )
        };
        if hr < 0 {
            return Err(hr);
        }
        // SAFETY: S_OK guarantees a valid AddRef'd pointer.
        unsafe { ComPtr::from_raw(out) }.ok_or(0x8000_4005u32 as i32)
    }

    pub fn check_feature_support<T>(&self, feature: u32, data: &mut T) -> Hresult {
        type FnCheck = unsafe extern "system" fn(*mut c_void, u32, *mut c_void, u32) -> Hresult;
        // SAFETY: ID3D12Device::CheckFeatureSupport is slot 13.
        unsafe {
            let f: FnCheck = self.vtbl_fn(13);
            f(
                self.as_ptr(),
                feature,
                (data as *mut T).cast::<c_void>(),
                size_of::<T>() as u32,
            )
        }
    }

    pub fn create_descriptor_heap(
        &self,
        desc: &D3d12DescriptorHeapDesc,
    ) -> Result<ComPtr<TagD3d12DescriptorHeap>, Hresult> {
        type FnCreate = unsafe extern "system" fn(
            *mut c_void,
            *const D3d12DescriptorHeapDesc,
            *const Guid,
            *mut *mut c_void,
        ) -> Hresult;
        let mut out: *mut c_void = ptr::null_mut();
        // SAFETY: ID3D12Device::CreateDescriptorHeap is slot 14.
        let hr = unsafe {
            let f: FnCreate = self.vtbl_fn(14);
            f(self.as_ptr(), desc, &IID_ID3D12DESCRIPTORHEAP, &mut out)
        };
        if hr < 0 {
            return Err(hr);
        }
        // SAFETY: S_OK guarantees a valid AddRef'd pointer.
        unsafe { ComPtr::from_raw(out) }.ok_or(0x8000_4005u32 as i32)
    }

    pub fn get_descriptor_handle_increment_size(&self, heap_type: u32) -> u32 {
        type FnInc = unsafe extern "system" fn(*mut c_void, u32) -> u32;
        // SAFETY: ID3D12Device::GetDescriptorHandleIncrementSize is slot 15.
        unsafe {
            let f: FnInc = self.vtbl_fn(15);
            f(self.as_ptr(), heap_type)
        }
    }

    pub fn create_root_signature(
        &self,
        node_mask: u32,
        bytecode: &[u8],
    ) -> Result<ComPtr<TagD3d12RootSignature>, Hresult> {
        type FnCreate = unsafe extern "system" fn(
            *mut c_void,
            u32,
            *const c_void,
            usize,
            *const Guid,
            *mut *mut c_void,
        ) -> Hresult;
        let mut out: *mut c_void = ptr::null_mut();
        // SAFETY: ID3D12Device::CreateRootSignature is slot 16.
        let hr = unsafe {
            let f: FnCreate = self.vtbl_fn(16);
            f(
                self.as_ptr(),
                node_mask,
                bytecode.as_ptr().cast(),
                bytecode.len(),
                &IID_ID3D12ROOTSIGNATURE,
                &mut out,
            )
        };
        if hr < 0 {
            return Err(hr);
        }
        // SAFETY: S_OK guarantees a valid AddRef'd pointer.
        unsafe { ComPtr::from_raw(out) }.ok_or(0x8000_4005u32 as i32)
    }

    pub fn create_constant_buffer_view(
        &self,
        desc: &D3d12ConstantBufferViewDesc,
        dest: D3d12CpuDescriptorHandle,
    ) {
        type FnCbv = unsafe extern "system" fn(
            *mut c_void,
            *const D3d12ConstantBufferViewDesc,
            D3d12CpuDescriptorHandle,
        );
        // SAFETY: ID3D12Device::CreateConstantBufferView is slot 17.
        unsafe {
            let f: FnCbv = self.vtbl_fn(17);
            f(self.as_ptr(), desc, dest);
        }
    }

    pub fn create_shader_resource_view(
        &self,
        resource: &ComPtr<TagD3d12Resource>,
        desc: Option<&D3d12ShaderResourceViewDesc>,
        dest: D3d12CpuDescriptorHandle,
    ) {
        type FnSrv = unsafe extern "system" fn(
            *mut c_void,
            *mut c_void,
            *const D3d12ShaderResourceViewDesc,
            D3d12CpuDescriptorHandle,
        );
        let p_desc = desc.map_or(ptr::null(), |d| d as *const D3d12ShaderResourceViewDesc);
        // SAFETY: ID3D12Device::CreateShaderResourceView is slot 18.
        unsafe {
            let f: FnSrv = self.vtbl_fn(18);
            f(self.as_ptr(), resource.as_ptr(), p_desc, dest);
        }
    }

    pub fn create_unordered_access_view(
        &self,
        resource: &ComPtr<TagD3d12Resource>,
        counter: Option<&ComPtr<TagD3d12Resource>>,
        desc: Option<&D3d12UnorderedAccessViewDesc>,
        dest: D3d12CpuDescriptorHandle,
    ) {
        type FnUav = unsafe extern "system" fn(
            *mut c_void,
            *mut c_void,
            *mut c_void,
            *const D3d12UnorderedAccessViewDesc,
            D3d12CpuDescriptorHandle,
        );
        let p_counter = counter.map_or(ptr::null_mut(), |c| c.as_ptr());
        let p_desc = desc.map_or(ptr::null(), |d| d as *const D3d12UnorderedAccessViewDesc);
        // SAFETY: ID3D12Device::CreateUnorderedAccessView is slot 19.
        unsafe {
            let f: FnUav = self.vtbl_fn(19);
            f(self.as_ptr(), resource.as_ptr(), p_counter, p_desc, dest);
        }
    }

    pub fn create_render_target_view(
        &self,
        resource: &ComPtr<TagD3d12Resource>,
        desc: Option<&D3d12RenderTargetViewDesc>,
        dest: D3d12CpuDescriptorHandle,
    ) {
        type FnRtv = unsafe extern "system" fn(
            *mut c_void,
            *mut c_void,
            *const D3d12RenderTargetViewDesc,
            D3d12CpuDescriptorHandle,
        );
        let p_desc = desc.map_or(ptr::null(), |d| d as *const D3d12RenderTargetViewDesc);
        // SAFETY: ID3D12Device::CreateRenderTargetView is slot 20.
        unsafe {
            let f: FnRtv = self.vtbl_fn(20);
            f(self.as_ptr(), resource.as_ptr(), p_desc, dest);
        }
    }

    pub fn create_depth_stencil_view(
        &self,
        resource: &ComPtr<TagD3d12Resource>,
        desc: Option<&D3d12DepthStencilViewDesc>,
        dest: D3d12CpuDescriptorHandle,
    ) {
        type FnDsv = unsafe extern "system" fn(
            *mut c_void,
            *mut c_void,
            *const D3d12DepthStencilViewDesc,
            D3d12CpuDescriptorHandle,
        );
        let p_desc = desc.map_or(ptr::null(), |d| d as *const D3d12DepthStencilViewDesc);
        // SAFETY: ID3D12Device::CreateDepthStencilView is slot 21.
        unsafe {
            let f: FnDsv = self.vtbl_fn(21);
            f(self.as_ptr(), resource.as_ptr(), p_desc, dest);
        }
    }

    pub fn create_sampler(&self, desc: &D3d12SamplerDesc, dest: D3d12CpuDescriptorHandle) {
        type FnSamp = unsafe extern "system" fn(
            *mut c_void,
            *const D3d12SamplerDesc,
            D3d12CpuDescriptorHandle,
        );
        // SAFETY: ID3D12Device::CreateSampler is slot 22.
        unsafe {
            let f: FnSamp = self.vtbl_fn(22);
            f(self.as_ptr(), desc, dest);
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn copy_descriptors(
        &self,
        dst_starts: &[D3d12CpuDescriptorHandle],
        dst_sizes: Option<&[u32]>,
        src_starts: &[D3d12CpuDescriptorHandle],
        src_sizes: Option<&[u32]>,
        heap_type: u32,
    ) {
        type FnCopyDesc = unsafe extern "system" fn(
            *mut c_void,
            u32,
            *const D3d12CpuDescriptorHandle,
            *const u32,
            u32,
            *const D3d12CpuDescriptorHandle,
            *const u32,
            u32,
        );
        let p_dst_sz = dst_sizes.map_or(ptr::null(), |s| s.as_ptr());
        let p_src_sz = src_sizes.map_or(ptr::null(), |s| s.as_ptr());
        // SAFETY: ID3D12Device::CopyDescriptors is slot 23.
        unsafe {
            let f: FnCopyDesc = self.vtbl_fn(23);
            f(
                self.as_ptr(),
                dst_starts.len() as u32,
                dst_starts.as_ptr(),
                p_dst_sz,
                src_starts.len() as u32,
                src_starts.as_ptr(),
                p_src_sz,
                heap_type,
            );
        }
    }

    pub fn copy_descriptors_simple(
        &self,
        num_descriptors: u32,
        dst_start: D3d12CpuDescriptorHandle,
        src_start: D3d12CpuDescriptorHandle,
        heap_type: u32,
    ) {
        type FnCopy = unsafe extern "system" fn(
            *mut c_void,
            u32,
            D3d12CpuDescriptorHandle,
            D3d12CpuDescriptorHandle,
            u32,
        );
        // SAFETY: ID3D12Device::CopyDescriptorsSimple is slot 24.
        unsafe {
            let f: FnCopy = self.vtbl_fn(24);
            f(self.as_ptr(), num_descriptors, dst_start, src_start, heap_type);
        }
    }

    pub fn get_resource_allocation_info(
        &self,
        visible_mask: u32,
        descs: &[D3d12ResourceDesc],
    ) -> D3d12ResourceAllocationInfo {
        // CRITICAL x64 MSVC/MinGW COM ABI: returns D3D12_RESOURCE_ALLOCATION_INFO via hidden out-ptr (RDX).
        type FnAllocInfo = unsafe extern "system" fn(
            *mut c_void,
            *mut D3d12ResourceAllocationInfo,
            u32,
            u32,
            *const D3d12ResourceDesc,
        ) -> *mut D3d12ResourceAllocationInfo;
        let mut out = D3d12ResourceAllocationInfo::default();
        // SAFETY: ID3D12Device::GetResourceAllocationInfo is slot 25.
        unsafe {
            let f: FnAllocInfo = self.vtbl_fn(25);
            let _ = f(
                self.as_ptr(),
                &mut out,
                visible_mask,
                descs.len() as u32,
                descs.as_ptr(),
            );
        }
        out
    }

    pub fn create_committed_resource(
        &self,
        heap_props: &D3d12HeapProperties,
        heap_flags: u32,
        desc: &D3d12ResourceDesc,
        initial_state: u32,
        clear_value: Option<&D3d12ClearValue>,
    ) -> Result<ComPtr<TagD3d12Resource>, Hresult> {
        type FnCreateRes = unsafe extern "system" fn(
            *mut c_void,
            *const D3d12HeapProperties,
            u32,
            *const D3d12ResourceDesc,
            u32,
            *const D3d12ClearValue,
            *const Guid,
            *mut *mut c_void,
        ) -> Hresult;
        let mut out: *mut c_void = ptr::null_mut();
        let p_clear = clear_value.map_or(ptr::null(), |c| c as *const D3d12ClearValue);
        // SAFETY: ID3D12Device::CreateCommittedResource is slot 27.
        let hr = unsafe {
            let f: FnCreateRes = self.vtbl_fn(27);
            f(
                self.as_ptr(),
                heap_props,
                heap_flags,
                desc,
                initial_state,
                p_clear,
                &IID_ID3D12RESOURCE,
                &mut out,
            )
        };
        if hr < 0 {
            return Err(hr);
        }
        // SAFETY: S_OK guarantees a valid AddRef'd ID3D12Resource pointer.
        unsafe { ComPtr::from_raw(out) }.ok_or(0x8000_4005u32 as i32)
    }

    pub fn create_heap(&self, desc: &D3d12HeapDesc) -> Result<ComPtr<TagD3d12Heap>, Hresult> {
        type FnCreateHeap = unsafe extern "system" fn(
            *mut c_void,
            *const D3d12HeapDesc,
            *const Guid,
            *mut *mut c_void,
        ) -> Hresult;
        let mut out: *mut c_void = ptr::null_mut();
        // SAFETY: ID3D12Device::CreateHeap is slot 28.
        let hr = unsafe {
            let f: FnCreateHeap = self.vtbl_fn(28);
            f(self.as_ptr(), desc, &IID_ID3D12HEAP, &mut out)
        };
        if hr < 0 {
            return Err(hr);
        }
        // SAFETY: S_OK guarantees a valid AddRef'd ID3D12Heap pointer.
        unsafe { ComPtr::from_raw(out) }.ok_or(0x8000_4005u32 as i32)
    }

    pub fn create_placed_resource(
        &self,
        heap: &ComPtr<TagD3d12Heap>,
        heap_offset: u64,
        desc: &D3d12ResourceDesc,
        initial_state: u32,
        clear_value: Option<&D3d12ClearValue>,
    ) -> Result<ComPtr<TagD3d12Resource>, Hresult> {
        type FnCreatePlaced = unsafe extern "system" fn(
            *mut c_void,
            *mut c_void,
            u64,
            *const D3d12ResourceDesc,
            u32,
            *const D3d12ClearValue,
            *const Guid,
            *mut *mut c_void,
        ) -> Hresult;
        let mut out: *mut c_void = ptr::null_mut();
        let p_clear = clear_value.map_or(ptr::null(), |c| c as *const D3d12ClearValue);
        // SAFETY: ID3D12Device::CreatePlacedResource is slot 29.
        let hr = unsafe {
            let f: FnCreatePlaced = self.vtbl_fn(29);
            f(
                self.as_ptr(),
                heap.as_ptr(),
                heap_offset,
                desc,
                initial_state,
                p_clear,
                &IID_ID3D12RESOURCE,
                &mut out,
            )
        };
        if hr < 0 {
            return Err(hr);
        }
        // SAFETY: S_OK guarantees a valid AddRef'd pointer.
        unsafe { ComPtr::from_raw(out) }.ok_or(0x8000_4005u32 as i32)
    }

    pub fn create_fence(
        &self,
        initial_value: u64,
        flags: u32,
    ) -> Result<ComPtr<TagD3d12Fence>, Hresult> {
        type FnCreateFence = unsafe extern "system" fn(
            *mut c_void,
            u64,
            u32,
            *const Guid,
            *mut *mut c_void,
        ) -> Hresult;
        let mut out: *mut c_void = ptr::null_mut();
        // SAFETY: ID3D12Device::CreateFence is slot 36.
        let hr = unsafe {
            let f: FnCreateFence = self.vtbl_fn(36);
            f(self.as_ptr(), initial_value, flags, &IID_ID3D12FENCE, &mut out)
        };
        if hr < 0 {
            return Err(hr);
        }
        // SAFETY: S_OK guarantees a valid AddRef'd ID3D12Fence pointer.
        unsafe { ComPtr::from_raw(out) }.ok_or(0x8000_4005u32 as i32)
    }

    pub fn get_device_removed_reason(&self) -> Hresult {
        type FnReason = unsafe extern "system" fn(*mut c_void) -> Hresult;
        // SAFETY: ID3D12Device::GetDeviceRemovedReason is slot 37.
        unsafe {
            let f: FnReason = self.vtbl_fn(37);
            f(self.as_ptr())
        }
    }

    pub fn get_copyable_footprints_subresource(
        &self,
        desc: &D3d12ResourceDesc,
        first_subresource: u32,
    ) -> (D3d12PlacedSubresourceFootprint, u32, u64, u64) {
        type FnFootprints = unsafe extern "system" fn(
            *mut c_void,
            *const D3d12ResourceDesc,
            u32,
            u32,
            u64,
            *mut D3d12PlacedSubresourceFootprint,
            *mut u32,
            *mut u64,
            *mut u64,
        );
        let mut layout = D3d12PlacedSubresourceFootprint::default();
        let mut num_rows = 0u32;
        let mut row_size = 0u64;
        let mut total_bytes = 0u64;
        // SAFETY: ID3D12Device::GetCopyableFootprints is slot 38.
        unsafe {
            let f: FnFootprints = self.vtbl_fn(38);
            f(
                self.as_ptr(),
                desc,
                first_subresource,
                1,
                0,
                &mut layout,
                &mut num_rows,
                &mut row_size,
                &mut total_bytes,
            );
        }
        (layout, num_rows, row_size, total_bytes)
    }

    pub fn get_copyable_footprints(
        &self,
        desc: &D3d12ResourceDesc,
    ) -> (D3d12PlacedSubresourceFootprint, u32, u64, u64) {
        self.get_copyable_footprints_subresource(desc, 0)
    }

    pub fn create_query_heap(
        &self,
        desc: &D3d12QueryHeapDesc,
    ) -> Result<ComPtr<TagD3d12QueryHeap>, Hresult> {
        type FnCreate = unsafe extern "system" fn(
            *mut c_void,
            *const D3d12QueryHeapDesc,
            *const Guid,
            *mut *mut c_void,
        ) -> Hresult;
        let mut out: *mut c_void = ptr::null_mut();
        // SAFETY: ID3D12Device::CreateQueryHeap is slot 39.
        let hr = unsafe {
            let f: FnCreate = self.vtbl_fn(39);
            f(self.as_ptr(), desc, &IID_ID3D12QUERYHEAP, &mut out)
        };
        if hr < 0 {
            return Err(hr);
        }
        // SAFETY: S_OK guarantees a valid AddRef'd pointer.
        unsafe { ComPtr::from_raw(out) }.ok_or(0x8000_4005u32 as i32)
    }

    pub fn create_command_signature(
        &self,
        desc: &D3d12CommandSignatureDesc,
        root_sig: Option<&ComPtr<TagD3d12RootSignature>>,
    ) -> Result<ComPtr<TagD3d12CommandSignature>, Hresult> {
        type FnCreate = unsafe extern "system" fn(
            *mut c_void,
            *const D3d12CommandSignatureDesc,
            *mut c_void,
            *const Guid,
            *mut *mut c_void,
        ) -> Hresult;
        let mut out: *mut c_void = ptr::null_mut();
        let p_rs = root_sig.map_or(ptr::null_mut(), |r| r.as_ptr());
        // SAFETY: ID3D12Device::CreateCommandSignature is slot 41.
        let hr = unsafe {
            let f: FnCreate = self.vtbl_fn(41);
            f(self.as_ptr(), desc, p_rs, &IID_ID3D12COMMANDSIGNATURE, &mut out)
        };
        if hr < 0 {
            return Err(hr);
        }
        // SAFETY: S_OK guarantees a valid AddRef'd pointer.
        unsafe { ComPtr::from_raw(out) }.ok_or(0x8000_4005u32 as i32)
    }
}

impl ComPtr<TagD3d12CommandQueue> {
    pub fn execute_command_list(&self, cmd_list: &ComPtr<TagD3d12GraphicsCommandList>) {
        let ptrs = [cmd_list.as_ptr()];
        self.execute_command_lists_raw(&ptrs);
    }

    pub fn execute_command_lists_raw(&self, lists: &[*mut c_void]) {
        type FnExec = unsafe extern "system" fn(*mut c_void, u32, *const *mut c_void);
        if lists.is_empty() {
            return;
        }
        // SAFETY: ID3D12CommandQueue::ExecuteCommandLists is slot 10.
        unsafe {
            let f: FnExec = self.vtbl_fn(10);
            f(self.as_ptr(), lists.len() as u32, lists.as_ptr());
        }
    }

    pub fn signal(&self, fence: &ComPtr<TagD3d12Fence>, value: u64) -> Hresult {
        type FnSignal = unsafe extern "system" fn(*mut c_void, *mut c_void, u64) -> Hresult;
        // SAFETY: ID3D12CommandQueue::Signal is slot 14.
        unsafe {
            let f: FnSignal = self.vtbl_fn(14);
            f(self.as_ptr(), fence.as_ptr(), value)
        }
    }

    pub fn wait(&self, fence: &ComPtr<TagD3d12Fence>, value: u64) -> Hresult {
        type FnWait = unsafe extern "system" fn(*mut c_void, *mut c_void, u64) -> Hresult;
        // SAFETY: ID3D12CommandQueue::Wait is slot 15.
        unsafe {
            let f: FnWait = self.vtbl_fn(15);
            f(self.as_ptr(), fence.as_ptr(), value)
        }
    }

    pub fn get_timestamp_frequency(&self) -> Result<u64, Hresult> {
        type FnFreq = unsafe extern "system" fn(*mut c_void, *mut u64) -> Hresult;
        let mut freq = 0u64;
        // SAFETY: ID3D12CommandQueue::GetTimestampFrequency is slot 16.
        let hr = unsafe {
            let f: FnFreq = self.vtbl_fn(16);
            f(self.as_ptr(), &mut freq)
        };
        if hr < 0 {
            Err(hr)
        } else {
            Ok(freq)
        }
    }
}

impl ComPtr<TagD3d12CommandAllocator> {
    pub fn reset(&self) -> Hresult {
        type FnReset = unsafe extern "system" fn(*mut c_void) -> Hresult;
        // SAFETY: ID3D12CommandAllocator::Reset is slot 8.
        unsafe {
            let f: FnReset = self.vtbl_fn(8);
            f(self.as_ptr())
        }
    }
}

impl ComPtr<TagD3d12GraphicsCommandList> {
    pub fn close(&self) -> Hresult {
        type FnClose = unsafe extern "system" fn(*mut c_void) -> Hresult;
        // SAFETY: ID3D12GraphicsCommandList::Close is slot 9.
        unsafe {
            let f: FnClose = self.vtbl_fn(9);
            f(self.as_ptr())
        }
    }

    pub fn reset(
        &self,
        allocator: &ComPtr<TagD3d12CommandAllocator>,
        initial_pso: Option<&ComPtr<TagD3d12PipelineState>>,
    ) -> Hresult {
        type FnReset =
            unsafe extern "system" fn(*mut c_void, *mut c_void, *mut c_void) -> Hresult;
        let p_pso = initial_pso.map_or(ptr::null_mut(), |p| p.as_ptr());
        // SAFETY: ID3D12GraphicsCommandList::Reset is slot 10.
        unsafe {
            let f: FnReset = self.vtbl_fn(10);
            f(self.as_ptr(), allocator.as_ptr(), p_pso)
        }
    }

    pub fn draw_instanced(
        &self,
        vertex_count_per_instance: u32,
        instance_count: u32,
        start_vertex: u32,
        start_instance: u32,
    ) {
        type FnDraw = unsafe extern "system" fn(*mut c_void, u32, u32, u32, u32);
        // SAFETY: ID3D12GraphicsCommandList::DrawInstanced is slot 12.
        unsafe {
            let f: FnDraw = self.vtbl_fn(12);
            f(
                self.as_ptr(),
                vertex_count_per_instance,
                instance_count,
                start_vertex,
                start_instance,
            );
        }
    }

    pub fn draw_indexed_instanced(
        &self,
        index_count_per_instance: u32,
        instance_count: u32,
        start_index: u32,
        base_vertex: i32,
        start_instance: u32,
    ) {
        type FnDrawIdx = unsafe extern "system" fn(*mut c_void, u32, u32, u32, i32, u32);
        // SAFETY: ID3D12GraphicsCommandList::DrawIndexedInstanced is slot 13.
        unsafe {
            let f: FnDrawIdx = self.vtbl_fn(13);
            f(
                self.as_ptr(),
                index_count_per_instance,
                instance_count,
                start_index,
                base_vertex,
                start_instance,
            );
        }
    }

    pub fn dispatch(&self, x: u32, y: u32, z: u32) {
        type FnDisp = unsafe extern "system" fn(*mut c_void, u32, u32, u32);
        // SAFETY: ID3D12GraphicsCommandList::Dispatch is slot 14.
        unsafe {
            let f: FnDisp = self.vtbl_fn(14);
            f(self.as_ptr(), x, y, z);
        }
    }

    pub fn copy_buffer_region(
        &self,
        dst: &ComPtr<TagD3d12Resource>,
        dst_offset: u64,
        src: &ComPtr<TagD3d12Resource>,
        src_offset: u64,
        num_bytes: u64,
    ) {
        type FnCopyBuf =
            unsafe extern "system" fn(*mut c_void, *mut c_void, u64, *mut c_void, u64, u64);
        // SAFETY: ID3D12GraphicsCommandList::CopyBufferRegion is slot 15.
        unsafe {
            let f: FnCopyBuf = self.vtbl_fn(15);
            f(
                self.as_ptr(),
                dst.as_ptr(),
                dst_offset,
                src.as_ptr(),
                src_offset,
                num_bytes,
            );
        }
    }

    pub fn copy_texture_region(
        &self,
        dst: &D3d12TextureCopyLocation,
        dst_x: u32,
        dst_y: u32,
        dst_z: u32,
        src: &D3d12TextureCopyLocation,
        src_box: Option<&D3d12Box>,
    ) {
        type FnCopyTex = unsafe extern "system" fn(
            *mut c_void,
            *const D3d12TextureCopyLocation,
            u32,
            u32,
            u32,
            *const D3d12TextureCopyLocation,
            *const D3d12Box,
        );
        let p_box = src_box.map_or(ptr::null(), |b| b as *const D3d12Box);
        // SAFETY: ID3D12GraphicsCommandList::CopyTextureRegion is slot 16.
        unsafe {
            let f: FnCopyTex = self.vtbl_fn(16);
            f(self.as_ptr(), dst, dst_x, dst_y, dst_z, src, p_box);
        }
    }

    pub fn copy_resource(&self, dst: &ComPtr<TagD3d12Resource>, src: &ComPtr<TagD3d12Resource>) {
        type FnCopyRes = unsafe extern "system" fn(*mut c_void, *mut c_void, *mut c_void);
        // SAFETY: ID3D12GraphicsCommandList::CopyResource is slot 17.
        unsafe {
            let f: FnCopyRes = self.vtbl_fn(17);
            f(self.as_ptr(), dst.as_ptr(), src.as_ptr());
        }
    }

    pub fn resolve_subresource(
        &self,
        dst: &ComPtr<TagD3d12Resource>,
        dst_subresource: u32,
        src: &ComPtr<TagD3d12Resource>,
        src_subresource: u32,
        format: u32,
    ) {
        type FnResolve =
            unsafe extern "system" fn(*mut c_void, *mut c_void, u32, *mut c_void, u32, u32);
        // SAFETY: ID3D12GraphicsCommandList::ResolveSubresource is slot 19.
        unsafe {
            let f: FnResolve = self.vtbl_fn(19);
            f(
                self.as_ptr(),
                dst.as_ptr(),
                dst_subresource,
                src.as_ptr(),
                src_subresource,
                format,
            );
        }
    }

    pub fn ia_set_primitive_topology(&self, topology: u32) {
        type FnTopo = unsafe extern "system" fn(*mut c_void, u32);
        // SAFETY: ID3D12GraphicsCommandList::IASetPrimitiveTopology is slot 20.
        unsafe {
            let f: FnTopo = self.vtbl_fn(20);
            f(self.as_ptr(), topology);
        }
    }

    pub fn rs_set_viewports(&self, viewports: &[D3d12Viewport]) {
        type FnVp = unsafe extern "system" fn(*mut c_void, u32, *const D3d12Viewport);
        // SAFETY: ID3D12GraphicsCommandList::RSSetViewports is slot 21.
        unsafe {
            let f: FnVp = self.vtbl_fn(21);
            f(self.as_ptr(), viewports.len() as u32, viewports.as_ptr());
        }
    }

    pub fn rs_set_scissor_rects(&self, rects: &[D3d12Rect]) {
        type FnScissor = unsafe extern "system" fn(*mut c_void, u32, *const D3d12Rect);
        // SAFETY: ID3D12GraphicsCommandList::RSSetScissorRects is slot 22.
        unsafe {
            let f: FnScissor = self.vtbl_fn(22);
            f(self.as_ptr(), rects.len() as u32, rects.as_ptr());
        }
    }

    pub fn om_set_blend_factor(&self, factor: &[f32; 4]) {
        type FnBlendFactor = unsafe extern "system" fn(*mut c_void, *const [f32; 4]);
        // SAFETY: ID3D12GraphicsCommandList::OMSetBlendFactor is slot 23.
        unsafe {
            let f: FnBlendFactor = self.vtbl_fn(23);
            f(self.as_ptr(), factor);
        }
    }

    pub fn om_set_stencil_ref(&self, stencil_ref: u32) {
        type FnRef = unsafe extern "system" fn(*mut c_void, u32);
        // SAFETY: ID3D12GraphicsCommandList::OMSetStencilRef is slot 24.
        unsafe {
            let f: FnRef = self.vtbl_fn(24);
            f(self.as_ptr(), stencil_ref);
        }
    }

    pub fn set_pipeline_state(&self, pso: &ComPtr<TagD3d12PipelineState>) {
        type FnPso = unsafe extern "system" fn(*mut c_void, *mut c_void);
        // SAFETY: ID3D12GraphicsCommandList::SetPipelineState is slot 25.
        unsafe {
            let f: FnPso = self.vtbl_fn(25);
            f(self.as_ptr(), pso.as_ptr());
        }
    }

    pub fn resource_barriers(&self, barriers: &[D3d12ResourceBarrier]) {
        type FnBarrier = unsafe extern "system" fn(*mut c_void, u32, *const D3d12ResourceBarrier);
        if barriers.is_empty() {
            return;
        }
        // SAFETY: ID3D12GraphicsCommandList::ResourceBarrier is slot 26.
        unsafe {
            let f: FnBarrier = self.vtbl_fn(26);
            f(self.as_ptr(), barriers.len() as u32, barriers.as_ptr());
        }
    }

    pub fn resource_barrier_transition(
        &self,
        resource: &ComPtr<TagD3d12Resource>,
        state_before: u32,
        state_after: u32,
    ) {
        self.resource_barrier_transition_subresource(
            resource,
            D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
            state_before,
            state_after,
        );
    }

    pub fn resource_barrier_transition_subresource(
        &self,
        resource: &ComPtr<TagD3d12Resource>,
        subresource: u32,
        state_before: u32,
        state_after: u32,
    ) {
        if state_before == state_after {
            return;
        }
        let barrier = D3d12ResourceBarrier {
            barrier_type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
            flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            u: D3d12ResourceBarrierUnion {
                transition: D3d12ResourceTransitionBarrier {
                    resource: resource.as_ptr(),
                    subresource,
                    state_before,
                    state_after,
                },
            },
        };
        self.resource_barriers(&[barrier]);
    }

    pub fn resource_barrier_transition_flagged(
        &self,
        resource: &ComPtr<TagD3d12Resource>,
        subresource: u32,
        state_before: u32,
        state_after: u32,
        flags: u32,
    ) {
        if state_before == state_after {
            return;
        }
        let barrier = D3d12ResourceBarrier {
            barrier_type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
            flags,
            u: D3d12ResourceBarrierUnion {
                transition: D3d12ResourceTransitionBarrier {
                    resource: resource.as_ptr(),
                    subresource,
                    state_before,
                    state_after,
                },
            },
        };
        self.resource_barriers(&[barrier]);
    }

    pub fn execute_bundle(&self, bundle: &ComPtr<TagD3d12GraphicsCommandList>) {
        type FnExecBundle = unsafe extern "system" fn(*mut c_void, *mut c_void);
        // SAFETY: ID3D12GraphicsCommandList::ExecuteBundle is slot 27.
        unsafe {
            let f: FnExecBundle = self.vtbl_fn(27);
            f(self.as_ptr(), bundle.as_ptr());
        }
    }

    pub fn resource_barrier_uav(&self, resource: Option<&ComPtr<TagD3d12Resource>>) {
        let barrier = D3d12ResourceBarrier {
            barrier_type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
            flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            u: D3d12ResourceBarrierUnion {
                uav: D3d12ResourceUavBarrier {
                    resource: resource.map_or(ptr::null_mut(), |r| r.as_ptr()),
                },
            },
        };
        self.resource_barriers(&[barrier]);
    }

    pub fn resource_barrier_aliasing(
        &self,
        before: Option<&ComPtr<TagD3d12Resource>>,
        after: Option<&ComPtr<TagD3d12Resource>>,
    ) {
        let barrier = D3d12ResourceBarrier {
            barrier_type: D3D12_RESOURCE_BARRIER_TYPE_ALIASING,
            flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            u: D3d12ResourceBarrierUnion {
                aliasing: D3d12ResourceAliasingBarrier {
                    resource_before: before.map_or(ptr::null_mut(), |r| r.as_ptr()),
                    resource_after: after.map_or(ptr::null_mut(), |r| r.as_ptr()),
                },
            },
        };
        self.resource_barriers(&[barrier]);
    }

    pub fn set_descriptor_heaps(&self, heaps: &[&ComPtr<TagD3d12DescriptorHeap>]) {
        type FnHeaps = unsafe extern "system" fn(*mut c_void, u32, *const *mut c_void);
        let mut raw = [ptr::null_mut(); 2];
        let count = heaps.len().min(2);
        for i in 0..count {
            raw[i] = heaps[i].as_ptr();
        }
        // SAFETY: ID3D12GraphicsCommandList::SetDescriptorHeaps is slot 28.
        unsafe {
            let f: FnHeaps = self.vtbl_fn(28);
            f(self.as_ptr(), count as u32, raw.as_ptr());
        }
    }

    pub fn set_compute_root_signature(&self, rs: &ComPtr<TagD3d12RootSignature>) {
        type FnRs = unsafe extern "system" fn(*mut c_void, *mut c_void);
        // SAFETY: ID3D12GraphicsCommandList::SetComputeRootSignature is slot 29.
        unsafe {
            let f: FnRs = self.vtbl_fn(29);
            f(self.as_ptr(), rs.as_ptr());
        }
    }

    pub fn set_graphics_root_signature(&self, rs: &ComPtr<TagD3d12RootSignature>) {
        type FnRs = unsafe extern "system" fn(*mut c_void, *mut c_void);
        // SAFETY: ID3D12GraphicsCommandList::SetGraphicsRootSignature is slot 30.
        unsafe {
            let f: FnRs = self.vtbl_fn(30);
            f(self.as_ptr(), rs.as_ptr());
        }
    }

    pub fn set_compute_root_descriptor_table(
        &self,
        root_param_index: u32,
        base_descriptor: D3d12GpuDescriptorHandle,
    ) {
        type FnTbl = unsafe extern "system" fn(*mut c_void, u32, D3d12GpuDescriptorHandle);
        // SAFETY: ID3D12GraphicsCommandList::SetComputeRootDescriptorTable is slot 31.
        unsafe {
            let f: FnTbl = self.vtbl_fn(31);
            f(self.as_ptr(), root_param_index, base_descriptor);
        }
    }

    pub fn set_graphics_root_descriptor_table(
        &self,
        root_param_index: u32,
        base_descriptor: D3d12GpuDescriptorHandle,
    ) {
        type FnTbl = unsafe extern "system" fn(*mut c_void, u32, D3d12GpuDescriptorHandle);
        // SAFETY: ID3D12GraphicsCommandList::SetGraphicsRootDescriptorTable is slot 32.
        unsafe {
            let f: FnTbl = self.vtbl_fn(32);
            f(self.as_ptr(), root_param_index, base_descriptor);
        }
    }

    pub fn set_compute_root_32bit_constants(
        &self,
        root_param_index: u32,
        values: &[u32],
        dest_offset: u32,
    ) {
        type FnConst = unsafe extern "system" fn(*mut c_void, u32, u32, *const c_void, u32);
        // SAFETY: ID3D12GraphicsCommandList::SetComputeRoot32BitConstants is slot 35.
        unsafe {
            let f: FnConst = self.vtbl_fn(35);
            f(
                self.as_ptr(),
                root_param_index,
                values.len() as u32,
                values.as_ptr().cast(),
                dest_offset,
            );
        }
    }

    pub fn set_graphics_root_32bit_constants(
        &self,
        root_param_index: u32,
        values: &[u32],
        dest_offset: u32,
    ) {
        type FnConst = unsafe extern "system" fn(*mut c_void, u32, u32, *const c_void, u32);
        // SAFETY: ID3D12GraphicsCommandList::SetGraphicsRoot32BitConstants is slot 36.
        unsafe {
            let f: FnConst = self.vtbl_fn(36);
            f(
                self.as_ptr(),
                root_param_index,
                values.len() as u32,
                values.as_ptr().cast(),
                dest_offset,
            );
        }
    }

    pub fn set_compute_root_cbv(&self, root_param_index: u32, gpu_va: u64) {
        type FnView = unsafe extern "system" fn(*mut c_void, u32, u64);
        // SAFETY: ID3D12GraphicsCommandList::SetComputeRootConstantBufferView is slot 37.
        unsafe {
            let f: FnView = self.vtbl_fn(37);
            f(self.as_ptr(), root_param_index, gpu_va);
        }
    }

    pub fn set_graphics_root_cbv(&self, root_param_index: u32, gpu_va: u64) {
        type FnView = unsafe extern "system" fn(*mut c_void, u32, u64);
        // SAFETY: ID3D12GraphicsCommandList::SetGraphicsRootConstantBufferView is slot 38.
        unsafe {
            let f: FnView = self.vtbl_fn(38);
            f(self.as_ptr(), root_param_index, gpu_va);
        }
    }

    pub fn set_compute_root_srv(&self, root_param_index: u32, gpu_va: u64) {
        type FnView = unsafe extern "system" fn(*mut c_void, u32, u64);
        // SAFETY: ID3D12GraphicsCommandList::SetComputeRootShaderResourceView is slot 39.
        unsafe {
            let f: FnView = self.vtbl_fn(39);
            f(self.as_ptr(), root_param_index, gpu_va);
        }
    }

    pub fn set_graphics_root_srv(&self, root_param_index: u32, gpu_va: u64) {
        type FnView = unsafe extern "system" fn(*mut c_void, u32, u64);
        // SAFETY: ID3D12GraphicsCommandList::SetGraphicsRootShaderResourceView is slot 40.
        unsafe {
            let f: FnView = self.vtbl_fn(40);
            f(self.as_ptr(), root_param_index, gpu_va);
        }
    }

    pub fn set_compute_root_uav(&self, root_param_index: u32, gpu_va: u64) {
        type FnView = unsafe extern "system" fn(*mut c_void, u32, u64);
        // SAFETY: ID3D12GraphicsCommandList::SetComputeRootUnorderedAccessView is slot 41.
        unsafe {
            let f: FnView = self.vtbl_fn(41);
            f(self.as_ptr(), root_param_index, gpu_va);
        }
    }

    pub fn set_graphics_root_uav(&self, root_param_index: u32, gpu_va: u64) {
        type FnView = unsafe extern "system" fn(*mut c_void, u32, u64);
        // SAFETY: ID3D12GraphicsCommandList::SetGraphicsRootUnorderedAccessView is slot 42.
        unsafe {
            let f: FnView = self.vtbl_fn(42);
            f(self.as_ptr(), root_param_index, gpu_va);
        }
    }

    pub fn ia_set_index_buffer(&self, view: &D3d12IndexBufferView) {
        type FnIb = unsafe extern "system" fn(*mut c_void, *const D3d12IndexBufferView);
        // SAFETY: ID3D12GraphicsCommandList::IASetIndexBuffer is slot 43.
        unsafe {
            let f: FnIb = self.vtbl_fn(43);
            f(self.as_ptr(), view);
        }
    }

    pub fn ia_set_vertex_buffers(&self, start_slot: u32, views: &[D3d12VertexBufferView]) {
        type FnVb = unsafe extern "system" fn(*mut c_void, u32, u32, *const D3d12VertexBufferView);
        // SAFETY: ID3D12GraphicsCommandList::IASetVertexBuffers is slot 44.
        unsafe {
            let f: FnVb = self.vtbl_fn(44);
            f(self.as_ptr(), start_slot, views.len() as u32, views.as_ptr());
        }
    }

    pub fn om_set_render_targets(
        &self,
        rtvs: &[D3d12CpuDescriptorHandle],
        dsv: Option<&D3d12CpuDescriptorHandle>,
    ) {
        type FnOm = unsafe extern "system" fn(
            *mut c_void,
            u32,
            *const D3d12CpuDescriptorHandle,
            i32,
            *const D3d12CpuDescriptorHandle,
        );
        let p_rtvs = if rtvs.is_empty() {
            ptr::null()
        } else {
            rtvs.as_ptr()
        };
        let p_dsv = dsv.map_or(ptr::null(), |d| d as *const D3d12CpuDescriptorHandle);
        // SAFETY: ID3D12GraphicsCommandList::OMSetRenderTargets is slot 46.
        unsafe {
            let f: FnOm = self.vtbl_fn(46);
            f(self.as_ptr(), rtvs.len() as u32, p_rtvs, 0, p_dsv);
        }
    }

    pub fn clear_depth_stencil_view(
        &self,
        dsv: D3d12CpuDescriptorHandle,
        flags: u32,
        depth: f32,
        stencil: u8,
    ) {
        type FnClearDsv = unsafe extern "system" fn(
            *mut c_void,
            D3d12CpuDescriptorHandle,
            u32,
            f32,
            u8,
            u32,
            *const D3d12Rect,
        );
        // SAFETY: ID3D12GraphicsCommandList::ClearDepthStencilView is slot 47.
        unsafe {
            let f: FnClearDsv = self.vtbl_fn(47);
            f(self.as_ptr(), dsv, flags, depth, stencil, 0, ptr::null());
        }
    }

    pub fn clear_render_target_view(
        &self,
        rtv: D3d12CpuDescriptorHandle,
        color: &[f32; 4],
        rect: Option<&D3d12Rect>,
    ) {
        type FnClearRtv = unsafe extern "system" fn(
            *mut c_void,
            D3d12CpuDescriptorHandle,
            *const [f32; 4],
            u32,
            *const D3d12Rect,
        );
        let (count, ptr_rect) = match rect {
            Some(r) => (1u32, r as *const D3d12Rect),
            None => (0u32, ptr::null()),
        };
        // SAFETY: ID3D12GraphicsCommandList::ClearRenderTargetView is slot 48.
        unsafe {
            let f: FnClearRtv = self.vtbl_fn(48);
            f(self.as_ptr(), rtv, color, count, ptr_rect);
        }
    }

    pub fn clear_render_target_view_rects(
        &self,
        rtv: D3d12CpuDescriptorHandle,
        color: &[f32; 4],
        rects: &[D3d12Rect],
    ) {
        type FnClearRtv = unsafe extern "system" fn(
            *mut c_void,
            D3d12CpuDescriptorHandle,
            *const [f32; 4],
            u32,
            *const D3d12Rect,
        );
        let ptr_rects = if rects.is_empty() {
            ptr::null()
        } else {
            rects.as_ptr()
        };
        // SAFETY: ID3D12GraphicsCommandList::ClearRenderTargetView is slot 48.
        unsafe {
            let f: FnClearRtv = self.vtbl_fn(48);
            f(self.as_ptr(), rtv, color, rects.len() as u32, ptr_rects);
        }
    }

    pub fn clear_uav_uint(
        &self,
        gpu_handle: D3d12GpuDescriptorHandle,
        cpu_handle: D3d12CpuDescriptorHandle,
        resource: &ComPtr<TagD3d12Resource>,
        values: &[u32; 4],
    ) {
        type FnClearUav = unsafe extern "system" fn(
            *mut c_void,
            D3d12GpuDescriptorHandle,
            D3d12CpuDescriptorHandle,
            *mut c_void,
            *const [u32; 4],
            u32,
            *const D3d12Rect,
        );
        // SAFETY: ID3D12GraphicsCommandList::ClearUnorderedAccessViewUint is slot 49.
        unsafe {
            let f: FnClearUav = self.vtbl_fn(49);
            f(
                self.as_ptr(),
                gpu_handle,
                cpu_handle,
                resource.as_ptr(),
                values,
                0,
                ptr::null(),
            );
        }
    }

    pub fn clear_uav_float(
        &self,
        gpu_handle: D3d12GpuDescriptorHandle,
        cpu_handle: D3d12CpuDescriptorHandle,
        resource: &ComPtr<TagD3d12Resource>,
        values: &[f32; 4],
    ) {
        type FnClearUavF = unsafe extern "system" fn(
            *mut c_void,
            D3d12GpuDescriptorHandle,
            D3d12CpuDescriptorHandle,
            *mut c_void,
            *const [f32; 4],
            u32,
            *const D3d12Rect,
        );
        // SAFETY: ID3D12GraphicsCommandList::ClearUnorderedAccessViewFloat is slot 50.
        unsafe {
            let f: FnClearUavF = self.vtbl_fn(50);
            f(
                self.as_ptr(),
                gpu_handle,
                cpu_handle,
                resource.as_ptr(),
                values,
                0,
                ptr::null(),
            );
        }
    }

    pub fn begin_query(
        &self,
        heap: &ComPtr<TagD3d12QueryHeap>,
        query_type: u32,
        index: u32,
    ) {
        type FnQ = unsafe extern "system" fn(*mut c_void, *mut c_void, u32, u32);
        // SAFETY: ID3D12GraphicsCommandList::BeginQuery is slot 52.
        unsafe {
            let f: FnQ = self.vtbl_fn(52);
            f(self.as_ptr(), heap.as_ptr(), query_type, index);
        }
    }

    pub fn end_query(&self, heap: &ComPtr<TagD3d12QueryHeap>, query_type: u32, index: u32) {
        type FnQ = unsafe extern "system" fn(*mut c_void, *mut c_void, u32, u32);
        // SAFETY: ID3D12GraphicsCommandList::EndQuery is slot 53.
        unsafe {
            let f: FnQ = self.vtbl_fn(53);
            f(self.as_ptr(), heap.as_ptr(), query_type, index);
        }
    }

    pub fn resolve_query_data(
        &self,
        heap: &ComPtr<TagD3d12QueryHeap>,
        query_type: u32,
        start_index: u32,
        num_queries: u32,
        dst_buffer: &ComPtr<TagD3d12Resource>,
        aligned_dst_offset: u64,
    ) {
        type FnRes =
            unsafe extern "system" fn(*mut c_void, *mut c_void, u32, u32, u32, *mut c_void, u64);
        // SAFETY: ID3D12GraphicsCommandList::ResolveQueryData is slot 54.
        unsafe {
            let f: FnRes = self.vtbl_fn(54);
            f(
                self.as_ptr(),
                heap.as_ptr(),
                query_type,
                start_index,
                num_queries,
                dst_buffer.as_ptr(),
                aligned_dst_offset,
            );
        }
    }

    pub fn set_predication(
        &self,
        buffer: Option<&ComPtr<TagD3d12Resource>>,
        aligned_buffer_offset: u64,
        operation: u32,
    ) {
        type FnPred = unsafe extern "system" fn(*mut c_void, *mut c_void, u64, u32);
        let p_buf = buffer.map_or(ptr::null_mut(), |b| b.as_ptr());
        // SAFETY: ID3D12GraphicsCommandList::SetPredication is slot 55.
        unsafe {
            let f: FnPred = self.vtbl_fn(55);
            f(self.as_ptr(), p_buf, aligned_buffer_offset, operation);
        }
    }

    pub fn execute_indirect(
        &self,
        cmd_sig: &ComPtr<TagD3d12CommandSignature>,
        max_command_count: u32,
        arg_buffer: &ComPtr<TagD3d12Resource>,
        arg_buffer_offset: u64,
        count_buffer: Option<&ComPtr<TagD3d12Resource>>,
        count_buffer_offset: u64,
    ) {
        type FnInd = unsafe extern "system" fn(
            *mut c_void,
            *mut c_void,
            u32,
            *mut c_void,
            u64,
            *mut c_void,
            u64,
        );
        let p_cnt = count_buffer.map_or(ptr::null_mut(), |c| c.as_ptr());
        // SAFETY: ID3D12GraphicsCommandList::ExecuteIndirect is slot 59.
        unsafe {
            let f: FnInd = self.vtbl_fn(59);
            f(
                self.as_ptr(),
                cmd_sig.as_ptr(),
                max_command_count,
                arg_buffer.as_ptr(),
                arg_buffer_offset,
                p_cnt,
                count_buffer_offset,
            );
        }
    }
}

impl ComPtr<TagD3d12Fence> {
    pub fn get_completed_value(&self) -> u64 {
        type FnVal = unsafe extern "system" fn(*mut c_void) -> u64;
        // SAFETY: ID3D12Fence::GetCompletedValue is slot 8.
        unsafe {
            let f: FnVal = self.vtbl_fn(8);
            f(self.as_ptr())
        }
    }

    pub fn set_event_on_completion(&self, value: u64, event: &Win32Event) -> Hresult {
        type FnSetEv = unsafe extern "system" fn(*mut c_void, u64, Handle) -> Hresult;
        // SAFETY: ID3D12Fence::SetEventOnCompletion is slot 9.
        unsafe {
            let f: FnSetEv = self.vtbl_fn(9);
            f(self.as_ptr(), value, event.handle())
        }
    }

    pub fn signal(&self, value: u64) -> Hresult {
        type FnSig = unsafe extern "system" fn(*mut c_void, u64) -> Hresult;
        // SAFETY: ID3D12Fence::Signal (CPU-side signal) is slot 10.
        unsafe {
            let f: FnSig = self.vtbl_fn(10);
            f(self.as_ptr(), value)
        }
    }
}

impl ComPtr<TagD3d12DescriptorHeap> {
    pub fn get_cpu_descriptor_handle_for_heap_start(&self) -> D3d12CpuDescriptorHandle {
        // CRITICAL x64 MSVC/MinGW COM ABI: returns D3D12_CPU_DESCRIPTOR_HANDLE via hidden out-ptr (RDX).
        type FnStart = unsafe extern "system" fn(
            *mut c_void,
            *mut D3d12CpuDescriptorHandle,
        ) -> *mut D3d12CpuDescriptorHandle;
        let mut out = D3d12CpuDescriptorHandle::default();
        // SAFETY: ID3D12DescriptorHeap::GetCPUDescriptorHandleForHeapStart is slot 9.
        unsafe {
            let f: FnStart = self.vtbl_fn(9);
            let _ = f(self.as_ptr(), &mut out);
        }
        out
    }

    pub fn get_gpu_descriptor_handle_for_heap_start(&self) -> D3d12GpuDescriptorHandle {
        // CRITICAL x64 MSVC/MinGW COM ABI: returns D3D12_GPU_DESCRIPTOR_HANDLE via hidden out-ptr (RDX).
        type FnStart = unsafe extern "system" fn(
            *mut c_void,
            *mut D3d12GpuDescriptorHandle,
        ) -> *mut D3d12GpuDescriptorHandle;
        let mut out = D3d12GpuDescriptorHandle::default();
        // SAFETY: ID3D12DescriptorHeap::GetGPUDescriptorHandleForHeapStart is slot 10.
        unsafe {
            let f: FnStart = self.vtbl_fn(10);
            let _ = f(self.as_ptr(), &mut out);
        }
        out
    }
}

impl ComPtr<TagD3d12Resource> {
    pub fn map(&self, read_range: Option<&D3d12Range>) -> Result<*mut u8, Hresult> {
        type FnMap = unsafe extern "system" fn(
            *mut c_void,
            u32,
            *const D3d12Range,
            *mut *mut c_void,
        ) -> Hresult;
        let range_ptr = read_range.map_or(ptr::null(), |r| r as *const D3d12Range);
        let mut data: *mut c_void = ptr::null_mut();
        // SAFETY: ID3D12Resource::Map is slot 8.
        let hr = unsafe {
            let f: FnMap = self.vtbl_fn(8);
            f(self.as_ptr(), 0, range_ptr, &mut data)
        };
        if hr < 0 {
            return Err(hr);
        }
        if data.is_null() {
            return Err(0x8000_4005u32 as i32);
        }
        Ok(data as *mut u8)
    }

    pub fn unmap(&self, written_range: Option<&D3d12Range>) {
        type FnUnmap = unsafe extern "system" fn(*mut c_void, u32, *const D3d12Range);
        let range_ptr = written_range.map_or(ptr::null(), |r| r as *const D3d12Range);
        // SAFETY: ID3D12Resource::Unmap is slot 9.
        unsafe {
            let f: FnUnmap = self.vtbl_fn(9);
            f(self.as_ptr(), 0, range_ptr);
        }
    }

    pub fn get_gpu_virtual_address(&self) -> u64 {
        type FnVa = unsafe extern "system" fn(*mut c_void) -> u64;
        // SAFETY: ID3D12Resource::GetGPUVirtualAddress is slot 11 (returns UINT64 in RAX).
        unsafe {
            let f: FnVa = self.vtbl_fn(11);
            f(self.as_ptr())
        }
    }
}
