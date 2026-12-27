//! Shared `Dx12Fixture` (single device, 3 command queues, descriptor heaps, shader cache)
//! and ergonomic D3D12 helpers used across all DX12 test submodules.

#![allow(dead_code)]

use super::ffi::*;
use super::format_hresult;
use crate::backends::CaseOutcome;
use crate::report::TestMetrics;
use crate::watchdog::WatchdogHandle;
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::ffi::{c_void, CString};
use std::ptr;

pub enum BootstrapError {
    Skip(String),
    Fail(String),
}

pub fn map_bootstrap_err(err: BootstrapError) -> CaseOutcome {
    match err {
        BootstrapError::Skip(reason) => CaseOutcome::Skip(reason),
        BootstrapError::Fail(error) => CaseOutcome::Fail {
            error,
            metrics: TestMetrics::default(),
        },
    }
}

pub fn fence_timeout_ms(wd: &WatchdogHandle) -> u32 {
    let three_quarters = wd.timeout_ms().saturating_mul(3) / 4;
    three_quarters.clamp(3_000, 15_000) as u32
}

pub fn heap_props(heap_type: u32) -> D3d12HeapProperties {
    D3d12HeapProperties {
        heap_type,
        cpu_page_property: D3D12_CPU_PAGE_PROPERTY_UNKNOWN,
        memory_pool_preference: D3D12_MEMORY_POOL_UNKNOWN,
        creation_node_mask: 1,
        visible_node_mask: 1,
    }
}

pub fn buffer_desc(size_bytes: u64, flags: u32) -> D3d12ResourceDesc {
    D3d12ResourceDesc {
        dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        alignment: 0,
        width: size_bytes,
        height: 1,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: DXGI_FORMAT_UNKNOWN,
        sample_desc: DxgiSampleDesc {
            count: 1,
            quality: 0,
        },
        layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        flags,
    }
}

pub fn tex2d_desc(
    width: u32,
    height: u32,
    format: u32,
    mip_levels: u16,
    array_size: u16,
    sample_count: u32,
    flags: u32,
) -> D3d12ResourceDesc {
    D3d12ResourceDesc {
        dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        alignment: 0,
        width: width as u64,
        height,
        depth_or_array_size: array_size,
        mip_levels,
        format,
        sample_desc: DxgiSampleDesc {
            count: sample_count,
            quality: 0,
        },
        layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
        flags,
    }
}

pub fn tex3d_desc(
    width: u32,
    height: u32,
    depth: u16,
    format: u32,
    mip_levels: u16,
    flags: u32,
) -> D3d12ResourceDesc {
    D3d12ResourceDesc {
        dimension: D3D12_RESOURCE_DIMENSION_TEXTURE3D,
        alignment: 0,
        width: width as u64,
        height,
        depth_or_array_size: depth,
        mip_levels,
        format,
        sample_desc: DxgiSampleDesc {
            count: 1,
            quality: 0,
        },
        layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
        flags,
    }
}

pub fn clear_value_color(format: u32, color: [f32; 4]) -> D3d12ClearValue {
    D3d12ClearValue {
        format,
        u: D3d12ClearValueUnion { color },
    }
}

pub fn clear_value_ds(format: u32, depth: f32, stencil: u8) -> D3d12ClearValue {
    D3d12ClearValue {
        format,
        u: D3d12ClearValueUnion {
            depth_stencil: D3d12DepthStencilValue { depth, stencil },
        },
    }
}

pub fn viewport(w: u32, h: u32) -> D3d12Viewport {
    D3d12Viewport {
        top_left_x: 0.0,
        top_left_y: 0.0,
        width: w as f32,
        height: h as f32,
        min_depth: 0.0,
        max_depth: 1.0,
    }
}

pub fn scissor_rect(w: u32, h: u32) -> D3d12Rect {
    D3d12Rect {
        left: 0,
        top: 0,
        right: w as i32,
        bottom: h as i32,
    }
}

pub fn root_param_constants(
    shader_register: u32,
    num_32bit_values: u32,
    visibility: u32,
) -> D3d12RootParameter {
    D3d12RootParameter {
        parameter_type: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
        u: D3d12RootParameterUnion {
            constants: D3d12RootConstants {
                shader_register,
                register_space: 0,
                num_32bit_values,
            },
        },
        shader_visibility: visibility,
    }
}

pub fn root_param_inline(param_type: u32, shader_register: u32, visibility: u32) -> D3d12RootParameter {
    D3d12RootParameter {
        parameter_type: param_type,
        u: D3d12RootParameterUnion {
            descriptor: D3d12RootDescriptor {
                shader_register,
                register_space: 0,
            },
        },
        shader_visibility: visibility,
    }
}

pub fn root_param_table(ranges: &[D3d12DescriptorRange], visibility: u32) -> D3d12RootParameter {
    D3d12RootParameter {
        parameter_type: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
        u: D3d12RootParameterUnion {
            descriptor_table: D3d12RootDescriptorTable {
                num_descriptor_ranges: ranges.len() as u32,
                descriptor_ranges: ranges.as_ptr(),
            },
        },
        shader_visibility: visibility,
    }
}

pub fn desc_range(range_type: u32, num_descriptors: u32, base_register: u32) -> D3d12DescriptorRange {
    D3d12DescriptorRange {
        range_type,
        num_descriptors,
        base_shader_register: base_register,
        register_space: 0,
        offset_in_descriptors_from_table_start: D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND,
    }
}

pub fn desc_range1(
    range_type: u32,
    num_descriptors: u32,
    base_register: u32,
    flags: u32,
) -> D3d12DescriptorRange1 {
    D3d12DescriptorRange1 {
        range_type,
        num_descriptors,
        base_shader_register: base_register,
        register_space: 0,
        flags,
        offset_in_descriptors_from_table_start: D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND,
    }
}

pub fn root_param1_table(ranges: &[D3d12DescriptorRange1], visibility: u32) -> D3d12RootParameter1 {
    D3d12RootParameter1 {
        parameter_type: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
        u: D3d12RootParameter1Union {
            descriptor_table: D3d12RootDescriptorTable1 {
                num_descriptor_ranges: ranges.len() as u32,
                descriptor_ranges: ranges.as_ptr(),
            },
        },
        shader_visibility: visibility,
    }
}

pub fn root_param1_constants(
    shader_register: u32,
    num_32bit_values: u32,
    visibility: u32,
) -> D3d12RootParameter1 {
    D3d12RootParameter1 {
        parameter_type: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
        u: D3d12RootParameter1Union {
            constants: D3d12RootConstants {
                shader_register,
                register_space: 0,
                num_32bit_values,
            },
        },
        shader_visibility: visibility,
    }
}

pub fn root_param1_inline(
    param_type: u32,
    shader_register: u32,
    flags: u32,
    visibility: u32,
) -> D3d12RootParameter1 {
    D3d12RootParameter1 {
        parameter_type: param_type,
        u: D3d12RootParameter1Union {
            descriptor: D3d12RootDescriptor1 {
                shader_register,
                register_space: 0,
                flags,
            },
        },
        shader_visibility: visibility,
    }
}

pub fn decode_utf16_z(buf: &[u16]) -> String {
    let len = buf.iter().position(|&c| c == 0).unwrap_or(buf.len());
    String::from_utf16_lossy(&buf[..len]).trim().to_string()
}

pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) & 1) as u32;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let frac = (bits & 0x3FF) as u32;
    let f_bits = if exp == 0 {
        if frac == 0 {
            sign << 31
        } else {
            let mut e = 127 - 14;
            let mut m = frac;
            while (m & 0x400) == 0 {
                m <<= 1;
                e -= 1;
            }
            (sign << 31) | (e << 23) | ((m & 0x3FF) << 13)
        }
    } else if exp == 31 {
        (sign << 31) | (0xFF << 23) | (frac << 13)
    } else {
        (sign << 31) | ((exp + 127 - 15) << 23) | (frac << 13)
    };
    f32::from_bits(f_bits)
}

pub fn decode_r11g11b10_float(packed: u32) -> [f32; 3] {
    fn decode_uf(bits: u32, mant_bits: u32) -> f32 {
        let exp = (bits >> mant_bits) & 0x1F;
        let mant = bits & ((1u32 << mant_bits) - 1);
        if exp == 0 {
            if mant == 0 {
                0.0
            } else {
                (mant as f32) * 2.0f32.powi(-(14 + mant_bits as i32))
            }
        } else if exp == 31 {
            f32::INFINITY
        } else {
            (1.0 + (mant as f32) / ((1u32 << mant_bits) as f32))
                * 2.0f32.powi(exp as i32 - 15)
        }
    }
    [
        decode_uf(packed & 0x7FF, 6),
        decode_uf((packed >> 11) & 0x7FF, 6),
        decode_uf((packed >> 22) & 0x3FF, 5),
    ]
}

fn create_dxgi_factory(libs: &Dx12Libs) -> Result<(ComPtr<TagDxgiFactory>, bool), String> {
    if let Some(f2) = libs.create_dxgi_factory2 {
        for iid in [&IID_IDXGIFACTORY4, &IID_IDXGIFACTORY2] {
            let mut raw: *mut c_void = ptr::null_mut();
            // SAFETY: Valid CreateDXGIFactory2 export with flags=0 and valid out-pointer.
            let hr = unsafe { f2(0, iid, &mut raw) };
            if hr >= 0 {
                // SAFETY: S_OK guarantees a valid AddRef'd IDXGIFactory2/4 pointer.
                if let Some(p) = unsafe { ComPtr::from_raw(raw) } {
                    return Ok((p, true));
                }
            }
        }
    }
    if let Some(f1) = libs.create_dxgi_factory1 {
        for (iid, has_f2) in [
            (&IID_IDXGIFACTORY4, true),
            (&IID_IDXGIFACTORY2, true),
            (&IID_IDXGIFACTORY1, false),
        ] {
            let mut raw: *mut c_void = ptr::null_mut();
            // SAFETY: Valid CreateDXGIFactory1 export and valid out-pointer.
            let hr = unsafe { f1(iid, &mut raw) };
            if hr >= 0 {
                // SAFETY: S_OK guarantees a valid AddRef'd IDXGIFactory pointer.
                if let Some(p) = unsafe { ComPtr::from_raw(raw) } {
                    return Ok((p, has_f2));
                }
            }
        }
    }
    Err("CreateDXGIFactory2 / CreateDXGIFactory1 failed for all factory IIDs".to_string())
}

/// Shared DirectX 12 test fixture created once per `run_tests` invocation.
/// Fields are declared child-first so Rust drops child COM objects before parent device/factory.
pub struct Dx12Fixture {
    shader_cache: RefCell<HashMap<&'static str, ComPtr<TagD3dBlob>>>,
    pub sampler_gpu_heap: ComPtr<TagD3d12DescriptorHeap>,
    pub csu_cpu_heap: ComPtr<TagD3d12DescriptorHeap>,
    pub csu_gpu_heap: ComPtr<TagD3d12DescriptorHeap>,
    pub dsv_heap: ComPtr<TagD3d12DescriptorHeap>,
    pub rtv_heap: ComPtr<TagD3d12DescriptorHeap>,
    pub fence_event: Win32Event,
    pub fence: ComPtr<TagD3d12Fence>,
    pub copy_list: ComPtr<TagD3d12GraphicsCommandList>,
    pub copy_alloc: ComPtr<TagD3d12CommandAllocator>,
    pub compute_list: ComPtr<TagD3d12GraphicsCommandList>,
    pub compute_alloc: ComPtr<TagD3d12CommandAllocator>,
    pub direct_list: ComPtr<TagD3d12GraphicsCommandList>,
    pub direct_alloc: ComPtr<TagD3d12CommandAllocator>,
    pub copy_queue: ComPtr<TagD3d12CommandQueue>,
    pub compute_queue: ComPtr<TagD3d12CommandQueue>,
    pub direct_queue: ComPtr<TagD3d12CommandQueue>,
    pub device: ComPtr<TagD3d12Device>,
    _adapter: ComPtr<TagDxgiAdapter1>,
    pub factory: ComPtr<TagDxgiFactory>,
    pub libs: &'static Dx12Libs,
    pub has_factory2: bool,
    pub adapter_name: String,
    pub vram_mb: f64,
    pub is_software_adapter: bool,
    pub feature_level_name: &'static str,
    pub d3d12_path: String,
    pub dxgi_path: String,
    pub rtv_inc: usize,
    pub dsv_inc: usize,
    pub csu_inc: usize,
    pub sampler_inc: usize,
    rtv_cpu_base: D3d12CpuDescriptorHandle,
    dsv_cpu_base: D3d12CpuDescriptorHandle,
    csu_gpu_cpu_base: D3d12CpuDescriptorHandle,
    csu_gpu_gpu_base: D3d12GpuDescriptorHandle,
    csu_cpu_base: D3d12CpuDescriptorHandle,
    sampler_cpu_base: D3d12CpuDescriptorHandle,
    sampler_gpu_base: D3d12GpuDescriptorHandle,
    fence_val: Cell<u64>,
}

impl Drop for Dx12Fixture {
    fn drop(&mut self) {
        // Best-effort GPU drain across all 3 queues before releasing COM objects.
        for q in [&self.direct_queue, &self.compute_queue, &self.copy_queue] {
            let next = self.fence_val.get().wrapping_add(1);
            self.fence_val.set(next);
            if q.signal(&self.fence, next) >= 0
                && self.fence.get_completed_value() < next
                && self.fence.set_event_on_completion(next, &self.fence_event) >= 0
            {
                // SAFETY: Valid Win32 event handle with bounded timeout.
                unsafe {
                    let _ = WaitForSingleObject(self.fence_event.handle(), 2_000);
                }
            }
        }
    }
}

impl Dx12Fixture {
    pub fn create(wd: &WatchdogHandle) -> Result<Self, BootstrapError> {
        wd.beat("load_dlls", 0);
        let libs = load_dx12_libs().map_err(BootstrapError::Skip)?;

        wd.beat("create_dxgi_factory", 0);
        let (factory, has_factory2) = create_dxgi_factory(libs).map_err(BootstrapError::Fail)?;

        wd.beat("enum_adapters", 0);
        let mut chosen: Option<(ComPtr<TagDxgiAdapter1>, String, f64, bool)> = None;
        let mut fallback_sw: Option<(ComPtr<TagDxgiAdapter1>, String, f64, bool)> = None;

        for idx in 0..16u32 {
            match factory.enum_adapters1(idx) {
                Ok(adapter) => {
                    let desc = adapter.get_desc1().map_err(|hr| {
                        BootstrapError::Fail(format!(
                            "IDXGIAdapter1::GetDesc1({idx}) failed: {}",
                            format_hresult(hr)
                        ))
                    })?;
                    let name = decode_utf16_z(&desc.description);
                    let vram_mb = (desc.dedicated_video_memory as f64) / (1024.0 * 1024.0);
                    let is_sw = (desc.flags & DXGI_ADAPTER_FLAG_SOFTWARE) != 0;
                    if !is_sw && chosen.is_none() {
                        chosen = Some((adapter, name, vram_mb, false));
                        break;
                    } else if is_sw && fallback_sw.is_none() {
                        fallback_sw = Some((adapter, name, vram_mb, true));
                    }
                }
                Err(hr) if hr == DXGI_ERROR_NOT_FOUND => break,
                Err(hr) => {
                    return Err(BootstrapError::Fail(format!(
                        "EnumAdapters1({idx}) failed: {}",
                        format_hresult(hr)
                    )));
                }
            }
        }

        let (adapter, adapter_name, vram_mb, is_software_adapter) = chosen
            .or(fallback_sw)
            .ok_or_else(|| BootstrapError::Fail("DXGI EnumAdapters1 found 0 adapters".to_string()))?;

        wd.beat("create_device", 0);
        let mut dev_raw: *mut c_void = ptr::null_mut();
        let mut fl_name = "12_0";
        // SAFETY: Valid D3D12CreateDevice export and valid IDXGIAdapter1 pointer.
        let mut hr = unsafe {
            (libs.d3d12_create_device)(
                adapter.as_ptr(),
                D3D_FEATURE_LEVEL_12_0,
                &IID_ID3D12DEVICE,
                &mut dev_raw,
            )
        };
        if hr < 0 {
            dev_raw = ptr::null_mut();
            fl_name = "11_0";
            // SAFETY: Fallback to D3D_FEATURE_LEVEL_11_0 with valid adapter pointer.
            hr = unsafe {
                (libs.d3d12_create_device)(
                    adapter.as_ptr(),
                    D3D_FEATURE_LEVEL_11_0,
                    &IID_ID3D12DEVICE,
                    &mut dev_raw,
                )
            };
        }
        if hr < 0 {
            return Err(BootstrapError::Fail(format!(
                "D3D12CreateDevice failed on '{}' (d3d12={}, dxgi={}): {}",
                adapter_name,
                libs.d3d12_path,
                libs.dxgi_path,
                format_hresult(hr)
            )));
        }
        // SAFETY: S_OK guarantees a valid AddRef'd ID3D12Device pointer.
        let device = unsafe { ComPtr::<TagD3d12Device>::from_raw(dev_raw) }.ok_or_else(|| {
            BootstrapError::Fail("D3D12CreateDevice returned S_OK with null device".to_string())
        })?;

        let make_queue = |qt: u32, label: &str| {
            device
                .create_command_queue(&D3d12CommandQueueDesc {
                    queue_type: qt,
                    priority: D3D12_COMMAND_QUEUE_PRIORITY_NORMAL,
                    flags: D3D12_COMMAND_QUEUE_FLAG_NONE,
                    node_mask: 0,
                })
                .map_err(|hr| {
                    BootstrapError::Fail(format!(
                        "CreateCommandQueue({label}) failed: {}",
                        format_hresult(hr)
                    ))
                })
        };

        wd.beat("create_queues", 0);
        let direct_queue = make_queue(D3D12_COMMAND_LIST_TYPE_DIRECT, "DIRECT")?;
        let compute_queue = make_queue(D3D12_COMMAND_LIST_TYPE_COMPUTE, "COMPUTE")?;
        let copy_queue = make_queue(D3D12_COMMAND_LIST_TYPE_COPY, "COPY")?;

        let make_pair = |qt: u32, label: &str| -> Result<
            (ComPtr<TagD3d12CommandAllocator>, ComPtr<TagD3d12GraphicsCommandList>),
            BootstrapError,
        > {
            let alloc = device.create_command_allocator(qt).map_err(|hr| {
                BootstrapError::Fail(format!(
                    "CreateCommandAllocator({label}) failed: {}",
                    format_hresult(hr)
                ))
            })?;
            let list = device.create_command_list(0, qt, &alloc).map_err(|hr| {
                BootstrapError::Fail(format!(
                    "CreateCommandList({label}) failed: {}",
                    format_hresult(hr)
                ))
            })?;
            let chr = list.close();
            if chr < 0 {
                return Err(BootstrapError::Fail(format!(
                    "Initial CommandList::Close({label}) failed: {}",
                    format_hresult(chr)
                )));
            }
            Ok((alloc, list))
        };

        wd.beat("create_cmdlists", 0);
        let (direct_alloc, direct_list) = make_pair(D3D12_COMMAND_LIST_TYPE_DIRECT, "DIRECT")?;
        let (compute_alloc, compute_list) = make_pair(D3D12_COMMAND_LIST_TYPE_COMPUTE, "COMPUTE")?;
        let (copy_alloc, copy_list) = make_pair(D3D12_COMMAND_LIST_TYPE_COPY, "COPY")?;

        wd.beat("create_fence", 0);
        let fence = device
            .create_fence(0, D3D12_FENCE_FLAG_NONE)
            .map_err(|hr| BootstrapError::Fail(format!("CreateFence failed: {}", format_hresult(hr))))?;
        let fence_event = Win32Event::new().map_err(BootstrapError::Fail)?;

        wd.beat("create_descriptor_heaps", 0);
        let make_heap = |ht: u32, count: u32, flags: u32, label: &str| {
            device
                .create_descriptor_heap(&D3d12DescriptorHeapDesc {
                    heap_type: ht,
                    num_descriptors: count,
                    flags,
                    node_mask: 0,
                })
                .map_err(|hr| {
                    BootstrapError::Fail(format!(
                        "CreateDescriptorHeap({label}) failed: {}",
                        format_hresult(hr)
                    ))
                })
        };

        let rtv_heap = make_heap(D3D12_DESCRIPTOR_HEAP_TYPE_RTV, 32, D3D12_DESCRIPTOR_HEAP_FLAG_NONE, "RTV")?;
        let dsv_heap = make_heap(D3D12_DESCRIPTOR_HEAP_TYPE_DSV, 8, D3D12_DESCRIPTOR_HEAP_FLAG_NONE, "DSV")?;
        let csu_gpu_heap = make_heap(
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            256,
            D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            "CBV_SRV_UAV_GPU",
        )?;
        let csu_cpu_heap = make_heap(
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            256,
            D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
            "CBV_SRV_UAV_CPU",
        )?;
        let sampler_gpu_heap = make_heap(
            D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
            32,
            D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            "SAMPLER_GPU",
        )?;

        let rtv_inc = device.get_descriptor_handle_increment_size(D3D12_DESCRIPTOR_HEAP_TYPE_RTV) as usize;
        let dsv_inc = device.get_descriptor_handle_increment_size(D3D12_DESCRIPTOR_HEAP_TYPE_DSV) as usize;
        let csu_inc = device.get_descriptor_handle_increment_size(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
        let sampler_inc = device.get_descriptor_handle_increment_size(D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER) as usize;

        let rtv_cpu_base = rtv_heap.get_cpu_descriptor_handle_for_heap_start();
        let dsv_cpu_base = dsv_heap.get_cpu_descriptor_handle_for_heap_start();
        let csu_gpu_cpu_base = csu_gpu_heap.get_cpu_descriptor_handle_for_heap_start();
        let csu_gpu_gpu_base = csu_gpu_heap.get_gpu_descriptor_handle_for_heap_start();
        let csu_cpu_base = csu_cpu_heap.get_cpu_descriptor_handle_for_heap_start();
        let sampler_cpu_base = sampler_gpu_heap.get_cpu_descriptor_handle_for_heap_start();
        let sampler_gpu_base = sampler_gpu_heap.get_gpu_descriptor_handle_for_heap_start();

        Ok(Self {
            shader_cache: RefCell::new(HashMap::new()),
            sampler_gpu_heap,
            csu_cpu_heap,
            csu_gpu_heap,
            dsv_heap,
            rtv_heap,
            fence_event,
            fence,
            copy_list,
            copy_alloc,
            compute_list,
            compute_alloc,
            direct_list,
            direct_alloc,
            copy_queue,
            compute_queue,
            direct_queue,
            device,
            _adapter: adapter,
            factory,
            libs,
            has_factory2,
            adapter_name,
            vram_mb,
            is_software_adapter,
            feature_level_name: fl_name,
            d3d12_path: libs.d3d12_path.clone(),
            dxgi_path: libs.dxgi_path.clone(),
            rtv_inc,
            dsv_inc,
            csu_inc,
            sampler_inc,
            rtv_cpu_base,
            dsv_cpu_base,
            csu_gpu_cpu_base,
            csu_gpu_gpu_base,
            csu_cpu_base,
            sampler_cpu_base,
            sampler_gpu_base,
            fence_val: Cell::new(0),
        })
    }

    // ---- Descriptor handle indexing ----

    #[inline]
    pub fn rtv_cpu(&self, slot: usize) -> D3d12CpuDescriptorHandle {
        D3d12CpuDescriptorHandle {
            ptr: self.rtv_cpu_base.ptr + slot * self.rtv_inc,
        }
    }

    #[inline]
    pub fn dsv_cpu(&self, slot: usize) -> D3d12CpuDescriptorHandle {
        D3d12CpuDescriptorHandle {
            ptr: self.dsv_cpu_base.ptr + slot * self.dsv_inc,
        }
    }

    #[inline]
    pub fn csu_gpu_cpu(&self, slot: usize) -> D3d12CpuDescriptorHandle {
        D3d12CpuDescriptorHandle {
            ptr: self.csu_gpu_cpu_base.ptr + slot * self.csu_inc,
        }
    }

    #[inline]
    pub fn csu_gpu_gpu(&self, slot: usize) -> D3d12GpuDescriptorHandle {
        D3d12GpuDescriptorHandle {
            ptr: self.csu_gpu_gpu_base.ptr + (slot * self.csu_inc) as u64,
        }
    }

    #[inline]
    pub fn csu_cpu_cpu(&self, slot: usize) -> D3d12CpuDescriptorHandle {
        D3d12CpuDescriptorHandle {
            ptr: self.csu_cpu_base.ptr + slot * self.csu_inc,
        }
    }

    #[inline]
    pub fn sampler_gpu_cpu(&self, slot: usize) -> D3d12CpuDescriptorHandle {
        D3d12CpuDescriptorHandle {
            ptr: self.sampler_cpu_base.ptr + slot * self.sampler_inc,
        }
    }

    #[inline]
    pub fn sampler_gpu_gpu(&self, slot: usize) -> D3d12GpuDescriptorHandle {
        D3d12GpuDescriptorHandle {
            ptr: self.sampler_gpu_base.ptr + (slot * self.sampler_inc) as u64,
        }
    }

    // ---- Metrics helpers ----

    pub fn pass(&self, notes: impl Into<String>) -> CaseOutcome {
        CaseOutcome::Pass(TestMetrics {
            vram_mb: Some(self.vram_mb),
            notes: notes.into(),
            ..TestMetrics::default()
        })
    }

    pub fn fail(&self, error: impl Into<String>) -> CaseOutcome {
        CaseOutcome::Fail {
            error: error.into(),
            metrics: TestMetrics {
                vram_mb: Some(self.vram_mb),
                notes: format!("adapter='{}'", self.adapter_name),
                ..TestMetrics::default()
            },
        }
    }

    // ---- Fence & Queue submission helpers ----

    pub fn next_fence_value(&self) -> u64 {
        let v = self.fence_val.get() + 1;
        self.fence_val.set(v);
        v
    }

    #[allow(clippy::too_many_arguments)]
    pub fn wait_fence_on(
        &self,
        fence: &ComPtr<TagD3d12Fence>,
        event: &Win32Event,
        target: u64,
        timeout_ms: u32,
        stage: &str,
        frame: u64,
        wd: &WatchdogHandle,
    ) -> Result<(), String> {
        wd.beat(stage, frame);
        if fence.get_completed_value() >= target {
            return Ok(());
        }
        let hr = fence.set_event_on_completion(target, event);
        if hr < 0 {
            return Err(format!(
                "ID3D12Fence::SetEventOnCompletion({target}) failed: {}",
                format_hresult(hr)
            ));
        }
        // SAFETY: Valid Win32 event handle with bounded timeout.
        let rc = unsafe { WaitForSingleObject(event.handle(), timeout_ms) };
        match rc {
            WAIT_OBJECT_0 => Ok(()),
            WAIT_TIMEOUT => {
                let completed = fence.get_completed_value();
                let removed = self.device.get_device_removed_reason();
                Err(format!(
                    "D3D12 fence timeout after {timeout_ms}ms at stage={stage} frame={frame} \
                     (completed={completed}, target={target}, removed_reason={})",
                    format_hresult(removed)
                ))
            }
            other => {
                // SAFETY: GetLastError has no preconditions.
                let err = unsafe { GetLastError() };
                Err(format!(
                    "WaitForSingleObject returned 0x{other:08X} (GetLastError={err})"
                ))
            }
        }
    }

    pub fn wait_shared_fence(
        &self,
        target: u64,
        stage: &str,
        frame: u64,
        wd: &WatchdogHandle,
    ) -> Result<(), String> {
        self.wait_fence_on(
            &self.fence,
            &self.fence_event,
            target,
            fence_timeout_ms(wd),
            stage,
            frame,
            wd,
        )
    }

    pub fn signal_and_wait_queue(
        &self,
        queue: &ComPtr<TagD3d12CommandQueue>,
        stage: &str,
        frame: u64,
        wd: &WatchdogHandle,
    ) -> Result<u64, String> {
        let v = self.next_fence_value();
        let hr = queue.signal(&self.fence, v);
        if hr < 0 {
            return Err(format!(
                "CommandQueue::Signal({v}) failed at {stage}: {}",
                format_hresult(hr)
            ));
        }
        self.wait_shared_fence(v, stage, frame, wd)?;
        Ok(v)
    }

    pub fn reset_direct(&self) -> Result<(), String> {
        let hr = self.direct_alloc.reset();
        if hr < 0 {
            return Err(format!("DIRECT CommandAllocator::Reset failed: {}", format_hresult(hr)));
        }
        let hr = self.direct_list.reset(&self.direct_alloc, None);
        if hr < 0 {
            return Err(format!("DIRECT CommandList::Reset failed: {}", format_hresult(hr)));
        }
        Ok(())
    }

    pub fn close_and_exec_direct(&self, wd: &WatchdogHandle, stage: &str) -> Result<(), String> {
        let hr = self.direct_list.close();
        if hr < 0 {
            return Err(format!("DIRECT CommandList::Close failed: {}", format_hresult(hr)));
        }
        self.direct_queue.execute_command_list(&self.direct_list);
        self.signal_and_wait_queue(&self.direct_queue, stage, 0, wd)?;
        Ok(())
    }

    pub fn reset_compute(&self) -> Result<(), String> {
        let hr = self.compute_alloc.reset();
        if hr < 0 {
            return Err(format!("COMPUTE CommandAllocator::Reset failed: {}", format_hresult(hr)));
        }
        let hr = self.compute_list.reset(&self.compute_alloc, None);
        if hr < 0 {
            return Err(format!("COMPUTE CommandList::Reset failed: {}", format_hresult(hr)));
        }
        Ok(())
    }

    pub fn close_and_exec_compute(&self, wd: &WatchdogHandle, stage: &str) -> Result<(), String> {
        let hr = self.compute_list.close();
        if hr < 0 {
            return Err(format!("COMPUTE CommandList::Close failed: {}", format_hresult(hr)));
        }
        self.compute_queue.execute_command_list(&self.compute_list);
        self.signal_and_wait_queue(&self.compute_queue, stage, 0, wd)?;
        Ok(())
    }

    pub fn reset_copy(&self) -> Result<(), String> {
        let hr = self.copy_alloc.reset();
        if hr < 0 {
            return Err(format!("COPY CommandAllocator::Reset failed: {}", format_hresult(hr)));
        }
        let hr = self.copy_list.reset(&self.copy_alloc, None);
        if hr < 0 {
            return Err(format!("COPY CommandList::Reset failed: {}", format_hresult(hr)));
        }
        Ok(())
    }

    pub fn close_and_exec_copy(&self, wd: &WatchdogHandle, stage: &str) -> Result<(), String> {
        let hr = self.copy_list.close();
        if hr < 0 {
            return Err(format!("COPY CommandList::Close failed: {}", format_hresult(hr)));
        }
        self.copy_queue.execute_command_list(&self.copy_list);
        self.signal_and_wait_queue(&self.copy_queue, stage, 0, wd)?;
        Ok(())
    }

    // ---- Resource creation & map/unmap helpers ----

    pub fn create_buffer(
        &self,
        heap_type: u32,
        size: u64,
        flags: u32,
        initial_state: u32,
    ) -> Result<ComPtr<TagD3d12Resource>, String> {
        self.device
            .create_committed_resource(
                &heap_props(heap_type),
                D3D12_HEAP_FLAG_NONE,
                &buffer_desc(size, flags),
                initial_state,
                None,
            )
            .map_err(|hr| {
                format!(
                    "CreateCommittedResource(buf size={size} heap={heap_type} flags={flags}) failed: {}",
                    format_hresult(hr)
                )
            })
    }

    pub fn create_upload_buffer_with_bytes(&self, data: &[u8]) -> Result<ComPtr<TagD3d12Resource>, String> {
        let size = data.len().max(256) as u64;
        let buf = self.create_buffer(
            D3D12_HEAP_TYPE_UPLOAD,
            size,
            D3D12_RESOURCE_FLAG_NONE,
            D3D12_RESOURCE_STATE_GENERIC_READ,
        )?;
        self.write_upload_buffer(&buf, data)?;
        Ok(buf)
    }

    pub fn write_upload_buffer(&self, buf: &ComPtr<TagD3d12Resource>, data: &[u8]) -> Result<(), String> {
        let zero = D3d12Range { begin: 0, end: 0 };
        let ptr = buf
            .map(Some(&zero))
            .map_err(|hr| format!("UPLOAD Map failed: {}", format_hresult(hr)))?;
        // SAFETY: Buffer is mapped and sized >= data.len().
        unsafe {
            ptr::copy_nonoverlapping(data.as_ptr(), ptr, data.len());
        }
        buf.unmap(None);
        Ok(())
    }

    pub fn read_readback_buffer(&self, buf: &ComPtr<TagD3d12Resource>, len: usize) -> Result<Vec<u8>, String> {
        let read_range = D3d12Range { begin: 0, end: len };
        let zero = D3d12Range { begin: 0, end: 0 };
        let ptr = buf
            .map(Some(&read_range))
            .map_err(|hr| format!("READBACK Map failed: {}", format_hresult(hr)))?;
        let mut out = vec![0u8; len];
        // SAFETY: Buffer is mapped after fence wait and sized >= len.
        unsafe {
            ptr::copy_nonoverlapping(ptr, out.as_mut_ptr(), len);
        }
        buf.unmap(Some(&zero));
        Ok(out)
    }

    pub fn create_tex2d(
        &self,
        desc: &D3d12ResourceDesc,
        initial_state: u32,
        clear_value: Option<&D3d12ClearValue>,
    ) -> Result<ComPtr<TagD3d12Resource>, String> {
        self.device
            .create_committed_resource(
                &heap_props(D3D12_HEAP_TYPE_DEFAULT),
                D3D12_HEAP_FLAG_NONE,
                desc,
                initial_state,
                clear_value,
            )
            .map_err(|hr| {
                format!(
                    "CreateCommittedResource(tex {}x{} fmt={} mips={} arr={} msaa={}) failed: {}",
                    desc.width,
                    desc.height,
                    desc.format,
                    desc.mip_levels,
                    desc.depth_or_array_size,
                    desc.sample_desc.count,
                    format_hresult(hr)
                )
            })
    }

    /// Read back a single subresource of a texture into a CPU byte buffer.
    /// Returns `(bytes, row_pitch, width, height)` where `bytes` starts at footprint offset 0.
    pub fn readback_texture_subresource(
        &self,
        tex: &ComPtr<TagD3d12Resource>,
        desc: &D3d12ResourceDesc,
        subresource: u32,
        current_state: u32,
        wd: &WatchdogHandle,
    ) -> Result<(Vec<u8>, D3d12PlacedSubresourceFootprint), String> {
        let (layout, _num_rows, _row_size, total_bytes) =
            self.device.get_copyable_footprints_subresource(desc, subresource);
        let rb_size = total_bytes.max(256);
        let rb = self.create_buffer(
            D3D12_HEAP_TYPE_READBACK,
            rb_size,
            D3D12_RESOURCE_FLAG_NONE,
            D3D12_RESOURCE_STATE_COPY_DEST,
        )?;

        self.reset_direct()?;
        self.direct_list.resource_barrier_transition_subresource(
            tex,
            subresource,
            current_state,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        );
        let dst_loc = D3d12TextureCopyLocation {
            resource: rb.as_ptr(),
            copy_type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            u: D3d12TextureCopyLocationUnion {
                placed_footprint: layout,
            },
        };
        let src_loc = D3d12TextureCopyLocation {
            resource: tex.as_ptr(),
            copy_type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            u: D3d12TextureCopyLocationUnion {
                subresource_index: subresource,
            },
        };
        self.direct_list
            .copy_texture_region(&dst_loc, 0, 0, 0, &src_loc, None);
        self.direct_list.resource_barrier_transition_subresource(
            tex,
            subresource,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
            current_state,
        );
        self.close_and_exec_direct(wd, "readback_texture")?;

        let raw = self.read_readback_buffer(&rb, rb_size as usize)?;
        let off = layout.offset as usize;
        let data = if off > 0 && off < raw.len() {
            raw[off..].to_vec()
        } else {
            raw
        };
        Ok((data, layout))
    }

    // ---- Shader compilation, Root Signatures & PSOs ----

    pub fn compile_hlsl(
        &self,
        cache_key: &'static str,
        source: &str,
        entry: &str,
        target: &str,
    ) -> Result<ComPtr<TagD3dBlob>, String> {
        if let Some(blob) = self.shader_cache.borrow().get(cache_key) {
            return Ok(blob.clone_ref());
        }
        let c_entry = CString::new(entry).map_err(|_| "invalid entry NUL".to_string())?;
        let c_target = CString::new(target).map_err(|_| "invalid target NUL".to_string())?;
        let mut code_raw: *mut c_void = ptr::null_mut();
        let mut err_raw: *mut c_void = ptr::null_mut();
        // SAFETY: Valid D3DCompile export, valid source slice, valid NUL-terminated ASCII strings.
        let hr = unsafe {
            (self.libs.d3d_compile)(
                source.as_ptr().cast(),
                source.len(),
                ptr::null(),
                ptr::null(),
                ptr::null(),
                c_entry.as_ptr(),
                c_target.as_ptr(),
                0,
                0,
                &mut code_raw,
                &mut err_raw,
            )
        };
        // SAFETY: Optional COM error blob returned by D3DCompile.
        let err_blob = unsafe { ComPtr::<TagD3dBlob>::from_raw(err_raw) };
        if hr < 0 {
            let msg = err_blob
                .as_ref()
                .map(|b| String::from_utf8_lossy(b.as_bytes()).trim().to_string())
                .unwrap_or_default();
            return Err(format!(
                "D3DCompile({cache_key}, {target}) failed: {} {msg}",
                format_hresult(hr)
            ));
        }
        // SAFETY: S_OK guarantees a valid AddRef'd ID3DBlob pointer.
        let blob = unsafe { ComPtr::<TagD3dBlob>::from_raw(code_raw) }
            .ok_or_else(|| format!("D3DCompile({cache_key}) returned null blob"))?;
        let cloned = blob.clone_ref();
        self.shader_cache.borrow_mut().insert(cache_key, blob);
        Ok(cloned)
    }

    pub fn create_root_signature(
        &self,
        params: &[D3d12RootParameter],
        static_samplers: &[D3d12StaticSamplerDesc],
        flags: u32,
    ) -> Result<ComPtr<TagD3d12RootSignature>, String> {
        let desc = D3d12RootSignatureDesc {
            num_parameters: params.len() as u32,
            parameters: if params.is_empty() {
                ptr::null()
            } else {
                params.as_ptr()
            },
            num_static_samplers: static_samplers.len() as u32,
            static_samplers: if static_samplers.is_empty() {
                ptr::null()
            } else {
                static_samplers.as_ptr()
            },
            flags,
        };
        let mut blob_raw: *mut c_void = ptr::null_mut();
        let mut err_raw: *mut c_void = ptr::null_mut();
        // SAFETY: Valid D3D12SerializeRootSignature export and valid desc pointer.
        let hr = unsafe {
            (self.libs.d3d12_serialize_root_signature)(
                &desc,
                D3D_ROOT_SIGNATURE_VERSION_1,
                &mut blob_raw,
                &mut err_raw,
            )
        };
        // SAFETY: Optional COM error blob.
        let err_blob = unsafe { ComPtr::<TagD3dBlob>::from_raw(err_raw) };
        if hr < 0 {
            let msg = err_blob
                .as_ref()
                .map(|b| String::from_utf8_lossy(b.as_bytes()).trim().to_string())
                .unwrap_or_default();
            return Err(format!(
                "D3D12SerializeRootSignature failed: {} {msg}",
                format_hresult(hr)
            ));
        }
        // SAFETY: S_OK guarantees valid serialized blob.
        let blob = unsafe { ComPtr::<TagD3dBlob>::from_raw(blob_raw) }
            .ok_or_else(|| "D3D12SerializeRootSignature returned null blob".to_string())?;
        self.device
            .create_root_signature(0, blob.as_bytes())
            .map_err(|hr| format!("CreateRootSignature failed: {}", format_hresult(hr)))
    }

    pub fn create_compute_pso(
        &self,
        rs: &ComPtr<TagD3d12RootSignature>,
        cs: &ComPtr<TagD3dBlob>,
    ) -> Result<ComPtr<TagD3d12PipelineState>, String> {
        let desc = D3d12ComputePipelineStateDesc {
            root_signature: rs.as_ptr(),
            cs: cs.bytecode(),
            node_mask: 0,
            cached_pso: D3d12CachedPipelineState::default(),
            flags: 0,
        };
        self.device
            .create_compute_pipeline_state(&desc)
            .map_err(|hr| format!("CreateComputePipelineState failed: {}", format_hresult(hr)))
    }

    pub fn create_graphics_pso(
        &self,
        desc: &D3d12GraphicsPipelineStateDesc,
    ) -> Result<ComPtr<TagD3d12PipelineState>, String> {
        self.device
            .create_graphics_pipeline_state(desc)
            .map_err(|hr| format!("CreateGraphicsPipelineState failed: {}", format_hresult(hr)))
    }

    pub fn create_root_signature_v1_1(
        &self,
        params: &[D3d12RootParameter1],
        static_samplers: &[D3d12StaticSamplerDesc],
        flags: u32,
    ) -> Result<ComPtr<TagD3d12RootSignature>, String> {
        let ser_fn = self
            .libs
            .d3d12_serialize_versioned_root_signature
            .ok_or_else(|| {
                "d3d12.dll does not export D3D12SerializeVersionedRootSignature".to_string()
            })?;
        let desc = D3d12VersionedRootSignatureDesc {
            version: D3D_ROOT_SIGNATURE_VERSION_1_1,
            u: D3d12VersionedRootSignatureUnion {
                desc_1_1: D3d12RootSignatureDesc1 {
                    num_parameters: params.len() as u32,
                    parameters: if params.is_empty() {
                        ptr::null()
                    } else {
                        params.as_ptr()
                    },
                    num_static_samplers: static_samplers.len() as u32,
                    static_samplers: if static_samplers.is_empty() {
                        ptr::null()
                    } else {
                        static_samplers.as_ptr()
                    },
                    flags,
                },
            },
        };
        let mut blob_raw: *mut c_void = ptr::null_mut();
        let mut err_raw: *mut c_void = ptr::null_mut();
        // SAFETY: Valid D3D12SerializeVersionedRootSignature export and valid desc pointer.
        let hr = unsafe { ser_fn(&desc, &mut blob_raw, &mut err_raw) };
        // SAFETY: Optional COM error blob.
        let err_blob = unsafe { ComPtr::<TagD3dBlob>::from_raw(err_raw) };
        if hr < 0 {
            let msg = err_blob
                .as_ref()
                .map(|b| String::from_utf8_lossy(b.as_bytes()).trim().to_string())
                .unwrap_or_default();
            return Err(format!(
                "D3D12SerializeVersionedRootSignature(v1.1) failed: {} {msg}",
                format_hresult(hr)
            ));
        }
        // SAFETY: S_OK guarantees valid serialized blob.
        let blob = unsafe { ComPtr::<TagD3dBlob>::from_raw(blob_raw) }
            .ok_or_else(|| "D3D12SerializeVersionedRootSignature returned null blob".to_string())?;
        self.device
            .create_root_signature(0, blob.as_bytes())
            .map_err(|hr| format!("CreateRootSignature(v1.1) failed: {}", format_hresult(hr)))
    }

    pub fn check_format_srv_support(&self, format: u32) -> bool {
        let mut data = D3d12FeatureDataFormatSupport {
            format,
            support1: 0,
            support2: 0,
        };
        if self
            .device
            .check_feature_support(D3D12_FEATURE_FORMAT_SUPPORT, &mut data)
            < 0
        {
            return false;
        }
        (data.support1 & D3D12_FORMAT_SUPPORT1_SHADER_SAMPLE) != 0
    }

    pub fn check_format_rtv_support(&self, format: u32) -> bool {
        let mut data = D3d12FeatureDataFormatSupport {
            format,
            support1: 0,
            support2: 0,
        };
        if self
            .device
            .check_feature_support(D3D12_FEATURE_FORMAT_SUPPORT, &mut data)
            < 0
        {
            return false;
        }
        (data.support1 & D3D12_FORMAT_SUPPORT1_RENDER_TARGET) != 0
    }

    pub fn check_msaa_support(&self, format: u32, sample_count: u32) -> bool {
        let mut data = D3d12FeatureDataMultisampleQualityLevels {
            format,
            sample_count,
            flags: 0,
            num_quality_levels: 0,
        };
        if self
            .device
            .check_feature_support(D3D12_FEATURE_MULTISAMPLE_QUALITY_LEVELS, &mut data)
            < 0
        {
            return false;
        }
        data.num_quality_levels > 0
    }
}

// ---- Reusable HLSL SM5 Shaders ----

/// Fullscreen triangle VS (no vertex buffer required; generates UV [0..1]).
pub const HLSL_VS_FULLSCREEN: &str = r#"
struct VSOut {
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};
VSOut main(uint vid : SV_VertexID) {
    VSOut o;
    float2 uv = float2((vid << 1) & 2, vid & 2);
    o.uv = uv;
    o.pos = float4(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.5, 1.0);
    return o;
}
"#;

/// Solid-color PS driven by 4 float root constants at register(b0).
pub const HLSL_PS_SOLID_CONST: &str = r#"
cbuffer ColorCB : register(b0) {
    float4 gColor;
};
float4 main() : SV_Target0 {
    return gColor;
}
"#;

/// Center-box / half-quad VS driven by root constants (posMinX, posMinY, posMaxX, posMaxY, z).
pub const HLSL_VS_RECT_CONST: &str = r#"
cbuffer RectCB : register(b0) {
    float4 gRect;   // minX, minY, maxX, maxY in NDC
    float4 gColor;
    float4 gExtra;  // x = depth z
};
struct VSOut {
    float4 pos   : SV_Position;
    float4 color : COLOR0;
};
VSOut main(uint vid : SV_VertexID) {
    float2 corners[6] = {
        float2(gRect.x, gRect.y),
        float2(gRect.x, gRect.w),
        float2(gRect.z, gRect.w),
        float2(gRect.x, gRect.y),
        float2(gRect.z, gRect.w),
        float2(gRect.z, gRect.y)
    };
    VSOut o;
    o.pos = float4(corners[vid % 6], gExtra.x, 1.0);
    o.color = gColor;
    return o;
}
"#;

/// Pass-through vertex color PS.
pub const HLSL_PS_COLOR_IN: &str = r#"
struct PSIn {
    float4 pos   : SV_Position;
    float4 color : COLOR0;
};
float4 main(PSIn i) : SV_Target0 {
    return i.color;
}
"#;

/// Uint solid PS for `DXGI_FORMAT_R32_UINT` render target.
pub const HLSL_PS_UINT_CONST: &str = r#"
cbuffer UintCB : register(b0) {
    uint4 gVal;
};
uint main() : SV_Target0 {
    return gVal.x;
}
"#;

/// Sample Texture2D(t0) with static point sampler(s0) and add constant offset from b0.
pub const HLSL_PS_SAMPLE_TEX_ADD: &str = r#"
Texture2D<float4> gTex : register(t0);
SamplerState gSamp : register(s0);
cbuffer AddCB : register(b0) {
    float4 gAdd;
};
struct PSIn {
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};
float4 main(PSIn i) : SV_Target0 {
    return gTex.Sample(gSamp, i.uv) + gAdd;
}
"#;

/// Compute shader: increments `uav[tid] += 1` (64 threads/group, inline Root UAV u0).
pub const HLSL_CS_UAV_INC: &str = r#"
RWStructuredBuffer<uint> gOut : register(u0);
[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    gOut[tid.x] = gOut[tid.x] + 1u;
}
"#;

/// Compute shader: non-commutative affine transform `uav[tid] = uav[tid] * gMul + gAdd`.
pub const HLSL_CS_UAV_AFFINE: &str = r#"
cbuffer ParamCB : register(b0) {
    uint gMul;
    uint gAdd;
    uint gOffset;
    uint gCount;
};
RWStructuredBuffer<uint> gBuf : register(u0);
[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    if (tid.x < gCount) {
        uint idx = gOffset + tid.x;
        gBuf[idx] = gBuf[idx] * gMul + gAdd;
    }
}
"#;

/// Compute shader: reads SRV buffer `t0`, writes `src[i] ^ gXor + gAdd` into UAV `u0`.
pub const HLSL_CS_SRV_TO_UAV: &str = r#"
cbuffer ParamCB : register(b0) {
    uint gXor;
    uint gAdd;
    uint gCount;
    uint gPad;
};
StructuredBuffer<uint> gIn : register(t0);
RWStructuredBuffer<uint> gOut : register(u0);
[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    if (tid.x < gCount) {
        gOut[tid.x] = (gIn[tid.x] ^ gXor) + gAdd;
    }
}
"#;
