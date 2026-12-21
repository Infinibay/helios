//! Unified Host CUDA Driver API Dispatcher (`0x0A01..=0x0A28`, Specs 02 & 05).
//!
//! Dynamically loads `libcuda.so.1` via `dlopen` on Linux when an NVIDIA driver is present,
//! returning `CUDA_ERROR_NO_DEVICE` gracefully on AMD/Intel/CPU or non-Linux hosts.
//! All `cuMemAlloc` / `cuMemFree` allocations are strictly accounted in the shared
//! `HeliosVramLedger` alongside Vulkan `DEVICE_LOCAL` VRAM, validated for pointer bounds,
//! isolated per owning SHM queue, and synchronized without holding a global session mutex.

use crate::vram_ledger::HeliosVramLedger;
use helios_proto::codec::{BinReader, BinWriter};
use helios_proto::cuda::{
    CudaRpcReq, CudaRpcResp, CUDA_ERROR_INVALID_HANDLE, CUDA_ERROR_INVALID_VALUE,
    CUDA_ERROR_NOT_SUPPORTED, CUDA_ERROR_NO_DEVICE, CUDA_ERROR_OUT_OF_MEMORY, CUDA_SUCCESS,
};
use helios_proto::events::VramPressureEvent;
use helios_shm::StatusBlockRef;
use parking_lot::Mutex;
#[cfg(target_os = "linux")]
use parking_lot::RwLock;
#[cfg(target_os = "linux")]
use std::collections::HashMap;
#[cfg(target_os = "linux")]
use std::ffi::{c_char, c_int, c_void, CString};
use std::sync::Arc;

mod driver_api;
mod handlers_device_ctx;
mod handlers_memory;
mod handlers_modules;
mod handlers_sync;
mod state;

#[cfg(target_os = "linux")]
use driver_api::*;
use state::*;

/// Output of a single CUDA RPC dispatch call.
pub struct CudaDispatchOutput {
    pub reply_payload: Vec<u8>,
    pub pressure_event: Option<VramPressureEvent>,
}

/// CUDA error code when a guest requests a device ordinal outside its assigned GPU(s).
#[cfg(target_os = "linux")]
const CUDA_ERROR_INVALID_DEVICE: u32 = 101;

/// Per-VM CUDA session state sharing `HeliosVramLedger` with Vulkan.
/// Uses fine-grained internal locking so blocking synchronizations never block sibling queues.
pub struct CudaSessionDispatcher {
    vm_id: String,
    vram_ledger: Arc<HeliosVramLedger>,
    /// Optional `(gpu_index, vulkan_device_uuid)` binding this VM strictly to its assigned GPU
    /// so multi-GPU or mixed-vendor hosts never expose another tenant's CUDA device.
    #[cfg(target_os = "linux")]
    assigned_gpu: Option<(u32, [u8; 16])>,
    #[cfg(target_os = "linux")]
    registry: Mutex<CudaRegistry>,
}

impl CudaSessionDispatcher {
    pub fn new(vm_id: String, vram_ledger: Arc<HeliosVramLedger>) -> Self {
        Self::with_assigned_gpu(vm_id, vram_ledger, None)
    }

    pub fn with_assigned_gpu(
        vm_id: String,
        vram_ledger: Arc<HeliosVramLedger>,
        assigned_gpu: Option<(u32, [u8; 16])>,
    ) -> Self {
        #[cfg(not(target_os = "linux"))]
        let _ = assigned_gpu;
        Self {
            vm_id,
            vram_ledger,
            #[cfg(target_os = "linux")]
            assigned_gpu,
            #[cfg(target_os = "linux")]
            registry: Mutex::new(CudaRegistry {
                initialized: false,
                next_id: 1,
                contexts: HashMap::new(),
            }),
        }
    }

    /// Returns whether `libcuda.so.1` was successfully loaded on this host.
    pub fn is_driver_available() -> bool {
        #[cfg(target_os = "linux")]
        {
            cuda_api().is_some()
        }
        #[cfg(not(target_os = "linux"))]
        {
            false
        }
    }

    /// Reclaims all CUDA contexts (and their allocations, modules, functions, streams, events)
    /// owned by `owner_group_id`, releasing their VRAM in `HeliosVramLedger`.
    pub fn reclaim_for_group(&self, owner_group_id: u64, status_block: Option<StatusBlockRef<'_>>) {
        #[cfg(target_os = "linux")]
        {
            let victims: Vec<Arc<CudaContextEntry>> = {
                let mut reg = self.registry.lock();
                let ids: Vec<u64> = reg
                    .contexts
                    .iter()
                    .filter_map(|(&id, entry)| {
                        (entry.owner_group_id == owner_group_id).then_some(id)
                    })
                    .collect();
                ids.into_iter()
                    .filter_map(|id| reg.contexts.remove(&id))
                    .collect()
            };
            if let Some(api) = cuda_api() {
                for entry in victims {
                    let _ = self.destroy_context_entry(api, &entry, status_block);
                }
            }
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = (owner_group_id, status_block);
        }
    }

    /// Reclaims all CUDA contexts across all queues (called during session teardown).
    pub fn destroy_all(&self, status_block: Option<StatusBlockRef<'_>>) {
        #[cfg(target_os = "linux")]
        {
            let victims: Vec<Arc<CudaContextEntry>> = {
                let mut reg = self.registry.lock();
                reg.contexts.drain().map(|(_, v)| v).collect()
            };
            if let Some(api) = cuda_api() {
                for entry in victims {
                    let _ = self.destroy_context_entry(api, &entry, status_block);
                }
            }
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = status_block;
        }
    }

    pub fn dispatch(
        &self,
        opcode: u16,
        owner_group_id: u64,
        payload: &[u8],
        status_block: Option<StatusBlockRef<'_>>,
    ) -> CudaDispatchOutput {
        let mut r = BinReader::new(payload);
        let req = match CudaRpcReq::decode(opcode, &mut r) {
            Ok(req) => req,
            Err(_) => {
                return Self::encode_resp(
                    CudaRpcResp::Status {
                        cu_result: CUDA_ERROR_INVALID_VALUE,
                    },
                    None,
                );
            }
        };

        #[cfg(target_os = "linux")]
        {
            let (resp, pressure) = self.handle_linux(req, owner_group_id, status_block);
            Self::encode_resp(resp, pressure)
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = (
                req,
                owner_group_id,
                status_block,
                &self.vm_id,
                &self.vram_ledger,
            );
            Self::encode_resp(
                CudaRpcResp::Status {
                    cu_result: CUDA_ERROR_NO_DEVICE,
                },
                None,
            )
        }
    }

    fn encode_resp(
        resp: CudaRpcResp,
        pressure_event: Option<VramPressureEvent>,
    ) -> CudaDispatchOutput {
        let mut w = BinWriter::with_capacity(64);
        let _ = resp.encode(&mut w);
        CudaDispatchOutput {
            reply_payload: w.into_vec(),
            pressure_event,
        }
    }

    #[cfg(target_os = "linux")]
    fn get_owned_ctx(&self, ctx_id: u64, owner_group_id: u64) -> Option<Arc<CudaContextEntry>> {
        let reg = self.registry.lock();
        let entry = reg.contexts.get(&ctx_id)?;
        if entry.owner_group_id != owner_group_id {
            return None;
        }
        Some(Arc::clone(entry))
    }

    #[cfg(target_os = "linux")]
    fn ensure_initialized(&self, api: &CudaDriverApi) {
        let mut reg = self.registry.lock();
        if !reg.initialized {
            // SAFETY: Lazily initialize CUDA driver if guest skipped explicit `cuInit`.
            let _ = unsafe { (api.cuInit)(0) };
            reg.initialized = true;
        }
    }

    #[cfg(target_os = "linux")]
    fn query_func_param_layout(
        api: &CudaDriverApi,
        cu_ctx: CuContext,
        cu_func: CuFunction,
    ) -> Option<(Vec<u32>, Vec<u32>)> {
        let get_info = api.cuFuncGetParamInfo?;
        // SAFETY: `cu_ctx` and `cu_func` are valid CUDA handles.
        unsafe {
            if (api.cuCtxSetCurrent)(cu_ctx) != CUDA_SUCCESS {
                return None;
            }
        }
        let mut offsets = Vec::new();
        let mut sizes = Vec::new();
        for idx in 0..MAX_KERNEL_PARAMS {
            let mut off: usize = 0;
            let mut sz: usize = 0;
            // SAFETY: `cu_func` is valid and `off`/`sz` are stack outputs.
            let rc = unsafe { get_info(cu_func, idx, &mut off, &mut sz) };
            if rc != CUDA_SUCCESS {
                break;
            }
            let Ok(off_u32) = u32::try_from(off) else {
                break;
            };
            let Ok(sz_u32) = u32::try_from(sz) else {
                break;
            };
            offsets.push(off_u32);
            sizes.push(sz_u32);
        }
        Some((offsets, sizes))
    }

    #[cfg(target_os = "linux")]
    fn resolve_assigned_cuda_device(
        &self,
        api: &CudaDriverApi,
    ) -> Result<Option<CuDevice>, CuResult> {
        let Some((fallback_idx, target_uuid)) = self.assigned_gpu else {
            return Ok(None);
        };
        let mut count: c_int = 0;
        // SAFETY: `count` is a valid stack `c_int`.
        let rc = unsafe { (api.cuDeviceGetCount)(&mut count) };
        if rc != CUDA_SUCCESS {
            return Err(rc);
        }
        if count <= 0 {
            return Ok(None);
        }
        if let Some(get_uuid) = api.cuDeviceGetUuid {
            if target_uuid != [0u8; 16] {
                for host_ord in 0..count {
                    let mut dev: CuDevice = 0;
                    // SAFETY: `dev` is a valid stack output.
                    if unsafe { (api.cuDeviceGet)(&mut dev, host_ord) } == CUDA_SUCCESS {
                        let mut uuid = [0u8; 16];
                        // SAFETY: `uuid` is a 16-byte writable buffer matching `CUuuid`.
                        if unsafe { get_uuid(uuid.as_mut_ptr(), dev) } == CUDA_SUCCESS
                            && uuid == target_uuid
                        {
                            return Ok(Some(dev));
                        }
                    }
                }
                // Assigned GPU is not a CUDA device (e.g. AMD/Intel GPU on a mixed-vendor host).
                return Ok(None);
            }
        }
        if (fallback_idx as c_int) < count {
            let mut dev: CuDevice = 0;
            // SAFETY: `dev` is a valid stack output.
            let rc = unsafe { (api.cuDeviceGet)(&mut dev, fallback_idx as c_int) };
            if rc == CUDA_SUCCESS {
                return Ok(Some(dev));
            }
            return Err(rc);
        }
        Ok(None)
    }

    #[cfg(target_os = "linux")]
    fn resolve_guest_ordinal(
        &self,
        api: &CudaDriverApi,
        ordinal: i32,
    ) -> Result<CuDevice, CuResult> {
        if self.assigned_gpu.is_some() {
            if ordinal != 0 {
                return Err(CUDA_ERROR_INVALID_DEVICE);
            }
            return match self.resolve_assigned_cuda_device(api)? {
                Some(dev) => Ok(dev),
                None => Err(CUDA_ERROR_NO_DEVICE),
            };
        }
        let mut dev: CuDevice = 0;
        // SAFETY: `dev` is a valid stack output.
        let rc = unsafe { (api.cuDeviceGet)(&mut dev, ordinal) };
        if rc == CUDA_SUCCESS {
            Ok(dev)
        } else {
            Err(rc)
        }
    }

    #[cfg(target_os = "linux")]
    fn handle_linux(
        &self,
        req: CudaRpcReq,
        queue_id: u64,
        status_block: Option<StatusBlockRef<'_>>,
    ) -> (CudaRpcResp, Option<VramPressureEvent>) {
        let Some(api) = cuda_api() else {
            return (
                CudaRpcResp::Status {
                    cu_result: CUDA_ERROR_NO_DEVICE,
                },
                None,
            );
        };

        match &req {
            CudaRpcReq::Init { .. }
            | CudaRpcReq::DeviceGetCount
            | CudaRpcReq::DeviceGetName { .. }
            | CudaRpcReq::DeviceTotalMem { .. }
            | CudaRpcReq::DeviceGetAttribute { .. }
            | CudaRpcReq::DeviceGetUuid { .. }
            | CudaRpcReq::DeviceGetPciBusId { .. }
            | CudaRpcReq::CtxCreate { .. }
            | CudaRpcReq::CtxDestroy { .. }
            | CudaRpcReq::CtxSynchronize { .. }
            | CudaRpcReq::CtxGetLimit { .. }
            | CudaRpcReq::CtxSetLimit { .. }
            | CudaRpcReq::CtxGetStreamPriorityRange { .. } => {
                self.handle_device_and_context(api, req, queue_id, status_block)
            }
            CudaRpcReq::MemAlloc { .. }
            | CudaRpcReq::MemFree { .. }
            | CudaRpcReq::MemcpyHtoD { .. }
            | CudaRpcReq::MemcpyDtoH { .. }
            | CudaRpcReq::MemcpyDtoD { .. }
            | CudaRpcReq::MemcpyHtoDAsync { .. }
            | CudaRpcReq::MemcpyDtoHAsync { .. }
            | CudaRpcReq::MemcpyDtoDAsync { .. }
            | CudaRpcReq::MemsetD8 { .. }
            | CudaRpcReq::MemsetD32 { .. }
            | CudaRpcReq::MemGetInfo { .. } => self.handle_memory(api, req, queue_id, status_block),
            CudaRpcReq::ModuleLoadData { .. }
            | CudaRpcReq::ModuleUnload { .. }
            | CudaRpcReq::ModuleGetFunction { .. }
            | CudaRpcReq::FuncGetParamInfo { .. }
            | CudaRpcReq::LaunchKernel { .. } => {
                self.handle_modules_and_kernels(api, req, queue_id, status_block)
            }
            CudaRpcReq::StreamCreate { .. }
            | CudaRpcReq::StreamDestroy { .. }
            | CudaRpcReq::StreamSynchronize { .. }
            | CudaRpcReq::StreamWaitEvent { .. }
            | CudaRpcReq::StreamQuery { .. }
            | CudaRpcReq::EventCreate { .. }
            | CudaRpcReq::EventDestroy { .. }
            | CudaRpcReq::EventRecord { .. }
            | CudaRpcReq::EventSynchronize { .. }
            | CudaRpcReq::EventQuery { .. }
            | CudaRpcReq::EventElapsedTime { .. } => {
                self.handle_streams_and_events(api, req, queue_id, status_block)
            }
        }
    }

    #[cfg(target_os = "linux")]
    fn destroy_context_entry(
        &self,
        api: &CudaDriverApi,
        entry: &CudaContextEntry,
        status_block: Option<StatusBlockRef<'_>>,
    ) -> CuResult {
        // Acquire exclusive write lock on `alive` so any in-flight `cu*Synchronize` finishes first.
        let mut alive = entry.alive.write();
        if !*alive {
            return CUDA_SUCCESS;
        }
        *alive = false;
        let mut st = entry.state.lock();
        // SAFETY: `entry.cu_ctx` is owned by this session and no concurrent waiters remain.
        unsafe {
            let _ = (api.cuCtxSetCurrent)(entry.cu_ctx);
            for (_, ev) in st.events.drain() {
                let _ = (api.cuEventDestroy)(ev);
            }
            for (_, s) in st.streams.drain() {
                let _ = (api.cuStreamDestroy)(s);
            }
            st.functions.clear();
            for (_, m) in st.modules.drain() {
                let _ = (api.cuModuleUnload)(m);
            }
            let mut freed_vram = 0u64;
            for (dptr, sz) in st.allocations.drain() {
                let _ = (api.cuMemFree)(dptr);
                freed_vram = freed_vram.saturating_add(sz);
            }
            if freed_vram > 0 {
                let _ = self
                    .vram_ledger
                    .release(&self.vm_id, freed_vram, status_block);
            }
            (api.cuCtxDestroy)(entry.cu_ctx)
        }
    }
}

impl Drop for CudaSessionDispatcher {
    fn drop(&mut self) {
        self.destroy_all(None);
    }
}
