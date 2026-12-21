//! Per-session CUDA context, module, kernel, stream, event, and allocation state tables.

#[cfg(target_os = "linux")]
use super::driver_api::*;
#[cfg(target_os = "linux")]
use parking_lot::{Mutex, RwLock};
#[cfg(target_os = "linux")]
use std::collections::HashMap;
#[cfg(target_os = "linux")]
use std::sync::Arc;

#[cfg(target_os = "linux")]
pub(super) struct CudaFunctionEntry {
    pub(super) module_id: u64,
    pub(super) cu_func: CuFunction,
    /// Optional parameter sizes queried via `cuFuncGetParamInfo` (CUDA 12.3+).
    pub(super) param_sizes: Option<Vec<usize>>,
}

#[cfg(target_os = "linux")]
pub(super) struct CudaContextState {
    /// Owned `dptr -> byte_size` map for bounds validation and exact `HeliosVramLedger` release.
    pub(super) allocations: HashMap<u64, u64>,
    pub(super) modules: HashMap<u64, CuModule>,
    pub(super) functions: HashMap<u64, CudaFunctionEntry>,
    pub(super) streams: HashMap<u64, CuStream>,
    pub(super) events: HashMap<u64, CuEvent>,
}

#[cfg(target_os = "linux")]
impl CudaContextState {
    pub(super) fn is_range_owned(&self, addr: u64, len: u64) -> bool {
        if len == 0 {
            return true;
        }
        let Some(end) = addr.checked_add(len) else {
            return false;
        };
        self.allocations.iter().any(|(&base, &size)| {
            base <= addr
                && base
                    .checked_add(size)
                    .is_some_and(|alloc_end| end <= alloc_end)
        })
    }
}

/// Per-context handle entry with an `alive` RwLock so blocking `cu*Synchronize` waits
/// never hold the global CUDA registry or `VmSession` mutex, while `CtxDestroy` / reclaim
/// waits cleanly for any in-flight synchronize before destroying the native `CUcontext`.
#[cfg(target_os = "linux")]
pub(super) struct CudaContextEntry {
    pub(super) owner_group_id: u64,
    pub(super) cu_ctx: CuContext,
    pub(super) alive: RwLock<bool>,
    pub(super) state: Mutex<CudaContextState>,
}

#[cfg(target_os = "linux")]
// SAFETY: `CudaContextEntry` synchronizes all mutations via `state` and lifetime via `alive`,
// and `cuCtxSetCurrent` binds `cu_ctx` to the calling thread before every CUDA driver call.
unsafe impl Send for CudaContextEntry {}
#[cfg(target_os = "linux")]
// SAFETY: Concurrent access is synchronized via `alive` RwLock and `state` Mutex.
unsafe impl Sync for CudaContextEntry {}

#[cfg(target_os = "linux")]
pub(super) struct CudaRegistry {
    pub(super) initialized: bool,
    pub(super) next_id: u64,
    pub(super) contexts: HashMap<u64, Arc<CudaContextEntry>>,
}

#[cfg(target_os = "linux")]
impl CudaRegistry {
    pub(super) fn alloc_id(&mut self) -> u64 {
        let id = self.next_id;
        self.next_id = self.next_id.wrapping_add(1).max(1);
        id
    }
}
