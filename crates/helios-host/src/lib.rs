//! Out-of-process multi-VM Vulkan 1.3 execution daemon & runtime (`helios-host`).
//!
//! Strictly implements Helios Specs 03, 04, and 05:
//! - Multi-vendor `HostGpuCapabilities` (NVIDIA, AMD, Intel, CPU)
//! - Bounded chunked `GenSlab<T>` with canonical caps & `SlotState::Poisoned`
//! - Dynamic `16..=64 MiB` `COHERENT_SHM` super-slab importer (`VK_EXT_external_memory_host`)
//! - Zero-allocation `HCMD` command stream replay (`ReplayScratch`) & 22-stage teardown
//! - Unified `HeliosVramLedger` + work-conserving `DrrScheduler` + BLAKE3 `SpirvCas`/`PipelineCas`
//! - WSI / Zero-Copy Present (`HPRS` + `ReadbackShm` + `ReadbackStream`)
//! - Multi-threaded SHM, `AF_VSOCK`, and TCP/TLS 1.3 server with `SandboxMode` isolation

pub mod cache;
pub mod capabilities;
pub mod coherent_shm;
pub mod control_api;
pub mod cuda;
pub mod device;
pub mod present;
pub mod scheduler;
pub mod server;
pub mod slab;
pub mod vram_ledger;

pub use cache::{blake3_hash, DriverCachePartition, PipelineCas, SpirvCas};
pub use capabilities::{GpuVendor, HostGpuCapabilities, HostVulkanInstance, SandboxMode};
pub use coherent_shm::{compute_super_slab_geometry, CoherentShmImporter};
pub use control_api::{spawn_control_api_server, VmRegistry};
pub use cuda::CudaSessionDispatcher;
pub use device::{partition_for_caps, DispatchOutcome, VmVkDevice};
pub use present::PresentIpcClient;
pub use scheduler::{AdmitDecision, DrrScheduler, DEFAULT_QUANTUM_NS};
pub use server::{
    create_shm_host_session, run_shm_session, run_stream_connection, HostConfig, HostServices,
    VmSession,
};
pub use slab::{GenSlab, SlabError};
pub use vram_ledger::{HeliosVramLedger, VmVramSnapshot, VramError};

#[cfg(test)]
mod live_gpu_tests;
