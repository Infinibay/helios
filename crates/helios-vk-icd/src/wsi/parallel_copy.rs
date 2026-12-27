//! Persistent striped parallel `COHERENT_SHM` (PCIe BAR2) reader pool.
//!
//! On Windows guests (`ivshmem.sys` mapping PCIe BAR2 as uncacheable `UC`), a single core
//! saturates at ~230 MB/s (~36 ms for a 1920×1080 frame). Reading disjoint horizontal row
//! bands across 4–6 persistent threads multiplies BAR2 MMIO throughput without per-frame
//! thread creation overhead, keeping fused AVX2/SSE4.1 RGBA→BGRA swizzle inside each band.

use super::pixels::{
    copy_rows_format_to_bgra, copy_rows_format_to_bgra_from_ptr, format_bytes_per_pixel,
    stream_copy_from_shm,
};
use parking_lot::{Condvar, Mutex};
use std::slice;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};

/// Minimum readback byte size before engaging multi-threaded BAR2 striping.
const PARALLEL_THRESHOLD_BYTES: usize = 512 * 1024;
/// Upper bound on striped reader threads (balances BAR2 concurrency against CPU overhead).
const MAX_SHM_COPY_THREADS: usize = 6;

#[derive(Clone, Copy)]
enum StripeKind {
    #[cfg_attr(not(any(target_os = "windows", test)), allow(dead_code))]
    Rows {
        src_ptr: usize,
        dst_ptr: usize,
        src_stride: usize,
        dst_stride: usize,
        width: usize,
        total_rows: usize,
        format: i32,
    },
    FlatBytes {
        src_ptr: usize,
        dst_ptr: usize,
        total_bytes: usize,
    },
}

#[derive(Clone, Copy)]
struct StripeJob {
    kind: StripeKind,
    workers: usize,
}

struct PoolState {
    job: Option<StripeJob>,
    generation: u64,
}

struct ParallelShmPool {
    dispatch_lock: Mutex<()>,
    state: Arc<(Mutex<PoolState>, Condvar)>,
    done_remaining: Arc<AtomicUsize>,
    done_notify: Arc<(Mutex<()>, Condvar)>,
    worker_count: usize,
}

impl ParallelShmPool {
    fn global() -> &'static Self {
        static POOL: OnceLock<ParallelShmPool> = OnceLock::new();
        POOL.get_or_init(Self::new)
    }

    fn new() -> Self {
        let worker_count = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .clamp(1, MAX_SHM_COPY_THREADS);
        let state = Arc::new((
            Mutex::new(PoolState {
                job: None,
                generation: 0,
            }),
            Condvar::new(),
        ));
        let done_remaining = Arc::new(AtomicUsize::new(0));
        let done_notify = Arc::new((Mutex::new(()), Condvar::new()));

        crate::pin_icd_module_on_windows();
        for worker_idx in 1..worker_count {
            let st = Arc::clone(&state);
            let rem = Arc::clone(&done_remaining);
            let dn = Arc::clone(&done_notify);
            let _ = std::thread::Builder::new()
                .name(format!("helios-shm-rd-{worker_idx}"))
                .spawn(move || {
                    let mut last_gen = 0u64;
                    loop {
                        let job = {
                            let mut guard = st.0.lock();
                            while guard.generation == last_gen {
                                st.1.wait(&mut guard);
                            }
                            last_gen = guard.generation;
                            guard.job
                        };
                        if let Some(j) = job {
                            if worker_idx < j.workers {
                                // SAFETY: Caller holds `dispatch_lock` and blocks until all
                                // workers finish before invalidating `src_ptr`/`dst_ptr`.
                                unsafe { execute_stripe(&j, worker_idx) };
                            }
                            if rem.fetch_sub(1, Ordering::AcqRel) == 1 {
                                let _g = dn.0.lock();
                                dn.1.notify_one();
                            }
                        }
                    }
                });
        }

        Self {
            dispatch_lock: Mutex::new(()),
            state,
            done_remaining,
            done_notify,
            worker_count,
        }
    }

    /// Executes `job` synchronously across `job.workers` threads (calling thread runs stripe 0)
    /// and guarantees every helper thread has finished before returning.
    ///
    /// # Safety
    /// All pointers inside `job` must remain valid for disjoint stripe reads/writes until return.
    unsafe fn run_sync(&self, job: StripeJob) {
        let helpers = self.worker_count.saturating_sub(1);
        if helpers == 0 || job.workers <= 1 {
            unsafe { execute_stripe(&job, 0) };
            return;
        }
        let _dispatch_guard = self.dispatch_lock.lock();
        self.done_remaining.store(helpers, Ordering::Release);
        {
            let mut st = self.state.0.lock();
            st.job = Some(job);
            st.generation = st.generation.wrapping_add(1);
            self.state.1.notify_all();
        }
        // Calling thread immediately executes stripe 0 in parallel with helpers.
        unsafe { execute_stripe(&job, 0) };

        // Brief spin before sleeping on condvar so fast copies avoid a kernel wait.
        for _ in 0..256 {
            if self.done_remaining.load(Ordering::Acquire) == 0 {
                return;
            }
            std::hint::spin_loop();
        }
        let mut done_guard = self.done_notify.0.lock();
        while self.done_remaining.load(Ordering::Acquire) != 0 {
            self.done_notify.1.wait(&mut done_guard);
        }
    }
}

/// Executes one disjoint stripe of `job`.
///
/// # Safety
/// Caller guarantees valid, non-overlapping bounds for the full job range and disjointness
/// across all `stripe_idx in 0..job.workers`.
unsafe fn execute_stripe(job: &StripeJob, stripe_idx: usize) {
    match job.kind {
        StripeKind::Rows {
            src_ptr,
            dst_ptr,
            src_stride,
            dst_stride,
            width,
            total_rows,
            format,
        } => {
            let y0 = (total_rows * stripe_idx) / job.workers;
            let y1 = (total_rows * (stripe_idx + 1)) / job.workers;
            if y0 >= y1 {
                return;
            }
            let band_rows = y1 - y0;
            let src_bpp = format_bytes_per_pixel(format);
            let src_band_len = (band_rows - 1) * src_stride + width * src_bpp;
            let dst_band_len = (band_rows - 1) * dst_stride + width * 4;
            // SAFETY: Validated non-overlapping row band `[y0..y1)` within caller's buffers.
            unsafe {
                let s_ptr = (src_ptr as *const u8).add(y0 * src_stride);
                let d_ptr = (dst_ptr as *mut u8).add(y0 * dst_stride);
                let d_slice = slice::from_raw_parts_mut(d_ptr, dst_band_len);
                let _ = copy_rows_format_to_bgra_from_ptr(
                    s_ptr,
                    src_band_len,
                    src_stride,
                    d_slice,
                    dst_stride,
                    width,
                    band_rows,
                    format,
                );
            }
        }
        StripeKind::FlatBytes {
            src_ptr,
            dst_ptr,
            total_bytes,
        } => {
            let b0 = ((total_bytes * stripe_idx) / job.workers) & !63;
            let b1 = if stripe_idx + 1 == job.workers {
                total_bytes
            } else {
                ((total_bytes * (stripe_idx + 1)) / job.workers) & !63
            };
            if b0 >= b1 {
                return;
            }
            // SAFETY: Disjoint 64-byte-aligned byte band `[b0..b1)` within validated buffers.
            unsafe {
                stream_copy_from_shm(
                    (src_ptr as *const u8).add(b0),
                    (dst_ptr as *mut u8).add(b0),
                    b1 - b0,
                    false,
                );
            }
        }
    }
}

/// Copies a `width × height` image band from a raw `COHERENT_SHM` pointer into 32bpp BGRA8
/// `dst`.
///
/// - When `cached_wb` is `true` (e.g. `helios_shm.sys` `MmCached` Write-Back BAR2), runs single-
///   threaded cached AVX2 directly at 20–30 GB/s (~0.35 ms for 1080p) with zero worker wakeups.
/// - When `cached_wb` is `false` (legacy Red Hat `ivshmem.sys` `UC` or `WC`), stripes across
///   `ParallelShmPool` when `>= 512 KiB` using `VMOVNTDQA` streaming loads.
///
/// Returns `(copied_ok, threads_used)`.
///
/// # Safety
/// `src_ptr` must be valid for reads of `src_len` bytes and not overlap `dst`.
#[cfg_attr(not(any(target_os = "windows", test)), allow(dead_code))]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn parallel_copy_rows_format_from_shm(
    src_ptr: *const u8,
    src_len: usize,
    src_stride: usize,
    dst: &mut [u8],
    dst_stride: usize,
    width: usize,
    height: usize,
    format: i32,
    cached_wb: bool,
) -> (bool, usize) {
    let src_bpp = format_bytes_per_pixel(format);
    let Some(src_row_bytes) = width.checked_mul(src_bpp) else {
        return (false, 1);
    };
    let Some(dst_row_bytes) = width.checked_mul(4) else {
        return (false, 1);
    };
    if dst_row_bytes == 0 || height == 0 {
        return (true, 1);
    }
    if src_ptr.is_null() || src_stride < src_row_bytes || dst_stride < dst_row_bytes {
        return (false, 1);
    }
    let Some(src_needed) = (height - 1)
        .checked_mul(src_stride)
        .and_then(|v| v.checked_add(src_row_bytes))
    else {
        return (false, 1);
    };
    let Some(dst_needed) = (height - 1)
        .checked_mul(dst_stride)
        .and_then(|v| v.checked_add(dst_row_bytes))
    else {
        return (false, 1);
    };
    if src_len < src_needed || dst.len() < dst_needed {
        return (false, 1);
    }

    if cached_wb {
        // SAFETY: `src_needed <= src_len` validated above; Write-Back `MmCached` memory runs at
        // full cached AVX2/memcpy bandwidth on a single core with zero thread-pool wakeup cost.
        let src_slice = unsafe { slice::from_raw_parts(src_ptr, src_needed) };
        let ok = copy_rows_format_to_bgra(
            src_slice, src_stride, dst, dst_stride, width, height, format,
        );
        return (ok, 1);
    }

    let pool = ParallelShmPool::global();
    if src_needed < PARALLEL_THRESHOLD_BYTES || height < 16 || pool.worker_count <= 1 {
        // SAFETY: Bounds validated above.
        let ok = unsafe {
            copy_rows_format_to_bgra_from_ptr(
                src_ptr, src_len, src_stride, dst, dst_stride, width, height, format,
            )
        };
        return (ok, 1);
    }

    let workers = pool.worker_count.min(height / 8).max(1);
    let job = StripeJob {
        kind: StripeKind::Rows {
            src_ptr: src_ptr as usize,
            dst_ptr: dst.as_mut_ptr() as usize,
            src_stride,
            dst_stride,
            width,
            total_rows: height,
            format,
        },
        workers,
    };
    // SAFETY: Bounds `[0..src_needed)` and `[0..dst_needed)` verified above; `run_sync` joins
    // all workers before returning.
    unsafe { pool.run_sync(job) };
    (true, workers)
}

/// Copies raw bytes (e.g., an `RLE4`-compacted `ReadbackShm` payload) from `COHERENT_SHM`
/// into cached guest RAM `dst`. Uses single-threaded cached `memcpy` when `cached_wb` is `true`,
/// or stripes across `ParallelShmPool` (`VMOVNTDQA`) when `>= 512 KiB` on UC/WC BAR2.
/// Returns `threads_used`.
///
/// # Safety
/// `src_ptr` must be valid for reads of `dst.len()` bytes and not overlap `dst`.
pub(super) unsafe fn parallel_copy_bytes_from_shm(
    src_ptr: *const u8,
    dst: &mut [u8],
    cached_wb: bool,
) -> usize {
    if dst.is_empty() {
        return 1;
    }
    if cached_wb {
        // SAFETY: Caller guarantees `src_ptr` is valid for `dst.len()` non-overlapping bytes.
        unsafe { core::ptr::copy_nonoverlapping(src_ptr, dst.as_mut_ptr(), dst.len()) };
        return 1;
    }
    let pool = ParallelShmPool::global();
    if dst.len() < PARALLEL_THRESHOLD_BYTES || pool.worker_count <= 1 {
        // SAFETY: Caller validates `src_ptr` for `dst.len()` bytes.
        unsafe { stream_copy_from_shm(src_ptr, dst.as_mut_ptr(), dst.len(), false) };
        return 1;
    }
    let workers = pool.worker_count;
    let job = StripeJob {
        kind: StripeKind::FlatBytes {
            src_ptr: src_ptr as usize,
            dst_ptr: dst.as_mut_ptr() as usize,
            total_bytes: dst.len(),
        },
        workers,
    };
    // SAFETY: Caller validates `src_ptr` and `dst`; `run_sync` joins before returning.
    unsafe { pool.run_sync(job) };
    workers
}
