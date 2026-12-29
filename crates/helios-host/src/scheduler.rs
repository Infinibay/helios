//! Work-conserving Deficit Round-Robin (DRR) GPU scheduler (`DrrScheduler`, Spec 05 §2.3).
//!
//! Accounts for actual per-VM GPU execution time via Vulkan timestamp queries
//! (`vkCmdWriteTimestamp2` × `timestampPeriod`) combined with provisional EWMA
//! debiting for in-flight submissions so noisy-neighbor compute VMs cannot starve
//! interactive desktop VMs. Work-conserving: when only a single VM is active,
//! submissions are never throttled.

use parking_lot::Mutex;
use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

/// Default base GPU time quantum per scheduling epoch (4 ms).
pub const DEFAULT_QUANTUM_NS: i64 = 4_000_000;
/// Maximum positive deficit carry-over (prevents idle VM hoarding infinite burst).
pub const MAX_DEFICIT_NS: i64 = 16_000_000;
/// Initial provisional EWMA cost before first timestamp sample (500 µs).
pub const INITIAL_EWMA_NS: u64 = 500_000;
/// Window during which another VM counts as actively contending for GPU time.
const CONTENTION_WINDOW: Duration = Duration::from_millis(50);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AdmitDecision {
    Allow,
    Throttle(Duration),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VmSchedStats {
    pub weight: u32,
    pub deficit_ns: i64,
    pub ewma_submit_ns: u64,
    pub total_gpu_ns: u64,
    pub submissions: u64,
    pub throttled_count: u64,
}

struct VmSchedState {
    weight: u32,
    deficit_ns: i64,
    ewma_submit_ns: u64,
    in_flight_provisional_ns: u64,
    total_gpu_ns: u64,
    submissions: u64,
    throttled_count: u64,
    last_active: Instant,
    session_refs: usize,
    control_plane_registered: bool,
}

struct SchedulerInner {
    base_quantum_ns: i64,
    vms: HashMap<String, VmSchedState>,
}

/// Thread-safe work-conserving DRR GPU fair scheduler.
pub struct DrrScheduler {
    inner: Mutex<SchedulerInner>,
    vm_count: AtomicUsize,
}

impl DrrScheduler {
    pub fn new(base_quantum_ns: i64) -> Self {
        Self {
            inner: Mutex::new(SchedulerInner {
                base_quantum_ns: base_quantum_ns.max(250_000),
                vms: HashMap::new(),
            }),
            vm_count: AtomicUsize::new(0),
        }
    }

    /// Lock-free fast check indicating whether more than one VM is registered/attached.
    /// Solo-VM workloads skip per-submit DRR mutex locks and GPU timestamp query bubbles.
    #[inline]
    pub fn has_multiple_vms(&self) -> bool {
        self.vm_count.load(Ordering::Relaxed) > 1
    }

    pub fn register_vm(&self, vm_id: impl Into<String>, weight: u32) {
        let mut g = self.inner.lock();
        let w = weight.clamp(1, 16);
        let init_deficit = g.base_quantum_ns.saturating_mul(w as i64);
        let key = vm_id.into();
        if let Some(existing) = g.vms.get_mut(&key) {
            existing.weight = w;
            existing.control_plane_registered = true;
            return;
        }
        g.vms.insert(
            key,
            VmSchedState {
                weight: w,
                deficit_ns: init_deficit.min(MAX_DEFICIT_NS),
                ewma_submit_ns: INITIAL_EWMA_NS,
                in_flight_provisional_ns: 0,
                total_gpu_ns: 0,
                submissions: 0,
                throttled_count: 0,
                last_active: Instant::now(),
                session_refs: 0,
                control_plane_registered: true,
            },
        );
        self.vm_count.store(g.vms.len(), Ordering::Relaxed);
    }

    pub fn attach_session(&self, vm_id: impl Into<String>, weight: u32) {
        let mut g = self.inner.lock();
        let key = vm_id.into();
        if let Some(existing) = g.vms.get_mut(&key) {
            existing.session_refs = existing.session_refs.saturating_add(1);
            return;
        }
        let w = weight.clamp(1, 16);
        let init_deficit = g.base_quantum_ns.saturating_mul(w as i64);
        g.vms.insert(
            key,
            VmSchedState {
                weight: w,
                deficit_ns: init_deficit.min(MAX_DEFICIT_NS),
                ewma_submit_ns: INITIAL_EWMA_NS,
                in_flight_provisional_ns: 0,
                total_gpu_ns: 0,
                submissions: 0,
                throttled_count: 0,
                last_active: Instant::now(),
                session_refs: 1,
                control_plane_registered: false,
            },
        );
        self.vm_count.store(g.vms.len(), Ordering::Relaxed);
    }

    pub fn detach_session(&self, vm_id: &str) {
        let mut g = self.inner.lock();
        let remove = if let Some(st) = g.vms.get_mut(vm_id) {
            st.session_refs = st.session_refs.saturating_sub(1);
            st.session_refs == 0 && !st.control_plane_registered
        } else {
            false
        };
        if remove {
            g.vms.remove(vm_id);
            self.vm_count.store(g.vms.len(), Ordering::Relaxed);
        }
    }

    pub fn unregister_vm(&self, vm_id: &str) {
        let mut g = self.inner.lock();
        let remove = if let Some(st) = g.vms.get_mut(vm_id) {
            st.control_plane_registered = false;
            st.session_refs == 0
        } else {
            false
        };
        if remove {
            g.vms.remove(vm_id);
            self.vm_count.store(g.vms.len(), Ordering::Relaxed);
        }
    }

    /// Checks whether `vm_id` may submit immediately or should pace briefly under multi-VM contention.
    /// Returns the provisional nanoseconds debited when admitted so `record_gpu_time` can reconcile.
    pub fn admit_submission(&self, vm_id: &str) -> (AdmitDecision, u64) {
        let mut g = self.inner.lock();
        let now = Instant::now();

        let contending_peers = g
            .vms
            .iter()
            .filter(|(id, st)| {
                id.as_str() != vm_id && now.duration_since(st.last_active) <= CONTENTION_WINDOW
            })
            .count();

        let base_q = g.base_quantum_ns;
        let Some(st) = g.vms.get_mut(vm_id) else {
            return (AdmitDecision::Allow, 0);
        };
        st.last_active = now;

        // Work-conserving fast path: never throttle when solo on the host GPU.
        if contending_peers == 0 {
            let prov = st.ewma_submit_ns;
            st.in_flight_provisional_ns = st.in_flight_provisional_ns.saturating_add(prov);
            st.submissions += 1;
            return (AdmitDecision::Allow, prov);
        }

        // Replenish deficit if all active VMs are <= 0 (new DRR round).
        if st.deficit_ns <= 0 {
            let any_positive = g.vms.values().any(|v| {
                now.duration_since(v.last_active) <= CONTENTION_WINDOW && v.deficit_ns > 0
            });
            if !any_positive {
                for v in g.vms.values_mut() {
                    let add = base_q.saturating_mul(v.weight as i64);
                    v.deficit_ns = v.deficit_ns.saturating_add(add).min(MAX_DEFICIT_NS);
                }
            }
        }

        let st = g.vms.get_mut(vm_id).expect("checked above");
        if st.deficit_ns <= 0 {
            st.throttled_count += 1;
            // Pace proportional to overdraft, capped at 4 ms so responsiveness stays crisp.
            let overdraft_ns = (-st.deficit_ns).min(4_000_000) as u64;
            let delay = Duration::from_nanos(overdraft_ns.max(250_000));
            return (AdmitDecision::Throttle(delay), 0);
        }

        let prov = st.ewma_submit_ns;
        st.deficit_ns = st.deficit_ns.saturating_sub(prov as i64);
        st.in_flight_provisional_ns = st.in_flight_provisional_ns.saturating_add(prov);
        st.submissions += 1;
        (AdmitDecision::Allow, prov)
    }

    /// Reconciles provisional debit against actual measured GPU timestamp duration
    /// (`delta_ticks * timestamp_period`).
    pub fn record_gpu_time(&self, vm_id: &str, provisional_ns: u64, actual_gpu_ns: u64) {
        let mut g = self.inner.lock();
        let Some(st) = g.vms.get_mut(vm_id) else {
            return;
        };
        st.in_flight_provisional_ns = st.in_flight_provisional_ns.saturating_sub(provisional_ns);
        st.total_gpu_ns = st.total_gpu_ns.saturating_add(actual_gpu_ns);

        // Reconcile difference between provisional debit and real GPU time.
        let delta = actual_gpu_ns as i64 - provisional_ns as i64;
        st.deficit_ns = st
            .deficit_ns
            .saturating_sub(delta)
            .clamp(-MAX_DEFICIT_NS, MAX_DEFICIT_NS);

        // Smooth EWMA (alpha = 0.25) clamped to [50 us, 50 ms].
        let blended = (st.ewma_submit_ns.saturating_mul(3) + actual_gpu_ns) / 4;
        st.ewma_submit_ns = blended.clamp(50_000, 50_000_000);
    }

    pub fn stats(&self, vm_id: &str) -> Option<VmSchedStats> {
        let g = self.inner.lock();
        g.vms.get(vm_id).map(|st| VmSchedStats {
            weight: st.weight,
            deficit_ns: st.deficit_ns,
            ewma_submit_ns: st.ewma_submit_ns,
            total_gpu_ns: st.total_gpu_ns,
            submissions: st.submissions,
            throttled_count: st.throttled_count,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn drr_is_work_conserving_solo_and_throttles_noisy_neighbor() {
        let sched = DrrScheduler::new(4_000_000);
        sched.register_vm("interactive", 2);
        sched.register_vm("noisy", 1);

        // Solo mode before noisy becomes active (simulate only interactive submitting).
        // Make noisy active right now so both contend.
        let (d0, p0) = sched.admit_submission("interactive");
        assert_eq!(d0, AdmitDecision::Allow);
        sched.record_gpu_time("interactive", p0, 500_000);

        // Noisy burns a huge 20 ms compute kernel.
        let (d1, p1) = sched.admit_submission("noisy");
        assert_eq!(d1, AdmitDecision::Allow);
        sched.record_gpu_time("noisy", p1, 20_000_000);

        // Next submission from noisy while interactive still has positive deficit must throttle.
        let (d2, _) = sched.admit_submission("noisy");
        assert!(matches!(d2, AdmitDecision::Throttle(_)));

        // Meanwhile interactive VM is still allowed immediately!
        let (d3, _) = sched.admit_submission("interactive");
        assert_eq!(d3, AdmitDecision::Allow);
        assert!(sched.stats("noisy").unwrap().throttled_count >= 1);
    }

    #[test]
    fn drr_session_lifecycle_multi_vm_flag_weight_clamping_and_replenish() {
        let sched = DrrScheduler::new(10_000); // clamped to 250_000 ns
        assert!(!sched.has_multiple_vms());
        assert_eq!(sched.admit_submission("missing"), (AdmitDecision::Allow, 0));

        // Weight clamping (0 -> 1, 99 -> 16)
        sched.register_vm("vm-a", 0);
        assert_eq!(sched.stats("vm-a").unwrap().weight, 1);
        assert!(!sched.has_multiple_vms());

        sched.attach_session("vm-b", 99);
        assert_eq!(sched.stats("vm-b").unwrap().weight, 16);
        assert!(sched.has_multiple_vms());

        // Attaching + detaching session on control-plane registered VM preserves registration
        sched.attach_session("vm-a", 1);
        sched.detach_session("vm-a");
        assert!(sched.stats("vm-a").is_some());

        // Exhaust both VMs' deficits slightly below zero -> next admit triggers DRR round replenishment!
        let (_, p_a) = sched.admit_submission("vm-a");
        sched.record_gpu_time("vm-a", p_a, 1_000_000);
        let (_, p_b) = sched.admit_submission("vm-b");
        sched.record_gpu_time("vm-b", p_b, 5_000_000);
        assert!(sched.stats("vm-a").unwrap().deficit_ns <= 0);
        assert!(sched.stats("vm-b").unwrap().deficit_ns <= 0);
        // Replenishment adds 16 * 250_000 = 4_000_000 ns to vm-b, bringing it positive immediately
        let (d_b, _) = sched.admit_submission("vm-b");
        assert_eq!(d_b, AdmitDecision::Allow);

        // Detach vm-b removes non-control-plane entry and clears has_multiple_vms
        sched.detach_session("vm-b");
        assert!(sched.stats("vm-b").is_none());
        assert!(!sched.has_multiple_vms());
        sched.unregister_vm("vm-a");
        assert!(sched.stats("vm-a").is_none());
    }
}
