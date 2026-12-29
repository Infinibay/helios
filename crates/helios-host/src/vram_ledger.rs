//! Unified multi-VM VRAM governance (`HeliosVramLedger`, Spec 05 §2.1–§2.2).
//!
//! Tracks `DEVICE_LOCAL` Vulkan allocations, swapchain backing images, and future CUDA
//! allocations under one per-VM elastic soft/hard quota while keeping `COHERENT_SHM`
//! host RAM strictly separate. Mirrors live usage and canonical 3-level `VramPressureLevel`
//! (`0=Normal`, `1=Elevated`, `2=Critical`) into `HostStatusBlock` CL1.

use helios_proto::events::{VramPressureEvent, VramPressureLevel};
use helios_shm::StatusBlockRef;
use parking_lot::Mutex;
use std::collections::HashMap;

/// Default cooperative reclaim deadline advertised in `VramPressureEvent` (Spec 05 §2.2).
pub const DEFAULT_PRESSURE_DEADLINE_MS: u32 = 200;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VmVramSnapshot {
    pub used_bytes: u64,
    pub soft_limit_bytes: u64,
    pub hard_limit_bytes: u64,
    pub pressure_level: VramPressureLevel,
    pub pressure_seq: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VramReserveOutcome {
    pub snapshot: VmVramSnapshot,
    /// Set when the reservation crossed upward into `Elevated` or `Critical` pressure.
    pub pressure_event: Option<VramPressureEvent>,
}

#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum VramError {
    #[error("unknown VM session '{0}' in VRAM ledger")]
    UnknownVm(String),
    #[error("VM '{vm_id}' hard VRAM quota exceeded: used={used} + req={requested} > hard={hard}")]
    HardQuotaExceeded {
        vm_id: String,
        used: u64,
        requested: u64,
        hard: u64,
    },
    #[error(
        "host physical VRAM pool exhausted: total={total} + req={requested} > host_cap={host_cap}"
    )]
    HostPoolExhausted {
        total: u64,
        requested: u64,
        host_cap: u64,
    },
}

struct VmBudgetEntry {
    soft_limit_bytes: u64,
    hard_limit_bytes: u64,
    used_bytes: u64,
    pressure_level: VramPressureLevel,
    pressure_seq: u64,
    session_refs: usize,
    control_plane_registered: bool,
}

impl VmBudgetEntry {
    fn compute_level(&self) -> VramPressureLevel {
        // Critical at >= 95% of hard limit; Elevated at >= soft limit.
        let critical_threshold = self.hard_limit_bytes.saturating_mul(95) / 100;
        if self.used_bytes >= critical_threshold && critical_threshold > 0 {
            VramPressureLevel::Critical
        } else if self.used_bytes >= self.soft_limit_bytes && self.soft_limit_bytes > 0 {
            VramPressureLevel::Elevated
        } else {
            VramPressureLevel::Normal
        }
    }

    fn snapshot(&self) -> VmVramSnapshot {
        VmVramSnapshot {
            used_bytes: self.used_bytes,
            soft_limit_bytes: self.soft_limit_bytes,
            hard_limit_bytes: self.hard_limit_bytes,
            pressure_level: self.pressure_level,
            pressure_seq: self.pressure_seq,
        }
    }
}

struct LedgerInner {
    host_total_vram_bytes: u64,
    total_allocated_bytes: u64,
    vms: HashMap<String, VmBudgetEntry>,
}

/// Thread-safe unified host VRAM ledger shared across all VM sessions.
pub struct HeliosVramLedger {
    inner: Mutex<LedgerInner>,
}

impl HeliosVramLedger {
    pub fn new(host_total_vram_bytes: u64) -> Self {
        Self {
            inner: Mutex::new(LedgerInner {
                host_total_vram_bytes,
                total_allocated_bytes: 0,
                vms: HashMap::new(),
            }),
        }
    }

    pub fn host_total_vram_bytes(&self) -> u64 {
        self.inner.lock().host_total_vram_bytes
    }

    pub fn total_allocated_bytes(&self) -> u64 {
        self.inner.lock().total_allocated_bytes
    }

    /// Registers or updates a VM's elastic soft & hard VRAM limits (control-plane owner).
    pub fn register_vm(
        &self,
        vm_id: impl Into<String>,
        soft_limit_bytes: u64,
        hard_limit_bytes: u64,
    ) -> VmVramSnapshot {
        let mut g = self.inner.lock();
        let hard = hard_limit_bytes
            .min(g.host_total_vram_bytes)
            .max(16 * 1024 * 1024);
        let soft = soft_limit_bytes.min(hard);
        let entry = g.vms.entry(vm_id.into()).or_insert(VmBudgetEntry {
            soft_limit_bytes: soft,
            hard_limit_bytes: hard,
            used_bytes: 0,
            pressure_level: VramPressureLevel::Normal,
            pressure_seq: 0,
            session_refs: 0,
            control_plane_registered: true,
        });
        entry.soft_limit_bytes = soft;
        entry.hard_limit_bytes = hard;
        entry.control_plane_registered = true;
        entry.pressure_level = entry.compute_level();
        entry.snapshot()
    }

    /// Attaches a `VmSession` reference to `vm_id`, preserving any existing control-plane
    /// limits and `used_bytes` so ephemeral `AF_VSOCK`/TCP sessions never reset or remove
    /// a live VM's VRAM budget on disconnect.
    pub fn attach_session(
        &self,
        vm_id: impl Into<String>,
        default_soft_bytes: u64,
        default_hard_bytes: u64,
    ) -> VmVramSnapshot {
        let mut g = self.inner.lock();
        let hard = default_hard_bytes
            .min(g.host_total_vram_bytes)
            .max(16 * 1024 * 1024);
        let soft = default_soft_bytes.min(hard);
        let key = vm_id.into();
        if let Some(entry) = g.vms.get_mut(&key) {
            entry.session_refs = entry.session_refs.saturating_add(1);
            entry.snapshot()
        } else {
            let entry = VmBudgetEntry {
                soft_limit_bytes: soft,
                hard_limit_bytes: hard,
                used_bytes: 0,
                pressure_level: VramPressureLevel::Normal,
                pressure_seq: 0,
                session_refs: 1,
                control_plane_registered: false,
            };
            let snap = entry.snapshot();
            g.vms.insert(key, entry);
            snap
        }
    }

    /// Releases one `VmSession` reference; removes the ledger entry only when `session_refs == 0`
    /// and the VM is not held open by control-plane registration.
    pub fn detach_session(&self, vm_id: &str) -> u64 {
        let mut g = self.inner.lock();
        let should_remove = if let Some(entry) = g.vms.get_mut(vm_id) {
            entry.session_refs = entry.session_refs.saturating_sub(1);
            entry.session_refs == 0 && !entry.control_plane_registered
        } else {
            false
        };
        if should_remove {
            if let Some(entry) = g.vms.remove(vm_id) {
                g.total_allocated_bytes = g.total_allocated_bytes.saturating_sub(entry.used_bytes);
                return entry.used_bytes;
            }
        }
        0
    }

    /// Unregisters a VM from control-plane ownership; removes the entry immediately once no
    /// active sessions remain (and releases any remaining accounted VRAM).
    pub fn unregister_vm(&self, vm_id: &str) -> u64 {
        let mut g = self.inner.lock();
        let should_remove = if let Some(entry) = g.vms.get_mut(vm_id) {
            entry.control_plane_registered = false;
            entry.session_refs == 0
        } else {
            false
        };
        if should_remove {
            if let Some(entry) = g.vms.remove(vm_id) {
                g.total_allocated_bytes = g.total_allocated_bytes.saturating_sub(entry.used_bytes);
                return entry.used_bytes;
            }
        }
        0
    }

    pub fn snapshot(&self, vm_id: &str) -> Option<VmVramSnapshot> {
        let g = self.inner.lock();
        g.vms.get(vm_id).map(VmBudgetEntry::snapshot)
    }

    /// Returns a snapshot of every currently registered VM for control-plane telemetry.
    pub fn all_vm_snapshots(&self) -> Vec<(String, VmVramSnapshot)> {
        let g = self.inner.lock();
        g.vms
            .iter()
            .map(|(k, v)| (k.clone(), v.snapshot()))
            .collect()
    }

    /// Dynamically updates an existing VM's soft and hard VRAM policy limits.
    pub fn update_vm_policy(
        &self,
        vm_id: &str,
        soft_limit_bytes: u64,
        hard_limit_bytes: u64,
        status_block: Option<StatusBlockRef<'_>>,
    ) -> Result<VmVramSnapshot, VramError> {
        let mut g = self.inner.lock();
        let host_cap = g.host_total_vram_bytes;
        let Some(entry) = g.vms.get_mut(vm_id) else {
            return Err(VramError::UnknownVm(vm_id.to_owned()));
        };
        let hard = hard_limit_bytes.min(host_cap).max(16 * 1024 * 1024);
        let soft = soft_limit_bytes.min(hard);
        entry.soft_limit_bytes = soft;
        entry.hard_limit_bytes = hard;
        let new_level = entry.compute_level();
        if new_level != entry.pressure_level {
            entry.pressure_level = new_level;
            entry.pressure_seq = entry.pressure_seq.wrapping_add(1);
        }
        let snap = entry.snapshot();
        drop(g);
        if let Some(sb) = status_block {
            mirror_snapshot(sb, &snap);
        }
        Ok(snap)
    }

    /// Attempts to reserve `bytes` of `DEVICE_LOCAL` VRAM for `vm_id`.
    /// Mirrors updated telemetry into `status_block` (if SHM is attached).
    pub fn try_reserve(
        &self,
        vm_id: &str,
        bytes: u64,
        status_block: Option<StatusBlockRef<'_>>,
    ) -> Result<VramReserveOutcome, VramError> {
        let mut g = self.inner.lock();
        let host_cap = g.host_total_vram_bytes;
        let total_now = g.total_allocated_bytes;

        let Some(entry) = g.vms.get(vm_id) else {
            return Err(VramError::UnknownVm(vm_id.to_owned()));
        };
        let new_vm_used = entry.used_bytes.saturating_add(bytes);
        if new_vm_used > entry.hard_limit_bytes {
            return Err(VramError::HardQuotaExceeded {
                vm_id: vm_id.to_owned(),
                used: entry.used_bytes,
                requested: bytes,
                hard: entry.hard_limit_bytes,
            });
        }
        let new_total = total_now.saturating_add(bytes);
        if new_total > host_cap {
            return Err(VramError::HostPoolExhausted {
                total: total_now,
                requested: bytes,
                host_cap,
            });
        }

        g.total_allocated_bytes = new_total;
        let entry = g.vms.get_mut(vm_id).expect("checked above");
        let prev_level = entry.pressure_level;
        entry.used_bytes = new_vm_used;
        let new_level = entry.compute_level();
        let mut pressure_event = None;
        if new_level != prev_level {
            entry.pressure_level = new_level;
            entry.pressure_seq = entry.pressure_seq.wrapping_add(1);
            if new_level > prev_level {
                let target_reclaim = entry.used_bytes.saturating_sub(entry.soft_limit_bytes);
                pressure_event = Some(VramPressureEvent {
                    pressure_seq: entry.pressure_seq,
                    vram_used_bytes: entry.used_bytes,
                    vram_soft_limit_bytes: entry.soft_limit_bytes,
                    vram_hard_limit_bytes: entry.hard_limit_bytes,
                    target_reclaim_bytes: target_reclaim,
                    level: new_level as u32,
                    deadline_ms: DEFAULT_PRESSURE_DEADLINE_MS,
                });
            }
        }
        let snap = entry.snapshot();
        drop(g);

        if let Some(sb) = status_block {
            mirror_snapshot(sb, &snap);
        }
        Ok(VramReserveOutcome {
            snapshot: snap,
            pressure_event,
        })
    }

    /// Releases `bytes` of `DEVICE_LOCAL` VRAM for `vm_id` and updates `HostStatusBlock`.
    pub fn release(
        &self,
        vm_id: &str,
        bytes: u64,
        status_block: Option<StatusBlockRef<'_>>,
    ) -> Option<VmVramSnapshot> {
        let mut g = self.inner.lock();
        let actual_released = {
            let entry = g.vms.get_mut(vm_id)?;
            let dec = bytes.min(entry.used_bytes);
            entry.used_bytes -= dec;
            let new_level = entry.compute_level();
            if new_level != entry.pressure_level {
                entry.pressure_level = new_level;
                entry.pressure_seq = entry.pressure_seq.wrapping_add(1);
            }
            dec
        };
        g.total_allocated_bytes = g.total_allocated_bytes.saturating_sub(actual_released);
        let snap = g.vms.get(vm_id).map(VmBudgetEntry::snapshot)?;
        drop(g);

        if let Some(sb) = status_block {
            mirror_snapshot(sb, &snap);
        }
        Some(snap)
    }
}

/// Mirrors a `VmVramSnapshot` outward into `HostStatusBlock` CL1 (host write-only mirror).
#[inline]
pub fn mirror_snapshot(sb: StatusBlockRef<'_>, snap: &VmVramSnapshot) {
    sb.mirror_vram_telemetry(
        snap.used_bytes,
        snap.soft_limit_bytes,
        snap.hard_limit_bytes,
        snap.pressure_level as u32,
        snap.pressure_seq,
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ledger_enforces_quotas_and_3_level_pressure_transitions() {
        let gib = 1024 * 1024 * 1024u64;
        let ledger = HeliosVramLedger::new(24 * gib);
        ledger.register_vm("vm-a", gib, 2 * gib);

        // Under soft limit -> Normal.
        let r1 = ledger.try_reserve("vm-a", 512 * 1024 * 1024, None).unwrap();
        assert_eq!(r1.snapshot.pressure_level, VramPressureLevel::Normal);
        assert!(r1.pressure_event.is_none());

        // Cross soft limit -> Elevated with pressure event.
        let r2 = ledger.try_reserve("vm-a", 768 * 1024 * 1024, None).unwrap();
        assert_eq!(r2.snapshot.pressure_level, VramPressureLevel::Elevated);
        assert_eq!(
            r2.pressure_event.unwrap().level,
            VramPressureLevel::Elevated as u32
        );

        // Cross 95% hard limit -> Critical.
        let r3 = ledger.try_reserve("vm-a", 700 * 1024 * 1024, None).unwrap();
        assert_eq!(r3.snapshot.pressure_level, VramPressureLevel::Critical);
        assert_eq!(
            r3.pressure_event.unwrap().level,
            VramPressureLevel::Critical as u32
        );

        // Exceed hard limit -> rejected cleanly without mutating balance.
        let err = ledger
            .try_reserve("vm-a", 512 * 1024 * 1024, None)
            .unwrap_err();
        assert!(matches!(err, VramError::HardQuotaExceeded { .. }));

        // Release returns to Normal.
        let after = ledger.release("vm-a", 1500 * 1024 * 1024, None).unwrap();
        assert_eq!(after.pressure_level, VramPressureLevel::Normal);
        assert_eq!(ledger.unregister_vm("vm-a"), after.used_bytes);
        assert_eq!(ledger.total_allocated_bytes(), 0);
    }

    #[test]
    fn ledger_host_pool_exhaustion_policy_updates_and_session_refcounting() {
        let mib = 1024 * 1024u64;
        let ledger = HeliosVramLedger::new(1024 * mib);
        assert_eq!(ledger.host_total_vram_bytes(), 1024 * mib);

        // Unknown VM errors cleanly
        assert_eq!(
            ledger.try_reserve("ghost", 64 * mib, None).unwrap_err(),
            VramError::UnknownVm("ghost".into())
        );
        assert!(ledger.release("ghost", 64 * mib, None).is_none());

        ledger.register_vm("vm-1", 512 * mib, 768 * mib);
        ledger.attach_session("vm-2", 512 * mib, 768 * mib);

        ledger.try_reserve("vm-1", 600 * mib, None).unwrap();
        // vm-2 fits its own hard limit (768 MiB) but exceeds shared 1024 MiB host pool!
        assert!(matches!(
            ledger.try_reserve("vm-2", 500 * mib, None),
            Err(VramError::HostPoolExhausted { .. })
        ));

        // Attaching & detaching an ephemeral session on control-plane vm-1 keeps vm-1 alive!
        ledger.attach_session("vm-1", 64 * mib, 64 * mib);
        assert_eq!(ledger.detach_session("vm-1"), 0);
        assert_eq!(ledger.total_allocated_bytes(), 600 * mib);

        // Policy update lowering soft limit transitions vm-1 immediately
        let updated = ledger
            .update_vm_policy("vm-1", 256 * mib, 620 * mib, None)
            .unwrap();
        assert_eq!(updated.pressure_level, VramPressureLevel::Critical);
        assert!(ledger
            .update_vm_policy("ghost", 64 * mib, 128 * mib, None)
            .is_err());

        // Over-releasing saturates at 0 without underflow
        let rel = ledger.release("vm-1", 9999 * mib, None).unwrap();
        assert_eq!(rel.used_bytes, 0);
        assert_eq!(ledger.total_allocated_bytes(), 0);
        ledger.detach_session("vm-2");
    }
}
