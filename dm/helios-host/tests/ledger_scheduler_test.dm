# Helios Host Tests — Unified VRAM Ledger (with Live SHM CL1 Mirroring) & DRR Scheduler

module HeliosHostLedgerSchedulerTest

import std.test as t
import vram_ledger as ledger
import scheduler as sched
import helios_proto.events as events
import helios_shm.geometry as shm_geom
import helios_shm.region as shm_region

def test_vram_ledger_conservation_and_shm_mirror
  # Verified kernels
  t.assert_eq!(ledger.compute_host_usable_cap(1000_u64, 200_u64), 800_u64)
  t.assert_eq!(ledger.compute_host_usable_cap(100_u64, 200_u64), 0_u64)
  t.assert_eq!(ledger.clamp_soft_limit(900_u64, 800_u64), 800_u64)
  t.assert_eq!(ledger.critical_threshold_bytes(1000_u64), 950_u64)
  t.assert_eq!(ledger.compute_pressure_code(500_u64, 700_u64, 1000_u64), 0_u32)
  t.assert_eq!(ledger.compute_pressure_code(700_u64, 700_u64, 1000_u64), 1_u32)
  t.assert_eq!(ledger.compute_pressure_code(950_u64, 700_u64, 1000_u64), 2_u32)
  t.assert!(ledger.vram_can_reserve?(100_u64, 500_u64, 200_u64, 1000_u64, 400_u64))
  t.assert!(!ledger.vram_can_reserve?(100_u64, 500_u64, 200_u64, 1000_u64, 401_u64))
  t.assert_eq!(ledger.vram_reclaim_target(900_u64, 700_u64), 200_u64)
  t.assert_eq!(ledger.pressure_to_code(ledger.pressure_from_code(2_u32)), 2_u32)
  t.assert_eq!(ledger.pressure_to_code(ledger.pressure_from_code(1_u32)), 1_u32)
  t.assert_eq!(ledger.pressure_to_code(ledger.pressure_from_code(0_u32)), 0_u32)

  # 1000 MiB total, 200 MiB host reserve -> 800 MiB usable cap
  mut l = ledger.HeliosVramLedger.create(1000_u64, 200_u64)
  t.assert_eq!(l.host_cap, 800_u64)

  l.register_vm!(ledger.VmVramPolicy.new(
    vm_id: "vm-a",
    hard_limit_bytes: 600_u64,
    soft_limit_bytes: 400_u64,
    overcommit_allowed: false
  ))
  l.register_vm!(ledger.VmVramPolicy.new(
    vm_id: "vm-b",
    hard_limit_bytes: 500_u64,
    soft_limit_bytes: 300_u64,
    overcommit_allowed: false
  ))
  l.attach_session!("vm-a")
  t.assert_eq!(l.vm_count, 2_u64)

  # Reserve 300 -> Normal, no pressure event
  match l.try_reserve!("vm-a", 300_u64)
    when Ok(out)
      t.assert_eq!(out.used_bytes, 300_u64)
      t.assert!(out.pressure_event.none?)
    when Err(_) then t.assert!(false)
  end

  # Reserve +150 -> 450 >= 400 soft -> Elevated pressure event emitted!
  match l.try_reserve!("vm-a", 150_u64)
    when Ok(out)
      t.assert_eq!(out.used_bytes, 450_u64)
      match out.pressure_event
        when Some(evt)
          t.assert_eq!(evt.level, 1_u32)
          t.assert_eq!(evt.target_reclaim_bytes, 50_u64)
        when None then t.assert!(false)
      end
    when Err(_) then t.assert!(false)
  end

  # Reserve +120 -> 570 >= 95% of 600 -> Critical pressure event emitted!
  match l.try_reserve!("vm-a", 120_u64)
    when Ok(out)
      t.assert_eq!(out.used_bytes, 570_u64)
      match out.pressure_event
        when Some(evt) then t.assert_eq!(evt.level, 2_u32)
        when None      then t.assert!(false)
      end
    when Err(_) then t.assert!(false)
  end

  # Exceed per-VM hard limit (570 + 31 > 600)
  match l.try_reserve!("vm-a", 31_u64)
    when Err(ledger.VramQuotaError::VmLimitExceeded(_, _, _)) then ()
    when _ then t.assert!(false)
  end

  # Exceed global host cap via vm-b (total 570 + 250 = 820 > 800)
  match l.try_reserve!("vm-b", 250_u64)
    when Err(ledger.VramQuotaError::HostCapExceeded(_, _, _)) then ()
    when _ then t.assert!(false)
  end

  # Mirror vm-a VRAM usage & Critical pressure into a real SHM memfd HostStatusBlock CL1!
  shm_reg = match shm_region.ShmRegion.create_memfd("helios-vram-mirror-test", 4_194_304_u64)
    when Ok(r) then r
    when Err(_)
      t.assert!(false)
      return
  end
  host_shm = match shm_region.ShmHostSession.init(take shm_reg, shm_geom.ShmLayoutConfig.compact_for_testing(1_u32))
    when Ok(s) then s
    when Err(_)
      t.assert!(false)
      return
  end
  sb = host_shm.status_block
  t.assert!(l.mirror_to_status_block("vm-a", sb))
  t.assert_eq!(sb.vram_used_bytes, 570_u64)
  t.assert_eq!(sb.vram_soft_limit_bytes, 400_u64)
  t.assert_eq!(sb.vram_hard_limit_bytes, 600_u64)
  t.assert_eq!(sb.vram_pressure_level, 2_u32)

  # Dynamic policy tightening emits pressure event
  t.assert!(l.update_vm_policy!("vm-a", 580_u64, 300_u64, false).some?)
  t.assert_eq!(l.all_vm_snapshots.size, 2_u64)

  # Release & unregister restores global total_allocated to 0
  t.assert_eq!(l.release!("vm-a", 200_u64), 370_u64)
  l.detach_session!("vm-a")
  t.assert!(l.unregister_vm!("vm-a"))
  t.assert_eq!(l.total_allocated, 0_u64)
end

def test_drr_scheduler_fairness_and_ewma
  # Verified kernels
  t.assert_eq!(sched.drr_clamp_weight(0_u32), 1_u32)
  t.assert_eq!(sched.drr_clamp_weight(99_u32), 16_u32)
  t.assert_eq!(sched.drr_quantum_ns(2_u32), 4000000)
  t.assert_eq!(sched.drr_clamp_deficit(-99999999), -16000000)
  t.assert_eq!(sched.drr_clamp_deficit(99999999), 16000000)
  t.assert_eq!(sched.drr_throttle_delay_ns(-100000, 0_u64), 0)
  t.assert_eq!(sched.drr_throttle_delay_ns(-100000, 1_u64), 250000)
  t.assert_eq!(sched.drr_throttle_delay_ns(-10000000, 1_u64), 4000000)
  t.assert_eq!(sched.drr_update_ewma(500000_u64, 900000_u64), 600000_u64)

  # Single-VM fast path: zero throttling
  mut d = sched.DrrScheduler.create
  d.register_vm!("vm-1", 1_u32)
  d.attach_session!("vm-1")
  t.assert!(!d.has_multiple_vms?)
  dec1 = d.admit_submission!("vm-1", 1000000000_u64)
  t.assert_eq!(dec1.throttle_ns, 0)
  t.assert_eq!(dec1.contenders, 0_u64)

  # Add second VM: work-conserving when vm-2 is idle
  d.register_vm!("vm-2", 4_u32)
  t.assert!(d.has_multiple_vms?)
  dec_idle = d.admit_submission!("vm-1", 1001000000_u64)
  t.assert_eq!(dec_idle.throttle_ns, 0)
  t.assert_eq!(dec_idle.contenders, 0_u64)

  # Now vm-2 becomes active within 50ms window -> contention begins!
  _ = d.admit_submission!("vm-2", 1002000000_u64)
  # Exhaust vm-1's 2ms quantum over multiple submissions while vm-2 stays positive
  mut throttled_once = false
  mut step: UInt64 = 0_u64
  while step < 8_u64
    dec = d.admit_submission!("vm-1", 1003000000_u64 + step * 100000_u64)
    if dec.throttle_ns >= sched.DRR_MIN_THROTTLE_NS && dec.throttle_ns <= sched.DRR_MAX_THROTTLE_NS
      throttled_once = true
    end
    step += 1_u64
  end
  t.assert!(throttled_once)

  # EWMA + deficit reconciliation (both overrun & underrun)
  d.record_gpu_time!("vm-1", 500000_u64, 2500000_u64)
  d.record_gpu_time!("vm-2", 500000_u64, 100000_u64)
  st = d.stats
  t.assert_eq!(st.size, 2_u64)
  d.detach_session!("vm-1")
  t.assert!(d.unregister_vm!("vm-2"))
  t.assert_eq!(d.vm_count, 1_u64)
end

def main -> Int32
  test_vram_ledger_conservation_and_shm_mirror
  test_drr_scheduler_fairness_and_ewma
  0_i32
end
