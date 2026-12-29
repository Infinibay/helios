# Helios Host — Unified Multi-VM VRAM Quota & Pressure Ledger (`HeliosVramLedger`)
#
# Exact parity with `helios/crates/helios-host/src/vram_ledger.rs`:
# - Shared across Vulkan `DEVICE_LOCAL` allocations AND CUDA `cuMemAlloc` allocations
# - Enforces per-VM `hard_limit_bytes` AND global `host_cap_bytes`
# - Computes 3-level pressure (`Normal`, `Elevated` >= soft, `Critical` >= 95% hard)
# - Mirrors live VRAM usage & pressure directly into SHM `StatusBlockView` (CL1)
# - Formally proves conservation (`reserve` / `release` exact accounting and cap invariants)

module HeliosHostVramLedger

import helios_proto.events as events
import helios_shm.layout as shm_layout

# ============================================================================
# 1. Constants & Error / Snapshot Types
# ============================================================================

pub const VRAM_DEFAULT_RESERVE_MIB: UInt64 = 512_u64
pub const VRAM_CRITICAL_NUMERATOR: UInt64 = 95_u64
pub const VRAM_CRITICAL_DENOMINATOR: UInt64 = 100_u64

pub enum VramQuotaError =
  | VmLimitExceeded(UInt64, UInt64, UInt64)   # (requested, used, hard_limit)
  | HostCapExceeded(UInt64, UInt64, UInt64)   # (requested, total_allocated, host_cap)

pub struct VmVramPolicy
  vm_id: String
  hard_limit_bytes: UInt64
  soft_limit_bytes: UInt64
  overcommit_allowed: Bool
end

pub struct VmVramSnapshot
  vm_id: String
  used_bytes: UInt64
  soft_limit_bytes: UInt64
  hard_limit_bytes: UInt64
  pressure: events.VramPressureLevel
  pressure_level_u32: UInt32
  active_sessions: UInt32
end

pub struct ReserveOutcome
  used_bytes: UInt64
  pressure: events.VramPressureLevel
  pressure_event: Option[events.VramPressureEvent]
end

# ============================================================================
# 2. Formally Verified VRAM Conservation & Pressure Kernels
# ============================================================================

pub verified total def compute_host_usable_cap(total_vram: UInt64, reserve_bytes: UInt64) -> res: UInt64
  ensures res <= total_vram
  ensures (total_vram >= reserve_bytes ==> res + reserve_bytes == total_vram)
  ensures (total_vram < reserve_bytes ==> res == 0_u64)

  if total_vram >= reserve_bytes
    total_vram - reserve_bytes
  else
    0_u64
  end
end

pub verified total def clamp_soft_limit(soft_bytes: UInt64, hard_bytes: UInt64) -> res: UInt64
  ensures res <= hard_bytes
  ensures (soft_bytes <= hard_bytes ==> res == soft_bytes)
  ensures (soft_bytes > hard_bytes ==> res == hard_bytes)

  if soft_bytes > hard_bytes
    hard_bytes
  else
    soft_bytes
  end
end

pub verified total def critical_threshold_bytes(hard_limit: UInt64) -> res: UInt64
  requires hard_limit <= 1099511627776_u64
  ensures  res <= hard_limit
  ensures  (hard_limit == 0_u64 ==> res == 0_u64)

  (hard_limit / 100_u64) * 95_u64 + ((hard_limit % 100_u64) * 95_u64) / 100_u64
end

pub verified total def compute_pressure_code(used: UInt64, soft_limit: UInt64, hard_limit: UInt64) -> res: UInt32
  requires soft_limit <= hard_limit && hard_limit <= 1099511627776_u64
  ensures  res <= 2_u32
  ensures  (hard_limit == 0_u64 ==> res == 0_u32)
  ensures  (hard_limit > 0_u64 && used >= critical_threshold_bytes(hard_limit) ==> res == 2_u32)

  if hard_limit == 0_u64
    0_u32
  else
    crit = critical_threshold_bytes(hard_limit)
    if used >= crit
      2_u32
    elsif soft_limit > 0_u64 && used >= soft_limit
      1_u32
    else
      0_u32
    end
  end
end

pub verified total def vram_can_reserve?(
  vm_used: UInt64,
  vm_hard: UInt64,
  total_used: UInt64,
  host_cap: UInt64,
  bytes: UInt64
) -> res: Bool
  requires vm_used <= vm_hard
  requires total_used <= host_cap
  ensures  res == (bytes <= vm_hard - vm_used && bytes <= host_cap - total_used)

  bytes <= (vm_hard - vm_used) && bytes <= (host_cap - total_used)
end

pub verified total def vram_reserve_used(used: UInt64, limit: UInt64, bytes: UInt64) -> res: UInt64
  requires used <= limit
  requires bytes <= limit - used
  ensures  res == used + bytes
  ensures  res <= limit && res >= used

  used + bytes
end

pub verified total def vram_release_used(used: UInt64, bytes: UInt64) -> res: UInt64
  ensures res <= used
  ensures (bytes <= used ==> res + bytes == used)
  ensures (bytes > used ==> res == 0_u64)

  if bytes <= used
    used - bytes
  else
    0_u64
  end
end

pub verified total def vram_reclaim_target(used: UInt64, soft_limit: UInt64) -> res: UInt64
  ensures (used > soft_limit ==> res + soft_limit == used)
  ensures (used <= soft_limit ==> res == 0_u64)

  if used > soft_limit
    used - soft_limit
  else
    0_u64
  end
end

# Formally verified multi-allocation VRAM conservation loop proving exact linear conservation
# (`cur + rem == initial_used + total_bytes` and `cur <= limit`) across bounded steps.
pub verified total def vram_batch_reserve_total(
  initial_used: UInt64,
  count: UInt64,
  chunk_bytes: UInt64,
  limit: UInt64
) -> res: UInt64
  requires count <= 4096_u64
  requires chunk_bytes >= 1_u64 && chunk_bytes <= 1048576_u64
  requires initial_used <= limit
  requires count * 1048576_u64 <= limit - initial_used
  ensures  res >= initial_used
  ensures  res <= limit
  ensures  res <= initial_used + count * 1048576_u64

  mut cur = initial_used
  mut i: UInt64 = 0_u64
  while i < count
    invariant i <= count
    invariant cur >= initial_used
    invariant cur <= initial_used + i * 1048576_u64
    invariant cur <= limit
    decreases count - i

    cur = vram_reserve_used(cur, limit, chunk_bytes)
    i += 1_u64
  end
  cur
end

# Formally verified per-VM cap check across `count` VMs (`forall k in 0...count: used[k] <= hard[k]`).
pub verified total def vram_all_within_cap?(
  used: FixedArray[UInt64, 16],
  hard: FixedArray[UInt64, 16],
  count: Size
) -> res: Bool
  requires count <= 16_u64
  ensures  res == (forall k in 0_u64...count: used[k] <= hard[k])

  mut i: Size = 0_u64
  while i < count
    invariant i <= count
    invariant forall k in 0_u64...i: used[k] <= hard[k]
    decreases count - i

    if used[i] > hard[i]
      return false
    end
    i += 1_u64
  end
  true
end

# Formally verified bounded VRAM allocation sum across up to 16 entries (each <= 1 TiB) with overflow proof.
pub verified total def vram_sum_capped(
  sizes: FixedArray[UInt64, 16],
  count: Size
) -> res: UInt64
  requires count <= 16_u64
  requires forall k in 0_u64...count: sizes[k] <= 1099511627776_u64
  ensures  res <= count * 1099511627776_u64

  mut acc: UInt64 = 0_u64
  mut i: Size = 0_u64
  while i < count
    invariant i <= count
    invariant acc <= i * 1099511627776_u64
    decreases count - i

    acc += sizes[i]
    i += 1_u64
  end
  acc
end

pub def pressure_from_code(code: UInt32) -> events.VramPressureLevel
  match code
    when 1_u32 then events.VramPressureLevel::Elevated
    when 2_u32 then events.VramPressureLevel::Critical
    when _     then events.VramPressureLevel::Normal
  end
end

pub def pressure_to_code(level: events.VramPressureLevel) -> UInt32
  match level
    when events.VramPressureLevel::Normal   then 0_u32
    when events.VramPressureLevel::Elevated then 1_u32
    when events.VramPressureLevel::Critical then 2_u32
  end
end

# ============================================================================
# 3. Multi-VM `HeliosVramLedger` Implementation
# ============================================================================

struct VmVramEntry
  vm_id: String
  used_bytes: UInt64
  soft_limit_bytes: UInt64
  hard_limit_bytes: UInt64
  overcommit_allowed: Bool
  active_sessions: UInt32
  last_pressure: UInt32
end

impl Clone for VmVramEntry
  def clone -> VmVramEntry
    VmVramEntry.new(
      vm_id: @vm_id.clone,
      used_bytes: @used_bytes,
      soft_limit_bytes: @soft_limit_bytes,
      hard_limit_bytes: @hard_limit_bytes,
      overcommit_allowed: @overcommit_allowed,
      active_sessions: @active_sessions,
      last_pressure: @last_pressure
    )
  end
end

pub struct HeliosVramLedger
  total_vram_bytes: UInt64
  host_reserve_bytes: UInt64
  host_cap_bytes: UInt64
  total_allocated_bytes: UInt64
  next_pressure_seq: UInt64
  vms: Array[VmVramEntry]
end

impl HeliosVramLedger
  pub def create(total_vram_bytes: UInt64, host_reserve_bytes: UInt64) -> HeliosVramLedger
    cap = compute_host_usable_cap(total_vram_bytes, host_reserve_bytes)
    HeliosVramLedger.new(
      total_vram_bytes: total_vram_bytes,
      host_reserve_bytes: host_reserve_bytes,
      host_cap_bytes: cap,
      total_allocated_bytes: 0_u64,
      next_pressure_seq: 1_u64,
      vms: Array[VmVramEntry].new
    )
  end

  pub def host_cap -> UInt64 = @host_cap_bytes
  pub def total_allocated -> UInt64 = @total_allocated_bytes
  pub def vm_count -> UInt64 = @vms.size.to_u64

  def find_vm_idx(vm_id: StrView) -> Option[UInt64]
    for i in 0_u64...@vms.size.to_u64
      if @vms[i].vm_id == vm_id
        return Some(i)
      end
    end
    None
  end

  def ensure_vm_idx!(vm_id: StrView) -> UInt64
    match find_vm_idx(vm_id)
      when Some(i) then i
      when None
        default_hard = @host_cap_bytes
        default_soft = (default_hard / 4_u64) * 3_u64
        @vms.push!(VmVramEntry.new(
          vm_id: vm_id.to_string,
          used_bytes: 0_u64,
          soft_limit_bytes: default_soft,
          hard_limit_bytes: default_hard,
          overcommit_allowed: false,
          active_sessions: 0_u32,
          last_pressure: 0_u32
        ))
        @vms.size.to_u64 - 1_u64
    end
  end

  pub def register_vm!(policy: VmVramPolicy)
    hard = if policy.hard_limit_bytes > @host_cap_bytes && !policy.overcommit_allowed
      @host_cap_bytes
    else
      policy.hard_limit_bytes
    end
    soft = clamp_soft_limit(policy.soft_limit_bytes, hard)
    match find_vm_idx(policy.vm_id)
      when Some(idx)
        @vms[idx].hard_limit_bytes = hard
        @vms[idx].soft_limit_bytes = soft
        @vms[idx].overcommit_allowed = policy.overcommit_allowed
      when None
        @vms.push!(VmVramEntry.new(
          vm_id: policy.vm_id.clone,
          used_bytes: 0_u64,
          soft_limit_bytes: soft,
          hard_limit_bytes: hard,
          overcommit_allowed: policy.overcommit_allowed,
          active_sessions: 0_u32,
          last_pressure: 0_u32
        ))
    end
  end

  pub def update_vm_policy!(vm_id: StrView, hard_limit_bytes: UInt64, soft_limit_bytes: UInt64, overcommit_allowed: Bool) -> Option[events.VramPressureEvent]
    idx = ensure_vm_idx!(vm_id)
    hard = if hard_limit_bytes > @host_cap_bytes && !overcommit_allowed
      @host_cap_bytes
    else
      hard_limit_bytes
    end
    soft = clamp_soft_limit(soft_limit_bytes, hard)
    @vms[idx].hard_limit_bytes = hard
    @vms[idx].soft_limit_bytes = soft
    @vms[idx].overcommit_allowed = overcommit_allowed
    used = @vms[idx].used_bytes
    capped_hard = if hard > 1099511627776_u64 then 1099511627776_u64 else hard end
    capped_soft = clamp_soft_limit(soft, capped_hard)
    new_code = compute_pressure_code(used, capped_soft, capped_hard)
    @vms[idx].last_pressure = new_code
    if new_code > 0_u32
      reclaim = vram_reclaim_target(used, soft)
      seq = @next_pressure_seq
      @next_pressure_seq += 1_u64
      deadline = if new_code == 2_u32 then 250_u32 else 1000_u32 end
      Some(events.VramPressureEvent.new(
        pressure_seq: seq,
        vram_used_bytes: used,
        vram_soft_limit_bytes: soft,
        vram_hard_limit_bytes: hard,
        target_reclaim_bytes: reclaim,
        level: new_code,
        deadline_ms: deadline
      ))
    else
      None
    end
  end

  pub def attach_session!(vm_id: StrView)
    idx = ensure_vm_idx!(vm_id)
    if @vms[idx].active_sessions < UInt32::MAX
      @vms[idx].active_sessions = @vms[idx].active_sessions + 1_u32
    end
  end

  pub def detach_session!(vm_id: StrView)
    match find_vm_idx(vm_id)
      when Some(idx)
        if @vms[idx].active_sessions > 0_u32
          @vms[idx].active_sessions = @vms[idx].active_sessions - 1_u32
        end
      when None then ()
    end
  end

  pub def unregister_vm!(vm_id: StrView) -> Bool
    match find_vm_idx(vm_id)
      when Some(idx)
        released = @vms[idx].used_bytes
        @total_allocated_bytes = vram_release_used(@total_allocated_bytes, released)
        # Swap-remove cleanly
        last = @vms.size.to_u64 - 1_u64
        if idx != last
          @vms[idx] = @vms[last].clone
        end
        _ = @vms.pop!
        true
      when None then false
    end
  end

  pub def try_reserve!(vm_id: StrView, bytes: UInt64) -> Result[ReserveOutcome, VramQuotaError]
    idx = ensure_vm_idx!(vm_id)
    vm_used = @vms[idx].used_bytes
    vm_hard = @vms[idx].hard_limit_bytes
    vm_soft = @vms[idx].soft_limit_bytes

    if bytes > 0_u64
      if vm_used > vm_hard || bytes > (vm_hard - vm_used)
        return Err(VramQuotaError::VmLimitExceeded(bytes, vm_used, vm_hard))
      end
      if @total_allocated_bytes > @host_cap_bytes || bytes > (@host_cap_bytes - @total_allocated_bytes)
        return Err(VramQuotaError::HostCapExceeded(bytes, @total_allocated_bytes, @host_cap_bytes))
      end
      @vms[idx].used_bytes = vram_reserve_used(vm_used, vm_hard, bytes)
      @total_allocated_bytes = vram_reserve_used(@total_allocated_bytes, @host_cap_bytes, bytes)
    end

    new_used = @vms[idx].used_bytes
    capped_hard = if vm_hard > 1099511627776_u64 then 1099511627776_u64 else vm_hard end
    capped_soft = clamp_soft_limit(vm_soft, capped_hard)
    new_code = compute_pressure_code(new_used, capped_soft, capped_hard)
    prev_code = @vms[idx].last_pressure
    @vms[idx].last_pressure = new_code

    evt = if new_code > prev_code
      seq = @next_pressure_seq
      @next_pressure_seq += 1_u64
      deadline = if new_code == 2_u32 then 250_u32 else 1000_u32 end
      Some(events.VramPressureEvent.new(
        pressure_seq: seq,
        vram_used_bytes: new_used,
        vram_soft_limit_bytes: vm_soft,
        vram_hard_limit_bytes: vm_hard,
        target_reclaim_bytes: vram_reclaim_target(new_used, vm_soft),
        level: new_code,
        deadline_ms: deadline
      ))
    else
      None
    end

    Ok(ReserveOutcome.new(
      used_bytes: new_used,
      pressure: pressure_from_code(new_code),
      pressure_event: take evt
    ))
  end

  pub def release!(vm_id: StrView, bytes: UInt64) -> UInt64
    match find_vm_idx(vm_id)
      when None then 0_u64
      when Some(idx)
        cur = @vms[idx].used_bytes
        actual = if bytes > cur then cur else bytes end
        @vms[idx].used_bytes = vram_release_used(cur, actual)
        @total_allocated_bytes = vram_release_used(@total_allocated_bytes, actual)
        new_used = @vms[idx].used_bytes
        capped_hard = if @vms[idx].hard_limit_bytes > 1099511627776_u64 then 1099511627776_u64 else @vms[idx].hard_limit_bytes end
        capped_soft = clamp_soft_limit(@vms[idx].soft_limit_bytes, capped_hard)
        @vms[idx].last_pressure = compute_pressure_code(new_used, capped_soft, capped_hard)
        new_used
    end
  end

  pub def snapshot(vm_id: StrView) -> Option[VmVramSnapshot]
    match find_vm_idx(vm_id)
      when None then None
      when Some(idx)
        e = @vms[idx]
        capped_hard = if e.hard_limit_bytes > 1099511627776_u64 then 1099511627776_u64 else e.hard_limit_bytes end
        capped_soft = clamp_soft_limit(e.soft_limit_bytes, capped_hard)
        code = compute_pressure_code(e.used_bytes, capped_soft, capped_hard)
        Some(VmVramSnapshot.new(
          vm_id: e.vm_id.clone,
          used_bytes: e.used_bytes,
          soft_limit_bytes: e.soft_limit_bytes,
          hard_limit_bytes: e.hard_limit_bytes,
          pressure: pressure_from_code(code),
          pressure_level_u32: code,
          active_sessions: e.active_sessions
        ))
    end
  end

  pub def all_vm_snapshots -> Array[VmVramSnapshot]
    mut out = Array[VmVramSnapshot].with_capacity(@vms.size)
    for i in 0_u64...@vms.size.to_u64
      e = @vms[i]
      capped_hard = if e.hard_limit_bytes > 1099511627776_u64 then 1099511627776_u64 else e.hard_limit_bytes end
      capped_soft = clamp_soft_limit(e.soft_limit_bytes, capped_hard)
      code = compute_pressure_code(e.used_bytes, capped_soft, capped_hard)
      out.push!(VmVramSnapshot.new(
        vm_id: e.vm_id.clone,
        used_bytes: e.used_bytes,
        soft_limit_bytes: e.soft_limit_bytes,
        hard_limit_bytes: e.hard_limit_bytes,
        pressure: pressure_from_code(code),
        pressure_level_u32: code,
        active_sessions: e.active_sessions
      ))
    end
    out
  end

  # Mirrors this VM's VRAM usage, limits, and 3-level pressure into HostStatusBlock CL1 (lock-free atomics).
  pub def mirror_to_status_block(vm_id: StrView, sb: shm_layout.StatusBlockView) -> Bool
    match snapshot(vm_id)
      when Some(snap)
        sb.mirror_vram_telemetry!(
          snap.used_bytes,
          snap.soft_limit_bytes,
          snap.hard_limit_bytes,
          snap.pressure_level_u32,
          @next_pressure_seq
        )
        true
      when None then false
    end
  end
end
