# Helios Host — Work-Conserving Deficit Round-Robin GPU Fair Scheduler (`DrrScheduler`)
#
# Exact parity with `helios/crates/helios-host/src/scheduler.rs`:
# - Single-VM zero-overhead fast path (`has_multiple_vms?` == false -> 0ns throttle)
# - Multi-VM weighted DRR (weights 1..=16, base quantum 2ms, deficit clamped [-16ms, +16ms])
# - Work-conserving throttle delay clamped to [250us, 4ms]
# - EWMA GPU job-time predictor (alpha = 1/4, clamped [50us, 50ms])
# - Formally verified weight, quantum, deficit, delay, and EWMA bounds

module HeliosHostScheduler

# ============================================================================
# 1. Constants (Exact Parity with Rust `scheduler.rs`)
# ============================================================================

pub const DRR_MIN_WEIGHT: UInt32 = 1_u32
pub const DRR_MAX_WEIGHT: UInt32 = 16_u32
pub const DRR_BASE_QUANTUM_NS: Int64 = 2000000     # 2 ms
pub const DRR_MAX_DEFICIT_NS: Int64 = 16000000     # +16 ms
pub const DRR_MIN_DEFICIT_NS: Int64 = -16000000    # -16 ms
pub const DRR_MIN_THROTTLE_NS: Int64 = 250000      # 250 us
pub const DRR_MAX_THROTTLE_NS: Int64 = 4000000     # 4 ms
pub const DRR_DEFAULT_EWMA_NS: UInt64 = 500000_u64 # 500 us
pub const DRR_MIN_EWMA_NS: UInt64 = 50000_u64      # 50 us
pub const DRR_MAX_EWMA_NS: UInt64 = 50000000_u64   # 50 ms
pub const DRR_ACTIVE_WINDOW_NS: UInt64 = 50000000_u64 # 50 ms

# ============================================================================
# 2. Formally Verified DRR Arithmetic Kernels
# ============================================================================

pub verified total def drr_clamp_weight(weight: UInt32) -> res: UInt32
  ensures res >= 1_u32 && res <= 16_u32
  ensures (weight >= 1_u32 && weight <= 16_u32 ==> res == weight)
  ensures (weight == 0_u32 ==> res == 1_u32)
  ensures (weight > 16_u32 ==> res == 16_u32)

  if weight < DRR_MIN_WEIGHT
    DRR_MIN_WEIGHT
  elsif weight > DRR_MAX_WEIGHT
    DRR_MAX_WEIGHT
  else
    weight
  end
end

pub verified total def drr_quantum_ns(weight: UInt32) -> res: Int64
  requires weight >= 1_u32 && weight <= 16_u32
  ensures  res >= 2000000 && res <= 32000000
  ensures  res == weight.to_i64 * 2000000

  weight.to_i64 * DRR_BASE_QUANTUM_NS
end

pub verified total def drr_clamp_deficit(deficit_ns: Int64) -> res: Int64
  ensures res >= -16000000 && res <= 16000000
  ensures (deficit_ns >= -16000000 && deficit_ns <= 16000000 ==> res == deficit_ns)
  ensures (deficit_ns < -16000000 ==> res == -16000000)
  ensures (deficit_ns > 16000000 ==> res == 16000000)

  if deficit_ns < DRR_MIN_DEFICIT_NS
    DRR_MIN_DEFICIT_NS
  elsif deficit_ns > DRR_MAX_DEFICIT_NS
    DRR_MAX_DEFICIT_NS
  else
    deficit_ns
  end
end

pub verified total def drr_refill_deficit(cur_deficit: Int64, weight: UInt32) -> res: Int64
  requires cur_deficit >= -16000000 && cur_deficit <= 16000000
  requires weight >= 1_u32 && weight <= 16_u32
  ensures  res >= -16000000 && res <= 16000000
  ensures  res >= cur_deficit

  drr_clamp_deficit(cur_deficit + drr_quantum_ns(weight))
end

pub verified total def drr_charge_deficit(cur_deficit: Int64, cost_ns: Int64) -> res: Int64
  requires cur_deficit >= -16000000 && cur_deficit <= 16000000
  requires cost_ns >= 0 && cost_ns <= 100000000
  ensures  res >= -16000000 && res <= 16000000
  ensures  res <= cur_deficit

  drr_clamp_deficit(cur_deficit - cost_ns)
end

pub verified total def drr_throttle_delay_ns(deficit_ns: Int64, contenders: UInt64) -> res: Int64
  requires deficit_ns >= -16000000 && deficit_ns <= 16000000
  ensures  res >= 0 && res <= 4000000
  ensures  (contenders == 0_u64 ==> res == 0)
  ensures  (deficit_ns >= 0 ==> res == 0)
  ensures  (contenders > 0_u64 && deficit_ns < 0 ==> res >= 250000 && res <= 4000000)

  if contenders == 0_u64 || deficit_ns >= 0
    0
  else
    owed = -deficit_ns
    if owed < DRR_MIN_THROTTLE_NS
      DRR_MIN_THROTTLE_NS
    elsif owed > DRR_MAX_THROTTLE_NS
      DRR_MAX_THROTTLE_NS
    else
      owed
    end
  end
end

pub verified total def drr_clamp_ewma(sample_ns: UInt64) -> res: UInt64
  ensures res >= 50000_u64 && res <= 50000000_u64
  ensures (sample_ns >= 50000_u64 && sample_ns <= 50000000_u64 ==> res == sample_ns)

  if sample_ns < DRR_MIN_EWMA_NS
    DRR_MIN_EWMA_NS
  elsif sample_ns > DRR_MAX_EWMA_NS
    DRR_MAX_EWMA_NS
  else
    sample_ns
  end
end

# EWMA update: (3 * prev + clamped_sample) / 4, strictly preserved inside [50us, 50ms].
pub verified total def drr_update_ewma(prev_ns: UInt64, sample_ns: UInt64) -> res: UInt64
  requires prev_ns >= 50000_u64 && prev_ns <= 50000000_u64
  ensures  res >= 50000_u64 && res <= 50000000_u64

  clamped = drr_clamp_ewma(sample_ns)
  (prev_ns * 3_u64 + clamped) / 4_u64
end

# Formally verified multi-round DRR fairness loop: proves deficit remains strictly inside
# `[-16ms, +16ms]` across ANY number of refill+charge rounds (`0..=1000`).
pub verified total def drr_simulate_rounds(
  init_deficit: Int64,
  raw_weight: UInt32,
  cost_ns: Int64,
  rounds: UInt64
) -> res: Int64
  requires init_deficit >= -16000000 && init_deficit <= 16000000
  requires cost_ns >= 0 && cost_ns <= 50000000
  requires rounds <= 1000_u64
  ensures  res >= -16000000 && res <= 16000000

  w = drr_clamp_weight(raw_weight)
  mut def_ns = init_deficit
  mut i: UInt64 = 0_u64
  while i < rounds
    invariant i <= rounds
    invariant def_ns >= -16000000 && def_ns <= 16000000
    decreases rounds - i

    refilled = drr_refill_deficit(def_ns, w)
    def_ns = drr_charge_deficit(refilled, cost_ns)
    i += 1_u64
  end
  def_ns
end

# Formally verified multi-step EWMA stability loop: proves EWMA stays inside `[50us, 50ms]`
# across arbitrary update counts (`0..=1000`).
pub verified total def drr_ewma_steps(
  init_ns: UInt64,
  sample_ns: UInt64,
  steps: UInt64
) -> res: UInt64
  requires init_ns >= 50000_u64 && init_ns <= 50000000_u64
  requires steps <= 1000_u64
  ensures  res >= 50000_u64 && res <= 50000000_u64

  mut cur = init_ns
  mut i: UInt64 = 0_u64
  while i < steps
    invariant i <= steps
    invariant cur >= 50000_u64 && cur <= 50000000_u64
    decreases steps - i

    cur = drr_update_ewma(cur, sample_ns)
    i += 1_u64
  end
  cur
end

# ============================================================================
# 3. Scheduler State & Snapshots
# ============================================================================

pub struct DrrVmStats
  vm_id: String
  weight: UInt32
  deficit_ns: Int64
  ewma_gpu_ns: UInt64
  submissions: UInt64
  throttled_submissions: UInt64
  total_gpu_ns: UInt64
  active_sessions: UInt32
end

pub struct AdmitDecision
  throttle_ns: Int64
  provisional_cost_ns: UInt64
  contenders: UInt64
  deficit_after_ns: Int64
end

struct DrrVmState
  vm_id: String
  weight: UInt32
  deficit_ns: Int64
  ewma_gpu_ns: UInt64
  last_submit_ns: UInt64
  submissions: UInt64
  throttled_submissions: UInt64
  total_gpu_ns: UInt64
  active_sessions: UInt32
end

impl Clone for DrrVmState
  def clone -> DrrVmState
    DrrVmState.new(
      vm_id: @vm_id.clone,
      weight: @weight,
      deficit_ns: @deficit_ns,
      ewma_gpu_ns: @ewma_gpu_ns,
      last_submit_ns: @last_submit_ns,
      submissions: @submissions,
      throttled_submissions: @throttled_submissions,
      total_gpu_ns: @total_gpu_ns,
      active_sessions: @active_sessions
    )
  end
end

pub struct DrrScheduler
  vms: Array[DrrVmState]
  round_counter: UInt64
end

impl DrrScheduler
  pub def create -> DrrScheduler
    DrrScheduler.new(
      vms: Array[DrrVmState].new,
      round_counter: 0_u64
    )
  end

  pub def vm_count -> UInt64 = @vms.size.to_u64

  pub def has_multiple_vms? -> Bool
    @vms.size.to_u64 > 1_u64
  end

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
        @vms.push!(DrrVmState.new(
          vm_id: vm_id.to_string,
          weight: DRR_MIN_WEIGHT,
          deficit_ns: DRR_BASE_QUANTUM_NS,
          ewma_gpu_ns: DRR_DEFAULT_EWMA_NS,
          last_submit_ns: 0_u64,
          submissions: 0_u64,
          throttled_submissions: 0_u64,
          total_gpu_ns: 0_u64,
          active_sessions: 0_u32
        ))
        @vms.size.to_u64 - 1_u64
    end
  end

  pub def register_vm!(vm_id: StrView, weight: UInt32)
    w = drr_clamp_weight(weight)
    match find_vm_idx(vm_id)
      when Some(idx)
        @vms[idx].weight = w
      when None
        q = drr_clamp_deficit(drr_quantum_ns(w))
        @vms.push!(DrrVmState.new(
          vm_id: vm_id.to_string,
          weight: w,
          deficit_ns: q,
          ewma_gpu_ns: DRR_DEFAULT_EWMA_NS,
          last_submit_ns: 0_u64,
          submissions: 0_u64,
          throttled_submissions: 0_u64,
          total_gpu_ns: 0_u64,
          active_sessions: 0_u32
        ))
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
        last = @vms.size.to_u64 - 1_u64
        if idx != last
          @vms[idx] = @vms[last].clone
        end
        _ = @vms.pop!
        true
      when None then false
    end
  end

  # Counts other VMs that submitted within `DRR_ACTIVE_WINDOW_NS` of `now_ns`.
  def count_active_contenders(self_idx: UInt64, now_ns: UInt64) -> UInt64
    mut count: UInt64 = 0_u64
    for i in 0_u64...@vms.size.to_u64
      if i != self_idx
        last = @vms[i].last_submit_ns
        if last > 0_u64 && now_ns >= last && (now_ns - last) <= DRR_ACTIVE_WINDOW_NS
          count += 1_u64
        end
      end
    end
    count
  end

  pub def admit_submission!(vm_id: StrView, now_ns: UInt64) -> AdmitDecision
    idx = ensure_vm_idx!(vm_id)
    @vms[idx].submissions += 1_u64
    @vms[idx].last_submit_ns = now_ns

    # Single-VM zero-overhead fast path
    if @vms.size.to_u64 <= 1_u64
      return AdmitDecision.new(
        throttle_ns: 0,
        provisional_cost_ns: @vms[idx].ewma_gpu_ns,
        contenders: 0_u64,
        deficit_after_ns: @vms[idx].deficit_ns
      )
    end

    contenders = count_active_contenders(idx, now_ns)
    provisional = @vms[idx].ewma_gpu_ns

    if contenders == 0_u64
      # Work-conserving: no active sibling VM -> do not throttle, keep deficit >= 0
      if @vms[idx].deficit_ns < 0
        @vms[idx].deficit_ns = 0
      end
      return AdmitDecision.new(
        throttle_ns: 0,
        provisional_cost_ns: provisional,
        contenders: 0_u64,
        deficit_after_ns: @vms[idx].deficit_ns
      )
    end

    # Check if all active contenders also have negative deficit -> advance round & refill all active VMs
    if @vms[idx].deficit_ns < 0
      mut any_other_positive = false
      n = @vms.size.to_u64
      for i in 0_u64...n
        if i != idx
          last = @vms[i].last_submit_ns
          if last > 0_u64 && now_ns >= last && (now_ns - last) <= DRR_ACTIVE_WINDOW_NS && @vms[i].deficit_ns >= 0
            any_other_positive = true
            break
          end
        end
      end
      if !any_other_positive
        @round_counter += 1_u64
        for k in 0_u64...n
          @vms[k].deficit_ns = drr_refill_deficit(@vms[k].deficit_ns, @vms[k].weight)
        end
      end
    end

    delay = drr_throttle_delay_ns(@vms[idx].deficit_ns, contenders)
    if delay > 0
      @vms[idx].throttled_submissions += 1_u64
    end

    cost_i64 = drr_clamp_ewma(provisional).to_i64
    @vms[idx].deficit_ns = drr_charge_deficit(@vms[idx].deficit_ns, cost_i64)

    AdmitDecision.new(
      throttle_ns: delay,
      provisional_cost_ns: provisional,
      contenders: contenders,
      deficit_after_ns: @vms[idx].deficit_ns
    )
  end

  # Reconciles actual measured GPU execution duration against the provisional EWMA debit.
  pub def record_gpu_time!(vm_id: StrView, provisional_ns: UInt64, actual_ns: UInt64)
    match find_vm_idx(vm_id)
      when None then ()
      when Some(idx)
        @vms[idx].total_gpu_ns += actual_ns
        @vms[idx].ewma_gpu_ns = drr_update_ewma(@vms[idx].ewma_gpu_ns, actual_ns)
        # Reconcile delta between provisional and actual cost into deficit
        if actual_ns > provisional_ns
          extra = actual_ns - provisional_ns
          extra_clamped = if extra > 100000000_u64 then 100000000 else extra.to_i64 end
          @vms[idx].deficit_ns = drr_charge_deficit(@vms[idx].deficit_ns, extra_clamped)
        elsif provisional_ns > actual_ns
          refund = provisional_ns - actual_ns
          refund_clamped = if refund > 32000000_u64 then 32000000 else refund.to_i64 end
          @vms[idx].deficit_ns = drr_clamp_deficit(@vms[idx].deficit_ns + refund_clamped)
        end
    end
  end

  pub def stats -> Array[DrrVmStats]
    mut out = Array[DrrVmStats].with_capacity(@vms.size)
    for i in 0_u64...@vms.size.to_u64
      v = @vms[i]
      out.push!(DrrVmStats.new(
        vm_id: v.vm_id.clone,
        weight: v.weight,
        deficit_ns: v.deficit_ns,
        ewma_gpu_ns: v.ewma_gpu_ns,
        submissions: v.submissions,
        throttled_submissions: v.throttled_submissions,
        total_gpu_ns: v.total_gpu_ns,
        active_sessions: v.active_sessions
      ))
    end
    out
  end
end
