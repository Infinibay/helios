# Helios KMD — Monotonic Fences, Coalesced IRQ No-Lost-Wakeup, IRQL & TDR State Machine (`no_alloc`)
# Owns:    Monotonic per-engine fence monotonicity proofs, coalesced IRQ (kmd_irq_armed) no-lost-wakeup
#          protocol state machine, IRQL discipline policy checks, and per-engine TDR recovery state machine.
# Flow:    adapter / ddi_pnp (ISR/DPC) / ddi_submit (Submit/Preempt/ResetEngine) -> sync_irq
# Failure: out-of-order fences clamped monotonically; invalid engine/IRQL rejected cleanly

module HeliosKmdSyncIrq
no_alloc

# ============================================================================
# 1. Windows IRQL Constants & Verified Discipline Policy (KMD-02, TST-01)
# ============================================================================

pub const IRQL_PASSIVE_LEVEL: UInt8  = 0_u8
pub const IRQL_APC_LEVEL: UInt8      = 1_u8
pub const IRQL_DISPATCH_LEVEL: UInt8 = 2_u8
pub const IRQL_DIRQL_MIN: UInt8      = 3_u8

# Operation classes for IRQL enforcement:
# 0 = ZwSection/Pool/PnP (strictly PASSIVE_LEVEL)
# 1 = DPC/Submit/Paging/Flip (<= DISPATCH_LEVEL)
# 2 = NotifyInterrupt (strictly DIRQL >= 3)
pub const OP_CLASS_PASSIVE_ONLY: UInt8    = 0_u8
pub const OP_CLASS_UP_TO_DISPATCH: UInt8  = 1_u8
pub const OP_CLASS_DIRQL_ONLY: UInt8      = 2_u8

pub verified total def irql_allowed_for_op?(current_irql: UInt8, op_class: UInt8) -> res: Bool
  ensures (op_class == 0_u8 ==> res == (current_irql == 0_u8))
  ensures (op_class == 1_u8 ==> res == (current_irql <= 2_u8))
  ensures (op_class == 2_u8 ==> res == (current_irql >= 3_u8))
  ensures (op_class > 2_u8 ==> !res)

  if op_class == OP_CLASS_PASSIVE_ONLY
    current_irql == IRQL_PASSIVE_LEVEL
  elsif op_class == OP_CLASS_UP_TO_DISPATCH
    current_irql <= IRQL_DISPATCH_LEVEL
  elsif op_class == OP_CLASS_DIRQL_ONLY
    current_irql >= IRQL_DIRQL_MIN
  else
    false
  end
end

# ============================================================================
# 2. Monotonic Fence Tracker & Coalesced IRQ No-Lost-Wakeup Model (TST-01)
# ============================================================================

pub struct EngineFenceState
  submitted: UInt64
  completed: UInt64
  notified: UInt64
  irq_armed: UInt32
  pending_irq_pulse: Bool

  invariant @notified <= @completed
  invariant @completed <= @submitted
  invariant @irq_armed <= 1_u32
end

impl EngineFenceState
  pub verified total def create -> res: EngineFenceState
    ensures res.submitted == 0_u64 && res.completed == 0_u64 && res.notified == 0_u64 && res.irq_armed == 1_u32

    EngineFenceState.new(
      submitted: 0_u64,
      completed: 0_u64,
      notified: 0_u64,
      irq_armed: 1_u32,
      pending_irq_pulse: false
    )
  end

  # Guest KMD submits a new monotonic fence (`next_fence > submitted`).
  pub verified total def submit!(next_fence: UInt64) -> ok: Bool
    requires next_fence > @submitted
    ensures  ok == true
    ensures  @submitted == next_fence
    ensures  @completed == old(@completed)
    ensures  @notified == old(@notified)

    @submitted = next_fence
    true
  end

  # Host completes fence `done_fence` (clamped monotonically to `[completed, submitted]`),
  # atomically consuming `irq_armed` -> 0 and emitting an MSI-X pulse iff `irq_armed` was 1.
  pub verified total def host_complete!(done_fence: UInt64) -> pulsed: Bool
    requires done_fence <= @submitted
    ensures  @completed >= old(@completed) && @completed <= @submitted
    ensures  (done_fence > old(@completed) ==> @completed == done_fence)
    ensures  (done_fence <= old(@completed) ==> @completed == old(@completed))
    ensures  (old(@irq_armed) == 1_u32 ==> (pulsed == true && @irq_armed == 0_u32 && @pending_irq_pulse == true))
    ensures  (old(@irq_armed) == 0_u32 ==> (pulsed == false && @irq_armed == 0_u32))

    if done_fence > @completed
      @completed = done_fence
    end
    if @irq_armed == 1_u32
      @irq_armed = 0_u32
      @pending_irq_pulse = true
      true
    else
      false
    end
  end

  # DPC drains completed fences, re-arms `irq_armed = 1`, and re-checks `completed > notified`
  # to guarantee ZERO lost wakeups even if host advanced `completed` concurrently with re-arm!
  pub verified total def dpc_drain_and_rearm! -> needs_rescan: Bool
    ensures @notified == @completed
    ensures @irq_armed == 1_u32
    ensures @pending_irq_pulse == false
    ensures (old(@completed) > old(@notified) ==> needs_rescan == true)
    ensures (old(@completed) == old(@notified) ==> needs_rescan == false)

    had_work = @completed > @notified
    @notified = @completed
    @pending_irq_pulse = false
    @irq_armed = 1_u32
    had_work
  end
end

# Pure monotonic advance helper for SHM CL3 / fence reporting.
pub verified total def monotonic_advance_u64(current: UInt64, candidate: UInt64) -> res: UInt64
  ensures res >= current && res >= candidate
  ensures (candidate > current ==> res == candidate)
  ensures (candidate <= current ==> res == current)

  if candidate > current
    candidate
  else
    current
  end
end

# Clamps a raw SHM CL3 hardware fence to the KMD's last submitted fence for this boot epoch
# so a stale fence from a previous VM boot can never exceed `submitted_fence` (prevents 0x119).
pub verified total def clamp_hw_fence_to_submitted(hw_fence: UInt64, submitted_fence: UInt64) -> res: UInt64
  ensures res <= submitted_fence && res <= hw_fence
  ensures (hw_fence <= submitted_fence ==> res == hw_fence)
  ensures (hw_fence > submitted_fence ==> res == submitted_fence)

  if hw_fence <= submitted_fence
    hw_fence
  else
    submitted_fence
  end
end

# Computes WDK `DXGKARG_RESETENGINE.LastAbortedFenceId` safely bounded by local KMD state
# (`max(submitted_fence, completed_fence)`), never reading raw unclamped SHM fences.
pub verified total def compute_reset_aborted_fence(submitted_fence: UInt64, completed_fence: UInt64) -> res: UInt64
  requires completed_fence <= submitted_fence
  ensures  res == submitted_fence && res >= completed_fence

  if submitted_fence > completed_fence
    submitted_fence
  else
    completed_fence
  end
end

# ============================================================================
# 3. Per-Engine TDR State Machine (Engine 0 = 3D, Engine 1 = Copy, KMD-08)
# ============================================================================

pub const ENGINE_COUNT: UInt32   = 2_u32
pub const ENGINE_3D: UInt32      = 0_u32
pub const ENGINE_COPY: UInt32    = 1_u32

pub const ENGINE_STATE_RUNNING: UInt8    = 0_u8
pub const ENGINE_STATE_PREEMPTING: UInt8 = 1_u8
pub const ENGINE_STATE_RESETTING: UInt8  = 2_u8
pub const ENGINE_STATE_FAULTED: UInt8    = 3_u8

pub struct EngineTdrMachine
  node_ordinal: UInt32
  state: UInt8
  reset_count: UInt32
  last_preempt_fence: UInt64
  last_completed_fence: UInt64

  invariant @node_ordinal < 2_u32
  invariant @state <= 3_u8
end

impl EngineTdrMachine
  pub verified total def create(node_ordinal: UInt32) -> res: EngineTdrMachine
    requires node_ordinal < 2_u32
    ensures  res.node_ordinal == node_ordinal && res.state == 0_u8 && res.reset_count == 0_u32

    EngineTdrMachine.new(
      node_ordinal: node_ordinal,
      state: ENGINE_STATE_RUNNING,
      reset_count: 0_u32,
      last_preempt_fence: 0_u64,
      last_completed_fence: 0_u64
    )
  end

  pub verified total def begin_preempt!(preempt_fence: UInt64) -> ok: Bool
    ensures (old(@state) == 0_u8 ==> (ok == true && @state == 1_u8 && @last_preempt_fence == preempt_fence))
    ensures (old(@state) != 0_u8 ==> (ok == false && @state == old(@state)))

    if @state == ENGINE_STATE_RUNNING
      @state = ENGINE_STATE_PREEMPTING
      @last_preempt_fence = preempt_fence
      true
    else
      false
    end
  end

  pub verified total def complete_preempt!(completed_fence: UInt64)
    ensures @state == 0_u8
    ensures @last_completed_fence >= old(@last_completed_fence)

    @last_completed_fence = monotonic_advance_u64(@last_completed_fence, completed_fence)
    @state = ENGINE_STATE_RUNNING
  end

  # Per-engine TDR reset (`DxgkDdiResetEngine` / `DxgkDdiResetFromTimeout`):
  # transitions engine through RESETTING -> RUNNING and advances reset counter without overflow.
  pub verified total def reset_engine!(abort_fence: UInt64)
    requires @reset_count < UInt32::MAX
    ensures  @state == 0_u8
    ensures  @reset_count == old(@reset_count) + 1_u32
    ensures  @last_completed_fence >= old(@last_completed_fence)

    @state = ENGINE_STATE_RESETTING
    @last_completed_fence = monotonic_advance_u64(@last_completed_fence, abort_fence)
    @reset_count += 1_u32
    @state = ENGINE_STATE_RUNNING
  end
end

pub verified total def valid_engine_node?(node_ordinal: UInt32) -> res: Bool
  ensures res == (node_ordinal < 2_u32)

  node_ordinal < ENGINE_COUNT
end
