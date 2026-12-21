//! Frame pacing state machine (`FIFO` / `FIFO_RELAXED` / `MAILBOX` / `IMMEDIATE` + VRR) and hybrid promote debounce.

use super::*;

// ---------------------------------------------------------------------------
// Frame Pacing State Machine (`FIFO` / `FIFO_RELAXED` / `MAILBOX` / `IMMEDIATE` + VRR)
// ---------------------------------------------------------------------------

/// Pure-logic host-driven frame pacer enforcing slot availability & VSync/VRR deadlines.
pub struct FramePacer {
    pub image_count: usize,
    pub present_mode: vk::PresentModeKHR,
    pub max_in_flight: u64,
    pub next_frame_seq: u64,
    pub next_cursor: usize,
    pub slot_busy_until: [u64; 8],
    pub slot_acquired: [bool; 8],
    pub last_acquire_at: Option<Instant>,
    pub past_timings: VecDeque<vk::PastPresentationTimingGOOGLE>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AcquireDecision {
    Ready { image_index: u32 },
    Wait { sleep_hint: Duration },
    NotReady,
    TimedOut,
}

impl FramePacer {
    pub fn new(image_count: usize, present_mode: vk::PresentModeKHR, max_in_flight: u64) -> Self {
        Self {
            image_count: image_count.clamp(2, 8),
            present_mode,
            max_in_flight: max_in_flight.clamp(1, 3),
            next_frame_seq: 1,
            next_cursor: 0,
            slot_busy_until: [0; 8],
            slot_acquired: [false; 8],
            last_acquire_at: None,
            past_timings: VecDeque::with_capacity(16),
        }
    }

    /// Evaluates whether an image slot can be acquired at `now` given the host's mirrored
    /// `timeline_counter` (`HostStatusBlock::sync_slots[timeline_sync_slot]`), `target_refresh_mhz`,
    /// `encoder_queue_depth`, `last_encode_us`, `pacing_phase_offset_ns`, and caller `deadline`.
    #[allow(clippy::too_many_arguments)]
    pub fn poll_acquire(
        &mut self,
        now: Instant,
        deadline: Option<Instant>,
        timeout_is_zero: bool,
        timeline_counter: u64,
        target_refresh_mhz: u32,
        encoder_queue_depth: u32,
        last_encode_us: u32,
        pacing_phase_offset_ns: i64,
        vrr_enabled: bool,
    ) -> AcquireDecision {
        // 1. Find a free image slot that is NOT currently acquired AND whose encode_done_val
        // (`2 * frame_seq`) has passed, so the same image is NEVER returned twice before present!
        let mut chosen = None;
        for step in 0..self.image_count {
            let idx = (self.next_cursor + step) % self.image_count;
            if !self.slot_acquired[idx] && timeline_counter >= self.slot_busy_until[idx] {
                chosen = Some(idx);
                break;
            }
        }

        let completed_frames = timeline_counter / 2;
        let in_flight = self
            .next_frame_seq
            .saturating_sub(1)
            .saturating_sub(completed_frames);

        // Enforce in-flight latency cap for FIFO / FIFO_RELAXED (MAILBOX supersedes old frames).
        let backpressured = chosen.is_none()
            || (matches!(
                self.present_mode,
                vk::PresentModeKHR::FIFO | vk::PresentModeKHR::FIFO_RELAXED
            ) && in_flight >= self.max_in_flight);

        if backpressured {
            if timeout_is_zero {
                return AcquireDecision::NotReady;
            }
            if let Some(dl) = deadline {
                if now >= dl {
                    return AcquireDecision::TimedOut;
                }
            }
            return AcquireDecision::Wait {
                sleep_hint: Duration::from_micros(250),
            };
        }

        // 2. Apply VSync deadline for FIFO / FIFO_RELAXED (unless VRR or uncapped modes).
        if matches!(
            self.present_mode,
            vk::PresentModeKHR::FIFO | vk::PresentModeKHR::FIFO_RELAXED
        ) && !vrr_enabled
        {
            let refresh_mhz = if target_refresh_mhz == 0 {
                60_000
            } else {
                target_refresh_mhz.clamp(1_000, 500_000)
            };
            let base_interval_ns = 1_000_000_000_000u64 / (refresh_mhz as u64);
            let phase_adj = pacing_phase_offset_ns.clamp(-2_000_000, 2_000_000);
            let queue_stretch_ns = if encoder_queue_depth >= 2 {
                (last_encode_us as u64).saturating_mul(500)
            } else {
                0
            };
            let interval_ns = (base_interval_ns as i64)
                .saturating_add(phase_adj)
                .saturating_add(queue_stretch_ns as i64)
                .max(1_000_000) as u64;

            if let Some(prev) = self.last_acquire_at {
                let target_at = prev + Duration::from_nanos(interval_ns);
                if now < target_at {
                    if timeout_is_zero {
                        return AcquireDecision::NotReady;
                    }
                    if let Some(dl) = deadline {
                        if now >= dl {
                            return AcquireDecision::TimedOut;
                        }
                        let rem_target = target_at.saturating_duration_since(now);
                        let rem_dl = dl.saturating_duration_since(now);
                        return AcquireDecision::Wait {
                            sleep_hint: rem_target.min(rem_dl),
                        };
                    }
                    return AcquireDecision::Wait {
                        sleep_hint: target_at.saturating_duration_since(now),
                    };
                }
            }
        }

        let idx = chosen.expect("checked above");
        self.slot_acquired[idx] = true;
        self.next_cursor = (idx + 1) % self.image_count;
        self.last_acquire_at = Some(now);
        AcquireDecision::Ready {
            image_index: idx as u32,
        }
    }

    /// Marks `image_index` busy until `signal_timeline_value = 2 * frame_seq` and releases its acquired bit.
    pub fn record_present(&mut self, image_index: u32, present_id: u32, timestamp_ns: u64) -> u64 {
        let seq = self.next_frame_seq;
        self.next_frame_seq = self.next_frame_seq.wrapping_add(1).max(1);
        let idx = (image_index as usize) % self.image_count;
        self.slot_acquired[idx] = false;
        self.slot_busy_until[idx] = seq.saturating_mul(2);
        if self.past_timings.len() >= 16 {
            self.past_timings.pop_front();
        }
        self.past_timings
            .push_back(vk::PastPresentationTimingGOOGLE {
                present_id,
                desired_present_time: timestamp_ns,
                actual_present_time: timestamp_ns,
                earliest_present_time: timestamp_ns,
                present_margin: 0,
            });
        seq
    }
}

/// 3-frame debounced fullscreen promotion/demotion tracker for `HybridPresent`.
#[derive(Debug, Default)]
pub struct HybridPromoteState {
    pub currently_direct: bool,
    pub(super) consecutive_matches: u8,
}

impl HybridPromoteState {
    pub fn update(&mut self, wants_direct: bool) -> bool {
        if wants_direct == self.currently_direct {
            self.consecutive_matches = 0;
        } else {
            self.consecutive_matches = self.consecutive_matches.saturating_add(1);
            if self.consecutive_matches >= 3 {
                self.currently_direct = wants_direct;
                self.consecutive_matches = 0;
            }
        }
        self.currently_direct
    }
}
