//! Bounded, chunked generational handle table (`GenSlab<T>`, Spec 03 §1.1).
//!
//! Provides O(1) direct-indexed handle lookup (~2 ns, zero SipHash) with strict
//! per-type caps (`helios_proto::handle_caps`) so forged `slot_index = u32::MAX`
//! handles are rejected immediately without OOM.

use helios_proto::handle::{HandleType, HeliosHandle};

/// Chunk size for on-demand backing allocation (1024 slots per chunk).
const CHUNK_SIZE: usize = 1024;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SlabError {
    NullHandle,
    WrongType { expected: HandleType, got: u8 },
    WrongDevice { expected: u8, got: u8 },
    ZeroGeneration,
    SlotOutOfRange { slot: u32, max_slots: u32 },
    StaleGeneration { expected: u16, got: u16 },
    NotFound,
    AlreadyOccupied,
    Poisoned(i32),
}

impl SlabError {
    #[inline]
    pub fn vk_result(&self) -> i32 {
        match self {
            Self::Poisoned(res) => *res,
            // VK_ERROR_INITIALIZATION_FAILED (-3) or OUT_OF_HOST_MEMORY (-1)
            Self::SlotOutOfRange { .. } => -1,
            _ => -3,
        }
    }
}

enum SlotState<T> {
    Empty,
    Live(T),
    Poisoned(i32),
}

struct GenSlot<T> {
    generation: u16,
    state: SlotState<T>,
}

impl<T> Default for GenSlot<T> {
    fn default() -> Self {
        Self {
            generation: 0,
            state: SlotState::Empty,
        }
    }
}

/// Bounded, chunk-allocated generational handle slab indexed directly by `HeliosHandle::slot_index()`.
pub struct GenSlab<T> {
    expected_type: HandleType,
    device_slot: u8,
    max_slots: u32,
    live_count: usize,
    chunks: Vec<Option<Box<[GenSlot<T>]>>>,
}

impl<T> GenSlab<T> {
    pub fn new(expected_type: HandleType, device_slot: u8, max_slots: u32) -> Self {
        let num_chunks = (max_slots as usize).div_ceil(CHUNK_SIZE);
        let mut chunks = Vec::with_capacity(num_chunks);
        chunks.resize_with(num_chunks, || None);
        Self {
            expected_type,
            device_slot,
            max_slots,
            live_count: 0,
            chunks,
        }
    }

    #[inline]
    pub fn max_slots(&self) -> u32 {
        self.max_slots
    }

    #[inline]
    pub fn live_count(&self) -> usize {
        self.live_count
    }

    #[inline]
    fn validate_coords(&self, h: HeliosHandle) -> Result<(usize, usize, u16), SlabError> {
        if h.is_null() {
            return Err(SlabError::NullHandle);
        }
        let raw_ty = h.type_tag_raw();
        if raw_ty != self.expected_type as u8 {
            return Err(SlabError::WrongType {
                expected: self.expected_type,
                got: raw_ty,
            });
        }
        let dev = h.device_slot();
        if dev != self.device_slot {
            return Err(SlabError::WrongDevice {
                expected: self.device_slot,
                got: dev,
            });
        }
        let gen_val = h.generation();
        if gen_val == 0 {
            return Err(SlabError::ZeroGeneration);
        }
        let slot = h.slot_index();
        if slot >= self.max_slots {
            return Err(SlabError::SlotOutOfRange {
                slot,
                max_slots: self.max_slots,
            });
        }
        let chunk_idx = (slot as usize) / CHUNK_SIZE;
        let local_idx = (slot as usize) % CHUNK_SIZE;
        Ok((chunk_idx, local_idx, gen_val))
    }

    fn ensure_chunk(&mut self, chunk_idx: usize) -> &mut [GenSlot<T>] {
        let slot = &mut self.chunks[chunk_idx];
        if slot.is_none() {
            let mut v = Vec::with_capacity(CHUNK_SIZE);
            v.resize_with(CHUNK_SIZE, GenSlot::default);
            *slot = Some(v.into_boxed_slice());
        }
        slot.as_deref_mut().expect("chunk initialized above")
    }

    /// Inserts a live object at `handle`. Rejects duplicate live slots or out-of-cap indices.
    pub fn insert(&mut self, handle: HeliosHandle, value: T) -> Result<(), SlabError> {
        self.try_insert(handle, value).map_err(|(e, _)| e)
    }

    /// Inserts a live object at `handle`, returning the uninserted `value` on error so callers
    /// can deterministically destroy host Vulkan resources without leaking them.
    pub fn try_insert(&mut self, handle: HeliosHandle, value: T) -> Result<(), (SlabError, T)> {
        let (chunk_idx, local_idx, gen_val) = match self.validate_coords(handle) {
            Ok(c) => c,
            Err(e) => return Err((e, value)),
        };
        let chunk = self.ensure_chunk(chunk_idx);
        let slot = &mut chunk[local_idx];
        if !matches!(slot.state, SlotState::Empty) {
            return Err((SlabError::AlreadyOccupied, value));
        }
        slot.generation = gen_val;
        slot.state = SlotState::Live(value);
        self.live_count += 1;
        Ok(())
    }

    /// Marks `handle` as `SlotState::Poisoned(vk_result)` so dependent async ops propagate
    /// the root failure cleanly without host Vulkan UB (Spec 03 §1.3).
    pub fn insert_poisoned(
        &mut self,
        handle: HeliosHandle,
        vk_result: i32,
    ) -> Result<(), SlabError> {
        let (chunk_idx, local_idx, gen_val) = self.validate_coords(handle)?;
        let was_live = {
            let chunk = self.ensure_chunk(chunk_idx);
            let slot = &mut chunk[local_idx];
            let live = matches!(slot.state, SlotState::Live(_));
            slot.generation = gen_val;
            slot.state = SlotState::Poisoned(vk_result);
            live
        };
        if was_live {
            self.live_count = self.live_count.saturating_sub(1);
        }
        Ok(())
    }

    #[inline]
    pub fn get(&self, handle: HeliosHandle) -> Result<&T, SlabError> {
        let (chunk_idx, local_idx, gen_val) = self.validate_coords(handle)?;
        let chunk = self.chunks[chunk_idx]
            .as_deref()
            .ok_or(SlabError::NotFound)?;
        let slot = &chunk[local_idx];
        match &slot.state {
            SlotState::Empty => Err(SlabError::NotFound),
            SlotState::Live(v) => {
                if slot.generation != gen_val {
                    return Err(SlabError::StaleGeneration {
                        expected: slot.generation,
                        got: gen_val,
                    });
                }
                Ok(v)
            }
            SlotState::Poisoned(err) => {
                if slot.generation != gen_val {
                    return Err(SlabError::StaleGeneration {
                        expected: slot.generation,
                        got: gen_val,
                    });
                }
                Err(SlabError::Poisoned(*err))
            }
        }
    }

    #[inline]
    pub fn get_mut(&mut self, handle: HeliosHandle) -> Result<&mut T, SlabError> {
        let (chunk_idx, local_idx, gen_val) = self.validate_coords(handle)?;
        let chunk = self.chunks[chunk_idx]
            .as_deref_mut()
            .ok_or(SlabError::NotFound)?;
        let slot = &mut chunk[local_idx];
        match &mut slot.state {
            SlotState::Empty => Err(SlabError::NotFound),
            SlotState::Live(v) => {
                if slot.generation != gen_val {
                    return Err(SlabError::StaleGeneration {
                        expected: slot.generation,
                        got: gen_val,
                    });
                }
                Ok(v)
            }
            SlotState::Poisoned(err) => {
                if slot.generation != gen_val {
                    return Err(SlabError::StaleGeneration {
                        expected: slot.generation,
                        got: gen_val,
                    });
                }
                Err(SlabError::Poisoned(*err))
            }
        }
    }

    /// Removes `handle`. Returns `Ok(Some(value))` if live, `Ok(None)` if poisoned or null.
    pub fn remove(&mut self, handle: HeliosHandle) -> Result<Option<T>, SlabError> {
        if handle.is_null() {
            return Ok(None);
        }
        let (chunk_idx, local_idx, gen_val) = self.validate_coords(handle)?;
        let Some(chunk) = self.chunks[chunk_idx].as_deref_mut() else {
            return Err(SlabError::NotFound);
        };
        let slot = &mut chunk[local_idx];
        match slot.state {
            SlotState::Empty => Err(SlabError::NotFound),
            SlotState::Poisoned(_) => {
                if slot.generation != gen_val {
                    return Err(SlabError::StaleGeneration {
                        expected: slot.generation,
                        got: gen_val,
                    });
                }
                slot.state = SlotState::Empty;
                Ok(None)
            }
            SlotState::Live(_) => {
                if slot.generation != gen_val {
                    return Err(SlabError::StaleGeneration {
                        expected: slot.generation,
                        got: gen_val,
                    });
                }
                let prev = std::mem::replace(&mut slot.state, SlotState::Empty);
                self.live_count = self.live_count.saturating_sub(1);
                match prev {
                    SlotState::Live(v) => Ok(Some(v)),
                    _ => unreachable!(),
                }
            }
        }
    }

    /// Iterates over all live values in slot order without removing them.
    pub fn values(&self) -> impl Iterator<Item = &T> {
        self.chunks
            .iter()
            .flatten()
            .flat_map(|chunk| chunk.iter())
            .filter_map(|slot| match &slot.state {
                SlotState::Live(v) => Some(v),
                _ => None,
            })
    }

    /// Drains all live values in deterministic slot order (used by 22-stage teardown).
    pub fn drain_live(&mut self) -> Vec<T> {
        let mut out = Vec::with_capacity(self.live_count);
        for chunk in self.chunks.iter_mut().flatten() {
            for slot in chunk.iter_mut() {
                let prev = std::mem::replace(&mut slot.state, SlotState::Empty);
                if let SlotState::Live(v) = prev {
                    out.push(v);
                }
            }
        }
        self.live_count = 0;
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gen_slab_insert_lookup_recycle_and_reject_forged() {
        let mut slab = GenSlab::<u64>::new(HandleType::Buffer, 1, 2048);

        let h1 = HeliosHandle::pack(HandleType::Buffer, 1, 1, 0);
        slab.insert(h1, 42).unwrap();
        assert_eq!(*slab.get(h1).unwrap(), 42);
        assert_eq!(slab.live_count(), 1);

        // Wrong type, wrong device, zero gen, out-of-range slot (u32::MAX anti-OOM).
        let wrong_ty = HeliosHandle::pack(HandleType::Image, 1, 1, 0);
        assert!(matches!(
            slab.get(wrong_ty),
            Err(SlabError::WrongType { .. })
        ));

        let wrong_dev = HeliosHandle::pack(HandleType::Buffer, 2, 1, 0);
        assert!(matches!(
            slab.get(wrong_dev),
            Err(SlabError::WrongDevice { .. })
        ));

        let forged_huge = HeliosHandle::pack(HandleType::Buffer, 1, 1, u32::MAX);
        assert!(matches!(
            slab.insert(forged_huge, 99),
            Err(SlabError::SlotOutOfRange { .. })
        ));

        // Remove and recycle with incremented generation.
        assert_eq!(slab.remove(h1).unwrap(), Some(42));
        assert_eq!(slab.live_count(), 0);
        assert!(matches!(slab.get(h1), Err(SlabError::NotFound)));

        let h2 = HeliosHandle::pack(HandleType::Buffer, 1, 2, 0);
        slab.insert(h2, 100).unwrap();
        assert!(matches!(
            slab.get(h1),
            Err(SlabError::StaleGeneration {
                expected: 2,
                got: 1
            })
        ));
        assert_eq!(*slab.get(h2).unwrap(), 100);

        // Poisoned handle propagation & cleanup.
        let h3 = HeliosHandle::pack(HandleType::Buffer, 1, 1, 1500);
        slab.insert_poisoned(h3, -2).unwrap();
        assert_eq!(slab.get(h3), Err(SlabError::Poisoned(-2)));
        assert_eq!(slab.remove(h3).unwrap(), None);

        let drained = slab.drain_live();
        assert_eq!(drained, vec![100]);
        assert_eq!(slab.live_count(), 0);
    }

    #[test]
    fn gen_slab_try_insert_ownership_vk_results_values_and_stale_remove() {
        let mut slab = GenSlab::<String>::new(HandleType::Image, 3, 2048);
        assert_eq!(slab.max_slots(), 2048);

        // SlabError::vk_result mappings
        assert_eq!(SlabError::Poisoned(-4).vk_result(), -4);
        assert_eq!(
            SlabError::SlotOutOfRange {
                slot: 9999,
                max_slots: 2048
            }
            .vk_result(),
            -1
        );
        assert_eq!(SlabError::NullHandle.vk_result(), -3);

        // try_insert returns value on error (Null, ZeroGen, AlreadyOccupied)
        let (e_null, val) = slab.try_insert(HeliosHandle::NULL, "owned".into()).unwrap_err();
        assert_eq!(e_null, SlabError::NullHandle);
        assert_eq!(val, "owned");

        let zero_gen = HeliosHandle(((HandleType::Image as u64) << 56) | (3u64 << 48));
        assert_eq!(
            slab.try_insert(zero_gen, "zg".into()).unwrap_err().0,
            SlabError::ZeroGeneration
        );

        let h1 = HeliosHandle::pack(HandleType::Image, 3, 1, 5);
        slab.try_insert(h1, "first".into()).unwrap();
        let (e_occ, ret) = slab.try_insert(h1, "dup".into()).unwrap_err();
        assert_eq!(e_occ, SlabError::AlreadyOccupied);
        assert_eq!(ret, "dup");

        // get_mut & values iterator
        slab.get_mut(h1).unwrap().push_str("-mut");
        let vals: Vec<&str> = slab.values().map(String::as_str).collect();
        assert_eq!(vals, vec!["first-mut"]);

        // remove(NULL) is Ok(None); remove with wrong generation returns StaleGeneration
        assert_eq!(slab.remove(HeliosHandle::NULL), Ok(None));
        let h1_bad_gen = HeliosHandle::pack(HandleType::Image, 3, 2, 5);
        assert_eq!(
            slab.remove(h1_bad_gen),
            Err(SlabError::StaleGeneration {
                expected: 1,
                got: 2
            })
        );

        // Poisoned slot with stale generation also returns StaleGeneration
        let hp = HeliosHandle::pack(HandleType::Image, 3, 4, 1200);
        slab.insert_poisoned(hp, -2).unwrap();
        let hp_stale = HeliosHandle::pack(HandleType::Image, 3, 5, 1200);
        assert_eq!(
            slab.remove(hp_stale),
            Err(SlabError::StaleGeneration {
                expected: 4,
                got: 5
            })
        );
    }
}
