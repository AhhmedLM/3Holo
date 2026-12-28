//! Generational arena and ABA-safe typed handles.
//!
//! 3Holo uses generational indices instead of `Rc<RefCell<...>>` graphs so scene
//! nodes and GPU resources stay cache-friendly, cycle-safe, and free of reference leaks.

use core::fmt;
use core::hash::{Hash, Hasher};
use core::marker::PhantomData;

use bytemuck::{Pod, Zeroable};
use serde::{Deserialize, Serialize};

use crate::error::{HoloError, Result};

/// Maximum number of slots addressable by a 32-bit generational handle.
/// `u32::MAX` is reserved as an internal sentinel (`NONE`).
pub const MAX_ARENA_SLOTS: usize = (u32::MAX - 1) as usize;

/// Untyped 64-bit generational handle suitable for FFI, WASM command buffers, and serialization.
///
/// Generation `0` is permanently reserved for [`RawHandle::INVALID`]. Valid live handles always
/// carry `generation >= 1`.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, Pod, Zeroable)]
pub struct RawHandle {
    /// Zero-based slot index inside the owning arena.
    pub index: u32,
    /// Monotonic generation counter for ABA detection (`0` denotes an invalid handle).
    pub generation: u32,
}

impl RawHandle {
    /// Sentinel value representing no handle / null reference.
    pub const INVALID: Self = Self {
        index: u32::MAX,
        generation: 0,
    };

    /// Creates a new raw handle from its components.
    #[inline]
    pub const fn new(index: u32, generation: u32) -> Self {
        Self { index, generation }
    }

    /// Returns `true` if this handle is non-null (`generation != 0`).
    #[inline]
    pub const fn is_valid(self) -> bool {
        self.generation != 0
    }

    /// Packs `(index, generation)` into a single `u64` for compact JS/WASM transport.
    #[inline]
    pub const fn to_u64(self) -> u64 {
        ((self.generation as u64) << 32) | (self.index as u64)
    }

    /// Unpacks a `u64` previously produced by [`Self::to_u64`].
    #[inline]
    pub const fn from_u64(bits: u64) -> Self {
        Self {
            index: bits as u32,
            generation: (bits >> 32) as u32,
        }
    }
}

/// Strongly-typed generational handle pointing to an entry of type `T` inside an [`Arena<T>`].
#[derive(Serialize, Deserialize)]
#[serde(transparent)]
pub struct Handle<T> {
    raw: RawHandle,
    #[serde(skip)]
    _marker: PhantomData<fn() -> T>,
}

impl<T> Handle<T> {
    /// Sentinel value representing no handle.
    pub const INVALID: Self = Self {
        raw: RawHandle::INVALID,
        _marker: PhantomData,
    };

    /// Wraps a [`RawHandle`] as a typed handle.
    #[inline]
    pub const fn from_raw(raw: RawHandle) -> Self {
        Self {
            raw,
            _marker: PhantomData,
        }
    }

    /// Returns the underlying untyped [`RawHandle`].
    #[inline]
    pub const fn raw(self) -> RawHandle {
        self.raw
    }

    /// Returns the slot index.
    #[inline]
    pub const fn index(self) -> u32 {
        self.raw.index
    }

    /// Returns the generation counter.
    #[inline]
    pub const fn generation(self) -> u32 {
        self.raw.generation
    }

    /// Returns `true` if this handle is syntactically non-null (`generation != 0`).
    #[inline]
    pub const fn is_valid(self) -> bool {
        self.raw.is_valid()
    }

    /// Packs this handle into a `u64`.
    #[inline]
    pub const fn to_u64(self) -> u64 {
        self.raw.to_u64()
    }

    /// Unpacks a handle from a `u64`.
    #[inline]
    pub const fn from_u64(bits: u64) -> Self {
        Self::from_raw(RawHandle::from_u64(bits))
    }
}

impl<T> Copy for Handle<T> {}

impl<T> Clone for Handle<T> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> PartialEq for Handle<T> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.raw == other.raw
    }
}

impl<T> Eq for Handle<T> {}

impl<T> Hash for Handle<T> {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.raw.hash(state);
    }
}

impl<T> fmt::Debug for Handle<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Handle")
            .field("index", &self.raw.index)
            .field("generation", &self.raw.generation)
            .finish()
    }
}

#[derive(Debug, Clone)]
struct Slot<T> {
    generation: u32,
    value: Option<T>,
}

/// Contiguous generational arena with O(1) insertion, lookup, and removal.
#[derive(Debug, Clone)]
pub struct Arena<T> {
    slots: Vec<Slot<T>>,
    free_list: Vec<u32>,
    len: usize,
}

impl<T> Default for Arena<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T> Arena<T> {
    /// Creates an empty arena.
    pub fn new() -> Self {
        Self {
            slots: Vec::new(),
            free_list: Vec::new(),
            len: 0,
        }
    }

    /// Creates an empty arena with pre-allocated slot capacity.
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            slots: Vec::with_capacity(capacity),
            free_list: Vec::new(),
            len: 0,
        }
    }

    /// Returns the number of live entries stored in this arena.
    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` if there are no live entries.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Returns the total number of allocated slot entries (live + recycled).
    #[inline]
    pub fn slot_count(&self) -> usize {
        self.slots.len()
    }

    /// Inserts a value into the arena and returns its ABA-safe handle.
    pub fn insert(&mut self, value: T) -> Result<Handle<T>> {
        self.insert_with(|_| value)
    }

    /// Inserts a value constructed from its future handle.
    pub fn insert_with<F>(&mut self, build: F) -> Result<Handle<T>>
    where
        F: FnOnce(Handle<T>) -> T,
    {
        if let Some(index) = self.free_list.pop() {
            let slot_idx = index as usize;
            let generation = match self.slots.get(slot_idx) {
                Some(slot) => slot.generation,
                None => {
                    return Err(HoloError::InvalidHandle {
                        kind: "ArenaSlot",
                        index,
                        generation: 0,
                    });
                }
            };
            let handle = Handle::from_raw(RawHandle::new(index, generation));
            let value = build(handle);
            if let Some(slot) = self.slots.get_mut(slot_idx) {
                slot.value = Some(value);
                self.len += 1;
                return Ok(handle);
            }
            return Err(HoloError::InvalidHandle {
                kind: "ArenaSlot",
                index,
                generation,
            });
        }

        if self.slots.len() >= MAX_ARENA_SLOTS {
            return Err(HoloError::CapacityExceeded {
                kind: "Arena",
                max: MAX_ARENA_SLOTS,
            });
        }

        let index = self.slots.len() as u32;
        let generation = 1;
        let handle = Handle::from_raw(RawHandle::new(index, generation));
        let value = build(handle);
        self.slots.push(Slot {
            generation,
            value: Some(value),
        });
        self.len += 1;
        Ok(handle)
    }

    /// Returns `true` if `handle` currently points to a live entry.
    #[inline]
    pub fn contains(&self, handle: Handle<T>) -> bool {
        if !handle.is_valid() {
            return false;
        }
        match self.slots.get(handle.index() as usize) {
            Some(slot) => slot.generation == handle.generation() && slot.value.is_some(),
            None => false,
        }
    }

    /// Returns a shared reference to the entry for `handle`, if live.
    #[inline]
    pub fn get(&self, handle: Handle<T>) -> Option<&T> {
        if !handle.is_valid() {
            return None;
        }
        let slot = self.slots.get(handle.index() as usize)?;
        if slot.generation == handle.generation() {
            slot.value.as_ref()
        } else {
            None
        }
    }

    /// Returns a mutable reference to the entry for `handle`, if live.
    #[inline]
    pub fn get_mut(&mut self, handle: Handle<T>) -> Option<&mut T> {
        if !handle.is_valid() {
            return None;
        }
        let slot = self.slots.get_mut(handle.index() as usize)?;
        if slot.generation == handle.generation() {
            slot.value.as_mut()
        } else {
            None
        }
    }

    /// Returns a shared reference or a typed [`HoloError::InvalidHandle`].
    #[inline]
    pub fn try_get(&self, handle: Handle<T>, kind: &'static str) -> Result<&T> {
        self.get(handle).ok_or(HoloError::InvalidHandle {
            kind,
            index: handle.index(),
            generation: handle.generation(),
        })
    }

    /// Returns a mutable reference or a typed [`HoloError::InvalidHandle`].
    #[inline]
    pub fn try_get_mut(&mut self, handle: Handle<T>, kind: &'static str) -> Result<&mut T> {
        self.get_mut(handle).ok_or(HoloError::InvalidHandle {
            kind,
            index: handle.index(),
            generation: handle.generation(),
        })
    }

    /// Returns mutable references to two distinct live entries without `unsafe`.
    ///
    /// Returns `None` if the handles alias or either handle is stale/invalid.
    pub fn get_disjoint_mut(&mut self, a: Handle<T>, b: Handle<T>) -> Option<(&mut T, &mut T)> {
        if !a.is_valid() || !b.is_valid() || a.index() == b.index() {
            return None;
        }
        let idx_a = a.index() as usize;
        let idx_b = b.index() as usize;
        if idx_a >= self.slots.len() || idx_b >= self.slots.len() {
            return None;
        }
        if idx_a < idx_b {
            let (left, right) = self.slots.split_at_mut(idx_b);
            let slot_a = left.get_mut(idx_a)?;
            let slot_b = right.first_mut()?;
            if slot_a.generation == a.generation() && slot_b.generation == b.generation() {
                Some((slot_a.value.as_mut()?, slot_b.value.as_mut()?))
            } else {
                None
            }
        } else {
            let (left, right) = self.slots.split_at_mut(idx_a);
            let slot_b = left.get_mut(idx_b)?;
            let slot_a = right.first_mut()?;
            if slot_a.generation == a.generation() && slot_b.generation == b.generation() {
                Some((slot_a.value.as_mut()?, slot_b.value.as_mut()?))
            } else {
                None
            }
        }
    }

    /// Removes and returns the entry for `handle`, bumping its slot generation.
    pub fn remove(&mut self, handle: Handle<T>) -> Option<T> {
        if !handle.is_valid() {
            return None;
        }
        let slot = self.slots.get_mut(handle.index() as usize)?;
        if slot.generation != handle.generation() {
            return None;
        }
        let removed = slot.value.take()?;
        // Wrap cleanly while skipping generation 0 (reserved sentinel).
        let next_gen = slot.generation.wrapping_add(1);
        slot.generation = if next_gen == 0 { 1 } else { next_gen };
        self.free_list.push(handle.index());
        self.len = self.len.saturating_sub(1);
        Some(removed)
    }

    /// Removes all live entries while bumping generations so old handles remain invalid.
    pub fn clear(&mut self) {
        self.free_list.clear();
        for (idx, slot) in self.slots.iter_mut().enumerate() {
            if slot.value.take().is_some() {
                let next_gen = slot.generation.wrapping_add(1);
                slot.generation = if next_gen == 0 { 1 } else { next_gen };
            }
            self.free_list.push(idx as u32);
        }
        self.len = 0;
    }

    /// Retains only entries matching `predicate`, invalidating removed handles.
    pub fn retain<F>(&mut self, mut predicate: F)
    where
        F: FnMut(Handle<T>, &mut T) -> bool,
    {
        for (idx, slot) in self.slots.iter_mut().enumerate() {
            let handle = Handle::from_raw(RawHandle::new(idx as u32, slot.generation));
            let should_remove = match slot.value.as_mut() {
                Some(val) => !predicate(handle, val),
                None => false,
            };
            if should_remove {
                slot.value = None;
                let next_gen = slot.generation.wrapping_add(1);
                slot.generation = if next_gen == 0 { 1 } else { next_gen };
                self.free_list.push(idx as u32);
                self.len = self.len.saturating_sub(1);
            }
        }
    }

    /// Iterates over all live `(Handle<T>, &T)` pairs.
    pub fn iter(&self) -> impl Iterator<Item = (Handle<T>, &T)> {
        self.slots.iter().enumerate().filter_map(|(idx, slot)| {
            let value = slot.value.as_ref()?;
            let handle = Handle::from_raw(RawHandle::new(idx as u32, slot.generation));
            Some((handle, value))
        })
    }

    /// Iterates over all live `(Handle<T>, &mut T)` pairs.
    pub fn iter_mut(&mut self) -> impl Iterator<Item = (Handle<T>, &mut T)> {
        self.slots.iter_mut().enumerate().filter_map(|(idx, slot)| {
            let handle = Handle::from_raw(RawHandle::new(idx as u32, slot.generation));
            let value = slot.value.as_mut()?;
            Some((handle, value))
        })
    }

    /// Iterates over all live handles.
    pub fn handles(&self) -> impl Iterator<Item = Handle<T>> + '_ {
        self.slots.iter().enumerate().filter_map(|(idx, slot)| {
            slot.value.as_ref()?;
            Some(Handle::from_raw(RawHandle::new(
                idx as u32,
                slot.generation,
            )))
        })
    }
}
