//! Tracked resource pools backed by generational arenas.
//!
//! Used across CPU assets and GPU buffers/textures to guarantee deterministic
//! reclamation and make leaks immediately observable in telemetry and tests.

use serde::{Deserialize, Serialize};

use crate::arena::{Arena, Handle};
use crate::error::Result;

/// Allocation and lifetime counters reported by a [`ResourcePool`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResourceStats {
    /// Currently live resources.
    pub live: usize,
    /// Historical maximum of simultaneously live resources.
    pub peak: usize,
    /// Cumulative resources allocated over the pool's lifetime.
    pub total_allocated: u64,
    /// Cumulative resources freed over the pool's lifetime.
    pub total_freed: u64,
}

/// Generational resource pool with automatic lifetime statistics.
#[derive(Debug, Clone)]
pub struct ResourcePool<T> {
    kind: &'static str,
    arena: Arena<T>,
    stats: ResourceStats,
}

impl<T> ResourcePool<T> {
    /// Creates a new empty pool labeled with `kind` (used in error diagnostics).
    pub fn new(kind: &'static str) -> Self {
        Self {
            kind,
            arena: Arena::new(),
            stats: ResourceStats::default(),
        }
    }

    /// Creates a new pool with pre-allocated slot capacity.
    pub fn with_capacity(kind: &'static str, capacity: usize) -> Self {
        Self {
            kind,
            arena: Arena::with_capacity(capacity),
            stats: ResourceStats::default(),
        }
    }

    /// Returns the human-readable resource kind label.
    #[inline]
    pub const fn kind(&self) -> &'static str {
        self.kind
    }

    /// Returns current lifetime statistics.
    #[inline]
    pub const fn stats(&self) -> ResourceStats {
        self.stats
    }

    /// Returns the number of live resources in this pool.
    #[inline]
    pub fn len(&self) -> usize {
        self.arena.len()
    }

    /// Returns `true` if no resources are live.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.arena.is_empty()
    }

    /// Allocates a resource in the pool and returns its generational handle.
    pub fn allocate(&mut self, resource: T) -> Result<Handle<T>> {
        let handle = self.arena.insert(resource)?;
        self.stats.live = self.arena.len();
        if self.stats.live > self.stats.peak {
            self.stats.peak = self.stats.live;
        }
        self.stats.total_allocated = self.stats.total_allocated.saturating_add(1);
        Ok(handle)
    }

    /// Returns `true` if `handle` refers to a live resource.
    #[inline]
    pub fn contains(&self, handle: Handle<T>) -> bool {
        self.arena.contains(handle)
    }

    /// Fetches a shared reference to a live resource.
    #[inline]
    pub fn get(&self, handle: Handle<T>) -> Option<&T> {
        self.arena.get(handle)
    }

    /// Fetches a mutable reference to a live resource.
    #[inline]
    pub fn get_mut(&mut self, handle: Handle<T>) -> Option<&mut T> {
        self.arena.get_mut(handle)
    }

    /// Fetches a shared reference or returns [`crate::HoloError::InvalidHandle`].
    #[inline]
    pub fn try_get(&self, handle: Handle<T>) -> Result<&T> {
        self.arena.try_get(handle, self.kind)
    }

    /// Fetches a mutable reference or returns [`crate::HoloError::InvalidHandle`].
    #[inline]
    pub fn try_get_mut(&mut self, handle: Handle<T>) -> Result<&mut T> {
        self.arena.try_get_mut(handle, self.kind)
    }

    /// Frees a live resource, returning ownership so callers or RAII drops reclaim memory.
    pub fn free(&mut self, handle: Handle<T>) -> Option<T> {
        let removed = self.arena.remove(handle)?;
        self.stats.live = self.arena.len();
        self.stats.total_freed = self.stats.total_freed.saturating_add(1);
        Some(removed)
    }

    /// Drops every live resource and updates freed statistics.
    pub fn clear(&mut self) {
        let live_before = self.arena.len() as u64;
        self.arena.clear();
        self.stats.live = 0;
        self.stats.total_freed = self.stats.total_freed.saturating_add(live_before);
    }

    /// Iterates over all live `(Handle<T>, &T)` pairs.
    pub fn iter(&self) -> impl Iterator<Item = (Handle<T>, &T)> {
        self.arena.iter()
    }

    /// Iterates over all live `(Handle<T>, &mut T)` pairs.
    pub fn iter_mut(&mut self) -> impl Iterator<Item = (Handle<T>, &mut T)> {
        self.arena.iter_mut()
    }
}
