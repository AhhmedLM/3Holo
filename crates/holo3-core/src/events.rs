//! Double-buffered typed event queue with zero steady-state heap allocation.

/// Double-buffered per-frame event channel.
///
/// Events pushed during frame `N` remain readable throughout frames `N` and `N + 1`,
/// after which [`Self::swap_buffers`] clears the older buffer while retaining its heap capacity.
#[derive(Debug, Clone)]
pub struct EventQueue<E> {
    previous: Vec<E>,
    current: Vec<E>,
}

impl<E> Default for EventQueue<E> {
    fn default() -> Self {
        Self::new()
    }
}

impl<E> EventQueue<E> {
    /// Creates an empty double-buffered event queue.
    pub fn new() -> Self {
        Self {
            previous: Vec::new(),
            current: Vec::new(),
        }
    }

    /// Creates a queue with initial capacity in both frame buffers.
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            previous: Vec::with_capacity(capacity),
            current: Vec::with_capacity(capacity),
        }
    }

    /// Pushes a single event into the current frame buffer.
    #[inline]
    pub fn send(&mut self, event: E) {
        self.current.push(event);
    }

    /// Appends multiple events into the current frame buffer.
    pub fn send_batch<I: IntoIterator<Item = E>>(&mut self, events: I) {
        self.current.extend(events);
    }

    /// Iterates over all unread events across the previous and current frame buffers in FIFO order.
    pub fn read(&self) -> impl Iterator<Item = &E> {
        self.previous.iter().chain(self.current.iter())
    }

    /// Iterates only over events sent during the current frame.
    pub fn read_current(&self) -> &[E] {
        &self.current
    }

    /// Total number of live events across both buffers.
    #[inline]
    pub fn len(&self) -> usize {
        self.previous.len() + self.current.len()
    }

    /// Returns `true` if no events are present in either buffer.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.previous.is_empty() && self.current.is_empty()
    }

    /// Advances the double buffer at frame boundaries without freeing allocated capacity.
    pub fn swap_buffers(&mut self) {
        self.previous.clear();
        core::mem::swap(&mut self.previous, &mut self.current);
    }

    /// Clears both buffers immediately.
    pub fn clear_all(&mut self) {
        self.previous.clear();
        self.current.clear();
    }
}
