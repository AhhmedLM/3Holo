//! Structured error types for the 3Holo engine.

use thiserror::Error;

/// Unified error type returned by core and world operations in 3Holo.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum HoloError {
    /// A handle referenced an entry that does not exist or has been freed (stale generation).
    #[error("invalid {kind} handle (index={index}, generation={generation})")]
    InvalidHandle {
        /// Human-readable resource kind (e.g., `"Node"`, `"Material"`).
        kind: &'static str,
        /// Slot index of the invalid handle.
        index: u32,
        /// Generation counter of the invalid handle.
        generation: u32,
    },

    /// Assigning a parent would introduce a cycle in the scene hierarchy.
    #[error("scene hierarchy cycle detected when parenting node {child} under {parent}")]
    CycleDetected {
        /// Index of the node being reparented.
        child: u32,
        /// Index of the proposed parent node.
        parent: u32,
    },

    /// A caller supplied an invalid or out-of-range parameter.
    #[error("invalid parameter `{name}`: {message}")]
    InvalidParameter {
        /// Parameter name.
        name: &'static str,
        /// Reason the parameter was rejected.
        message: String,
    },

    /// An internal container reached its maximum addressable capacity.
    #[error("{kind} capacity exceeded (max={max})")]
    CapacityExceeded {
        /// Container or resource kind.
        kind: &'static str,
        /// Maximum supported capacity.
        max: usize,
    },

    /// A named resource or object could not be found.
    #[error("{kind} not found: {name}")]
    NotFound {
        /// Resource kind.
        kind: &'static str,
        /// Requested identifier or name.
        name: String,
    },

    /// Serialization or deserialization failed.
    #[error("serialization error: {0}")]
    Serialization(String),

    /// A `.3holo` document used an unsupported schema version.
    #[error("unsupported .3holo format version {found} (supported: {supported})")]
    UnsupportedFormatVersion {
        /// Version found in the input document.
        found: u32,
        /// Version supported by this engine build.
        supported: u32,
    },
}

/// Convenience result alias for 3Holo operations.
pub type Result<T> = core::result::Result<T, HoloError>;
