//! Visibility and rendering layer bitmasks for cameras, lights, and scene nodes.

use bitflags::bitflags;
use serde::{Deserialize, Serialize};

bitflags! {
    /// 32-bit layer mask used for selective camera culling, shadows, and raycasting.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
    #[serde(transparent)]
    pub struct Layers: u32 {
        /// No layers enabled.
        const NONE = 0;
        /// Primary gameplay world geometry (bit 0).
        const DEFAULT = 1 << 0;
        /// UI and HUD overlay elements (bit 1).
        const UI = 1 << 1;
        /// Editor / studio gizmos and debug overlays (bit 2).
        const STUDIO = 1 << 2;
        /// Skybox / environment backdrop (bit 3).
        const ENVIRONMENT = 1 << 3;
        /// All 32 layers enabled.
        const ALL = u32::MAX;
    }
}

impl Default for Layers {
    #[inline]
    fn default() -> Self {
        Self::DEFAULT
    }
}

impl Layers {
    /// Returns a mask with only bit `index` (`0..32`) enabled, or [`Self::NONE`] if out of range.
    #[inline]
    pub const fn bit(index: u32) -> Self {
        if index < 32 {
            Self::from_bits_truncate(1_u32 << index)
        } else {
            Self::NONE
        }
    }
}
