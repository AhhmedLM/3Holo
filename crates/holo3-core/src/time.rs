//! Frame clock and deterministic fixed-timestep simulation accumulator.

use serde::{Deserialize, Serialize};

use crate::error::{HoloError, Result};

/// Tracks variable-timestep frame timing, elapsed time, and smoothed FPS.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct Time {
    delta_seconds: f32,
    unscaled_delta_seconds: f32,
    elapsed_seconds: f64,
    frame_count: u64,
    time_scale: f32,
    smoothed_dt: f32,
}

impl Default for Time {
    fn default() -> Self {
        Self::new()
    }
}

impl Time {
    /// Creates a new clock at `t = 0`.
    pub const fn new() -> Self {
        Self {
            delta_seconds: 0.0,
            unscaled_delta_seconds: 0.0,
            elapsed_seconds: 0.0,
            frame_count: 0,
            time_scale: 1.0,
            smoothed_dt: 1.0 / 60.0,
        }
    }

    /// Advances the clock by `raw_delta_seconds` (negative or non-finite inputs clamp to `0.0`).
    pub fn advance(&mut self, raw_delta_seconds: f32) {
        let clamped_raw = if raw_delta_seconds.is_finite() && raw_delta_seconds > 0.0 {
            raw_delta_seconds
        } else {
            0.0
        };
        self.unscaled_delta_seconds = clamped_raw;
        self.delta_seconds = clamped_raw * self.time_scale;
        self.elapsed_seconds += f64::from(self.delta_seconds);
        self.frame_count = self.frame_count.saturating_add(1);

        if clamped_raw > 0.0 {
            // Exponential moving average for stable FPS readout.
            const ALPHA: f32 = 0.1;
            self.smoothed_dt = self.smoothed_dt * (1.0 - ALPHA) + clamped_raw * ALPHA;
        }
    }

    /// Scaled delta time for the current frame in seconds.
    #[inline]
    pub const fn delta_seconds(&self) -> f32 {
        self.delta_seconds
    }

    /// Unscaled real wall-clock delta time for the current frame in seconds.
    #[inline]
    pub const fn unscaled_delta_seconds(&self) -> f32 {
        self.unscaled_delta_seconds
    }

    /// Total elapsed scaled simulation time in seconds.
    #[inline]
    pub const fn elapsed_seconds(&self) -> f64 {
        self.elapsed_seconds
    }

    /// Number of rendered frames since startup.
    #[inline]
    pub const fn frame_count(&self) -> u64 {
        self.frame_count
    }

    /// Current time scale multiplier (`1.0` = real time, `0.0` = paused).
    #[inline]
    pub const fn time_scale(&self) -> f32 {
        self.time_scale
    }

    /// Sets the simulation time scale (clamped to `>= 0.0`).
    pub fn set_time_scale(&mut self, scale: f32) {
        self.time_scale = if scale.is_finite() && scale >= 0.0 {
            scale
        } else {
            0.0
        };
    }

    /// Returns the exponentially smoothed frames-per-second estimate.
    #[inline]
    pub fn smoothed_fps(&self) -> f32 {
        if self.smoothed_dt > 1e-6 {
            1.0 / self.smoothed_dt
        } else {
            0.0
        }
    }
}

/// Deterministic fixed-timestep accumulator (Gaffer on Games pattern).
///
/// Guarantees identical physics and gameplay simulation regardless of monitor
/// refresh rate (60Hz, 120Hz, 144Hz, or variable browser RAF jitter), while
/// exposing an interpolation factor [`Self::alpha`] for silky-smooth rendering.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct FixedTimestep {
    fixed_dt: f64,
    max_frame_delta: f64,
    max_steps_per_frame: u32,
    accumulator: f64,
    steps_this_frame: u32,
    total_steps: u64,
}

impl Default for FixedTimestep {
    fn default() -> Self {
        Self {
            fixed_dt: 1.0 / 60.0,
            max_frame_delta: 0.25,
            max_steps_per_frame: 8,
            accumulator: 0.0,
            steps_this_frame: 0,
            total_steps: 0,
        }
    }
}

impl FixedTimestep {
    /// Creates a fixed timestep loop targeting `hz` updates per second (e.g., `60.0`).
    pub fn from_hz(hz: f64) -> Result<Self> {
        if !hz.is_finite() || hz <= 0.0 {
            return Err(HoloError::InvalidParameter {
                name: "hz",
                message: "fixed timestep frequency must be finite and positive".to_owned(),
            });
        }
        Ok(Self {
            fixed_dt: 1.0 / hz,
            ..Self::default()
        })
    }

    /// Sets the upper bound on incoming frame delta to prevent the spiral of death.
    pub fn with_max_frame_delta(mut self, seconds: f64) -> Result<Self> {
        if !seconds.is_finite() || seconds <= 0.0 {
            return Err(HoloError::InvalidParameter {
                name: "max_frame_delta",
                message: "max_frame_delta must be finite and positive".to_owned(),
            });
        }
        self.max_frame_delta = seconds;
        Ok(self)
    }

    /// Caps the maximum number of fixed simulation steps executed during a single render frame.
    pub fn with_max_steps_per_frame(mut self, max_steps: u32) -> Result<Self> {
        if max_steps == 0 {
            return Err(HoloError::InvalidParameter {
                name: "max_steps_per_frame",
                message: "max_steps_per_frame must be at least 1".to_owned(),
            });
        }
        self.max_steps_per_frame = max_steps;
        Ok(self)
    }

    /// Feeds the current frame delta into the accumulator and resets the per-frame step counter.
    pub fn accumulate(&mut self, frame_dt_seconds: f64) {
        self.steps_this_frame = 0;
        if frame_dt_seconds.is_finite() && frame_dt_seconds > 0.0 {
            let clamped = frame_dt_seconds.min(self.max_frame_delta);
            self.accumulator += clamped;
        }
    }

    /// Attempts to consume one fixed simulation tick.
    ///
    /// Call in a `while timestep.consume_step() { ... }` loop each frame.
    pub fn consume_step(&mut self) -> bool {
        if self.accumulator + 1e-12 >= self.fixed_dt
            && self.steps_this_frame < self.max_steps_per_frame
        {
            self.accumulator = (self.accumulator - self.fixed_dt).max(0.0);
            self.steps_this_frame += 1;
            self.total_steps = self.total_steps.saturating_add(1);
            true
        } else {
            if self.steps_this_frame >= self.max_steps_per_frame && self.accumulator > self.fixed_dt
            {
                // Shed excess backlog so we never spiral behind wall clock time.
                self.accumulator %= self.fixed_dt;
            }
            false
        }
    }

    /// Fixed delta step size in seconds (`f32`).
    #[inline]
    pub fn dt_f32(&self) -> f32 {
        self.fixed_dt as f32
    }

    /// Fixed delta step size in seconds (`f64`).
    #[inline]
    pub const fn dt(&self) -> f64 {
        self.fixed_dt
    }

    /// Interpolation factor in `[0.0, 1.0]` representing residual time between fixed steps.
    #[inline]
    pub fn alpha(&self) -> f32 {
        (self.accumulator / self.fixed_dt).clamp(0.0, 1.0) as f32
    }

    /// Total number of fixed steps executed since creation.
    #[inline]
    pub const fn total_steps(&self) -> u64 {
        self.total_steps
    }
}
