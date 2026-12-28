//! Physically based light sources (Directional, Point, Spot, and Rectangular Area lights).

use core::f32::consts::FRAC_PI_4;

use holo3_core::{Kelvin, Lumens, Lux, Vec3};
use serde::{Deserialize, Serialize};

/// Shadow mapping configuration attached to a [`Light`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ShadowSettings {
    /// Whether this light casts real-time shadows.
    pub enabled: bool,
    /// Shadow map resolution in texels (e.g., `1024`, `2048`).
    pub resolution: u32,
    /// Constant depth bias to prevent shadow acne.
    pub depth_bias: f32,
    /// Normal-offset bias along the surface normal.
    pub normal_bias: f32,
    /// PCF/PCSS penumbra softness multiplier.
    pub softness: f32,
}

impl Default for ShadowSettings {
    fn default() -> Self {
        Self {
            enabled: false,
            resolution: 2048,
            depth_bias: 0.0005,
            normal_bias: 0.02,
            softness: 1.0,
        }
    }
}

/// Specific light emitter geometry and photometric intensity.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum LightKind {
    /// Infinite directional light (sun / moon), pointing along the node's local `-Z` forward axis.
    Directional {
        /// Surface illuminance in Lux.
        illuminance: Lux,
        /// Angular diameter of the light disc in degrees (sun ≈ `0.53°`) for soft shadows.
        angular_diameter_deg: f32,
        /// Number of Cascaded Shadow Map splits (`1..=4`).
        shadow_cascades: u8,
    },
    /// Omnidirectional spherical point light.
    Point {
        /// Total emitted luminous flux in Lumens.
        intensity: Lumens,
        /// Physical emitter sphere radius in meters (softens specular highlights).
        radius: f32,
        /// Maximum attenuation cutoff radius in meters.
        range: f32,
    },
    /// Focused cone spotlight pointing along the node's local `-Z` forward axis.
    Spot {
        /// Emitted luminous flux in Lumens.
        intensity: Lumens,
        /// Full-intensity inner cone half-angle in radians.
        inner_cone_radians: f32,
        /// Cutoff outer cone half-angle in radians.
        outer_cone_radians: f32,
        /// Physical emitter radius in meters.
        radius: f32,
        /// Maximum attenuation cutoff distance in meters.
        range: f32,
    },
    /// Rectangular area light (UE5 RectLight / Three.js RectAreaLight parity) emitting along `-Z`.
    Area {
        /// Total emitted luminous flux in Lumens.
        intensity: Lumens,
        /// Rectangle width in meters along local `X`.
        width: f32,
        /// Rectangle height in meters along local `Y`.
        height: f32,
    },
}

/// Light component attachable to any scene node.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Light {
    /// Emitter type and photometric output.
    pub kind: LightKind,
    /// Linear RGB tint color (default white `[1, 1, 1]`).
    pub color: Vec3,
    /// Optional blackbody color temperature in Kelvin multiplied with `color`.
    pub temperature: Option<Kelvin>,
    /// Shadow map configuration.
    pub shadows: ShadowSettings,
}

impl Light {
    /// Creates a physically calibrated directional sunlight.
    pub fn directional(illuminance: Lux, color: Vec3) -> Self {
        Self {
            kind: LightKind::Directional {
                illuminance,
                angular_diameter_deg: 0.53,
                shadow_cascades: 3,
            },
            color,
            temperature: Some(Kelvin::DAYLIGHT_D65),
            shadows: ShadowSettings {
                enabled: true,
                ..ShadowSettings::default()
            },
        }
    }

    /// Creates a point light with physical lumen output and cutoff range.
    pub fn point(intensity: Lumens, range: f32, color: Vec3) -> Self {
        Self {
            kind: LightKind::Point {
                intensity,
                radius: 0.05,
                range: range.max(0.01),
            },
            color,
            temperature: None,
            shadows: ShadowSettings::default(),
        }
    }

    /// Creates a spotlight with inner/outer cone half-angles.
    pub fn spot(
        intensity: Lumens,
        range: f32,
        inner_cone_radians: f32,
        outer_cone_radians: f32,
        color: Vec3,
    ) -> Self {
        let outer = outer_cone_radians.clamp(0.01, core::f32::consts::FRAC_PI_2 - 0.01);
        let inner = inner_cone_radians.clamp(0.0, outer);
        Self {
            kind: LightKind::Spot {
                intensity,
                inner_cone_radians: inner,
                outer_cone_radians: outer,
                radius: 0.05,
                range: range.max(0.01),
            },
            color,
            temperature: None,
            shadows: ShadowSettings::default(),
        }
    }

    /// Creates a studio rectangular area light.
    pub fn area(intensity: Lumens, width: f32, height: f32, color: Vec3) -> Self {
        Self {
            kind: LightKind::Area {
                intensity,
                width: width.max(0.01),
                height: height.max(0.01),
            },
            color,
            temperature: Some(Kelvin::DAYLIGHT_D65),
            shadows: ShadowSettings::default(),
        }
    }

    /// Convenience preset for a warm indoor spotlight.
    pub fn studio_spot() -> Self {
        Self::spot(Lumens(2_500.0), 20.0, FRAC_PI_4 * 0.6, FRAC_PI_4, Vec3::ONE)
            .with_temperature(Kelvin::TUNGSTEN)
            .with_shadows(true)
    }

    /// Sets the Kelvin color temperature.
    #[inline]
    pub const fn with_temperature(mut self, kelvin: Kelvin) -> Self {
        self.temperature = Some(kelvin);
        self
    }

    /// Enables or disables shadow casting.
    #[inline]
    pub const fn with_shadows(mut self, enabled: bool) -> Self {
        self.shadows.enabled = enabled;
        self
    }

    /// Returns the effective linear RGB color after applying any configured Kelvin temperature.
    #[inline]
    pub fn effective_linear_color(&self) -> Vec3 {
        let base = self.color.max(Vec3::ZERO);
        match self.temperature {
            Some(k) => base * k.to_linear_rgb(),
            None => base,
        }
    }
}
