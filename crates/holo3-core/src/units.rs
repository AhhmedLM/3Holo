//! Physically based photometric and camera units (UE5 / Filament convention).
//!
//! Using real physical units eliminates arbitrary brightness constants and keeps
//! lighting, skyboxes, emissive surfaces, and auto-exposure mutually consistent.

use core::f32::consts::PI;

use glam::Vec3;
use serde::{Deserialize, Serialize};

/// Illuminance measured in **Lux** (`lm / m²`), used for directional sun/moon lights.
///
/// Reference values:
/// - Bright direct sunlight: `100_000.0` lx
/// - Overcast daylight: `10_000.0` lx
/// - Indoor studio lighting: `1_000.0` lx
/// - Full moon night: `0.25` lx
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd, Serialize, Deserialize)]
#[serde(transparent)]
pub struct Lux(pub f32);

impl Lux {
    /// Direct midday sunlight (~100,000 lx).
    pub const SUNLIGHT: Self = Self(100_000.0);
    /// Bright overcast sky (~10,000 lx).
    pub const OVERCAST: Self = Self(10_000.0);
    /// Balanced studio key light (~5,000 lx).
    pub const STUDIO_KEY: Self = Self(5_000.0);

    /// Returns the non-negative raw lux value.
    #[inline]
    pub fn value(self) -> f32 {
        self.0.max(0.0)
    }
}

/// Luminous flux measured in **Lumens** (`lm`), used for point and spot lights.
///
/// Reference values:
/// - 60W household bulb: `800.0` lm
/// - Bright floodlight: `4_000.0` lm
/// - Streetlamp: `15_000.0` lm
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd, Serialize, Deserialize)]
#[serde(transparent)]
pub struct Lumens(pub f32);

impl Lumens {
    /// Standard 60W incandescent bulb (~800 lm).
    pub const BULB_60W: Self = Self(800.0);

    /// Converts total isotropic flux (`lm`) to luminous intensity (`cd = lm / 4π`).
    #[inline]
    pub fn to_candela_isotropic(self) -> Candela {
        Candela(self.0.max(0.0) / (4.0 * PI))
    }

    /// Converts hemispherical / focused spot flux (`lm`) to luminous intensity (`cd = lm / π`).
    #[inline]
    pub fn to_candela_hemisphere(self) -> Candela {
        Candela(self.0.max(0.0) / PI)
    }

    /// Returns the non-negative raw lumen value.
    #[inline]
    pub fn value(self) -> f32 {
        self.0.max(0.0)
    }
}

/// Luminous intensity measured in **Candela** (`cd = lm / sr`).
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd, Serialize, Deserialize)]
#[serde(transparent)]
pub struct Candela(pub f32);

impl Candela {
    /// Returns the non-negative raw candela value.
    #[inline]
    pub fn value(self) -> f32 {
        self.0.max(0.0)
    }
}

/// Correlated color temperature measured in **Kelvin** (`K`).
///
/// Reference values:
/// - Candle flame: `1900.0` K
/// - Warm tungsten lamp: `2700.0` K
/// - Neutral daylight (D65): `6500.0` K
/// - Clear blue sky shade: `10000.0` K
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd, Serialize, Deserialize)]
#[serde(transparent)]
pub struct Kelvin(pub f32);

impl Kelvin {
    /// Warm candle glow (1900 K).
    pub const CANDLE: Self = Self(1_900.0);
    /// Warm indoor tungsten bulb (2700 K).
    pub const TUNGSTEN: Self = Self(2_700.0);
    /// Neutral D65 standard daylight (6500 K).
    pub const DAYLIGHT_D65: Self = Self(6_500.0);
    /// Cool overcast / blue sky tint (9500 K).
    pub const COOL_SKY: Self = Self(9_500.0);

    /// Converts a blackbody color temperature in `[1000, 40000]` K to a normalized linear RGB tint.
    ///
    /// Uses Tanner Helland's sRGB fit followed by sRGB-to-linear conversion so `6500 K` evaluates
    /// near neutral white `(1.0, 1.0, 1.0)` in linear working space.
    pub fn to_linear_rgb(self) -> Vec3 {
        let temp = self.0.clamp(1_000.0, 40_000.0) / 100.0;

        let r = if temp <= 66.0 {
            255.0
        } else {
            (329.698_73 * (temp - 60.0).powf(-0.133_204_76)).clamp(0.0, 255.0)
        };

        let g = if temp <= 66.0 {
            (99.470_8 * temp.ln() - 161.119_57).clamp(0.0, 255.0)
        } else {
            (288.122_16 * (temp - 60.0).powf(-0.075_514_85)).clamp(0.0, 255.0)
        };

        let b = if temp >= 66.0 {
            255.0
        } else if temp <= 19.0 {
            0.0
        } else {
            (138.517_73 * (temp - 10.0).ln() - 305.044_8).clamp(0.0, 255.0)
        };

        let srgb = Vec3::new(r, g, b) / 255.0;
        let linear = Vec3::new(
            srgb_channel_to_linear(srgb.x),
            srgb_channel_to_linear(srgb.y),
            srgb_channel_to_linear(srgb.z),
        );
        let peak = linear.max_element().max(1e-6);
        linear / peak
    }
}

/// Exposure Value at ISO 100 (`EV100`), matching physical DSLR and UE5 camera exposure.
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd, Serialize, Deserialize)]
#[serde(transparent)]
pub struct Ev100(pub f32);

impl Ev100 {
    /// Sunny outdoor daylight ("Sunny 16" rule: f/16, 1/125s, ISO 100 ≈ EV 15.0).
    pub const SUNNY_DAYLIGHT: Self = Self(15.0);
    /// Neutral studio exposure (f/4, 1/60s, ISO 100 ≈ EV 10.0).
    pub const STUDIO: Self = Self(10.0);
    /// Unit-scale unattenuated exposure (~0.0 EV, convenient for artistic non-physical scenes).
    pub const NEUTRAL: Self = Self(0.0);

    /// Computes `EV100` from physical camera settings:
    /// `EV100 = log2((aperture^2 / shutter_speed_s) * (100 / iso))`.
    pub fn from_camera(aperture_f_stop: f32, shutter_speed_s: f32, iso: f32) -> Self {
        let n = aperture_f_stop.max(0.5);
        let t = shutter_speed_s.max(1e-6);
        let s = iso.max(1.0);
        Self(((n * n) / t * (100.0 / s)).log2())
    }

    /// Computes the linear exposure multiplier (`1 / (1.2 * 2^EV100)`) per Lagarde / Frostbite / UE5.
    #[inline]
    pub fn to_exposure_scale(self) -> f32 {
        let max_luminance = 1.2 * 2.0_f32.powf(self.0);
        1.0 / max_luminance.max(1e-6)
    }
}

#[inline]
fn srgb_channel_to_linear(c: f32) -> f32 {
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}
