//! Environment sky, atmospheric fog, and UE5-style post-processing volume configuration.

use serde::{Deserialize, Serialize};

use crate::material::TextureHandle;

/// Skybox / atmospheric background configuration.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum SkyMode {
    /// Uniform linear RGB background color.
    SolidColor([f32; 3]),
    /// Procedural 3-stop sky dome gradient.
    Gradient {
        /// Overhead zenith linear RGB color.
        zenith: [f32; 3],
        /// Horizon band linear RGB color.
        horizon: [f32; 3],
        /// Ground hemisphere linear RGB color.
        ground: [f32; 3],
    },
    /// Physically based Rayleigh + Mie atmospheric sky scattering (UE5 SkyAtmosphere style).
    PhysicalAtmosphere {
        /// Sun elevation angle above the horizon in degrees.
        sun_elevation_deg: f32,
        /// Sun azimuth angle around `+Y` in degrees.
        sun_azimuth_deg: f32,
        /// Atmospheric haze turbidity (`1.0` = crystal clear, `10.0` = dusty).
        turbidity: f32,
        /// Rayleigh scattering scale multiplier.
        rayleigh_scale: f32,
        /// Mie aerosol scattering scale multiplier.
        mie_scale: f32,
    },
    /// Equirectangular HDR / EXR environment map driving both skybox and IBL reflections.
    EnvironmentMap {
        /// Handle to the HDR/EXR environment texture.
        texture: TextureHandle,
        /// Radiance intensity multiplier.
        intensity: f32,
        /// Yaw rotation around `+Y` in radians.
        rotation_radians: f32,
    },
}

impl Default for SkyMode {
    fn default() -> Self {
        Self::Gradient {
            zenith: [0.08, 0.18, 0.42],
            horizon: [0.48, 0.62, 0.78],
            ground: [0.12, 0.11, 0.10],
        }
    }
}

/// Atmospheric distance or exponential height fog.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub enum FogSettings {
    /// Fog disabled.
    #[default]
    None,
    /// Classic linear distance fog.
    Linear {
        /// Linear RGB fog color.
        color: [f32; 3],
        /// Start distance from camera in meters.
        start: f32,
        /// Full-opacity distance from camera in meters.
        end: f32,
    },
    /// UE5-style exponential height fog (denser in valleys, clearer at altitude).
    ExponentialHeight {
        /// Linear RGB inscattering fog color.
        color: [f32; 3],
        /// Base optical density.
        density: f32,
        /// Exponential falloff rate with world height `Y`.
        height_falloff: f32,
        /// World-space reference height in meters.
        base_height: f32,
    },
}

/// Global world environment and IBL lighting settings.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct EnvironmentSettings {
    /// Background sky rendering mode.
    pub sky: SkyMode,
    /// Ambient / IBL fill intensity multiplier.
    pub ambient_intensity: f32,
    /// Fallback hemispherical ambient color when no HDR environment map is bound.
    pub ambient_color: [f32; 3],
    /// Distance or exponential height fog settings.
    pub fog: FogSettings,
}

impl Default for EnvironmentSettings {
    fn default() -> Self {
        Self {
            sky: SkyMode::default(),
            ambient_intensity: 0.35,
            ambient_color: [0.65, 0.75, 0.90],
            fog: FogSettings::None,
        }
    }
}

/// HDR-to-display tone mapping operator.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum ToneMapping {
    /// Modern AgX tone mapper (preserves saturated highlights cleanly without hue skew).
    #[default]
    AgX,
    /// Filmic ACES fitted curve (UE5 classic look).
    AcesFilmic,
    /// Simple Reinhard tone curve.
    Reinhard,
    /// Bypass tone mapping (clamped linear output for debug views).
    Linear,
}

/// Anti-aliasing mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum AntiAliasing {
    /// No post-process anti-aliasing.
    None,
    /// Fast Approximate Anti-Aliasing (works on Tier 0 WebGL2 and above).
    #[default]
    Fxaa,
    /// Temporal Anti-Aliasing with motion vectors (Tier 1 WebGPU / Tier 2 Native).
    Taa,
}

/// Physical Dual-Kawase bloom settings.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BloomSettings {
    /// Enable bloom pass.
    pub enabled: bool,
    /// Luminance threshold above which highlights bloom.
    pub threshold: f32,
    /// Final bloom blend intensity.
    pub intensity: f32,
    /// Blur scatter radius in `[0.0, 1.0]`.
    pub scatter: f32,
}

impl Default for BloomSettings {
    fn default() -> Self {
        Self {
            enabled: true,
            threshold: 1.0,
            intensity: 0.15,
            scatter: 0.65,
        }
    }
}

/// Screen-space ambient occlusion settings (GTAO on Tier 1+, SSAO fallback).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AoSettings {
    /// Enable ambient occlusion pass.
    pub enabled: bool,
    /// World-space sampling radius in meters.
    pub radius: f32,
    /// Occlusion darkness strength.
    pub intensity: f32,
}

impl Default for AoSettings {
    fn default() -> Self {
        Self {
            enabled: true,
            radius: 0.75,
            intensity: 1.0,
        }
    }
}

/// Screen-space reflection settings (Tier 1 WebGPU / Tier 2 Native).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SsrSettings {
    /// Enable screen-space reflections.
    pub enabled: bool,
    /// Maximum surface roughness eligible for SSR rays.
    pub max_roughness: f32,
    /// Maximum ray march distance in meters.
    pub max_distance: f32,
}

impl Default for SsrSettings {
    fn default() -> Self {
        Self {
            enabled: false,
            max_roughness: 0.45,
            max_distance: 32.0,
        }
    }
}

/// Complete UE5-style post-processing volume configuration.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PostProcessSettings {
    /// HDR tone mapping curve.
    pub tone_mapping: ToneMapping,
    /// Anti-aliasing strategy.
    pub anti_aliasing: AntiAliasing,
    /// Bloom configuration.
    pub bloom: BloomSettings,
    /// Ambient occlusion configuration.
    pub ambient_occlusion: AoSettings,
    /// Screen-space reflection configuration.
    pub ssr: SsrSettings,
    /// Exposure bias multiplier applied post-lighting.
    pub exposure_compensation: f32,
    /// Saturation adjustment (`1.0` = neutral).
    pub saturation: f32,
    /// Contrast adjustment (`1.0` = neutral).
    pub contrast: f32,
}

impl Default for PostProcessSettings {
    fn default() -> Self {
        Self {
            tone_mapping: ToneMapping::AgX,
            anti_aliasing: AntiAliasing::Fxaa,
            bloom: BloomSettings::default(),
            ambient_occlusion: AoSettings::default(),
            ssr: SsrSettings::default(),
            exposure_compensation: 0.0,
            saturation: 1.0,
            contrast: 1.0,
        }
    }
}
