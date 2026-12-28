//! Physical cameras supporting standard-Z, reverse-Z / infinite-Z, and DSLR exposure (EV100).

use core::f32::consts::FRAC_PI_3;

use holo3_core::{Ev100, Frustum, Mat4, Ray, Vec3, Vec4};
use serde::{Deserialize, Serialize};

use crate::layers::Layers;

/// Camera projection model (right-handed, `[0, 1]` WebGPU/Vulkan/DX12 depth range).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum Projection {
    /// Perspective projection with optional reverse-Z and infinite far plane (UE5-style depth precision).
    Perspective {
        /// Vertical field of view in radians (default: 60° = `PI / 3`).
        fov_y_radians: f32,
        /// Viewport width / height ratio.
        aspect: f32,
        /// Near clip plane distance in meters (`> 0.0`).
        near: f32,
        /// Optional far clip plane distance in meters (`None` = infinite far plane when `reverse_z` is true).
        far: Option<f32>,
        /// When `true`, maps near to `1.0` and far to `0.0` for superior floating-point depth precision.
        reverse_z: bool,
    },
    /// Orthographic projection suitable for 2D/isometric views or directional shadow cascades.
    Orthographic {
        /// Left plane in view space.
        left: f32,
        /// Right plane in view space.
        right: f32,
        /// Bottom plane in view space.
        bottom: f32,
        /// Top plane in view space.
        top: f32,
        /// Near plane distance.
        near: f32,
        /// Far plane distance.
        far: f32,
    },
}

impl Default for Projection {
    fn default() -> Self {
        Self::Perspective {
            fov_y_radians: FRAC_PI_3,
            aspect: 16.0 / 9.0,
            near: 0.1,
            far: Some(1_000.0),
            reverse_z: false,
        }
    }
}

impl Projection {
    /// Standard perspective projection with `[0, 1]` forward-Z depth.
    pub fn perspective(fov_y_radians: f32, aspect: f32, near: f32, far: f32) -> Self {
        Self::Perspective {
            fov_y_radians: fov_y_radians.clamp(0.01, core::f32::consts::PI - 0.01),
            aspect: aspect.max(1e-4),
            near: near.max(1e-4),
            far: Some(far.max(near + 1e-3)),
            reverse_z: false,
        }
    }

    /// Infinite reverse-Z perspective projection for large open worlds (UE5 convention).
    pub fn perspective_infinite_reverse_z(fov_y_radians: f32, aspect: f32, near: f32) -> Self {
        Self::Perspective {
            fov_y_radians: fov_y_radians.clamp(0.01, core::f32::consts::PI - 0.01),
            aspect: aspect.max(1e-4),
            near: near.max(1e-4),
            far: None,
            reverse_z: true,
        }
    }

    /// Symmetric orthographic projection centered around the camera axis.
    pub fn orthographic_symmetric(half_height: f32, aspect: f32, near: f32, far: f32) -> Self {
        let hh = half_height.max(1e-4);
        let hw = hh * aspect.max(1e-4);
        Self::Orthographic {
            left: -hw,
            right: hw,
            bottom: -hh,
            top: hh,
            near,
            far,
        }
    }

    /// Updates the aspect ratio of this projection (preserving vertical FOV / height).
    pub fn set_aspect(&mut self, aspect: f32) {
        let safe_aspect = aspect.max(1e-4);
        match self {
            Self::Perspective { aspect: a, .. } => *a = safe_aspect,
            Self::Orthographic {
                left,
                right,
                bottom,
                top,
                ..
            } => {
                let half_height = (*top - *bottom) * 0.5;
                let center_x = (*left + *right) * 0.5;
                let half_width = half_height * safe_aspect;
                *left = center_x - half_width;
                *right = center_x + half_width;
            }
        }
    }

    /// Builds the 4x4 projection matrix for `[0, 1]` NDC Z space.
    pub fn to_matrix(&self) -> Mat4 {
        match *self {
            Self::Perspective {
                fov_y_radians,
                aspect,
                near,
                far,
                reverse_z,
            } => {
                let safe_fov = fov_y_radians.clamp(0.01, core::f32::consts::PI - 0.01);
                let safe_aspect = aspect.max(1e-4);
                let safe_near = near.max(1e-4);
                if reverse_z {
                    match far {
                        Some(f) if f > safe_near + 1e-4 => {
                            // Finite reverse-Z: swap near and far in right-handed [0, 1] perspective.
                            holo3_core::math::proj::perspective(safe_fov, safe_aspect, f, safe_near)
                        }
                        _ => holo3_core::math::proj::perspective_infinite_reverse(
                            safe_fov,
                            safe_aspect,
                            safe_near,
                        ),
                    }
                } else {
                    match far {
                        Some(f) if f > safe_near + 1e-4 => {
                            holo3_core::math::proj::perspective(safe_fov, safe_aspect, safe_near, f)
                        }
                        _ => holo3_core::math::proj::perspective_infinite(
                            safe_fov,
                            safe_aspect,
                            safe_near,
                        ),
                    }
                }
            }
            Self::Orthographic {
                left,
                right,
                bottom,
                top,
                near,
                far,
            } => holo3_core::math::proj::orthographic(left, right, bottom, top, near, far),
        }
    }
}

/// Physical or artistic camera exposure control.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum ExposureMode {
    /// Direct manual exposure value (`EV100`).
    Manual(Ev100),
    /// Physical DSLR camera parameters (aperture, shutter speed, ISO).
    Physical {
        /// Lens f-number (e.g., `4.0` for f/4, `16.0` for f/16).
        aperture_f_stop: f32,
        /// Shutter speed in seconds (e.g., `1.0 / 125.0`).
        shutter_speed_s: f32,
        /// Sensor sensitivity (e.g., `100.0`).
        iso: f32,
    },
    /// Automatic luminance adaptation (eye adaptation, UE5-style).
    AutoExposure {
        /// Minimum allowed `EV100` in dark environments.
        min_ev: f32,
        /// Maximum allowed `EV100` in bright environments.
        max_ev: f32,
        /// Exposure compensation offset in stops (`+/- EV`).
        compensation_ev: f32,
        /// Adaptation speed when moving dark -> bright (EV/s).
        speed_up: f32,
        /// Adaptation speed when moving bright -> dark (EV/s).
        speed_down: f32,
    },
}

impl Default for ExposureMode {
    fn default() -> Self {
        Self::Manual(Ev100::NEUTRAL)
    }
}

impl ExposureMode {
    /// Resolves the baseline `EV100` value for this exposure mode.
    pub fn base_ev100(&self) -> Ev100 {
        match *self {
            Self::Manual(ev) => ev,
            Self::Physical {
                aperture_f_stop,
                shutter_speed_s,
                iso,
            } => Ev100::from_camera(aperture_f_stop, shutter_speed_s, iso),
            Self::AutoExposure {
                min_ev,
                max_ev,
                compensation_ev,
                ..
            } => Ev100(0.5 * (min_ev + max_ev) - compensation_ev),
        }
    }

    /// Computes the baseline linear exposure multiplier.
    #[inline]
    pub fn exposure_scale(&self) -> f32 {
        self.base_ev100().to_exposure_scale()
    }
}

/// Camera component attachable to any scene node.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Camera {
    /// Perspective or orthographic projection parameters.
    pub projection: Projection,
    /// Physical or manual exposure settings.
    pub exposure: ExposureMode,
    /// Layer mask selecting which scene nodes this camera renders.
    pub layers: Layers,
    /// Render order priority for multi-camera setups (lower renders first).
    pub priority: i32,
    /// Optional RGBA clear color (linear); `None` preserves existing target contents.
    pub clear_color: Option<[f32; 4]>,
}

impl Default for Camera {
    fn default() -> Self {
        Self {
            projection: Projection::default(),
            exposure: ExposureMode::default(),
            layers: Layers::ALL,
            priority: 0,
            clear_color: Some([0.05, 0.06, 0.09, 1.0]),
        }
    }
}

impl Camera {
    /// Creates a standard perspective camera.
    pub fn perspective(fov_y_radians: f32, aspect: f32, near: f32, far: f32) -> Self {
        Self {
            projection: Projection::perspective(fov_y_radians, aspect, near, far),
            ..Self::default()
        }
    }

    /// Creates a UE5-style infinite reverse-Z perspective camera.
    pub fn perspective_reverse_z(fov_y_radians: f32, aspect: f32, near: f32) -> Self {
        Self {
            projection: Projection::perspective_infinite_reverse_z(fov_y_radians, aspect, near),
            ..Self::default()
        }
    }

    /// Computes the camera projection matrix.
    #[inline]
    pub fn projection_matrix(&self) -> Mat4 {
        self.projection.to_matrix()
    }

    /// Computes the view matrix from the owning node's `world_matrix`.
    #[inline]
    pub fn view_matrix(world_matrix: Mat4) -> Mat4 {
        world_matrix.inverse()
    }

    /// Computes the combined `projection * view` matrix.
    #[inline]
    pub fn view_projection(&self, world_matrix: Mat4) -> Mat4 {
        self.projection_matrix() * Self::view_matrix(world_matrix)
    }

    /// Extracts the world-space view [`Frustum`] from the owning node's `world_matrix`.
    #[inline]
    pub fn frustum(&self, world_matrix: Mat4) -> Frustum {
        Frustum::from_view_projection(self.view_projection(world_matrix))
    }

    /// Unprojects normalized device coordinates (`ndc_x`, `ndc_y` in `[-1, 1]`, `+Y` up) into a
    /// world-space picking [`Ray`].
    pub fn screen_ray(&self, world_matrix: Mat4, ndc_x: f32, ndc_y: f32) -> Ray {
        let inv_vp = self.view_projection(world_matrix).inverse();
        let (near_z, far_z) = match self.projection {
            Projection::Perspective {
                reverse_z: true, ..
            } => (1.0_f32, 0.5_f32),
            _ => (0.0_f32, 0.5_f32),
        };

        let near_clip = inv_vp * Vec4::new(ndc_x, ndc_y, near_z, 1.0);
        let far_clip = inv_vp * Vec4::new(ndc_x, ndc_y, far_z, 1.0);

        let near_w = if near_clip.w.abs() > 1e-7 {
            near_clip.w
        } else {
            1.0
        };
        let far_w = if far_clip.w.abs() > 1e-7 {
            far_clip.w
        } else {
            1.0
        };

        let origin = near_clip.truncate() / near_w;
        let target = far_clip.truncate() / far_w;
        let direction = (target - origin).normalize_or_zero();
        if direction.length_squared() <= 1e-10 {
            let fallback_origin = world_matrix.w_axis.truncate();
            let fallback_dir = (-world_matrix.z_axis.truncate()).normalize_or(Vec3::NEG_Z);
            Ray::new(fallback_origin, fallback_dir)
        } else {
            Ray::new(origin, direction)
        }
    }
}
