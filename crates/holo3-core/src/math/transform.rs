//! Spatial transforms using SIMD-accelerated `glam` primitives.

use glam::{Affine3A, Mat3, Mat4, Quat, Vec3};
use serde::{Deserialize, Serialize};

#[inline]
fn normalize_quat(q: Quat) -> Quat {
    let len_sq = q.length_squared();
    if len_sq.is_finite() && len_sq > 1e-12 {
        q * len_sq.sqrt().recip()
    } else {
        Quat::IDENTITY
    }
}

/// Position, orientation, and scale in 3D right-handed space (`+X` right, `+Y` up, `-Z` forward).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Transform {
    /// World or local translation in meters.
    pub position: Vec3,
    /// Unit orientation quaternion.
    pub rotation: Quat,
    /// Per-axis scale factors.
    pub scale: Vec3,
}

impl Default for Transform {
    #[inline]
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl Transform {
    /// Identity transform at the origin with no rotation and unit scale.
    pub const IDENTITY: Self = Self {
        position: Vec3::ZERO,
        rotation: Quat::IDENTITY,
        scale: Vec3::ONE,
    };

    /// Creates a transform with only a translation.
    #[inline]
    pub const fn from_position(position: Vec3) -> Self {
        Self {
            position,
            rotation: Quat::IDENTITY,
            scale: Vec3::ONE,
        }
    }

    /// Creates a transform with only a translation given by scalar coordinates.
    #[inline]
    pub const fn from_xyz(x: f32, y: f32, z: f32) -> Self {
        Self::from_position(Vec3::new(x, y, z))
    }

    /// Creates a transform with only a rotation.
    #[inline]
    pub fn from_rotation(rotation: Quat) -> Self {
        Self {
            position: Vec3::ZERO,
            rotation: normalize_quat(rotation),
            scale: Vec3::ONE,
        }
    }

    /// Creates a transform with only a non-uniform scale.
    #[inline]
    pub const fn from_scale(scale: Vec3) -> Self {
        Self {
            position: Vec3::ZERO,
            rotation: Quat::IDENTITY,
            scale,
        }
    }

    /// Creates a transform with uniform scale.
    #[inline]
    pub const fn from_uniform_scale(scale: f32) -> Self {
        Self::from_scale(Vec3::splat(scale))
    }

    /// Creates a transform from translation, rotation, and scale.
    #[inline]
    pub fn from_trs(position: Vec3, rotation: Quat, scale: Vec3) -> Self {
        Self {
            position,
            rotation: normalize_quat(rotation),
            scale,
        }
    }

    /// Attempts to decompose a 4x4 TRS matrix into a [`Transform`].
    ///
    /// Returns `None` if the matrix is degenerate (e.g., zero scale or non-finite values).
    pub fn from_matrix(matrix: Mat4) -> Option<Self> {
        if !matrix.is_finite() {
            return None;
        }
        let col_x = matrix.x_axis.truncate();
        let col_y = matrix.y_axis.truncate();
        let col_z = matrix.z_axis.truncate();
        let sx = col_x.length();
        let sy = col_y.length();
        let sz = col_z.length();
        if sx <= 1e-8 || sy <= 1e-8 || sz <= 1e-8 {
            return None;
        }
        let (scale, rotation, position) = matrix.to_scale_rotation_translation();
        if !scale.is_finite() || !rotation.is_finite() || !position.is_finite() {
            return None;
        }
        Some(Self {
            position,
            rotation: normalize_quat(rotation),
            scale,
        })
    }

    /// Converts this transform into a 4x4 column-major matrix (`T * R * S`).
    #[inline]
    pub fn to_matrix(&self) -> Mat4 {
        Mat4::from_scale_rotation_translation(
            self.scale,
            normalize_quat(self.rotation),
            self.position,
        )
    }

    /// Converts this transform into a compact SIMD [`Affine3A`].
    #[inline]
    pub fn to_affine(&self) -> Affine3A {
        Affine3A::from_scale_rotation_translation(
            self.scale,
            normalize_quat(self.rotation),
            self.position,
        )
    }

    /// Local forward direction (`-Z` rotated by `self.rotation`).
    #[inline]
    pub fn forward(&self) -> Vec3 {
        normalize_quat(self.rotation) * Vec3::NEG_Z
    }

    /// Local right direction (`+X` rotated by `self.rotation`).
    #[inline]
    pub fn right(&self) -> Vec3 {
        normalize_quat(self.rotation) * Vec3::X
    }

    /// Local up direction (`+Y` rotated by `self.rotation`).
    #[inline]
    pub fn up(&self) -> Vec3 {
        normalize_quat(self.rotation) * Vec3::Y
    }

    /// Returns a copy of this transform rotated so its local `-Z` axis points toward `target`.
    ///
    /// Handles degenerate cases cleanly: if `target` coincides with `self.position`, the current
    /// rotation is preserved; if the view direction aligns with `up`, an orthogonal fallback up
    /// vector is selected automatically.
    pub fn looking_at(mut self, target: Vec3, up: Vec3) -> Self {
        let to_target = target - self.position;
        if to_target.length_squared() <= 1e-12 {
            return self;
        }
        let back = (-to_target).normalize();
        let up_dir = if up.length_squared() > 1e-12 {
            up.normalize()
        } else {
            Vec3::Y
        };
        let right_candidate = up_dir.cross(back);
        let right = if right_candidate.length_squared() > 1e-10 {
            right_candidate.normalize()
        } else {
            let fallback = if back.y.abs() < 0.99 {
                Vec3::Y
            } else {
                Vec3::Z
            };
            fallback.cross(back).normalize()
        };
        let ortho_up = back.cross(right).normalize();
        let basis = Mat3::from_cols(right, ortho_up, back);
        self.rotation = normalize_quat(Quat::from_mat3(&basis));
        self
    }

    /// Transforms a 3D point from local space to parent/world space.
    #[inline]
    pub fn transform_point(&self, point: Vec3) -> Vec3 {
        normalize_quat(self.rotation) * (point * self.scale) + self.position
    }

    /// Transforms a direction vector (applies scale and rotation, ignoring translation).
    #[inline]
    pub fn transform_vector(&self, vector: Vec3) -> Vec3 {
        normalize_quat(self.rotation) * (vector * self.scale)
    }

    /// Composes `self` (parent) followed by `child` (`parent * child`).
    ///
    /// Note: if `self` has non-uniform scale combined with a rotated child, exact shear can only
    /// be represented by a full `Mat4` (which `holo3-world` propagates for rendering).
    #[inline]
    pub fn mul_transform(&self, child: &Self) -> Self {
        let rot = normalize_quat(self.rotation);
        let position = self.position + rot * (self.scale * child.position);
        let rotation = normalize_quat(rot * normalize_quat(child.rotation));
        let scale = self.scale * child.scale;
        Self {
            position,
            rotation,
            scale,
        }
    }

    /// Smoothly interpolates between `self` and `other` using linear interpolation for position
    /// and scale, and spherical linear interpolation (`slerp`) for rotation.
    #[inline]
    pub fn lerp(&self, other: &Self, t: f32) -> Self {
        let t = t.clamp(0.0, 1.0);
        Self {
            position: self.position.lerp(other.position, t),
            rotation: normalize_quat(self.rotation).slerp(normalize_quat(other.rotation), t),
            scale: self.scale.lerp(other.scale, t),
        }
    }
}
