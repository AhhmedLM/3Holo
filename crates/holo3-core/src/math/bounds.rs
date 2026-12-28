//! Axis-aligned bounding boxes and bounding spheres for culling and spatial queries.

use glam::{Mat4, Vec3};
use serde::{Deserialize, Serialize};

/// Axis-aligned bounding box (AABB) defined by minimum and maximum corners.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Aabb {
    /// Minimum corner `(min_x, min_y, min_z)`.
    pub min: Vec3,
    /// Maximum corner `(max_x, max_y, max_z)`.
    pub max: Vec3,
}

impl Default for Aabb {
    #[inline]
    fn default() -> Self {
        Self::EMPTY
    }
}

impl Aabb {
    /// Sentinel empty AABB (`min = +inf`, `max = -inf`) ready to absorb points via [`Self::expand_point`].
    pub const EMPTY: Self = Self {
        min: Vec3::splat(f32::INFINITY),
        max: Vec3::splat(f32::NEG_INFINITY),
    };

    /// Unit cube centered at the origin (`[-0.5, 0.5]^3`).
    pub const UNIT: Self = Self {
        min: Vec3::splat(-0.5),
        max: Vec3::splat(0.5),
    };

    /// Creates an AABB from two arbitrary corners, normalizing min/max per axis.
    #[inline]
    pub fn from_min_max(a: Vec3, b: Vec3) -> Self {
        Self {
            min: a.min(b),
            max: a.max(b),
        }
    }

    /// Creates an AABB from its center and non-negative half-extents.
    #[inline]
    pub fn from_center_half_extents(center: Vec3, half_extents: Vec3) -> Self {
        let he = half_extents.abs();
        Self {
            min: center - he,
            max: center + he,
        }
    }

    /// Computes the tightest AABB enclosing an iterator of points.
    ///
    /// Returns [`Self::EMPTY`] if the iterator yields no finite points.
    pub fn from_points<I: IntoIterator<Item = Vec3>>(points: I) -> Self {
        let mut aabb = Self::EMPTY;
        for p in points {
            if p.is_finite() {
                aabb.expand_point(p);
            }
        }
        aabb
    }

    /// Returns `true` if `min <= max` on all axes and all components are finite.
    #[inline]
    pub fn is_valid(&self) -> bool {
        self.min.is_finite()
            && self.max.is_finite()
            && self.min.x <= self.max.x
            && self.min.y <= self.max.y
            && self.min.z <= self.max.z
    }

    /// Expands this AABB in-place to enclose `point`.
    #[inline]
    pub fn expand_point(&mut self, point: Vec3) {
        self.min = self.min.min(point);
        self.max = self.max.max(point);
    }

    /// Expands this AABB in-place to enclose `other` (ignoring invalid/empty boxes).
    #[inline]
    pub fn expand_aabb(&mut self, other: &Self) {
        if other.is_valid() {
            self.min = self.min.min(other.min);
            self.max = self.max.max(other.max);
        }
    }

    /// Returns the union of two AABBs.
    #[inline]
    pub fn union(&self, other: &Self) -> Self {
        match (self.is_valid(), other.is_valid()) {
            (true, true) => Self {
                min: self.min.min(other.min),
                max: self.max.max(other.max),
            },
            (true, false) => *self,
            (false, true) => *other,
            (false, false) => Self::EMPTY,
        }
    }

    /// Center point of the box.
    #[inline]
    pub fn center(&self) -> Vec3 {
        (self.min + self.max) * 0.5
    }

    /// Full size `(width, height, depth)` of the box.
    #[inline]
    pub fn extents(&self) -> Vec3 {
        (self.max - self.min).max(Vec3::ZERO)
    }

    /// Half-size from center to maximum corner.
    #[inline]
    pub fn half_extents(&self) -> Vec3 {
        self.extents() * 0.5
    }

    /// Surface area of the box (used in BVH Surface Area Heuristic).
    #[inline]
    pub fn surface_area(&self) -> f32 {
        if !self.is_valid() {
            return 0.0;
        }
        let e = self.extents();
        2.0 * (e.x * e.y + e.y * e.z + e.z * e.x)
    }

    /// Volume of the box.
    #[inline]
    pub fn volume(&self) -> f32 {
        if !self.is_valid() {
            return 0.0;
        }
        let e = self.extents();
        e.x * e.y * e.z
    }

    /// Index of the longest axis (`0 = X`, `1 = Y`, `2 = Z`).
    #[inline]
    pub fn longest_axis(&self) -> usize {
        let e = self.extents();
        if e.x >= e.y && e.x >= e.z {
            0
        } else if e.y >= e.z {
            1
        } else {
            2
        }
    }

    /// Returns `true` if `point` lies inside or on the boundary of this AABB.
    #[inline]
    pub fn contains_point(&self, point: Vec3) -> bool {
        self.is_valid()
            && point.x >= self.min.x
            && point.x <= self.max.x
            && point.y >= self.min.y
            && point.y <= self.max.y
            && point.z >= self.min.z
            && point.z <= self.max.z
    }

    /// Returns `true` if two valid AABBs overlap or touch.
    #[inline]
    pub fn intersects_aabb(&self, other: &Self) -> bool {
        self.is_valid()
            && other.is_valid()
            && self.min.x <= other.max.x
            && self.max.x >= other.min.x
            && self.min.y <= other.max.y
            && self.max.y >= other.min.y
            && self.min.z <= other.max.z
            && self.max.z >= other.min.z
    }

    /// Returns the point on or inside this AABB closest to `point`.
    #[inline]
    pub fn closest_point(&self, point: Vec3) -> Vec3 {
        point.clamp(self.min, self.max)
    }

    /// Squared Euclidean distance from `point` to this AABB (`0.0` if inside).
    #[inline]
    pub fn distance_sq_to_point(&self, point: Vec3) -> f32 {
        self.closest_point(point).distance_squared(point)
    }

    /// Transforms this AABB by an affine 4x4 matrix using Arvo's exact tight-fit method.
    pub fn transform_matrix(&self, matrix: Mat4) -> Self {
        if !self.is_valid() {
            return Self::EMPTY;
        }
        let center = matrix.transform_point3(self.center());
        let he = self.half_extents();
        let col_x = matrix.x_axis.truncate().abs();
        let col_y = matrix.y_axis.truncate().abs();
        let col_z = matrix.z_axis.truncate().abs();
        let new_he = col_x * he.x + col_y * he.y + col_z * he.z;
        Self::from_center_half_extents(center, new_he)
    }
}

/// Bounding sphere defined by center and radius.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BoundingSphere {
    /// Sphere center in local or world space.
    pub center: Vec3,
    /// Non-negative radius.
    pub radius: f32,
}

impl Default for BoundingSphere {
    #[inline]
    fn default() -> Self {
        Self {
            center: Vec3::ZERO,
            radius: 0.0,
        }
    }
}

impl BoundingSphere {
    /// Creates a new bounding sphere with non-negative radius.
    #[inline]
    pub fn new(center: Vec3, radius: f32) -> Self {
        Self {
            center,
            radius: radius.max(0.0),
        }
    }

    /// Creates a bounding sphere tightly circumscribing `aabb`.
    #[inline]
    pub fn from_aabb(aabb: &Aabb) -> Self {
        if !aabb.is_valid() {
            return Self::default();
        }
        Self {
            center: aabb.center(),
            radius: aabb.half_extents().length(),
        }
    }

    /// Computes a bounding sphere enclosing a set of points.
    pub fn from_points(points: &[Vec3]) -> Self {
        let aabb = Aabb::from_points(points.iter().copied());
        if !aabb.is_valid() {
            return Self::default();
        }
        let center = aabb.center();
        let mut max_dist_sq = 0.0_f32;
        for &p in points {
            if p.is_finite() {
                max_dist_sq = max_dist_sq.max(p.distance_squared(center));
            }
        }
        Self {
            center,
            radius: max_dist_sq.sqrt(),
        }
    }

    /// Returns `true` if `point` lies inside or on this sphere.
    #[inline]
    pub fn contains_point(&self, point: Vec3) -> bool {
        point.distance_squared(self.center) <= self.radius * self.radius
    }

    /// Returns `true` if this sphere overlaps `other`.
    #[inline]
    pub fn intersects_sphere(&self, other: &Self) -> bool {
        let sum = self.radius + other.radius;
        self.center.distance_squared(other.center) <= sum * sum
    }

    /// Returns `true` if this sphere overlaps `aabb`.
    #[inline]
    pub fn intersects_aabb(&self, aabb: &Aabb) -> bool {
        aabb.is_valid() && aabb.distance_sq_to_point(self.center) <= self.radius * self.radius
    }

    /// Transforms this bounding sphere by a 4x4 affine matrix, scaling radius by the maximum axis scale.
    pub fn transform_matrix(&self, matrix: Mat4) -> Self {
        let center = matrix.transform_point3(self.center);
        let sx = matrix.x_axis.truncate().length_squared();
        let sy = matrix.y_axis.truncate().length_squared();
        let sz = matrix.z_axis.truncate().length_squared();
        let max_scale = sx.max(sy).max(sz).sqrt();
        Self {
            center,
            radius: self.radius * max_scale,
        }
    }
}
