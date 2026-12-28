//! Rays, infinite planes, and exact geometric intersection routines.

use glam::Vec3;
use serde::{Deserialize, Serialize};

use crate::math::bounds::{Aabb, BoundingSphere};

/// Infinite plane in Hessian normal form: `normal.dot(p) + distance = 0`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Plane {
    /// Inward-pointing unit normal (may be zero for degenerate infinite clip planes).
    pub normal: Vec3,
    /// Signed offset `d` such that points with `normal.dot(p) + distance >= 0` lie on the positive side.
    pub distance: f32,
}

impl Plane {
    /// Creates a plane from an arbitrary normal and signed offset, normalizing if non-degenerate.
    pub fn from_normal_distance(normal: Vec3, distance: f32) -> Self {
        let len = normal.length();
        if len > 1e-12 {
            Self {
                normal: normal / len,
                distance: distance / len,
            }
        } else {
            Self {
                normal: Vec3::ZERO,
                distance,
            }
        }
    }

    /// Creates a plane passing through `point` with the given unit `normal`.
    pub fn from_point_normal(point: Vec3, normal: Vec3) -> Self {
        let n = normal.normalize_or_zero();
        Self {
            normal: n,
            distance: -n.dot(point),
        }
    }

    /// Signed distance from `point` to this plane (positive on the normal side).
    #[inline]
    pub fn signed_distance(&self, point: Vec3) -> f32 {
        self.normal.dot(point) + self.distance
    }
}

/// Ray–triangle intersection result with barycentric coordinates.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TriangleHit {
    /// Distance `t >= 0` along the ray (`ray.at(t)`).
    pub t: f32,
    /// Barycentric weight `u` associated with vertex `v1`.
    pub u: f32,
    /// Barycentric weight `v` associated with vertex `v2` (`w = 1 - u - v` for `v0`).
    pub v: f32,
}

/// Half-infinite ray defined by an origin and a unit direction vector.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Ray {
    /// Starting point of the ray.
    pub origin: Vec3,
    /// Normalized direction vector.
    pub direction: Vec3,
}

impl Ray {
    /// Constructs a ray, normalizing `direction` (falling back to `-Z` if zero-length).
    pub fn new(origin: Vec3, direction: Vec3) -> Self {
        let dir = if direction.length_squared() > 1e-12 {
            direction.normalize()
        } else {
            Vec3::NEG_Z
        };
        Self {
            origin,
            direction: dir,
        }
    }

    /// Evaluates the point along the ray at parameter `t`.
    #[inline]
    pub fn at(&self, t: f32) -> Vec3 {
        self.origin + self.direction * t
    }

    /// Tests intersection against an [`Aabb`] within `[t_min, t_max]` using a NaN-safe slab method.
    ///
    /// Returns the nearest entry distance `t` in `[t_min, t_max]` (or `t_min` when starting inside).
    pub fn intersect_aabb(&self, aabb: &Aabb, mut t_min: f32, mut t_max: f32) -> Option<f32> {
        if !aabb.is_valid() || t_min > t_max {
            return None;
        }

        let origins = self.origin.to_array();
        let dirs = self.direction.to_array();
        let mins = aabb.min.to_array();
        let maxs = aabb.max.to_array();

        for i in 0..3 {
            let d = dirs[i];
            let o = origins[i];
            if d.abs() < 1e-12 {
                if o < mins[i] || o > maxs[i] {
                    return None;
                }
            } else {
                let inv_d = 1.0 / d;
                let mut t0 = (mins[i] - o) * inv_d;
                let mut t1 = (maxs[i] - o) * inv_d;
                if t0 > t1 {
                    core::mem::swap(&mut t0, &mut t1);
                }
                if t0 > t_min {
                    t_min = t0;
                }
                if t1 < t_max {
                    t_max = t1;
                }
                if t_min > t_max {
                    return None;
                }
            }
        }

        Some(t_min)
    }

    /// Tests intersection against a [`BoundingSphere`], returning the closest distance `t >= 0`.
    pub fn intersect_sphere(&self, sphere: &BoundingSphere, max_t: f32) -> Option<f32> {
        let oc = self.origin - sphere.center;
        let b = oc.dot(self.direction);
        let c = oc.length_squared() - sphere.radius * sphere.radius;
        let discriminant = b * b - c;
        if discriminant < 0.0 {
            return None;
        }
        let sqrt_d = discriminant.sqrt();
        let t_near = -b - sqrt_d;
        if t_near >= 0.0 && t_near <= max_t {
            return Some(t_near);
        }
        let t_far = -b + sqrt_d;
        if t_far >= 0.0 && t_far <= max_t {
            return Some(t_far);
        }
        None
    }

    /// Tests intersection against an infinite [`Plane`], returning distance `t >= 0`.
    pub fn intersect_plane(&self, plane: &Plane) -> Option<f32> {
        let denom = plane.normal.dot(self.direction);
        if denom.abs() < 1e-8 {
            return None;
        }
        let t = -(plane.normal.dot(self.origin) + plane.distance) / denom;
        if t >= 0.0 { Some(t) } else { None }
    }

    /// Tests intersection against triangle `(v0, v1, v2)` using the Möller–Trumbore algorithm.
    ///
    /// When `cull_backface` is `true`, only counter-clockwise front faces are hit.
    pub fn intersect_triangle(
        &self,
        v0: Vec3,
        v1: Vec3,
        v2: Vec3,
        max_t: f32,
        cull_backface: bool,
    ) -> Option<TriangleHit> {
        const EPSILON: f32 = 1e-7;
        let e1 = v1 - v0;
        let e2 = v2 - v0;
        let pvec = self.direction.cross(e2);
        let det = e1.dot(pvec);

        if cull_backface {
            if det < EPSILON {
                return None;
            }
        } else if det.abs() < EPSILON {
            return None;
        }

        let inv_det = 1.0 / det;
        let tvec = self.origin - v0;
        let u = tvec.dot(pvec) * inv_det;
        if !(0.0..=1.0).contains(&u) {
            return None;
        }

        let qvec = tvec.cross(e1);
        let v = self.direction.dot(qvec) * inv_det;
        if v < 0.0 || u + v > 1.0 {
            return None;
        }

        let t = e2.dot(qvec) * inv_det;
        if t >= 0.0 && t <= max_t {
            Some(TriangleHit { t, u, v })
        } else {
            None
        }
    }
}
