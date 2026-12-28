//! View frustum extraction and visibility culling against points, spheres, and AABBs.

use glam::{Mat4, Vec3, Vec4};
use serde::{Deserialize, Serialize};

use crate::math::bounds::{Aabb, BoundingSphere};
use crate::math::ray::Plane;

/// Six-plane camera view frustum (`Left`, `Right`, `Bottom`, `Top`, `Near`, `Far`).
///
/// All plane normals point **inward** toward the visible volume.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Frustum {
    /// Inward-pointing clipping planes `[left, right, bottom, top, near, far]`.
    pub planes: [Plane; 6],
}

impl Frustum {
    /// Extracts a view frustum from a column-major `view_projection` matrix using WebGPU/Vulkan/DX12
    /// `[0, 1]` NDC depth range (works seamlessly for both standard-Z and reverse-Z / infinite-Z).
    pub fn from_view_projection(view_proj: Mat4) -> Self {
        let r0 = view_proj.row(0);
        let r1 = view_proj.row(1);
        let r2 = view_proj.row(2);
        let r3 = view_proj.row(3);

        Self {
            planes: [
                plane_from_vec4(r3 + r0), // Left:   x >= -w
                plane_from_vec4(r3 - r0), // Right:  x <=  w
                plane_from_vec4(r3 + r1), // Bottom: y >= -w
                plane_from_vec4(r3 - r1), // Top:    y <=  w
                plane_from_vec4(r2),      // Near/Far Z >= 0
                plane_from_vec4(r3 - r2), // Far/Near Z <= w
            ],
        }
    }

    /// Extracts a view frustum from an OpenGL `[-1, 1]` NDC depth matrix.
    pub fn from_view_projection_opengl(view_proj: Mat4) -> Self {
        let r0 = view_proj.row(0);
        let r1 = view_proj.row(1);
        let r2 = view_proj.row(2);
        let r3 = view_proj.row(3);

        Self {
            planes: [
                plane_from_vec4(r3 + r0),
                plane_from_vec4(r3 - r0),
                plane_from_vec4(r3 + r1),
                plane_from_vec4(r3 - r1),
                plane_from_vec4(r3 + r2),
                plane_from_vec4(r3 - r2),
            ],
        }
    }

    /// Returns `true` if `point` lies inside or on the boundary of the frustum.
    #[inline]
    pub fn contains_point(&self, point: Vec3) -> bool {
        for plane in &self.planes {
            if plane.signed_distance(point) < 0.0 {
                return false;
            }
        }
        true
    }

    /// Returns `true` if `sphere` intersects or lies inside the frustum.
    #[inline]
    pub fn intersects_sphere(&self, sphere: &BoundingSphere) -> bool {
        for plane in &self.planes {
            if plane.signed_distance(sphere.center) < -sphere.radius {
                return false;
            }
        }
        true
    }

    /// Returns `true` if `aabb` intersects or lies inside the frustum using the p-vertex test.
    #[inline]
    pub fn intersects_aabb(&self, aabb: &Aabb) -> bool {
        if !aabb.is_valid() {
            return false;
        }
        for plane in &self.planes {
            let n = plane.normal;
            let p_vertex = Vec3::new(
                if n.x >= 0.0 { aabb.max.x } else { aabb.min.x },
                if n.y >= 0.0 { aabb.max.y } else { aabb.min.y },
                if n.z >= 0.0 { aabb.max.z } else { aabb.min.z },
            );
            if plane.signed_distance(p_vertex) < 0.0 {
                return false;
            }
        }
        true
    }
}

#[inline]
fn plane_from_vec4(v: Vec4) -> Plane {
    Plane::from_normal_distance(v.truncate(), v.w)
}
