//! SIMD-accelerated 3D math primitives, transforms, bounds, frustums, rays, and SAH-BVH.

pub mod bounds;
pub mod bvh;
pub mod frustum;
pub mod ray;
pub mod transform;

pub use bounds::{Aabb, BoundingSphere};
pub use bvh::{Bvh, BvhItem, BvhRayHit};
pub use frustum::Frustum;
/// Right-handed `[0, 1]` NDC Z, `+Y`-up projection matrix builders (WebGPU / wgpu / DX12 / Metal).
pub use glam::camera::rh::proj::directx as proj;
/// Right-handed `+Y`-up view matrix builders.
pub use glam::camera::rh::view;
pub use glam::{
    Affine3A, EulerRot, IVec2, IVec3, IVec4, Mat2, Mat3, Mat4, Quat, UVec2, UVec3, UVec4, Vec2,
    Vec3, Vec4,
};
pub use ray::{Plane, Ray, TriangleHit};
pub use transform::Transform;
