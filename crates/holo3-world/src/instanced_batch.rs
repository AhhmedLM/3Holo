//! High-throughput dynamic GPU instancing batch bypassing per-node scene-graph traversal
//! and SAH-BVH rebuilds for thousands of rapidly animated visual instances (e.g. waves,
//! foliage, particles, crowds, procedural grids).

use holo3_core::{Aabb, Handle, Mat4, Quat, Transform, Vec3};

use crate::layers::Layers;
use crate::material::MaterialRef;
use crate::mesh::MeshHandle;

/// Strongly typed generational handle to a [`DynamicInstancedBatch`] inside [`crate::World`].
pub type InstancedBatchHandle = Handle<DynamicInstancedBatch>;

/// Flat bulk-updatable instanced mesh batch rendered in a single GPU instanced draw call.
///
/// Unlike spawning N individual scene nodes (which maintain parent-child links, names, tags,
/// and spatial BVH entries), a [`DynamicInstancedBatch`] stores a tightly packed array of
/// world-space matrices and optional per-instance RGBA colors that stream directly into
/// `holo3-render`'s GPU instance vertex buffer with zero scene-graph or BVH overhead.
#[derive(Debug, Clone)]
pub struct DynamicInstancedBatch {
    /// Human-readable batch name.
    pub name: String,
    /// Shared mesh geometry rendered for every instance in the batch.
    pub mesh: MeshHandle,
    /// Master material or lightweight material instance providing base PBR parameters & texture.
    pub material: MaterialRef,
    /// Whether instances in this batch cast directional shadows.
    pub cast_shadows: bool,
    /// Whether instances in this batch receive shadows.
    pub receive_shadows: bool,
    /// Master visibility toggle for the entire batch.
    pub visible: bool,
    /// Visibility/culling layer bitmask.
    pub layers: Layers,
    matrices: Vec<Mat4>,
    colors: Option<Vec<[f32; 4]>>,
    bounds: Aabb,
    revision: u64,
}

impl DynamicInstancedBatch {
    /// Creates a new batch initialized with `count` identity transforms.
    pub fn new(
        name: impl Into<String>,
        mesh: MeshHandle,
        material: MaterialRef,
        count: usize,
    ) -> Self {
        Self {
            name: name.into(),
            mesh,
            material,
            cast_shadows: true,
            receive_shadows: true,
            visible: true,
            layers: Layers::DEFAULT,
            matrices: vec![Mat4::IDENTITY; count],
            colors: None,
            bounds: Aabb::EMPTY,
            revision: 1,
        }
    }

    /// Number of active instances currently in this batch.
    #[inline]
    pub fn count(&self) -> usize {
        self.matrices.len()
    }

    /// Read-only slice of column-major 4x4 world matrices.
    #[inline]
    pub fn matrices(&self) -> &[Mat4] {
        &self.matrices
    }

    /// Optional per-instance linear RGBA base color overrides (`None` = inherit material base color).
    #[inline]
    pub fn colors(&self) -> Option<&[[f32; 4]]> {
        self.colors.as_deref()
    }

    /// Approximate world-space bounding box covering the batch (updated on bulk writes).
    #[inline]
    pub const fn bounds(&self) -> Aabb {
        self.bounds
    }

    /// Monotonic revision counter bumped whenever transforms or colors change.
    #[inline]
    pub const fn revision(&self) -> u64 {
        self.revision
    }

    /// Resizes the instance count, padding new slots with identity matrices (and white colors if active).
    pub fn resize(&mut self, new_count: usize) {
        self.matrices.resize(new_count, Mat4::IDENTITY);
        if let Some(cols) = &mut self.colors {
            cols.resize(new_count, [1.0, 1.0, 1.0, 1.0]);
        }
        self.bump_revision();
    }

    /// Updates a single instance's 4x4 world matrix.
    #[inline]
    pub fn set_matrix(&mut self, index: usize, matrix: Mat4) {
        if let Some(slot) = self.matrices.get_mut(index) {
            *slot = matrix;
            self.bounds.expand_point(matrix.w_axis.truncate());
            self.bump_revision();
        }
    }

    /// Updates a single instance's [`Transform`].
    #[inline]
    pub fn set_transform(&mut self, index: usize, transform: Transform) {
        self.set_matrix(index, transform.to_matrix());
    }

    /// Bulk-updates instance matrices from a flat slice of column-major 4x4 matrices (`16` floats/instance).
    ///
    /// Automatically resizes the batch to match `matrices_f32.len() / 16` when the slice has
    /// at least one matrix, returning the number of updated instances.
    pub fn set_matrices_slice(&mut self, matrices_f32: &[f32]) -> usize {
        let count = matrices_f32.len() / 16;
        self.matrices.resize(count, Mat4::IDENTITY);
        if let Some(cols) = &mut self.colors {
            cols.resize(count, [1.0, 1.0, 1.0, 1.0]);
        }

        let mut min_p = Vec3::splat(f32::INFINITY);
        let mut max_p = Vec3::splat(f32::NEG_INFINITY);
        for (dst, chunk) in self.matrices.iter_mut().zip(matrices_f32.chunks_exact(16)) {
            let m = Mat4::from_cols_slice(chunk);
            let p = m.w_axis.truncate();
            min_p = min_p.min(p);
            max_p = max_p.max(p);
            *dst = m;
        }
        self.bounds = if count > 0 && min_p.is_finite() && max_p.is_finite() {
            Aabb {
                min: min_p - Vec3::ONE,
                max: max_p + Vec3::ONE,
            }
        } else {
            Aabb::EMPTY
        };
        self.bump_revision();
        count
    }

    /// Bulk-updates instance transforms from packed TRS tuples:
    /// `[px, py, pz, qx, qy, qz, qw, sx, sy, sz]` (`10` floats/instance).
    pub fn set_trs_slice(&mut self, trs_f32: &[f32]) -> usize {
        let count = trs_f32.len() / 10;
        self.matrices.resize(count, Mat4::IDENTITY);
        if let Some(cols) = &mut self.colors {
            cols.resize(count, [1.0, 1.0, 1.0, 1.0]);
        }

        let mut min_p = Vec3::splat(f32::INFINITY);
        let mut max_p = Vec3::splat(f32::NEG_INFINITY);
        for (dst, c) in self.matrices.iter_mut().zip(trs_f32.chunks_exact(10)) {
            let pos = Vec3::new(c[0], c[1], c[2]);
            let rot = Quat::from_xyzw(c[3], c[4], c[5], c[6]);
            let scale = Vec3::new(c[7], c[8], c[9]);
            let q = if rot.length_squared() > 1e-8 {
                rot.normalize()
            } else {
                Quat::IDENTITY
            };
            *dst = Mat4::from_scale_rotation_translation(scale, q, pos);
            min_p = min_p.min(pos);
            max_p = max_p.max(pos);
        }
        self.bounds = if count > 0 && min_p.is_finite() && max_p.is_finite() {
            Aabb {
                min: min_p - Vec3::ONE,
                max: max_p + Vec3::ONE,
            }
        } else {
            Aabb::EMPTY
        };
        self.bump_revision();
        count
    }

    /// Bulk-updates axis-aligned instances from compact `[px, py, pz, sx, sy, sz]` tuples
    /// (`6` floats/instance — ideal for wave grids, foliage, and particle-like batches).
    pub fn set_positions_scales_slice(&mut self, pos_scale_f32: &[f32]) -> usize {
        let count = pos_scale_f32.len() / 6;
        self.matrices.resize(count, Mat4::IDENTITY);
        if let Some(cols) = &mut self.colors {
            cols.resize(count, [1.0, 1.0, 1.0, 1.0]);
        }

        let mut min_p = Vec3::splat(f32::INFINITY);
        let mut max_p = Vec3::splat(f32::NEG_INFINITY);
        for (dst, c) in self.matrices.iter_mut().zip(pos_scale_f32.chunks_exact(6)) {
            let pos = Vec3::new(c[0], c[1], c[2]);
            *dst = Mat4::from_cols_array(&[
                c[3], 0.0, 0.0, 0.0, 0.0, c[4], 0.0, 0.0, 0.0, 0.0, c[5], 0.0, c[0], c[1], c[2],
                1.0,
            ]);
            min_p = min_p.min(pos);
            max_p = max_p.max(pos);
        }
        self.bounds = if count > 0 && min_p.is_finite() && max_p.is_finite() {
            Aabb {
                min: min_p - Vec3::ONE,
                max: max_p + Vec3::ONE,
            }
        } else {
            Aabb::EMPTY
        };
        self.bump_revision();
        count
    }

    /// Bulk-updates per-instance linear RGBA colors from a flat `[r, g, b, a]` slice (`4` floats/instance).
    pub fn set_colors_slice(&mut self, colors_f32: &[f32]) -> usize {
        let count = colors_f32.len() / 4;
        let vec = self
            .colors
            .get_or_insert_with(|| vec![[1.0, 1.0, 1.0, 1.0]; self.matrices.len().max(count)]);
        vec.resize(self.matrices.len().max(count), [1.0, 1.0, 1.0, 1.0]);
        for (dst, c) in vec.iter_mut().zip(colors_f32.chunks_exact(4)) {
            *dst = [c[0], c[1], c[2], c[3]];
        }
        self.bump_revision();
        count
    }

    /// Clears per-instance color overrides so all instances inherit the batch material's base color.
    pub fn clear_colors(&mut self) {
        self.colors = None;
        self.bump_revision();
    }

    /// Recomputes exact tight world bounds using `local_mesh_bounds`.
    pub fn recompute_bounds(&mut self, local_mesh_bounds: Aabb) {
        if !local_mesh_bounds.is_valid() || self.matrices.is_empty() {
            self.bounds = Aabb::EMPTY;
            return;
        }
        let mut acc = Aabb::EMPTY;
        for m in &self.matrices {
            acc.expand_aabb(&local_mesh_bounds.transform_matrix(*m));
        }
        self.bounds = acc;
    }

    #[inline]
    fn bump_revision(&mut self) {
        self.revision = self.revision.wrapping_add(1);
    }
}
