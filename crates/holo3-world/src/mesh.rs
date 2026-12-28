//! Pure CPU mesh geometry representation with sub-meshes, LODs, and precomputed bounds.

use bytemuck::{Pod, Zeroable};
use holo3_core::{Aabb, BoundingSphere, Handle, Vec3};
use serde::{Deserialize, Serialize};

/// Interleaved standard PBR vertex layout (`48 bytes`, 16-byte friendly for WebGPU & WebGL2).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, Pod, Zeroable)]
pub struct Vertex {
    /// Local-space vertex position `(x, y, z)`.
    pub position: [f32; 3],
    /// Unit surface normal `(nx, ny, nz)`.
    pub normal: [f32; 3],
    /// Unit tangent `(tx, ty, tz)` with bitangent handedness sign `w` (`+1.0` or `-1.0`).
    pub tangent: [f32; 4],
    /// Primary texture coordinates `(u, v)`.
    pub uv0: [f32; 2],
}

impl Vertex {
    /// Constructs a vertex with a default tangent along `+X`.
    #[inline]
    pub const fn new(position: [f32; 3], normal: [f32; 3], uv0: [f32; 2]) -> Self {
        Self {
            position,
            normal,
            tangent: [1.0, 0.0, 0.0, 1.0],
            uv0,
        }
    }
}

/// Contiguous slice of indices sharing one material slot inside a [`LodLevel`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SubMesh {
    /// Starting index inside [`LodLevel::indices`].
    pub index_offset: u32,
    /// Number of triangle indices belonging to this sub-mesh.
    pub index_count: u32,
    /// Material slot index mapped to the mesh attachment.
    pub material_slot: u32,
    /// Tight local-space bounding box of this sub-mesh.
    pub bounds: Aabb,
}

/// Single Level-of-Detail (LOD) triangle mesh payload.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LodLevel {
    /// Interleaved vertices.
    pub vertices: Vec<Vertex>,
    /// 32-bit triangle list indices (`indices.len() % 3 == 0`).
    pub indices: Vec<u32>,
    /// Material sub-mesh partitions.
    pub sub_meshes: Vec<SubMesh>,
    /// Minimum projected screen-height ratio (`[0.0, 1.0]`) at which this LOD stays active.
    pub screen_coverage_threshold: f32,
}

impl LodLevel {
    /// Number of triangles in this LOD.
    #[inline]
    pub fn triangle_count(&self) -> usize {
        self.indices.len() / 3
    }
}

/// Pure CPU mesh asset supporting multi-material sub-meshes and LOD chains.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MeshData {
    /// Human-readable mesh name.
    pub name: String,
    /// Ordered LOD chain from highest detail (`lods[0]`) to lowest detail.
    pub lods: Vec<LodLevel>,
    /// Tight local-space AABB derived from `lods[0]`.
    pub bounds: Aabb,
    /// Local-space bounding sphere derived from `lods[0]`.
    pub bounding_sphere: BoundingSphere,
    /// Monotonic revision bumped if geometry is dynamically regenerated.
    pub revision: u64,
}

impl MeshData {
    /// Builds a single-LOD, single-submesh [`MeshData`] and automatically computes tight bounds.
    pub fn from_vertices_indices(
        name: impl Into<String>,
        vertices: Vec<Vertex>,
        indices: Vec<u32>,
    ) -> Self {
        let positions: Vec<Vec3> = vertices
            .iter()
            .map(|v| Vec3::from_array(v.position))
            .collect();
        let bounds = Aabb::from_points(positions.iter().copied());
        let bounding_sphere = BoundingSphere::from_points(&positions);
        let sub_mesh = SubMesh {
            index_offset: 0,
            index_count: indices.len() as u32,
            material_slot: 0,
            bounds,
        };
        let lod0 = LodLevel {
            vertices,
            indices,
            sub_meshes: vec![sub_mesh],
            screen_coverage_threshold: 0.0,
        };

        Self {
            name: name.into(),
            lods: vec![lod0],
            bounds,
            bounding_sphere,
            revision: 1,
        }
    }

    /// Returns the base (highest-detail) LOD level, if present.
    #[inline]
    pub fn lod0(&self) -> Option<&LodLevel> {
        self.lods.first()
    }

    /// Returns the triangle count of LOD 0.
    #[inline]
    pub fn triangle_count(&self) -> usize {
        self.lod0().map_or(0, LodLevel::triangle_count)
    }

    /// Selects the appropriate LOD index given an estimated projected screen-height coverage in `[0, 1]`.
    pub fn select_lod(&self, screen_coverage: f32) -> usize {
        for (idx, lod) in self.lods.iter().enumerate() {
            if screen_coverage >= lod.screen_coverage_threshold {
                return idx;
            }
        }
        self.lods.len().saturating_sub(1)
    }
}

/// Strongly typed handle to a [`MeshData`] asset.
pub type MeshHandle = Handle<MeshData>;
