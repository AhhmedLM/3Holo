//! Procedural 3D primitive mesh generators with smooth normals and Lengyel tangent spaces.

use core::f32::consts::{PI, TAU};
use std::collections::HashMap;

use holo3_core::{Vec2, Vec3};
use holo3_world::{MeshData, Vertex};

/// Computes area-weighted smooth vertex normals from triangle indices when absent.
pub fn compute_smooth_normals(vertices: &mut [Vertex], indices: &[u32]) {
    let mut accum = vec![Vec3::ZERO; vertices.len()];
    for tri in indices.chunks_exact(3) {
        let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        let (Some(v0), Some(v1), Some(v2)) = (vertices.get(i0), vertices.get(i1), vertices.get(i2))
        else {
            continue;
        };
        let p0 = Vec3::from_array(v0.position);
        let p1 = Vec3::from_array(v1.position);
        let p2 = Vec3::from_array(v2.position);
        let face_normal = (p1 - p0).cross(p2 - p0);
        accum[i0] += face_normal;
        accum[i1] += face_normal;
        accum[i2] += face_normal;
    }

    for (v, n) in vertices.iter_mut().zip(accum) {
        let unit = if n.length_squared() > 1e-12 {
            n.normalize()
        } else {
            Vec3::Y
        };
        v.normal = unit.to_array();
    }
}

/// Computes orthogonalized Gram-Schmidt tangents and bitangent handedness (`w = +/- 1.0`)
/// from vertex positions, normals, and primary UVs.
pub fn compute_tangents(vertices: &mut [Vertex], indices: &[u32]) {
    let n = vertices.len();
    let mut tan1 = vec![Vec3::ZERO; n];
    let mut tan2 = vec![Vec3::ZERO; n];

    for tri in indices.chunks_exact(3) {
        let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        let (Some(v0), Some(v1), Some(v2)) = (vertices.get(i0), vertices.get(i1), vertices.get(i2))
        else {
            continue;
        };
        let p0 = Vec3::from_array(v0.position);
        let p1 = Vec3::from_array(v1.position);
        let p2 = Vec3::from_array(v2.position);
        let uv0 = Vec2::from_array(v0.uv0);
        let uv1 = Vec2::from_array(v1.uv0);
        let uv2 = Vec2::from_array(v2.uv0);

        let e1 = p1 - p0;
        let e2 = p2 - p0;
        let d_uv1 = uv1 - uv0;
        let d_uv2 = uv2 - uv0;

        let denom = d_uv1.x * d_uv2.y - d_uv2.x * d_uv1.y;
        if denom.abs() <= 1e-10 {
            continue;
        }
        let r = 1.0 / denom;
        let sdir = (e1 * d_uv2.y - e2 * d_uv1.y) * r;
        let tdir = (e2 * d_uv1.x - e1 * d_uv2.x) * r;

        tan1[i0] += sdir;
        tan1[i1] += sdir;
        tan1[i2] += sdir;
        tan2[i0] += tdir;
        tan2[i1] += tdir;
        tan2[i2] += tdir;
    }

    for (i, v) in vertices.iter_mut().enumerate() {
        let normal = Vec3::from_array(v.normal).normalize_or(Vec3::Y);
        let t = tan1[i];
        let ortho = t - normal * normal.dot(t);
        let tangent = if ortho.length_squared() > 1e-10 {
            ortho.normalize()
        } else {
            let fallback = if normal.y.abs() < 0.99 {
                Vec3::Y
            } else {
                Vec3::X
            };
            fallback.cross(normal).normalize()
        };
        let handedness = if normal.cross(t).dot(tan2[i]) < 0.0 {
            -1.0
        } else {
            1.0
        };
        v.tangent = [tangent.x, tangent.y, tangent.z, handedness];
    }
}

/// Builds a centered axis-aligned box with crisp per-face normals, UVs, and tangents.
pub fn box_mesh(width: f32, height: f32, depth: f32) -> MeshData {
    let hx = (width * 0.5).max(1e-4);
    let hy = (height * 0.5).max(1e-4);
    let hz = (depth * 0.5).max(1e-4);

    let faces: [([f32; 3], [[f32; 3]; 4]); 6] = [
        // +Z front
        (
            [0.0, 0.0, 1.0],
            [[-hx, -hy, hz], [hx, -hy, hz], [hx, hy, hz], [-hx, hy, hz]],
        ),
        // -Z back
        (
            [0.0, 0.0, -1.0],
            [
                [hx, -hy, -hz],
                [-hx, -hy, -hz],
                [-hx, hy, -hz],
                [hx, hy, -hz],
            ],
        ),
        // +X right
        (
            [1.0, 0.0, 0.0],
            [[hx, -hy, hz], [hx, -hy, -hz], [hx, hy, -hz], [hx, hy, hz]],
        ),
        // -X left
        (
            [-1.0, 0.0, 0.0],
            [
                [-hx, -hy, -hz],
                [-hx, -hy, hz],
                [-hx, hy, hz],
                [-hx, hy, -hz],
            ],
        ),
        // +Y top
        (
            [0.0, 1.0, 0.0],
            [[-hx, hy, hz], [hx, hy, hz], [hx, hy, -hz], [-hx, hy, -hz]],
        ),
        // -Y bottom
        (
            [0.0, -1.0, 0.0],
            [
                [-hx, -hy, -hz],
                [hx, -hy, -hz],
                [hx, -hy, hz],
                [-hx, -hy, hz],
            ],
        ),
    ];

    let uvs = [[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]];
    let mut vertices = Vec::with_capacity(24);
    let mut indices = Vec::with_capacity(36);

    for (normal, corners) in faces {
        let base = vertices.len() as u32;
        for (pos, uv) in corners.into_iter().zip(uvs) {
            vertices.push(Vertex::new(pos, normal, uv));
        }
        indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }

    compute_tangents(&mut vertices, &indices);
    MeshData::from_vertices_indices("Box", vertices, indices)
}

/// Builds a horizontal XZ plane facing `+Y` with configurable grid subdivisions.
pub fn plane_mesh(width: f32, depth: f32, subdivisions_x: u32, subdivisions_z: u32) -> MeshData {
    let sx = subdivisions_x.max(1);
    let sz = subdivisions_z.max(1);
    let cols = sx + 1;
    let rows = sz + 1;

    let mut vertices = Vec::with_capacity((cols * rows) as usize);
    let mut indices = Vec::with_capacity((sx * sz * 6) as usize);

    for rz in 0..rows {
        let v = rz as f32 / sz as f32;
        let z = (v - 0.5) * depth;
        for rx in 0..cols {
            let u = rx as f32 / sx as f32;
            let x = (u - 0.5) * width;
            vertices.push(Vertex::new([x, 0.0, z], [0.0, 1.0, 0.0], [u, v]));
        }
    }

    for rz in 0..sz {
        for rx in 0..sx {
            let tl = rz * cols + rx;
            let tr = tl + 1;
            let bl = (rz + 1) * cols + rx;
            let br = bl + 1;
            indices.extend_from_slice(&[tl, bl, br, tl, br, tr]);
        }
    }

    compute_tangents(&mut vertices, &indices);
    MeshData::from_vertices_indices("Plane", vertices, indices)
}

/// Builds a smooth UV sphere centered at the origin.
pub fn uv_sphere_mesh(radius: f32, segments: u32, rings: u32) -> MeshData {
    let segs = segments.max(6);
    let rgs = rings.max(4);
    let r = radius.max(1e-4);

    let mut vertices = Vec::with_capacity(((segs + 1) * (rgs + 1)) as usize);
    let mut indices = Vec::with_capacity((segs * rgs * 6) as usize);

    for y in 0..=rgs {
        let v = y as f32 / rgs as f32;
        let theta = v * PI;
        let sin_t = theta.sin();
        let cos_t = theta.cos();

        for x in 0..=segs {
            let u = x as f32 / segs as f32;
            let phi = u * TAU;
            let nx = sin_t * phi.cos();
            let ny = cos_t;
            let nz = sin_t * phi.sin();
            vertices.push(Vertex::new([nx * r, ny * r, nz * r], [nx, ny, nz], [u, v]));
        }
    }

    let stride = segs + 1;
    for y in 0..rgs {
        for x in 0..segs {
            let a = y * stride + x;
            let b = (y + 1) * stride + x;
            let c = b + 1;
            let d = a + 1;
            // Outward-facing CCW winding
            indices.extend_from_slice(&[a, d, b, d, c, b]);
        }
    }

    compute_tangents(&mut vertices, &indices);
    MeshData::from_vertices_indices("UVSphere", vertices, indices)
}

/// Builds a geodesic subdivided icosphere (uniform triangle distribution, zero pole pinching).
pub fn icosphere_mesh(radius: f32, subdivisions: u32) -> MeshData {
    let r = radius.max(1e-4);
    let subs = subdivisions.min(5);
    let phi = (1.0 + 5.0_f32.sqrt()) * 0.5;

    let mut positions: Vec<Vec3> = vec![
        Vec3::new(-1.0, phi, 0.0),
        Vec3::new(1.0, phi, 0.0),
        Vec3::new(-1.0, -phi, 0.0),
        Vec3::new(1.0, -phi, 0.0),
        Vec3::new(0.0, -1.0, phi),
        Vec3::new(0.0, 1.0, phi),
        Vec3::new(0.0, -1.0, -phi),
        Vec3::new(0.0, 1.0, -phi),
        Vec3::new(phi, 0.0, -1.0),
        Vec3::new(phi, 0.0, 1.0),
        Vec3::new(-phi, 0.0, -1.0),
        Vec3::new(-phi, 0.0, 1.0),
    ]
    .into_iter()
    .map(Vec3::normalize)
    .collect();

    let mut tris: Vec<[u32; 3]> = vec![
        [0, 11, 5],
        [0, 5, 1],
        [0, 1, 7],
        [0, 7, 10],
        [0, 10, 11],
        [1, 5, 9],
        [5, 11, 4],
        [11, 10, 2],
        [10, 7, 6],
        [7, 1, 8],
        [3, 9, 4],
        [3, 4, 2],
        [3, 2, 6],
        [3, 6, 8],
        [3, 8, 9],
        [4, 9, 5],
        [2, 4, 11],
        [6, 2, 10],
        [8, 6, 7],
        [9, 8, 1],
    ];

    for _ in 0..subs {
        let mut midpoint_cache: HashMap<(u32, u32), u32> = HashMap::new();
        let mut next_tris = Vec::with_capacity(tris.len() * 4);
        let mut midpoint = |a: u32, b: u32, pos: &mut Vec<Vec3>| -> u32 {
            let key = if a < b { (a, b) } else { (b, a) };
            if let Some(&idx) = midpoint_cache.get(&key) {
                return idx;
            }
            let pa = pos.get(a as usize).copied().unwrap_or(Vec3::Y);
            let pb = pos.get(b as usize).copied().unwrap_or(Vec3::Y);
            let mid = (pa + pb).normalize();
            let idx = pos.len() as u32;
            pos.push(mid);
            midpoint_cache.insert(key, idx);
            idx
        };

        for [a, b, c] in tris {
            let ab = midpoint(a, b, &mut positions);
            let bc = midpoint(b, c, &mut positions);
            let ca = midpoint(c, a, &mut positions);
            next_tris.push([a, ab, ca]);
            next_tris.push([b, bc, ab]);
            next_tris.push([c, ca, bc]);
            next_tris.push([ab, bc, ca]);
        }
        tris = next_tris;
    }

    let mut vertices: Vec<Vertex> = positions
        .into_iter()
        .map(|n| {
            let u = 0.5 + n.z.atan2(n.x) / TAU;
            let v = 0.5 - n.y.clamp(-1.0, 1.0).asin() / PI;
            Vertex::new((n * r).to_array(), n.to_array(), [u, v])
        })
        .collect();
    let mut indices = Vec::with_capacity(tris.len() * 3);
    for [a, b, c] in tris {
        indices.extend_from_slice(&[a, b, c]);
    }

    compute_tangents(&mut vertices, &indices);
    MeshData::from_vertices_indices("Icosphere", vertices, indices)
}

/// Builds a vertical cylinder (or tapered cone when `radius_top == 0.0`) with optional endcaps.
pub fn cylinder_mesh(
    radius_top: f32,
    radius_bottom: f32,
    height: f32,
    radial_segments: u32,
) -> MeshData {
    let segs = radial_segments.max(6);
    let rt = radius_top.max(0.0);
    let rb = radius_bottom.max(0.0);
    let half_h = (height * 0.5).max(1e-4);

    let mut vertices = Vec::new();
    let mut indices = Vec::new();

    // Side wall
    let slope = (rb - rt) / (2.0 * half_h);
    let side_base = vertices.len() as u32;
    for row in 0..=1 {
        let v = row as f32;
        let y = if row == 0 { half_h } else { -half_h };
        let radius = if row == 0 { rt } else { rb };
        for s in 0..=segs {
            let u = s as f32 / segs as f32;
            let theta = u * TAU;
            let (sin_t, cos_t) = theta.sin_cos();
            let normal = Vec3::new(cos_t, slope, sin_t).normalize_or(Vec3::X);
            vertices.push(Vertex::new(
                [radius * cos_t, y, radius * sin_t],
                normal.to_array(),
                [u, v],
            ));
        }
    }
    let stride = segs + 1;
    for s in 0..segs {
        let a = side_base + s;
        let b = side_base + stride + s;
        let c = b + 1;
        let d = a + 1;
        indices.extend_from_slice(&[a, d, b, d, c, b]);
    }

    // Top cap (+Y)
    if rt > 1e-5 {
        let center_idx = vertices.len() as u32;
        vertices.push(Vertex::new([0.0, half_h, 0.0], [0.0, 1.0, 0.0], [0.5, 0.5]));
        let ring_start = vertices.len() as u32;
        for s in 0..=segs {
            let theta = (s as f32 / segs as f32) * TAU;
            let (sin_t, cos_t) = theta.sin_cos();
            vertices.push(Vertex::new(
                [rt * cos_t, half_h, rt * sin_t],
                [0.0, 1.0, 0.0],
                [0.5 + 0.5 * cos_t, 0.5 + 0.5 * sin_t],
            ));
        }
        for s in 0..segs {
            indices.extend_from_slice(&[center_idx, ring_start + s + 1, ring_start + s]);
        }
    }

    // Bottom cap (-Y)
    if rb > 1e-5 {
        let center_idx = vertices.len() as u32;
        vertices.push(Vertex::new(
            [0.0, -half_h, 0.0],
            [0.0, -1.0, 0.0],
            [0.5, 0.5],
        ));
        let ring_start = vertices.len() as u32;
        for s in 0..=segs {
            let theta = (s as f32 / segs as f32) * TAU;
            let (sin_t, cos_t) = theta.sin_cos();
            vertices.push(Vertex::new(
                [rb * cos_t, -half_h, rb * sin_t],
                [0.0, -1.0, 0.0],
                [0.5 + 0.5 * cos_t, 0.5 - 0.5 * sin_t],
            ));
        }
        for s in 0..segs {
            indices.extend_from_slice(&[center_idx, ring_start + s, ring_start + s + 1]);
        }
    }

    compute_tangents(&mut vertices, &indices);
    MeshData::from_vertices_indices("Cylinder", vertices, indices)
}

/// Builds a smooth parametric torus lying in the XZ plane around the `+Y` axis.
pub fn torus_mesh(
    major_radius: f32,
    minor_radius: f32,
    radial_segments: u32,
    tubular_segments: u32,
) -> MeshData {
    let maj = major_radius.max(1e-4);
    let min = minor_radius.max(1e-4);
    let r_segs = radial_segments.max(6);
    let t_segs = tubular_segments.max(6);

    let mut vertices = Vec::with_capacity(((r_segs + 1) * (t_segs + 1)) as usize);
    let mut indices = Vec::with_capacity((r_segs * t_segs * 6) as usize);

    for j in 0..=r_segs {
        let v = j as f32 / r_segs as f32;
        let phi = v * TAU;
        let (sin_p, cos_p) = phi.sin_cos();

        for i in 0..=t_segs {
            let u = i as f32 / t_segs as f32;
            let theta = u * TAU;
            let (sin_t, cos_t) = theta.sin_cos();

            let ring_r = maj + min * cos_p;
            let px = ring_r * cos_t;
            let py = min * sin_p;
            let pz = ring_r * sin_t;

            let nx = cos_p * cos_t;
            let ny = sin_p;
            let nz = cos_p * sin_t;
            vertices.push(Vertex::new([px, py, pz], [nx, ny, nz], [u, v]));
        }
    }

    let stride = t_segs + 1;
    for j in 0..r_segs {
        for i in 0..t_segs {
            let a = j * stride + i;
            let b = (j + 1) * stride + i;
            let c = b + 1;
            let d = a + 1;
            indices.extend_from_slice(&[a, b, d, d, b, c]);
        }
    }

    compute_tangents(&mut vertices, &indices);
    MeshData::from_vertices_indices("Torus", vertices, indices)
}
