//! Cache-friendly Surface Area Heuristic (SAH) Bounding Volume Hierarchy (BVH).
//!
//! Used for fast O(log N) raycasting, picking, spatial overlap queries, and
//! hierarchical frustum culling across thousands of scene nodes or mesh triangles.

use glam::Vec3;

use crate::math::bounds::{Aabb, BoundingSphere};
use crate::math::frustum::Frustum;
use crate::math::ray::Ray;

const SAH_BINS: usize = 8;
const MAX_LEAF_ITEMS: usize = 4;
const MAX_BVH_DEPTH: usize = 48;
const TRAVERSAL_STACK_SIZE: usize = 64;

/// Primitive entry supplied when constructing a [`Bvh`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BvhItem {
    /// Caller-chosen identifier (e.g., node slot index or triangle index).
    pub id: u32,
    /// Tight world- or local-space bounding box of the primitive.
    pub bounds: Aabb,
}

/// Closest raycast hit returned by [`Bvh::raycast_bounds`] or [`Bvh::raycast_closest`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BvhRayHit {
    /// Identifier of the hit [`BvhItem`].
    pub id: u32,
    /// Distance `t >= 0` along the ray.
    pub t: f32,
}

#[derive(Debug, Clone, Copy)]
struct BvhNode {
    bounds: Aabb,
    /// For internal nodes (`count == 0`): index of left child (`right = left + 1`).
    /// For leaf nodes (`count > 0`): starting offset in `Bvh::item_ids`.
    left_or_first: u32,
    /// `0` denotes an internal node; `> 0` denotes a leaf containing `count` items.
    count: u32,
}

#[derive(Debug, Clone, Copy)]
struct BuildEntry {
    id: u32,
    bounds: Aabb,
    centroid: Vec3,
}

#[derive(Debug, Clone, Copy)]
struct Bin {
    bounds: Aabb,
    count: usize,
}

impl Default for Bin {
    fn default() -> Self {
        Self {
            bounds: Aabb::EMPTY,
            count: 0,
        }
    }
}

/// Flat, iterative-traversal SAH Bounding Volume Hierarchy.
#[derive(Debug, Clone, Default)]
pub struct Bvh {
    nodes: Vec<BvhNode>,
    item_ids: Vec<u32>,
    item_bounds: Vec<Aabb>,
}

impl Bvh {
    /// Builds a new BVH over `items` using binned Surface Area Heuristic (SAH) partitioning.
    ///
    /// Items with invalid/empty bounds are silently skipped.
    pub fn build(items: &[BvhItem]) -> Self {
        let mut entries: Vec<BuildEntry> = items
            .iter()
            .filter(|item| item.bounds.is_valid())
            .map(|item| BuildEntry {
                id: item.id,
                bounds: item.bounds,
                centroid: item.bounds.center(),
            })
            .collect();

        if entries.is_empty() {
            return Self::default();
        }

        let n = entries.len();
        let mut nodes = Vec::with_capacity(n.saturating_mul(2));
        // Reserve root node at index 0.
        nodes.push(BvhNode {
            bounds: Aabb::EMPTY,
            left_or_first: 0,
            count: 0,
        });

        let mut item_ids = Vec::with_capacity(n);
        let mut item_bounds = Vec::with_capacity(n);

        Self::build_recursive(
            0,
            &mut entries,
            0,
            &mut nodes,
            &mut item_ids,
            &mut item_bounds,
        );

        Self {
            nodes,
            item_ids,
            item_bounds,
        }
    }

    /// Returns `true` if the BVH contains no primitives.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// Number of indexed primitives stored in this BVH.
    #[inline]
    pub fn item_count(&self) -> usize {
        self.item_ids.len()
    }

    /// Total number of BVH nodes (internal + leaf).
    #[inline]
    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    /// Root bounding box covering all primitives, if non-empty.
    #[inline]
    pub fn root_bounds(&self) -> Option<Aabb> {
        self.nodes.first().map(|n| n.bounds)
    }

    /// Casts `ray` against item AABBs and returns the closest hit within `[0, max_t]`.
    pub fn raycast_bounds(&self, ray: &Ray, max_t: f32) -> Option<BvhRayHit> {
        self.raycast_closest(ray, max_t, |_id, bounds, current_max_t| {
            ray.intersect_aabb(bounds, 0.0, current_max_t)
        })
    }

    /// Casts `ray` through the BVH with ordered front-to-back child traversal, invoking
    /// `intersect_leaf(item_id, item_bounds, current_best_t)` for candidate leaves.
    pub fn raycast_closest<F>(
        &self,
        ray: &Ray,
        max_t: f32,
        mut intersect_leaf: F,
    ) -> Option<BvhRayHit>
    where
        F: FnMut(u32, &Aabb, f32) -> Option<f32>,
    {
        let root = self.nodes.first()?;
        ray.intersect_aabb(&root.bounds, 0.0, max_t)?;

        let mut best_t = max_t;
        let mut best_id: Option<u32> = None;

        let mut stack = [0_u32; TRAVERSAL_STACK_SIZE];
        let mut sp: usize = 1;
        stack[0] = 0;

        while sp > 0 {
            sp -= 1;
            let node_idx = stack[sp] as usize;
            let Some(node) = self.nodes.get(node_idx) else {
                continue;
            };

            if node.count > 0 {
                let start = node.left_or_first as usize;
                let end = start.saturating_add(node.count as usize);
                for idx in start..end {
                    let (Some(&id), Some(bounds)) =
                        (self.item_ids.get(idx), self.item_bounds.get(idx))
                    else {
                        continue;
                    };
                    if let Some(hit_t) = intersect_leaf(id, bounds, best_t)
                        && hit_t >= 0.0
                        && hit_t < best_t
                    {
                        best_t = hit_t;
                        best_id = Some(id);
                    }
                }
            } else {
                let left_idx = node.left_or_first as usize;
                let right_idx = left_idx + 1;

                let hit_left = self
                    .nodes
                    .get(left_idx)
                    .and_then(|c| ray.intersect_aabb(&c.bounds, 0.0, best_t));
                let hit_right = self
                    .nodes
                    .get(right_idx)
                    .and_then(|c| ray.intersect_aabb(&c.bounds, 0.0, best_t));

                match (hit_left, hit_right) {
                    (Some(tl), Some(tr)) => {
                        // Push farther child first so nearer child is popped and tested first.
                        let (far, near) = if tl <= tr {
                            (right_idx as u32, left_idx as u32)
                        } else {
                            (left_idx as u32, right_idx as u32)
                        };
                        if sp + 2 <= TRAVERSAL_STACK_SIZE {
                            stack[sp] = far;
                            stack[sp + 1] = near;
                            sp += 2;
                        }
                    }
                    (Some(_), None) => {
                        if sp < TRAVERSAL_STACK_SIZE {
                            stack[sp] = left_idx as u32;
                            sp += 1;
                        }
                    }
                    (None, Some(_)) => {
                        if sp < TRAVERSAL_STACK_SIZE {
                            stack[sp] = right_idx as u32;
                            sp += 1;
                        }
                    }
                    (None, None) => {}
                }
            }
        }

        best_id.map(|id| BvhRayHit { id, t: best_t })
    }

    /// Appends all item IDs whose bounding box intersects `query`.
    pub fn query_aabb(&self, query: &Aabb, out: &mut Vec<u32>) {
        let Some(root) = self.nodes.first() else {
            return;
        };
        if !root.bounds.intersects_aabb(query) {
            return;
        }

        let mut stack = [0_u32; TRAVERSAL_STACK_SIZE];
        let mut sp = 1_usize;
        stack[0] = 0;

        while sp > 0 {
            sp -= 1;
            let Some(node) = self.nodes.get(stack[sp] as usize) else {
                continue;
            };
            if !node.bounds.intersects_aabb(query) {
                continue;
            }
            if node.count > 0 {
                let start = node.left_or_first as usize;
                let end = start.saturating_add(node.count as usize);
                for idx in start..end {
                    if let (Some(&id), Some(b)) =
                        (self.item_ids.get(idx), self.item_bounds.get(idx))
                        && b.intersects_aabb(query)
                    {
                        out.push(id);
                    }
                }
            } else if sp + 2 <= TRAVERSAL_STACK_SIZE {
                stack[sp] = node.left_or_first;
                stack[sp + 1] = node.left_or_first + 1;
                sp += 2;
            }
        }
    }

    /// Appends all item IDs whose bounding box intersects `sphere`.
    pub fn query_sphere(&self, sphere: &BoundingSphere, out: &mut Vec<u32>) {
        let Some(root) = self.nodes.first() else {
            return;
        };
        if !sphere.intersects_aabb(&root.bounds) {
            return;
        }

        let mut stack = [0_u32; TRAVERSAL_STACK_SIZE];
        let mut sp = 1_usize;
        stack[0] = 0;

        while sp > 0 {
            sp -= 1;
            let Some(node) = self.nodes.get(stack[sp] as usize) else {
                continue;
            };
            if !sphere.intersects_aabb(&node.bounds) {
                continue;
            }
            if node.count > 0 {
                let start = node.left_or_first as usize;
                let end = start.saturating_add(node.count as usize);
                for idx in start..end {
                    if let (Some(&id), Some(b)) =
                        (self.item_ids.get(idx), self.item_bounds.get(idx))
                        && sphere.intersects_aabb(b)
                    {
                        out.push(id);
                    }
                }
            } else if sp + 2 <= TRAVERSAL_STACK_SIZE {
                stack[sp] = node.left_or_first;
                stack[sp + 1] = node.left_or_first + 1;
                sp += 2;
            }
        }
    }

    /// Appends all item IDs whose bounding box intersects `frustum`.
    pub fn query_frustum(&self, frustum: &Frustum, out: &mut Vec<u32>) {
        let Some(root) = self.nodes.first() else {
            return;
        };
        if !frustum.intersects_aabb(&root.bounds) {
            return;
        }

        let mut stack = [0_u32; TRAVERSAL_STACK_SIZE];
        let mut sp = 1_usize;
        stack[0] = 0;

        while sp > 0 {
            sp -= 1;
            let Some(node) = self.nodes.get(stack[sp] as usize) else {
                continue;
            };
            if !frustum.intersects_aabb(&node.bounds) {
                continue;
            }
            if node.count > 0 {
                let start = node.left_or_first as usize;
                let end = start.saturating_add(node.count as usize);
                for idx in start..end {
                    if let (Some(&id), Some(b)) =
                        (self.item_ids.get(idx), self.item_bounds.get(idx))
                        && frustum.intersects_aabb(b)
                    {
                        out.push(id);
                    }
                }
            } else if sp + 2 <= TRAVERSAL_STACK_SIZE {
                stack[sp] = node.left_or_first;
                stack[sp + 1] = node.left_or_first + 1;
                sp += 2;
            }
        }
    }

    fn build_recursive(
        node_idx: usize,
        entries: &mut [BuildEntry],
        depth: usize,
        nodes: &mut Vec<BvhNode>,
        item_ids: &mut Vec<u32>,
        item_bounds: &mut Vec<Aabb>,
    ) {
        let mut node_bounds = Aabb::EMPTY;
        let mut centroid_bounds = Aabb::EMPTY;
        for entry in entries.iter() {
            node_bounds.expand_aabb(&entry.bounds);
            centroid_bounds.expand_point(entry.centroid);
        }

        if entries.len() <= MAX_LEAF_ITEMS || depth >= MAX_BVH_DEPTH {
            let first = item_ids.len() as u32;
            for entry in entries.iter() {
                item_ids.push(entry.id);
                item_bounds.push(entry.bounds);
            }
            if let Some(node) = nodes.get_mut(node_idx) {
                node.bounds = node_bounds;
                node.left_or_first = first;
                node.count = entries.len() as u32;
            }
            return;
        }

        let split_index = Self::partition_sah(entries, &centroid_bounds);

        let left_idx = nodes.len();
        nodes.push(BvhNode {
            bounds: Aabb::EMPTY,
            left_or_first: 0,
            count: 0,
        });
        nodes.push(BvhNode {
            bounds: Aabb::EMPTY,
            left_or_first: 0,
            count: 0,
        });

        if let Some(node) = nodes.get_mut(node_idx) {
            node.bounds = node_bounds;
            node.left_or_first = left_idx as u32;
            node.count = 0;
        }

        let (left_entries, right_entries) = entries.split_at_mut(split_index);
        Self::build_recursive(
            left_idx,
            left_entries,
            depth + 1,
            nodes,
            item_ids,
            item_bounds,
        );
        Self::build_recursive(
            left_idx + 1,
            right_entries,
            depth + 1,
            nodes,
            item_ids,
            item_bounds,
        );
    }

    fn partition_sah(entries: &mut [BuildEntry], centroid_bounds: &Aabb) -> usize {
        let c_min = centroid_bounds.min.to_array();
        let c_max = centroid_bounds.max.to_array();

        let mut best_cost = f32::INFINITY;
        let mut best_axis = centroid_bounds.longest_axis();
        let mut best_split_pos = 0.5 * (c_min[best_axis] + c_max[best_axis]);

        for axis in 0..3 {
            let extent = c_max[axis] - c_min[axis];
            if extent <= 1e-6 {
                continue;
            }

            let mut bins = [Bin::default(); SAH_BINS];
            let scale = (SAH_BINS as f32) / extent;
            for entry in entries.iter() {
                let c = entry.centroid.to_array()[axis];
                let bin_idx = (((c - c_min[axis]) * scale) as usize).min(SAH_BINS - 1);
                bins[bin_idx].count += 1;
                bins[bin_idx].bounds.expand_aabb(&entry.bounds);
            }

            let mut left_area = [0.0_f32; SAH_BINS - 1];
            let mut left_count = [0_usize; SAH_BINS - 1];
            let mut acc_bounds = Aabb::EMPTY;
            let mut acc_count = 0_usize;
            for i in 0..(SAH_BINS - 1) {
                acc_count += bins[i].count;
                acc_bounds.expand_aabb(&bins[i].bounds);
                left_count[i] = acc_count;
                left_area[i] = acc_bounds.surface_area();
            }

            let mut right_bounds = Aabb::EMPTY;
            let mut right_count = 0_usize;
            for i in (0..(SAH_BINS - 1)).rev() {
                right_count += bins[i + 1].count;
                right_bounds.expand_aabb(&bins[i + 1].bounds);
                if left_count[i] == 0 || right_count == 0 {
                    continue;
                }
                let cost = (left_count[i] as f32) * left_area[i]
                    + (right_count as f32) * right_bounds.surface_area();
                if cost < best_cost {
                    best_cost = cost;
                    best_axis = axis;
                    best_split_pos = c_min[axis] + extent * ((i + 1) as f32 / SAH_BINS as f32);
                }
            }
        }

        // In-place Hoare partition around `best_split_pos`.
        let mut left = 0_usize;
        let mut right = entries.len();
        while left < right {
            let val = entries[left].centroid.to_array()[best_axis];
            if val < best_split_pos {
                left += 1;
            } else {
                right -= 1;
                entries.swap(left, right);
            }
        }

        if left == 0 || left == entries.len() {
            // Degenerate centroid overlap: fall back to balanced median split.
            entries.len() / 2
        } else {
            left
        }
    }
}
