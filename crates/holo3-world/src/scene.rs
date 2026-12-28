//! Data-oriented Structure-of-Arrays (SoA) Scene Graph with generational handles,
//! hierarchical transform propagation, frustum culling, and World BVH raycasting.

use holo3_core::{
    Aabb, Bvh, BvhItem, Frustum, Handle, HoloError, MAX_ARENA_SLOTS, Mat4, RawHandle, Ray,
    ResourcePool, Result, Transform,
};
use serde::{Deserialize, Serialize};

use crate::camera::Camera;
use crate::environment::{EnvironmentSettings, PostProcessSettings};
use crate::instanced_batch::{DynamicInstancedBatch, InstancedBatchHandle};
use crate::layers::Layers;
use crate::light::Light;
use crate::material::{
    Material, MaterialHandle, MaterialInstance, MaterialInstanceHandle, MaterialRef, PbrSurface,
    TextureAsset, TextureHandle,
};
use crate::mesh::{MeshData, MeshHandle};

const NONE: u32 = u32::MAX;

/// Marker type distinguishing [`NodeHandle`] from other arena handle types.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct NodeMarker;

/// ABA-safe generational handle pointing to a node inside a [`World`].
pub type NodeHandle = Handle<NodeMarker>;

/// Renderable mesh + material attachment on a scene node.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct MeshAttachment {
    /// Geometry asset handle inside [`World::meshes`].
    pub mesh: MeshHandle,
    /// Master material or lightweight material instance reference.
    pub material: MaterialRef,
    /// Whether this node casts shadows.
    pub cast_shadows: bool,
    /// Whether this node receives shadows.
    pub receive_shadows: bool,
}

impl MeshAttachment {
    /// Creates a shadow-casting & shadow-receiving attachment using a master material.
    #[inline]
    pub const fn new(mesh: MeshHandle, material: MaterialHandle) -> Self {
        Self {
            mesh,
            material: MaterialRef::Master(material),
            cast_shadows: true,
            receive_shadows: true,
        }
    }

    /// Creates a shadow-casting & shadow-receiving attachment using a material instance.
    #[inline]
    pub const fn with_instance(mesh: MeshHandle, instance: MaterialInstanceHandle) -> Self {
        Self {
            mesh,
            material: MaterialRef::Instance(instance),
            cast_shadows: true,
            receive_shadows: true,
        }
    }
}

/// Raycast hit against a live visible node in [`World`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WorldRayHit {
    /// Handle of the hit scene node.
    pub node: NodeHandle,
    /// Distance `t >= 0` along the cast ray.
    pub distance: f32,
}

/// CPU-only, data-oriented 3D world holding the SoA scene graph and asset pools.
#[derive(Debug, Clone)]
pub struct World {
    // --- Generational slot tracking ---
    generations: Vec<u32>,
    alive: Vec<bool>,
    free_list: Vec<u32>,
    live_count: usize,

    // --- Structure-of-Arrays (SoA) node columns ---
    names: Vec<String>,
    local_transforms: Vec<Transform>,
    world_matrices: Vec<Mat4>,
    local_bounds: Vec<Aabb>,
    world_bounds: Vec<Aabb>,
    local_visible: Vec<bool>,
    world_visible: Vec<bool>,
    layers: Vec<Layers>,
    tags: Vec<Vec<String>>,
    dirty: Vec<bool>,

    // --- Intrusive index hierarchy (zero per-node Vec allocations) ---
    parents: Vec<u32>,
    first_child: Vec<u32>,
    next_sibling: Vec<u32>,
    prev_sibling: Vec<u32>,

    // --- Node component attachments ---
    mesh_attachments: Vec<Option<MeshAttachment>>,
    cameras: Vec<Option<Camera>>,
    lights: Vec<Option<Light>>,

    // --- Dirty state & spatial acceleration ---
    any_dirty: bool,
    bfs_scratch: Vec<u32>,
    bvh_query_scratch: Vec<u32>,
    world_bvh: Bvh,
    bvh_dirty: bool,
    transforms_changed_since_cull: bool,
    clean_frames_since_dirty: u8,

    // --- Owned CPU asset pools & global world state ---
    /// Mesh geometry pool.
    pub meshes: ResourcePool<MeshData>,
    /// Master PBR materials pool.
    pub materials: ResourcePool<Material>,
    /// Lightweight material instances pool.
    pub material_instances: ResourcePool<MaterialInstance>,
    /// Texture asset descriptors pool.
    pub textures: ResourcePool<TextureAsset>,
    /// High-throughput dynamic instanced batches bypassing per-node hierarchy and BVH updates.
    pub instanced_batches: ResourcePool<DynamicInstancedBatch>,
    /// Currently active primary rendering camera node.
    pub active_camera: Option<NodeHandle>,
    /// Global sky, IBL, and fog configuration.
    pub environment: EnvironmentSettings,
    /// Global UE5-style post-processing volume settings.
    pub post_process: PostProcessSettings,
}

impl Default for World {
    fn default() -> Self {
        Self::new()
    }
}

impl World {
    /// Creates an empty [`World`] with default environment and post-process presets.
    pub fn new() -> Self {
        Self {
            generations: Vec::new(),
            alive: Vec::new(),
            free_list: Vec::new(),
            live_count: 0,
            names: Vec::new(),
            local_transforms: Vec::new(),
            world_matrices: Vec::new(),
            local_bounds: Vec::new(),
            world_bounds: Vec::new(),
            local_visible: Vec::new(),
            world_visible: Vec::new(),
            layers: Vec::new(),
            tags: Vec::new(),
            dirty: Vec::new(),
            parents: Vec::new(),
            first_child: Vec::new(),
            next_sibling: Vec::new(),
            prev_sibling: Vec::new(),
            mesh_attachments: Vec::new(),
            cameras: Vec::new(),
            lights: Vec::new(),
            any_dirty: false,
            bfs_scratch: Vec::new(),
            bvh_query_scratch: Vec::new(),
            world_bvh: Bvh::default(),
            bvh_dirty: true,
            transforms_changed_since_cull: false,
            clean_frames_since_dirty: 0,
            meshes: ResourcePool::new("Mesh"),
            materials: ResourcePool::new("Material"),
            material_instances: ResourcePool::new("MaterialInstance"),
            textures: ResourcePool::new("Texture"),
            instanced_batches: ResourcePool::new("InstancedBatch"),
            active_camera: None,
            environment: EnvironmentSettings::default(),
            post_process: PostProcessSettings::default(),
        }
    }

    // -------------------------------------------------------------------------
    // Asset convenience helpers
    // -------------------------------------------------------------------------

    /// Registers a CPU mesh asset and returns its handle.
    pub fn add_mesh(&mut self, mesh: MeshData) -> Result<MeshHandle> {
        self.meshes.allocate(mesh)
    }

    /// Registers a master material and returns its handle.
    pub fn add_material(&mut self, material: Material) -> Result<MaterialHandle> {
        self.materials.allocate(material)
    }

    /// Registers a lightweight material instance inheriting from a master material.
    pub fn add_material_instance(
        &mut self,
        instance: MaterialInstance,
    ) -> Result<MaterialInstanceHandle> {
        let _ = self.materials.try_get(instance.parent)?;
        self.material_instances.allocate(instance)
    }

    /// Registers a logical texture descriptor and returns its handle.
    pub fn add_texture(&mut self, texture: TextureAsset) -> Result<TextureHandle> {
        self.textures.allocate(texture)
    }

    /// Registers a bulk-updatable [`DynamicInstancedBatch`] validated against live mesh & material handles.
    pub fn add_instanced_batch(
        &mut self,
        batch: DynamicInstancedBatch,
    ) -> Result<InstancedBatchHandle> {
        let _ = self.meshes.try_get(batch.mesh)?;
        let _ = self.resolve_material(batch.material)?;
        self.instanced_batches.allocate(batch)
    }

    /// Returns a shared reference to a live [`DynamicInstancedBatch`].
    pub fn instanced_batch(&self, handle: InstancedBatchHandle) -> Result<&DynamicInstancedBatch> {
        self.instanced_batches.try_get(handle)
    }

    /// Returns a mutable reference to a live [`DynamicInstancedBatch`].
    pub fn instanced_batch_mut(
        &mut self,
        handle: InstancedBatchHandle,
    ) -> Result<&mut DynamicInstancedBatch> {
        self.instanced_batches.try_get_mut(handle)
    }

    /// Removes a [`DynamicInstancedBatch`] from the world.
    pub fn remove_instanced_batch(&mut self, handle: InstancedBatchHandle) -> bool {
        self.instanced_batches.free(handle).is_some()
    }

    /// Resolves the effective [`PbrSurface`] and parent [`Material`] for any [`MaterialRef`].
    pub fn resolve_material(&self, mat_ref: MaterialRef) -> Result<(&Material, PbrSurface)> {
        match mat_ref {
            MaterialRef::Master(handle) => {
                let mat = self.materials.try_get(handle)?;
                Ok((mat, mat.surface))
            }
            MaterialRef::Instance(inst_handle) => {
                let inst = self.material_instances.try_get(inst_handle)?;
                let parent = self.materials.try_get(inst.parent)?;
                Ok((parent, inst.resolve_surface(parent)))
            }
        }
    }

    // -------------------------------------------------------------------------
    // Node lifecycle (spawn / despawn)
    // -------------------------------------------------------------------------

    /// Number of currently live scene nodes.
    #[inline]
    pub const fn node_count(&self) -> usize {
        self.live_count
    }

    /// Returns `true` if `handle` refers to a currently live node.
    #[inline]
    pub fn contains_node(&self, handle: NodeHandle) -> bool {
        self.validate_slot(handle).is_some()
    }

    /// Spawns a new empty node at the origin.
    pub fn spawn_node(&mut self, name: impl Into<String>) -> Result<NodeHandle> {
        let name = name.into();
        if let Some(slot_u32) = self.free_list.pop() {
            let slot = slot_u32 as usize;
            let generation = *self.generations.get(slot).ok_or(HoloError::InvalidHandle {
                kind: "Node",
                index: slot_u32,
                generation: 0,
            })?;
            self.alive[slot] = true;
            self.names[slot] = name;
            self.local_transforms[slot] = Transform::IDENTITY;
            self.world_matrices[slot] = Mat4::IDENTITY;
            self.local_bounds[slot] = Aabb::EMPTY;
            self.world_bounds[slot] = Aabb::EMPTY;
            self.local_visible[slot] = true;
            self.world_visible[slot] = true;
            self.layers[slot] = Layers::DEFAULT;
            self.tags[slot].clear();
            self.dirty[slot] = true;
            self.parents[slot] = NONE;
            self.first_child[slot] = NONE;
            self.next_sibling[slot] = NONE;
            self.prev_sibling[slot] = NONE;
            self.mesh_attachments[slot] = None;
            self.cameras[slot] = None;
            self.lights[slot] = None;
            self.live_count += 1;
            self.any_dirty = true;
            self.bvh_dirty = true;
            return Ok(NodeHandle::from_raw(RawHandle::new(slot_u32, generation)));
        }

        if self.alive.len() >= MAX_ARENA_SLOTS {
            return Err(HoloError::CapacityExceeded {
                kind: "Node",
                max: MAX_ARENA_SLOTS,
            });
        }

        let slot_u32 = self.alive.len() as u32;
        let generation = 1_u32;
        self.generations.push(generation);
        self.alive.push(true);
        self.names.push(name);
        self.local_transforms.push(Transform::IDENTITY);
        self.world_matrices.push(Mat4::IDENTITY);
        self.local_bounds.push(Aabb::EMPTY);
        self.world_bounds.push(Aabb::EMPTY);
        self.local_visible.push(true);
        self.world_visible.push(true);
        self.layers.push(Layers::DEFAULT);
        self.tags.push(Vec::new());
        self.dirty.push(true);
        self.parents.push(NONE);
        self.first_child.push(NONE);
        self.next_sibling.push(NONE);
        self.prev_sibling.push(NONE);
        self.mesh_attachments.push(None);
        self.cameras.push(None);
        self.lights.push(None);

        self.live_count += 1;
        self.any_dirty = true;
        self.bvh_dirty = true;
        Ok(NodeHandle::from_raw(RawHandle::new(slot_u32, generation)))
    }

    /// Spawns a node with an attached mesh and material, automatically adopting the mesh's bounds.
    pub fn spawn_mesh(
        &mut self,
        name: impl Into<String>,
        mesh: MeshHandle,
        material: MaterialRef,
        transform: Transform,
    ) -> Result<NodeHandle> {
        let bounds = self.meshes.try_get(mesh)?.bounds;
        let _ = self.resolve_material(material)?;
        let node = self.spawn_node(name)?;
        let slot = node.index() as usize;
        self.local_transforms[slot] = transform;
        self.local_bounds[slot] = bounds;
        self.mesh_attachments[slot] = Some(MeshAttachment {
            mesh,
            material,
            cast_shadows: true,
            receive_shadows: true,
        });
        Ok(node)
    }

    /// Spawns a camera node and optionally sets it as [`Self::active_camera`] if none is active.
    pub fn spawn_camera(
        &mut self,
        name: impl Into<String>,
        camera: Camera,
        transform: Transform,
    ) -> Result<NodeHandle> {
        let node = self.spawn_node(name)?;
        let slot = node.index() as usize;
        self.local_transforms[slot] = transform;
        self.cameras[slot] = Some(camera);
        if self.active_camera.is_none() {
            self.active_camera = Some(node);
        }
        Ok(node)
    }

    /// Spawns a light node with the given transform.
    pub fn spawn_light(
        &mut self,
        name: impl Into<String>,
        light: Light,
        transform: Transform,
    ) -> Result<NodeHandle> {
        let node = self.spawn_node(name)?;
        let slot = node.index() as usize;
        self.local_transforms[slot] = transform;
        self.lights[slot] = Some(light);
        Ok(node)
    }

    /// Recursively despawns `handle` and its entire descendant subtree, bumping slot generations.
    pub fn despawn_node(&mut self, handle: NodeHandle) -> Result<usize> {
        let root_slot = self.try_slot(handle)?;
        self.unlink_from_parent(root_slot);

        let mut stack = vec![root_slot as u32];
        let mut removed_count = 0_usize;

        while let Some(slot_u32) = stack.pop() {
            let slot = slot_u32 as usize;
            if !self.alive.get(slot).copied().unwrap_or(false) {
                continue;
            }

            // Queue children before wiping links.
            let mut child = self.first_child[slot];
            while child != NONE {
                stack.push(child);
                child = self.next_sibling[child as usize];
            }

            if let Some(active) = self.active_camera
                && active.index() == slot_u32
                && active.generation() == self.generations[slot]
            {
                self.active_camera = None;
            }

            self.alive[slot] = false;
            let next_gen = self.generations[slot].wrapping_add(1);
            self.generations[slot] = if next_gen == 0 { 1 } else { next_gen };
            self.names[slot].clear();
            self.tags[slot].clear();
            self.mesh_attachments[slot] = None;
            self.cameras[slot] = None;
            self.lights[slot] = None;
            self.local_bounds[slot] = Aabb::EMPTY;
            self.world_bounds[slot] = Aabb::EMPTY;
            self.parents[slot] = NONE;
            self.first_child[slot] = NONE;
            self.next_sibling[slot] = NONE;
            self.prev_sibling[slot] = NONE;
            self.dirty[slot] = false;

            self.free_list.push(slot_u32);
            self.live_count = self.live_count.saturating_sub(1);
            removed_count += 1;
        }

        self.any_dirty = true;
        self.bvh_dirty = true;
        Ok(removed_count)
    }

    // -------------------------------------------------------------------------
    // Hierarchy management (cycle-safe)
    // -------------------------------------------------------------------------

    /// Attaches `child` under `new_parent` (or detaches to root when `new_parent` is `None`).
    ///
    /// Returns [`HoloError::CycleDetected`] if `new_parent` equals `child` or is a descendant of `child`.
    pub fn set_parent(&mut self, child: NodeHandle, new_parent: Option<NodeHandle>) -> Result<()> {
        let child_slot = self.try_slot(child)?;
        let parent_slot = match new_parent {
            Some(p) => Some(self.try_slot(p)?),
            None => None,
        };

        if let Some(p_slot) = parent_slot {
            // Walk up from proposed parent to ensure `child` is not an ancestor.
            let mut cursor = p_slot as u32;
            while cursor != NONE {
                if cursor as usize == child_slot {
                    return Err(HoloError::CycleDetected {
                        child: child.index(),
                        parent: p_slot as u32,
                    });
                }
                cursor = self.parents[cursor as usize];
            }

            if self.parents[child_slot] == p_slot as u32 {
                return Ok(());
            }
        } else if self.parents[child_slot] == NONE {
            return Ok(());
        }

        self.unlink_from_parent(child_slot);

        if let Some(p_slot) = parent_slot {
            let old_first = self.first_child[p_slot];
            self.parents[child_slot] = p_slot as u32;
            self.prev_sibling[child_slot] = NONE;
            self.next_sibling[child_slot] = old_first;
            if old_first != NONE {
                self.prev_sibling[old_first as usize] = child_slot as u32;
            }
            self.first_child[p_slot] = child_slot as u32;
        }

        self.dirty[child_slot] = true;
        self.any_dirty = true;
        self.bvh_dirty = true;
        Ok(())
    }

    /// Returns the parent handle of `node`, or `None` if it is a root node.
    pub fn parent(&self, node: NodeHandle) -> Result<Option<NodeHandle>> {
        let slot = self.try_slot(node)?;
        let p = self.parents[slot];
        Ok(self.slot_to_handle(p))
    }

    /// Returns a list of direct children of `node`.
    pub fn children(&self, node: NodeHandle) -> Result<Vec<NodeHandle>> {
        let slot = self.try_slot(node)?;
        let mut out = Vec::new();
        let mut cursor = self.first_child[slot];
        while cursor != NONE {
            if let Some(h) = self.slot_to_handle(cursor) {
                out.push(h);
            }
            cursor = self.next_sibling[cursor as usize];
        }
        Ok(out)
    }

    // -------------------------------------------------------------------------
    // Node property accessors & mutators
    // -------------------------------------------------------------------------

    /// Returns a node's name.
    pub fn name(&self, node: NodeHandle) -> Result<&str> {
        let slot = self.try_slot(node)?;
        Ok(&self.names[slot])
    }

    /// Updates a node's name.
    pub fn set_name(&mut self, node: NodeHandle, name: impl Into<String>) -> Result<()> {
        let slot = self.try_slot(node)?;
        self.names[slot] = name.into();
        Ok(())
    }

    /// Returns a node's local [`Transform`].
    pub fn transform(&self, node: NodeHandle) -> Result<Transform> {
        let slot = self.try_slot(node)?;
        Ok(self.local_transforms[slot])
    }

    /// Sets a node's local [`Transform`] and marks its subtree dirty for propagation.
    pub fn set_transform(&mut self, node: NodeHandle, transform: Transform) -> Result<()> {
        let slot = self.try_slot(node)?;
        self.local_transforms[slot] = transform;
        self.dirty[slot] = true;
        self.any_dirty = true;
        Ok(())
    }

    /// Mutates a node's local [`Transform`] in place and marks its subtree dirty.
    pub fn modify_transform<F>(&mut self, node: NodeHandle, f: F) -> Result<()>
    where
        F: FnOnce(&mut Transform),
    {
        let slot = self.try_slot(node)?;
        f(&mut self.local_transforms[slot]);
        self.dirty[slot] = true;
        self.any_dirty = true;
        Ok(())
    }

    /// Returns the last propagated world-space 4x4 matrix of `node`.
    ///
    /// Call [`Self::propagate_transforms`] after modifying transforms before reading world state.
    pub fn world_matrix(&self, node: NodeHandle) -> Result<Mat4> {
        let slot = self.try_slot(node)?;
        Ok(self.world_matrices[slot])
    }

    /// Returns the last propagated world-space [`Aabb`] of `node`.
    pub fn world_bounds(&self, node: NodeHandle) -> Result<Aabb> {
        let slot = self.try_slot(node)?;
        Ok(self.world_bounds[slot])
    }

    /// Sets an explicit local-space bounding box for `node` (useful for custom bounds or lights).
    pub fn set_local_bounds(&mut self, node: NodeHandle, bounds: Aabb) -> Result<()> {
        let slot = self.try_slot(node)?;
        self.local_bounds[slot] = bounds;
        self.dirty[slot] = true;
        self.any_dirty = true;
        Ok(())
    }

    /// Sets local visibility (`false` hides `node` and all of its descendants).
    pub fn set_visible(&mut self, node: NodeHandle, visible: bool) -> Result<()> {
        let slot = self.try_slot(node)?;
        if self.local_visible[slot] != visible {
            self.local_visible[slot] = visible;
            self.dirty[slot] = true;
            self.any_dirty = true;
            self.bvh_dirty = true;
        }
        Ok(())
    }

    /// Returns a node's local visibility flag.
    pub fn is_local_visible(&self, node: NodeHandle) -> Result<bool> {
        let slot = self.try_slot(node)?;
        Ok(self.local_visible[slot])
    }

    /// Returns a node's effective world visibility after hierarchy propagation.
    pub fn is_world_visible(&self, node: NodeHandle) -> Result<bool> {
        let slot = self.try_slot(node)?;
        Ok(self.world_visible[slot])
    }

    /// Sets the visibility/culling layer bitmask of `node`.
    pub fn set_layers(&mut self, node: NodeHandle, layers: Layers) -> Result<()> {
        let slot = self.try_slot(node)?;
        self.layers[slot] = layers;
        Ok(())
    }

    /// Returns the layer bitmask of `node`.
    pub fn layers(&self, node: NodeHandle) -> Result<Layers> {
        let slot = self.try_slot(node)?;
        Ok(self.layers[slot])
    }

    /// Adds a gameplay tag to `node` (no-op if already present).
    pub fn add_tag(&mut self, node: NodeHandle, tag: impl Into<String>) -> Result<()> {
        let slot = self.try_slot(node)?;
        let tag = tag.into();
        if !self.tags[slot].iter().any(|existing| existing == &tag) {
            self.tags[slot].push(tag);
        }
        Ok(())
    }

    /// Returns all tags attached to `node`.
    pub fn tags(&self, node: NodeHandle) -> Result<&[String]> {
        let slot = self.try_slot(node)?;
        Ok(&self.tags[slot])
    }

    /// Attaches or replaces a mesh+material on `node`, updating local bounds from the mesh.
    pub fn set_mesh_attachment(
        &mut self,
        node: NodeHandle,
        attachment: Option<MeshAttachment>,
    ) -> Result<()> {
        let slot = self.try_slot(node)?;
        if let Some(att) = attachment {
            let bounds = self.meshes.try_get(att.mesh)?.bounds;
            let _ = self.resolve_material(att.material)?;
            self.local_bounds[slot] = bounds;
            self.mesh_attachments[slot] = Some(att);
        } else {
            self.mesh_attachments[slot] = None;
            self.local_bounds[slot] = Aabb::EMPTY;
        }
        self.dirty[slot] = true;
        self.any_dirty = true;
        self.bvh_dirty = true;
        Ok(())
    }

    /// Returns a node's mesh attachment, if any.
    pub fn mesh_attachment(&self, node: NodeHandle) -> Result<Option<MeshAttachment>> {
        let slot = self.try_slot(node)?;
        Ok(self.mesh_attachments[slot])
    }

    /// Returns a shared reference to a node's [`Camera`], if attached.
    pub fn camera(&self, node: NodeHandle) -> Result<Option<&Camera>> {
        let slot = self.try_slot(node)?;
        Ok(self.cameras[slot].as_ref())
    }

    /// Returns a mutable reference to a node's [`Camera`], if attached.
    pub fn camera_mut(&mut self, node: NodeHandle) -> Result<Option<&mut Camera>> {
        let slot = self.try_slot(node)?;
        Ok(self.cameras[slot].as_mut())
    }

    /// Attaches or removes a [`Camera`] on `node`.
    pub fn set_camera(&mut self, node: NodeHandle, camera: Option<Camera>) -> Result<()> {
        let slot = self.try_slot(node)?;
        self.cameras[slot] = camera;
        Ok(())
    }

    /// Returns a shared reference to a node's [`Light`], if attached.
    pub fn light(&self, node: NodeHandle) -> Result<Option<&Light>> {
        let slot = self.try_slot(node)?;
        Ok(self.lights[slot].as_ref())
    }

    /// Returns a mutable reference to a node's [`Light`], if attached.
    pub fn light_mut(&mut self, node: NodeHandle) -> Result<Option<&mut Light>> {
        let slot = self.try_slot(node)?;
        Ok(self.lights[slot].as_mut())
    }

    /// Attaches or removes a [`Light`] on `node`.
    pub fn set_light(&mut self, node: NodeHandle, light: Option<Light>) -> Result<()> {
        let slot = self.try_slot(node)?;
        self.lights[slot] = light;
        Ok(())
    }

    // -------------------------------------------------------------------------
    // Queries & iteration
    // -------------------------------------------------------------------------

    /// Iterates over all live node handles in slot order.
    pub fn nodes(&self) -> impl Iterator<Item = NodeHandle> + '_ {
        self.alive
            .iter()
            .enumerate()
            .filter_map(|(idx, &is_alive)| {
                if is_alive {
                    Some(NodeHandle::from_raw(RawHandle::new(
                        idx as u32,
                        self.generations[idx],
                    )))
                } else {
                    None
                }
            })
    }

    /// Finds the first live node whose name matches `name`.
    pub fn find_by_name(&self, name: &str) -> Option<NodeHandle> {
        for (idx, &is_alive) in self.alive.iter().enumerate() {
            if is_alive && self.names[idx] == name {
                return Some(NodeHandle::from_raw(RawHandle::new(
                    idx as u32,
                    self.generations[idx],
                )));
            }
        }
        None
    }

    /// Finds all live nodes carrying `tag`.
    pub fn find_by_tag(&self, tag: &str) -> Vec<NodeHandle> {
        let mut results = Vec::new();
        for (idx, &is_alive) in self.alive.iter().enumerate() {
            if is_alive && self.tags[idx].iter().any(|t| t == tag) {
                results.push(NodeHandle::from_raw(RawHandle::new(
                    idx as u32,
                    self.generations[idx],
                )));
            }
        }
        results
    }

    /// Iterates over all live, world-visible lights with their propagated world matrices.
    pub fn visible_lights(&self) -> impl Iterator<Item = (NodeHandle, Mat4, &Light)> {
        self.alive
            .iter()
            .enumerate()
            .filter_map(|(idx, &is_alive)| {
                if !is_alive || !self.world_visible[idx] {
                    return None;
                }
                let light = self.lights[idx].as_ref()?;
                let handle =
                    NodeHandle::from_raw(RawHandle::new(idx as u32, self.generations[idx]));
                Some((handle, self.world_matrices[idx], light))
            })
    }

    /// Deep-clones `source` and its entire descendant hierarchy into a new root node.
    ///
    /// Cloned mesh attachments share the exact same [`MeshHandle`] and [`MaterialRef`]
    /// so repeated clones automatically collapse into GPU-instanced draw calls.
    pub fn clone_subtree(
        &mut self,
        source: NodeHandle,
        new_root_name: impl Into<String>,
    ) -> Result<NodeHandle> {
        let root_slot = self.try_slot(source)?;
        let root_name = new_root_name.into();

        // Snapshot source subtree indices in top-down order before mutating arena columns.
        let mut pairs: Vec<(usize, Option<usize>)> = Vec::new();
        pairs.push((root_slot, None));
        let mut cursor = 0_usize;
        while cursor < pairs.len() {
            let src_slot = pairs[cursor].0;
            let parent_out_idx = cursor;
            cursor += 1;

            // Collect children in sibling order so cloning preserves hierarchy order.
            let mut child = self.first_child[src_slot];
            let mut children_slots = Vec::new();
            while child != NONE {
                children_slots.push(child as usize);
                child = self.next_sibling[child as usize];
            }
            for c_slot in children_slots.into_iter().rev() {
                pairs.push((c_slot, Some(parent_out_idx)));
            }
        }

        let mut cloned_handles: Vec<NodeHandle> = Vec::with_capacity(pairs.len());
        for (idx, (src_slot, parent_out_idx)) in pairs.into_iter().enumerate() {
            let name = if idx == 0 {
                root_name.clone()
            } else {
                self.names[src_slot].clone()
            };
            let new_handle = self.spawn_node(name)?;
            let dst_slot = new_handle.index() as usize;

            self.local_transforms[dst_slot] = self.local_transforms[src_slot];
            self.local_bounds[dst_slot] = self.local_bounds[src_slot];
            self.local_visible[dst_slot] = self.local_visible[src_slot];
            self.layers[dst_slot] = self.layers[src_slot];
            let src_tags = self.tags[src_slot].clone();
            self.tags[dst_slot] = src_tags;
            self.mesh_attachments[dst_slot] = self.mesh_attachments[src_slot];
            self.cameras[dst_slot] = self.cameras[src_slot];
            self.lights[dst_slot] = self.lights[src_slot];

            if let Some(p_idx) = parent_out_idx
                && let Some(&parent_h) = cloned_handles.get(p_idx)
            {
                self.set_parent(new_handle, Some(parent_h))?;
            }
            cloned_handles.push(new_handle);
        }

        cloned_handles
            .first()
            .copied()
            .ok_or(HoloError::InvalidHandle {
                kind: "Node",
                index: source.index(),
                generation: source.generation(),
            })
    }

    /// Bulk-updates local transforms for a slice of `(handle, transform)` pairs, returning updated count.
    pub fn set_transforms_bulk(
        &mut self,
        handles: &[NodeHandle],
        transforms: &[Transform],
    ) -> usize {
        let mut updated = 0_usize;
        for (&handle, &transform) in handles.iter().zip(transforms.iter()) {
            if let Some(slot) = self.validate_slot(handle) {
                self.local_transforms[slot] = transform;
                self.dirty[slot] = true;
                updated += 1;
            }
        }
        if updated > 0 {
            self.any_dirty = true;
        }
        updated
    }

    /// Returns `true` when the spatial SAH-BVH has not yet been rebuilt after recent scene edits.
    #[inline]
    pub const fn is_bvh_dirty(&self) -> bool {
        self.bvh_dirty
    }

    // -------------------------------------------------------------------------
    // Hierarchy propagation, BVH acceleration, Frustum culling & Raycasting
    // -------------------------------------------------------------------------

    /// Propagates local transforms, visibility, and world bounds top-down iteratively.
    ///
    /// Returns the number of nodes whose world state was recomputed (`0` if already clean).
    pub fn propagate_transforms(&mut self) -> usize {
        if !self.any_dirty {
            return 0;
        }

        self.bfs_scratch.clear();
        let mut updated = 0_usize;

        // Fast linear pass over root nodes: leaf roots update directly in-place without BFS queue overhead.
        for (idx, &is_alive) in self.alive.iter().enumerate() {
            if !is_alive || self.parents[idx] != NONE {
                continue;
            }
            let has_children = self.first_child[idx] != NONE;
            if has_children {
                self.bfs_scratch.push(idx as u32);
            } else if self.dirty[idx] {
                let local_mat = self.local_transforms[idx].to_matrix();
                self.world_matrices[idx] = local_mat;
                self.world_visible[idx] = self.local_visible[idx];
                let lb = self.local_bounds[idx];
                self.world_bounds[idx] = if lb.is_valid() {
                    lb.transform_matrix(local_mat)
                } else {
                    Aabb::EMPTY
                };
                self.dirty[idx] = false;
                updated += 1;
            }
        }

        let mut head = 0_usize;
        while head < self.bfs_scratch.len() {
            let slot = self.bfs_scratch[head] as usize;
            head += 1;

            let is_dirty = self.dirty[slot];
            if is_dirty {
                let local_mat = self.local_transforms[slot].to_matrix();
                let parent = self.parents[slot];
                if parent == NONE {
                    self.world_matrices[slot] = local_mat;
                    self.world_visible[slot] = self.local_visible[slot];
                } else {
                    let p = parent as usize;
                    self.world_matrices[slot] = self.world_matrices[p] * local_mat;
                    self.world_visible[slot] = self.world_visible[p] && self.local_visible[slot];
                }

                let lb = self.local_bounds[slot];
                self.world_bounds[slot] = if lb.is_valid() {
                    lb.transform_matrix(self.world_matrices[slot])
                } else {
                    Aabb::EMPTY
                };
                self.dirty[slot] = false;
                updated += 1;
            }

            let mut child = self.first_child[slot];
            while child != NONE {
                let c = child as usize;
                if is_dirty {
                    self.dirty[c] = true;
                }
                self.bfs_scratch.push(child);
                child = self.next_sibling[c];
            }
        }

        self.any_dirty = false;
        if updated > 0 {
            self.bvh_dirty = true;
            self.transforms_changed_since_cull = true;
            self.clean_frames_since_dirty = 0;
        }
        updated
    }

    /// Rebuilds the world-space SAH-BVH over all live visible nodes with valid world bounds.
    pub fn ensure_bvh(&mut self) {
        if self.any_dirty {
            self.propagate_transforms();
        }
        if !self.bvh_dirty {
            return;
        }

        let mut items = Vec::with_capacity(self.live_count);
        for (idx, &is_alive) in self.alive.iter().enumerate() {
            if is_alive && self.world_visible[idx] && self.world_bounds[idx].is_valid() {
                items.push(BvhItem {
                    id: idx as u32,
                    bounds: self.world_bounds[idx],
                });
            }
        }
        self.world_bvh = Bvh::build(&items);
        self.bvh_dirty = false;
    }

    /// Collects all visible renderable nodes intersecting `frustum` and matching `layer_mask`.
    ///
    /// Uses the cached SAH-BVH for static scenes and falls back to an allocation-free linear SoA
    /// frustum scan on dynamic frames so rapidly animated transforms never pay a per-frame BVH rebuild.
    pub fn cull_frustum(
        &mut self,
        frustum: &Frustum,
        layer_mask: Layers,
        out: &mut Vec<NodeHandle>,
    ) {
        if self.any_dirty {
            self.propagate_transforms();
        }

        if self.transforms_changed_since_cull {
            self.transforms_changed_since_cull = false;
            self.clean_frames_since_dirty = 0;
        } else {
            self.clean_frames_since_dirty = self.clean_frames_since_dirty.saturating_add(1);
        }

        // Lazily build BVH for large static scenes once transforms settle for 3+ clean frames.
        if self.bvh_dirty && self.live_count >= 512 && self.clean_frames_since_dirty >= 3 {
            self.ensure_bvh();
        }

        out.clear();

        if !self.bvh_dirty && !self.world_bvh.is_empty() {
            let mut raw_ids = core::mem::take(&mut self.bvh_query_scratch);
            raw_ids.clear();
            self.world_bvh.query_frustum(frustum, &mut raw_ids);
            for &slot_u32 in &raw_ids {
                let slot = slot_u32 as usize;
                if self.alive.get(slot).copied().unwrap_or(false)
                    && self.world_visible[slot]
                    && self.mesh_attachments[slot].is_some()
                    && self.layers[slot].intersects(layer_mask)
                {
                    out.push(NodeHandle::from_raw(RawHandle::new(
                        slot_u32,
                        self.generations[slot],
                    )));
                }
            }
            self.bvh_query_scratch = raw_ids;
        } else {
            for (slot, &is_alive) in self.alive.iter().enumerate() {
                if is_alive
                    && self.world_visible[slot]
                    && self.mesh_attachments[slot].is_some()
                    && self.layers[slot].intersects(layer_mask)
                    && frustum.intersects_aabb(&self.world_bounds[slot])
                {
                    out.push(NodeHandle::from_raw(RawHandle::new(
                        slot as u32,
                        self.generations[slot],
                    )));
                }
            }
        }
    }

    /// Performs frustum culling against [`Self::active_camera`].
    pub fn cull_active_camera(&mut self, out: &mut Vec<NodeHandle>) -> Result<()> {
        self.propagate_transforms();
        let cam_node = self.active_camera.ok_or_else(|| HoloError::NotFound {
            kind: "ActiveCamera",
            name: "world.active_camera".to_owned(),
        })?;
        let cam_slot = self.try_slot(cam_node)?;
        let camera = self.cameras[cam_slot].ok_or_else(|| HoloError::NotFound {
            kind: "CameraComponent",
            name: self.names[cam_slot].clone(),
        })?;
        let frustum = camera.frustum(self.world_matrices[cam_slot]);
        self.cull_frustum(&frustum, camera.layers, out);
        Ok(())
    }

    /// Casts a world-space [`Ray`] through the BVH and returns the closest visible node hit matching `layer_mask`.
    pub fn raycast(&mut self, ray: &Ray, max_t: f32, layer_mask: Layers) -> Option<WorldRayHit> {
        self.ensure_bvh();
        let hit = self
            .world_bvh
            .raycast_closest(ray, max_t, |slot_u32, bounds, best_t| {
                let slot = slot_u32 as usize;
                if !self.alive.get(slot).copied().unwrap_or(false)
                    || !self.world_visible[slot]
                    || !self.layers[slot].intersects(layer_mask)
                {
                    return None;
                }
                ray.intersect_aabb(bounds, 0.0, best_t)
            })?;

        let slot = hit.id as usize;
        let generation = *self.generations.get(slot)?;
        Some(WorldRayHit {
            node: NodeHandle::from_raw(RawHandle::new(hit.id, generation)),
            distance: hit.t,
        })
    }

    // -------------------------------------------------------------------------
    // Internal helpers
    // -------------------------------------------------------------------------

    #[inline]
    fn validate_slot(&self, handle: NodeHandle) -> Option<usize> {
        if !handle.is_valid() {
            return None;
        }
        let slot = handle.index() as usize;
        let is_alive = *self.alive.get(slot)?;
        let generation = *self.generations.get(slot)?;
        if is_alive && generation == handle.generation() {
            Some(slot)
        } else {
            None
        }
    }

    #[inline]
    fn try_slot(&self, handle: NodeHandle) -> Result<usize> {
        self.validate_slot(handle).ok_or(HoloError::InvalidHandle {
            kind: "Node",
            index: handle.index(),
            generation: handle.generation(),
        })
    }

    #[inline]
    fn slot_to_handle(&self, slot_u32: u32) -> Option<NodeHandle> {
        if slot_u32 == NONE {
            return None;
        }
        let slot = slot_u32 as usize;
        if *self.alive.get(slot)? {
            Some(NodeHandle::from_raw(RawHandle::new(
                slot_u32,
                *self.generations.get(slot)?,
            )))
        } else {
            None
        }
    }

    fn unlink_from_parent(&mut self, slot: usize) {
        let parent = self.parents[slot];
        if parent == NONE {
            return;
        }
        let prev = self.prev_sibling[slot];
        let next = self.next_sibling[slot];

        if prev == NONE {
            self.first_child[parent as usize] = next;
        } else {
            self.next_sibling[prev as usize] = next;
        }
        if next != NONE {
            self.prev_sibling[next as usize] = prev;
        }

        self.parents[slot] = NONE;
        self.prev_sibling[slot] = NONE;
        self.next_sibling[slot] = NONE;
    }
}
