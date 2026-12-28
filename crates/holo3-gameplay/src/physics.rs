//! Lightweight built-in collision/raycast engine + kinematic `CharacterController`,
//! with optional `rapier3d` rigid-body dynamics integration behind the `rapier` feature flag.

use holo3_core::{Aabb, BoundingSphere, Bvh, BvhItem, Ray, Vec3};
use serde::{Deserialize, Serialize};

/// Collision shape primitive for static world geometry and triggers.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum ColliderShape {
    /// Axis-aligned box defined by center and half-extents.
    Aabb(Aabb),
    /// Sphere defined by center and radius.
    Sphere(BoundingSphere),
}

impl ColliderShape {
    /// Tight bounding box enclosing this shape.
    pub fn bounds(&self) -> Aabb {
        match *self {
            Self::Aabb(aabb) => aabb,
            Self::Sphere(sphere) => {
                Aabb::from_center_half_extents(sphere.center, Vec3::splat(sphere.radius))
            }
        }
    }

    /// Exact ray intersection returning closest distance `t >= 0` within `[0, max_t]`.
    pub fn raycast(&self, ray: &Ray, max_t: f32) -> Option<f32> {
        match *self {
            Self::Aabb(aabb) => ray.intersect_aabb(&aabb, 0.0, max_t),
            Self::Sphere(sphere) => ray.intersect_sphere(&sphere, max_t),
        }
    }
}

/// Static physics collider entry stored inside [`PhysicsWorld`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct StaticCollider {
    /// Caller-supplied user tag or node index.
    pub tag: u32,
    /// World-space shape geometry.
    pub shape: ColliderShape,
    /// When `true`, fires overlap/pickup triggers without physically blocking characters.
    pub is_trigger: bool,
}

/// Result of a [`PhysicsWorld::raycast`] query.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PhysicsRayHit {
    /// Collider index in [`PhysicsWorld`].
    pub collider_index: usize,
    /// Caller tag attached to the hit collider.
    pub tag: u32,
    /// Hit distance along the ray.
    pub distance: f32,
    /// World-space hit position.
    pub point: Vec3,
}

/// Lightweight BVH-accelerated collision world for fast web games (zero heavy physics overhead).
#[derive(Debug, Clone, Default)]
pub struct PhysicsWorld {
    colliders: Vec<StaticCollider>,
    bvh: Bvh,
    bvh_dirty: bool,
}

impl PhysicsWorld {
    /// Creates an empty collision world.
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds a solid or trigger static collider and returns its index.
    pub fn add_collider(&mut self, collider: StaticCollider) -> usize {
        let idx = self.colliders.len();
        self.colliders.push(collider);
        self.bvh_dirty = true;
        idx
    }

    /// Convenience helper to add a solid axis-aligned box collider.
    pub fn add_box(&mut self, tag: u32, center: Vec3, half_extents: Vec3) -> usize {
        self.add_collider(StaticCollider {
            tag,
            shape: ColliderShape::Aabb(Aabb::from_center_half_extents(center, half_extents)),
            is_trigger: false,
        })
    }

    /// Convenience helper to add a collectible / sensor trigger sphere.
    pub fn add_trigger_sphere(&mut self, tag: u32, center: Vec3, radius: f32) -> usize {
        self.add_collider(StaticCollider {
            tag,
            shape: ColliderShape::Sphere(BoundingSphere::new(center, radius)),
            is_trigger: true,
        })
    }

    /// Rebuilds the internal BVH broadphase if colliders were added.
    pub fn rebuild_bvh(&mut self) {
        if !self.bvh_dirty {
            return;
        }
        let items: Vec<BvhItem> = self
            .colliders
            .iter()
            .enumerate()
            .map(|(i, c)| BvhItem {
                id: i as u32,
                bounds: c.shape.bounds(),
            })
            .collect();
        self.bvh = Bvh::build(&items);
        self.bvh_dirty = false;
    }

    /// Casts a ray against all solid (non-trigger) colliders via the BVH.
    pub fn raycast(&mut self, ray: &Ray, max_t: f32) -> Option<PhysicsRayHit> {
        self.rebuild_bvh();
        let hit = self
            .bvh
            .raycast_closest(ray, max_t, |id, _bounds, best_t| {
                let col = self.colliders.get(id as usize)?;
                if col.is_trigger {
                    return None;
                }
                col.shape.raycast(ray, best_t)
            })?;
        let col = self.colliders.get(hit.id as usize)?;
        Some(PhysicsRayHit {
            collider_index: hit.id as usize,
            tag: col.tag,
            distance: hit.t,
            point: ray.at(hit.t),
        })
    }

    /// Returns tags of all trigger colliders overlapping a sphere centered at `pos` with `radius`.
    pub fn query_triggers(&mut self, pos: Vec3, radius: f32) -> Vec<u32> {
        self.rebuild_bvh();
        let sphere = BoundingSphere::new(pos, radius);
        let mut candidates = Vec::new();
        self.bvh.query_sphere(&sphere, &mut candidates);
        let mut tags = Vec::new();
        for id in candidates {
            if let Some(col) = self.colliders.get(id as usize)
                && col.is_trigger
            {
                let overlaps = match col.shape {
                    ColliderShape::Aabb(aabb) => sphere.intersects_aabb(&aabb),
                    ColliderShape::Sphere(s) => sphere.intersects_sphere(&s),
                };
                if overlaps {
                    tags.push(col.tag);
                }
            }
        }
        tags
    }

    /// Returns all solid colliders overlapping `aabb`.
    fn query_solid_aabbs(&mut self, aabb: &Aabb) -> Vec<Aabb> {
        self.rebuild_bvh();
        let mut ids = Vec::new();
        self.bvh.query_aabb(aabb, &mut ids);
        let mut out = Vec::with_capacity(ids.len());
        for id in ids {
            if let Some(col) = self.colliders.get(id as usize)
                && !col.is_trigger
            {
                out.push(col.shape.bounds());
            }
        }
        out
    }
}

/// Kinematic game-ready Character Controller with gravity, jumping, coyote time,
/// step-up climbing, and smooth wall sliding against [`PhysicsWorld`] geometry.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct CharacterController {
    /// World-space feet position `(x, y, z)`.
    pub position: Vec3,
    /// Current linear velocity in `m/s`.
    pub velocity: Vec3,
    /// Character horizontal collision radius in meters.
    pub radius: f32,
    /// Total character height in meters.
    pub height: f32,
    /// Downward gravity acceleration (default `-18.0 m/s²` for crisp game feel).
    pub gravity: f32,
    /// Upward jump impulse velocity (`m/s`).
    pub jump_speed: f32,
    /// Maximum obstacle step-up height in meters.
    pub step_height: f32,
    /// True when standing on solid ground.
    pub grounded: bool,
    /// Grace window allowing jumps right after walking off a ledge (seconds).
    pub coyote_timer: f32,
}

impl Default for CharacterController {
    fn default() -> Self {
        Self {
            position: Vec3::ZERO,
            velocity: Vec3::ZERO,
            radius: 0.4,
            height: 1.8,
            gravity: -18.0,
            jump_speed: 7.5,
            step_height: 0.45,
            grounded: false,
            coyote_timer: 0.0,
        }
    }
}

impl CharacterController {
    /// Returns the world-space AABB enclosing this character capsule.
    pub fn bounds(&self) -> Aabb {
        let min = Vec3::new(
            self.position.x - self.radius,
            self.position.y,
            self.position.z - self.radius,
        );
        let max = Vec3::new(
            self.position.x + self.radius,
            self.position.y + self.height,
            self.position.z + self.radius,
        );
        Aabb { min, max }
    }

    /// Advances character physics by `dt` seconds given desired horizontal velocity `(vx, vz)` and `jump_requested`.
    pub fn step(
        &mut self,
        world: &mut PhysicsWorld,
        desired_horizontal_vel: Vec3,
        jump_requested: bool,
        dt: f32,
    ) {
        let dt = dt.clamp(0.0, 0.05);

        if self.grounded {
            self.coyote_timer = 0.12;
        } else {
            self.coyote_timer = (self.coyote_timer - dt).max(0.0);
        }

        // Smooth responsive horizontal acceleration
        let accel = if self.grounded { 14.0 } else { 5.0 };
        let blend = (accel * dt).clamp(0.0, 1.0);
        self.velocity.x += (desired_horizontal_vel.x - self.velocity.x) * blend;
        self.velocity.z += (desired_horizontal_vel.z - self.velocity.z) * blend;

        if jump_requested && self.coyote_timer > 0.0 {
            self.velocity.y = self.jump_speed;
            self.grounded = false;
            self.coyote_timer = 0.0;
        }

        // Apply gravity
        self.velocity.y += self.gravity * dt;

        // 1. Move horizontally along X, then Z, resolving collisions with step-up support
        self.move_axis_horizontal(world, 0, self.velocity.x * dt);
        self.move_axis_horizontal(world, 2, self.velocity.z * dt);

        // 2. Move vertically along Y and detect ground/ceiling
        self.grounded = false;
        self.position.y += self.velocity.y * dt;
        let query = self.bounds();
        let solids = world.query_solid_aabbs(&query);
        for solid in solids {
            let cur = self.bounds();
            if cur.intersects_aabb(&solid) {
                if self.velocity.y <= 0.0 {
                    self.position.y = solid.max.y;
                    self.velocity.y = 0.0;
                    self.grounded = true;
                } else {
                    self.position.y = solid.min.y - self.height;
                    self.velocity.y = 0.0;
                }
            }
        }
    }

    fn move_axis_horizontal(&mut self, world: &mut PhysicsWorld, axis: usize, delta: f32) {
        if delta.abs() <= 1e-7 {
            return;
        }
        let mut pos = self.position.to_array();
        pos[axis] += delta;
        self.position = Vec3::from_array(pos);

        let cur = self.bounds();
        let solids = world.query_solid_aabbs(&cur);
        for solid in solids {
            let b = self.bounds();
            if !b.intersects_aabb(&solid) {
                continue;
            }
            // Attempt automatic stair step-up when grounded and obstacle top is within `step_height`.
            let step_delta = solid.max.y - self.position.y;
            if self.grounded && step_delta > 0.0 && step_delta <= self.step_height {
                self.position.y = solid.max.y;
                continue;
            }
            let s_min = solid.min.to_array();
            let s_max = solid.max.to_array();
            let mut p = self.position.to_array();
            if delta > 0.0 {
                p[axis] = s_min[axis] - self.radius - 1e-4;
            } else {
                p[axis] = s_max[axis] + self.radius + 1e-4;
            }
            self.position = Vec3::from_array(p);
            let mut v = self.velocity.to_array();
            v[axis] = 0.0;
            self.velocity = Vec3::from_array(v);
        }
    }
}

/// Optional full rigid-body physics bridge backed by `rapier3d` (enabled via `features = ["rapier"]`).
#[cfg(feature = "rapier")]
pub mod rapier_bridge {
    use holo3_core::{Quat, Transform, Vec3};
    use holo3_world::{NodeHandle, World};
    use rapier3d::prelude::*;

    /// Rigid-body dynamics simulation synchronized with [`holo3_world::World`] scene nodes.
    pub struct RapierPhysicsWorld {
        gravity: Vector<Real>,
        integration_parameters: IntegrationParameters,
        pipeline: PhysicsPipeline,
        island_manager: IslandManager,
        broad_phase: DefaultBroadPhase,
        narrow_phase: NarrowPhase,
        impulse_joint_set: ImpulseJointSet,
        multibody_joint_set: MultibodyJointSet,
        ccd_solver: CCDSolver,
        rigid_body_set: RigidBodySet,
        collider_set: ColliderSet,
        bindings: Vec<(RigidBodyHandle, NodeHandle)>,
    }

    impl Default for RapierPhysicsWorld {
        fn default() -> Self {
            Self::new(Vec3::new(0.0, -9.81, 0.0))
        }
    }

    impl RapierPhysicsWorld {
        /// Creates a new Rapier3D physics world with the given gravity vector.
        pub fn new(gravity: Vec3) -> Self {
            Self {
                gravity: vector![gravity.x, gravity.y, gravity.z],
                integration_parameters: IntegrationParameters::default(),
                pipeline: PhysicsPipeline::new(),
                island_manager: IslandManager::new(),
                broad_phase: DefaultBroadPhase::new(),
                narrow_phase: NarrowPhase::new(),
                impulse_joint_set: ImpulseJointSet::new(),
                multibody_joint_set: MultibodyJointSet::new(),
                ccd_solver: CCDSolver::new(),
                rigid_body_set: RigidBodySet::new(),
                collider_set: ColliderSet::new(),
                bindings: Vec::new(),
            }
        }

        /// Adds a static box floor/wall collider.
        pub fn add_static_box(&mut self, center: Vec3, half_extents: Vec3) -> ColliderHandle {
            let collider = ColliderBuilder::cuboid(half_extents.x, half_extents.y, half_extents.z)
                .translation(vector![center.x, center.y, center.z])
                .build();
            self.collider_set.insert(collider)
        }

        /// Adds a dynamic box rigid body linked to a `holo3-world` [`NodeHandle`].
        pub fn add_dynamic_box(
            &mut self,
            node: NodeHandle,
            position: Vec3,
            half_extents: Vec3,
            restitution: f32,
        ) -> RigidBodyHandle {
            let rb = RigidBodyBuilder::dynamic()
                .translation(vector![position.x, position.y, position.z])
                .build();
            let handle = self.rigid_body_set.insert(rb);
            let col = ColliderBuilder::cuboid(half_extents.x, half_extents.y, half_extents.z)
                .restitution(restitution)
                .build();
            self.collider_set
                .insert_with_parent(col, handle, &mut self.rigid_body_set);
            self.bindings.push((handle, node));
            handle
        }

        /// Steps the rigid-body simulation by `dt` seconds and writes updated transforms back to `world`.
        pub fn step(&mut self, world: &mut World, dt: f32) {
            self.integration_parameters.dt = dt.clamp(1.0 / 240.0, 0.05);
            self.pipeline.step(
                &self.gravity,
                &self.integration_parameters,
                &mut self.island_manager,
                &mut self.broad_phase,
                &mut self.narrow_phase,
                &mut self.rigid_body_set,
                &mut self.collider_set,
                &mut self.impulse_joint_set,
                &mut self.multibody_joint_set,
                &mut self.ccd_solver,
                None,
                &(),
                &(),
            );

            for &(rb_handle, node) in &self.bindings {
                if let Some(body) = self.rigid_body_set.get(rb_handle) {
                    let t = body.translation();
                    let r = body.rotation();
                    let q = Quat::from_xyzw(r.i, r.j, r.k, r.w);
                    let scale = world
                        .transform(node)
                        .map_or(Vec3::ONE, |existing| existing.scale);
                    let _ = world.set_transform(
                        node,
                        Transform::from_trs(Vec3::new(t.x, t.y, t.z), q, scale),
                    );
                }
            }
        }
    }
}
