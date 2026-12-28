//! Core foundational primitives for the **3Holo** 3D engine.
//!
//! `holo3-core` has zero GPU or OS windowing dependencies and provides:
//! - SIMD-accelerated math (`glam`), [`Transform`], [`Ray`], [`Aabb`], [`BoundingSphere`],
//!   [`Frustum`], and a cache-friendly SAH-binned [`Bvh`].
//! - ABA-safe generational [`Arena`], [`Handle<T>`], [`RawHandle`], and tracked [`ResourcePool`].
//! - Deterministic [`FixedTimestep`] accumulator, [`Time`], and double-buffered [`EventQueue`].
//! - UE5-grade physical lighting and camera units ([`Lux`], [`Lumens`], [`Candela`], [`Kelvin`], [`Ev100`]).
//! - Structured, panic-free error handling via [`HoloError`].

pub mod arena;
pub mod error;
pub mod events;
pub mod math;
pub mod pool;
pub mod time;
pub mod units;

pub use arena::{Arena, Handle, MAX_ARENA_SLOTS, RawHandle};
pub use error::{HoloError, Result};
pub use events::EventQueue;
pub use math::{
    Aabb, Affine3A, BoundingSphere, Bvh, BvhItem, BvhRayHit, EulerRot, Frustum, Mat3, Mat4, Plane,
    Quat, Ray, Transform, TriangleHit, UVec2, UVec3, Vec2, Vec3, Vec4,
};
pub use pool::{ResourcePool, ResourceStats};
pub use time::{FixedTimestep, Time};
pub use units::{Candela, Ev100, Kelvin, Lumens, Lux};

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use core::f32::consts::FRAC_PI_2;

    use super::*;

    #[test]
    fn arena_prevents_aba_and_reuses_slots() {
        let mut arena: Arena<String> = Arena::new();
        let h1 = arena.insert("alpha".to_owned()).unwrap();
        let h2 = arena.insert("beta".to_owned()).unwrap();
        assert_eq!(arena.len(), 2);
        assert_eq!(arena.get(h1).map(String::as_str), Some("alpha"));

        let removed = arena.remove(h1);
        assert_eq!(removed.as_deref(), Some("alpha"));
        assert!(!arena.contains(h1));
        assert!(arena.get(h1).is_none());

        // Re-inserting should recycle slot 0 with an incremented generation.
        let h3 = arena.insert("gamma".to_owned()).unwrap();
        assert_eq!(h3.index(), h1.index());
        assert_ne!(h3.generation(), h1.generation());
        assert!(arena.get(h1).is_none());
        assert_eq!(arena.get(h3).map(String::as_str), Some("gamma"));
        assert_eq!(arena.get(h2).map(String::as_str), Some("beta"));

        // Packed u64 round-trip for JS/WASM transport.
        let packed = h3.to_u64();
        let unpacked: Handle<String> = Handle::from_u64(packed);
        assert_eq!(unpacked, h3);

        // Disjoint mutable access succeeds for distinct handles and rejects aliasing.
        let (a, b) = arena.get_disjoint_mut(h2, h3).unwrap();
        a.push('!');
        b.push('?');
        assert!(arena.get_disjoint_mut(h2, h2).is_none());
        assert_eq!(arena.get(h2).map(String::as_str), Some("beta!"));
        assert_eq!(arena.get(h3).map(String::as_str), Some("gamma?"));
    }

    #[test]
    fn resource_pool_tracks_exact_lifetime_stats() {
        let mut pool: ResourcePool<u32> = ResourcePool::new("Buffer");
        let a = pool.allocate(10).unwrap();
        let b = pool.allocate(20).unwrap();
        let c = pool.allocate(30).unwrap();
        assert_eq!(pool.stats().live, 3);
        assert_eq!(pool.stats().peak, 3);
        assert_eq!(pool.stats().total_allocated, 3);

        assert_eq!(pool.free(b), Some(20));
        assert_eq!(pool.free(b), None);
        assert!(matches!(
            pool.try_get(b),
            Err(HoloError::InvalidHandle { kind: "Buffer", .. })
        ));

        pool.clear();
        assert_eq!(pool.stats().live, 0);
        assert_eq!(pool.stats().peak, 3);
        assert_eq!(pool.stats().total_allocated, 3);
        assert_eq!(pool.stats().total_freed, 3);
        assert!(!pool.contains(a));
        assert!(!pool.contains(c));
    }

    #[test]
    fn fixed_timestep_prevents_spiral_of_death_and_computes_alpha() {
        let mut fixed = FixedTimestep::from_hz(60.0)
            .unwrap()
            .with_max_frame_delta(0.1)
            .unwrap()
            .with_max_steps_per_frame(4)
            .unwrap();

        // Simulate 1.5 fixed frames (25ms): should execute 1 step with alpha ≈ 0.5.
        fixed.accumulate(0.025);
        let mut count = 0;
        while fixed.consume_step() {
            count += 1;
        }
        assert_eq!(count, 1);
        assert!((fixed.alpha() - 0.5).abs() < 0.02);

        // Huge lag spike (5.0s) must clamp and never exceed max_steps_per_frame.
        fixed.accumulate(5.0);
        let mut spike_steps = 0;
        while fixed.consume_step() {
            spike_steps += 1;
        }
        assert_eq!(spike_steps, 4);
        assert_eq!(fixed.total_steps(), 5);
    }

    #[test]
    fn event_queue_double_buffers_cleanly() {
        let mut events: EventQueue<u32> = EventQueue::with_capacity(8);
        events.send(1);
        events.send(2);
        assert_eq!(events.read().copied().collect::<Vec<_>>(), vec![1, 2]);

        events.swap_buffers();
        events.send(3);
        assert_eq!(events.read().copied().collect::<Vec<_>>(), vec![1, 2, 3]);

        events.swap_buffers();
        assert_eq!(events.read().copied().collect::<Vec<_>>(), vec![3]);

        events.swap_buffers();
        assert!(events.is_empty());
    }

    #[test]
    fn physical_units_match_photometric_reference_values() {
        // Sunny 16 rule: f/16, 1/125s, ISO 100 -> EV100 ≈ 14.966
        let ev = Ev100::from_camera(16.0, 1.0 / 125.0, 100.0);
        assert!((ev.0 - 14.966).abs() < 0.02);
        assert!(ev.to_exposure_scale() > 0.0 && ev.to_exposure_scale() < 1e-4);

        // Warm tungsten (2700K) has stronger red than blue; cool sky (10000K) has stronger blue than red.
        let warm = Kelvin::TUNGSTEN.to_linear_rgb();
        let cool = Kelvin::COOL_SKY.to_linear_rgb();
        let neutral = Kelvin::DAYLIGHT_D65.to_linear_rgb();
        assert!(warm.x > warm.z);
        assert!(cool.z > cool.x);
        assert!((neutral.x - 1.0).abs() < 0.05 && (neutral.y - 1.0).abs() < 0.05);

        let cd = Lumens(4.0 * core::f32::consts::PI).to_candela_isotropic();
        assert!((cd.value() - 1.0).abs() < 1e-5);
    }

    #[test]
    fn transform_looking_at_and_matrix_roundtrip() {
        let t = Transform::from_xyz(0.0, 2.0, 5.0).looking_at(Vec3::ZERO, Vec3::Y);
        let expected_dir = (Vec3::ZERO - t.position).normalize();
        assert!((t.forward() - expected_dir).length() < 1e-5);

        // Degenerate look-at (straight down along Y) must never produce NaN.
        let straight_down = Transform::from_xyz(0.0, 10.0, 0.0).looking_at(Vec3::ZERO, Vec3::Y);
        assert!(straight_down.rotation.is_finite());
        assert!((straight_down.forward() - Vec3::NEG_Y).length() < 1e-5);

        let trs = Transform::from_trs(
            Vec3::new(3.0, -2.0, 7.0),
            Quat::from_rotation_y(FRAC_PI_2),
            Vec3::new(2.0, 3.0, 4.0),
        );
        let mat = trs.to_matrix();
        let recovered = Transform::from_matrix(mat).unwrap();
        assert!((recovered.position - trs.position).length() < 1e-5);
        assert!((recovered.scale - trs.scale).length() < 1e-5);
        assert!(recovered.rotation.abs_diff_eq(trs.rotation, 1e-4));
    }

    #[test]
    fn ray_intersections_and_frustum_culling() {
        let aabb = Aabb::from_center_half_extents(Vec3::new(0.0, 0.0, -5.0), Vec3::ONE);
        let ray = Ray::new(Vec3::ZERO, Vec3::NEG_Z);
        let hit_t = ray.intersect_aabb(&aabb, 0.0, 100.0).unwrap();
        assert!((hit_t - 4.0).abs() < 1e-5);

        // Triangle hit test.
        let tri = ray
            .intersect_triangle(
                Vec3::new(-1.0, -1.0, -3.0),
                Vec3::new(1.0, -1.0, -3.0),
                Vec3::new(0.0, 1.0, -3.0),
                100.0,
                true,
            )
            .unwrap();
        assert!((tri.t - 3.0).abs() < 1e-5);

        // Standard WebGPU right-handed perspective frustum [0, 1] Z.
        let proj = math::proj::perspective(FRAC_PI_2, 16.0 / 9.0, 0.1, 100.0);
        let view = math::view::look_at_mat4(Vec3::ZERO, Vec3::NEG_Z, Vec3::Y);
        let frustum = Frustum::from_view_projection(proj * view);
        assert!(frustum.intersects_aabb(&aabb));

        let behind = Aabb::from_center_half_extents(Vec3::new(0.0, 0.0, 5.0), Vec3::ONE);
        assert!(!frustum.intersects_aabb(&behind));

        // Infinite Reverse-Z frustum must work cleanly with no NaN planes!
        let rev_proj = math::proj::perspective_infinite_reverse(FRAC_PI_2, 16.0 / 9.0, 0.1);
        let rev_frustum = Frustum::from_view_projection(rev_proj * view);
        assert!(rev_frustum.intersects_aabb(&aabb));
        assert!(!rev_frustum.intersects_aabb(&behind));
    }

    #[test]
    fn bvh_raycast_and_spatial_queries_at_scale() {
        // Build a 10x10x10 grid = 1,000 boxes spaced 3m apart.
        let mut items = Vec::with_capacity(1_000);
        let mut id = 0_u32;
        for x in 0..10 {
            for y in 0..10 {
                for z in 0..10 {
                    let center = Vec3::new(x as f32 * 3.0, y as f32 * 3.0, z as f32 * 3.0);
                    items.push(BvhItem {
                        id,
                        bounds: Aabb::from_center_half_extents(center, Vec3::splat(0.5)),
                    });
                    id += 1;
                }
            }
        }

        let bvh = Bvh::build(&items);
        assert_eq!(bvh.item_count(), 1_000);

        // Shoot a ray straight through (x=2, y=3, z=0..9) from z=-5 -> must hit (2, 3, 0) first!
        let ray = Ray::new(Vec3::new(6.0, 9.0, -5.0), Vec3::Z);
        let hit = bvh.raycast_bounds(&ray, 1000.0).unwrap();
        let expected_id = (2 * 100 + 3 * 10) as u32;
        assert_eq!(hit.id, expected_id);
        assert!((hit.t - 4.5).abs() < 1e-4);

        // AABB overlap query around origin should return exactly box (0,0,0).
        let mut hits = Vec::new();
        bvh.query_aabb(
            &Aabb::from_center_half_extents(Vec3::ZERO, Vec3::splat(1.0)),
            &mut hits,
        );
        assert_eq!(hits, vec![0]);

        // Sphere query enclosing 2x2x2 corner boxes around (1.5, 1.5, 1.5).
        hits.clear();
        bvh.query_sphere(&BoundingSphere::new(Vec3::splat(1.5), 2.5), &mut hits);
        assert_eq!(hits.len(), 8);
    }
}
