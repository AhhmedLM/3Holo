//! 3Holo Engine Benchmark Suite — measures real CPU & headless GPU throughput across
//! SoA hierarchy propagation, SAH-BVH raycasting, frustum culling, and instanced PBR rendering.

use std::time::Instant;

use holo3::prelude::*;

fn main() -> Result<()> {
    println!("=== 3Holo Engine Benchmark Suite ===");

    // 1. 10,000-node SoA hierarchy propagation & frustum culling & BVH raycasting
    let mut world = World::new();
    let mesh = world.add_mesh(box_mesh(1.0, 1.0, 1.0))?;
    let mat = world.add_material(Material::standard("BenchMat"))?;

    let t_spawn = Instant::now();
    for x in 0..100 {
        for z in 0..100 {
            world.spawn_mesh(
                "Node",
                mesh,
                MaterialRef::Master(mat),
                Transform::from_xyz((x as f32 - 50.0) * 2.5, 0.0, -(z as f32 + 1.0) * 2.5),
            )?;
        }
    }
    let spawn_ms = t_spawn.elapsed().as_secs_f64() * 1000.0;

    let t_prop = Instant::now();
    let updated = world.propagate_transforms();
    let prop_ms = t_prop.elapsed().as_secs_f64() * 1000.0;

    let t_bvh = Instant::now();
    world.ensure_bvh();
    let bvh_build_ms = t_bvh.elapsed().as_secs_f64() * 1000.0;

    let cam = Camera::perspective_reverse_z(core::f32::consts::FRAC_PI_3, 16.0 / 9.0, 0.1);
    let cam_node = world.spawn_camera(
        "BenchCam",
        cam,
        Transform::from_xyz(0.0, 8.0, 10.0).looking_at(Vec3::new(0.0, 0.0, -30.0), Vec3::Y),
    )?;
    world.propagate_transforms();

    let mut visible = Vec::with_capacity(4096);
    let cull_iters = 500;
    let t_cull = Instant::now();
    for _ in 0..cull_iters {
        world.cull_active_camera(&mut visible)?;
    }
    let cull_us = (t_cull.elapsed().as_secs_f64() * 1e6) / f64::from(cull_iters);

    let ray_iters = 10_000;
    let ray = Ray::new(Vec3::new(0.0, 0.0, 5.0), Vec3::NEG_Z);
    let mut hits = 0_u32;
    let t_ray = Instant::now();
    for _ in 0..ray_iters {
        if world.raycast(&ray, 500.0, Layers::DEFAULT).is_some() {
            hits += 1;
        }
    }
    let ray_us = (t_ray.elapsed().as_secs_f64() * 1e6) / f64::from(ray_iters);

    println!("10,000-node SoA spawn:          {spawn_ms:.2} ms");
    println!("10,000-node transform prop:     {prop_ms:.2} ms (updated={updated})");
    println!("10,000-node SAH-BVH build:      {bvh_build_ms:.2} ms");
    println!(
        "BVH Frustum Culling (10k):      {cull_us:.1} us/frame (visible={})",
        visible.len()
    );
    println!("BVH Raycast (10k nodes):        {ray_us:.2} us/ray (hits={hits}/{ray_iters})");
    println!("Camera node handle:             {:?}", cam_node);

    // 2. Automatic GPU Instancing compression check (1,000 unique MaterialInstance cubes -> 1 draw call!)
    let mut engine = Engine::headless(640, 360)?;
    let cube = engine.add_mesh_data(box_mesh(0.6, 0.6, 0.6))?;
    let master = engine.add_pbr_material("InstMaster", [1.0, 1.0, 1.0, 1.0], 0.5, 0.35)?;
    for x in 0..25 {
        for z in 0..40 {
            let mut inst = MaterialInstance::new("I", master);
            inst.overrides.base_color = Some([(x as f32) / 25.0, 0.45, (z as f32) / 40.0, 1.0]);
            inst.overrides.roughness = Some(0.15 + ((x + z) % 5) as f32 * 0.15);
            let ih = engine.add_material_instance(inst)?;
            engine.world.spawn_mesh(
                "Cube",
                cube,
                MaterialRef::Instance(ih),
                Transform::from_xyz((x as f32 - 12.0) * 1.1, 0.3, -(z as f32) * 1.1),
            )?;
        }
    }
    engine.add_sun(
        "Sun",
        Lux::STUDIO_KEY,
        Vec3::new(10.0, 18.0, 10.0),
        Vec3::ZERO,
    )?;
    engine.set_perspective_camera(Vec3::new(0.0, 10.0, 12.0), Vec3::new(0.0, 0.0, -14.0), 55.0)?;

    let _rgba = engine.renderer.render_to_rgba8(&mut engine.world, 0.016)?;
    let stats = engine.stats();
    println!(
        "1,000 Instanced Cubes Render:   visible={} -> instanced_batches={} | total_draw_calls={} | tris={}",
        stats.visible_instances, stats.instanced_batches, stats.draw_calls, stats.triangles
    );
    Ok(())
}
