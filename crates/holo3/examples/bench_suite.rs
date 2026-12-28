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

    // 3. 15,000 Dynamic Moving Cubes: Scene-Graph Bulk Update (zero BVH rebuild) & DynamicInstancedBatch
    let mut dyn_world = World::new();
    let dyn_mesh = dyn_world.add_mesh(box_mesh(0.5, 0.5, 0.5))?;
    let dyn_mat = dyn_world.add_material(Material::standard("DynCube"))?;
    let mut handles = Vec::with_capacity(15_000);
    for i in 0..15_000_usize {
        let x = (i % 150) as f32 * 1.2 - 90.0;
        let z = -((i / 150) as f32 * 1.2 + 2.0);
        handles.push(dyn_world.spawn_mesh(
            "D",
            dyn_mesh,
            MaterialRef::Master(dyn_mat),
            Transform::from_xyz(x, 0.0, z),
        )?);
    }
    dyn_world.spawn_camera(
        "DynCam",
        Camera::perspective_reverse_z(core::f32::consts::FRAC_PI_3, 16.0 / 9.0, 0.1),
        Transform::from_xyz(0.0, 20.0, 20.0).looking_at(Vec3::new(0.0, 0.0, -50.0), Vec3::Y),
    )?;
    dyn_world.propagate_transforms();

    let mut transforms = Vec::with_capacity(15_000);
    let mut flat_trs = vec![0.0_f32; 15_000 * 10];
    for i in 0..15_000_usize {
        let x = (i % 150) as f32 * 1.2 - 90.0;
        let y = (i as f32 * 0.01).sin();
        let z = -((i / 150) as f32 * 1.2 + 2.0);
        transforms.push(Transform::from_xyz(x, y, z));
        let off = i * 10;
        flat_trs[off] = x;
        flat_trs[off + 1] = y;
        flat_trs[off + 2] = z;
        flat_trs[off + 6] = 1.0; // identity quat w
        flat_trs[off + 7] = 1.0;
        flat_trs[off + 8] = 1.0;
        flat_trs[off + 9] = 1.0;
    }

    let dyn_iters = 50_u32;
    let mut dyn_vis = Vec::with_capacity(15_000);
    let t_dyn = Instant::now();
    for _ in 0..dyn_iters {
        dyn_world.set_transforms_bulk(&handles, &transforms);
        dyn_world.propagate_transforms();
        dyn_world.cull_active_camera(&mut dyn_vis)?;
    }
    let dyn_ms = (t_dyn.elapsed().as_secs_f64() * 1000.0) / f64::from(dyn_iters);
    println!(
        "15,000 Dynamic Scene Nodes:     {dyn_ms:.2} ms/frame (bulk TRS + prop + cull, visible={})",
        dyn_vis.len()
    );

    let mut batch =
        DynamicInstancedBatch::new("Cubes15k", dyn_mesh, MaterialRef::Master(dyn_mat), 15_000);
    let t_batch = Instant::now();
    for _ in 0..dyn_iters {
        batch.set_trs_slice(&flat_trs);
    }
    let batch_ms = (t_batch.elapsed().as_secs_f64() * 1000.0) / f64::from(dyn_iters);
    println!(
        "15,000 DynamicInstancedBatch:   {batch_ms:.2} ms/frame (flat TRS -> GPU instance mats, count={})",
        batch.count()
    );

    // 4. 64 Simultaneous Dynamic Lights (Tiled Forward+ up to 255 lights)
    let mut light_engine = Engine::headless(640, 360)?;
    let floor_mesh = light_engine.add_mesh_data(box_mesh(40.0, 0.2, 40.0))?;
    let floor_mat = light_engine.add_pbr_material("DarkFloor", [0.18, 0.18, 0.2, 1.0], 0.2, 0.4)?;
    light_engine.world.spawn_mesh(
        "Floor",
        floor_mesh,
        MaterialRef::Master(floor_mat),
        Transform::from_xyz(0.0, -0.1, 0.0),
    )?;
    for i in 0..64_u32 {
        let angle = (i as f32 / 64.0) * core::f32::consts::TAU;
        let radius = 4.0 + (i % 4) as f32 * 3.0;
        let light = Light::point(
            Lumens(1500.0),
            8.0,
            Vec3::new(angle.sin() * 0.5 + 0.5, angle.cos() * 0.5 + 0.5, 0.7),
        );
        light_engine.world.spawn_light(
            format!("L{i}"),
            light,
            Transform::from_xyz(angle.cos() * radius, 2.0, angle.sin() * radius),
        )?;
    }
    light_engine.set_perspective_camera(Vec3::new(0.0, 14.0, 18.0), Vec3::ZERO, 55.0)?;
    let _rgba_lights = light_engine
        .renderer
        .render_to_rgba8(&mut light_engine.world, 0.016)?;
    let lstats = light_engine.stats();
    println!(
        "64-Light Tiled Forward+ Render: active_lights={} | draw_calls={} | tris={}",
        lstats.active_lights, lstats.draw_calls, lstats.triangles
    );
    Ok(())
}
