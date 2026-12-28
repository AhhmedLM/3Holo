//! 3Holo PBR Showcase — renders a 1280x720 physically lit scene with a metallic-roughness
//! sphere matrix (all merged into ONE instanced draw call), clearcoat hero geometry,
//! studio grid floor, PCF shadows, Physical Atmosphere sky, Bloom, AgX tone mapping, and
//! a UE5-style Normals debug buffer view.

use holo3::prelude::*;

fn main() -> Result<()> {
    let out_dir = std::env::args().nth(1).unwrap_or_else(|| "out".to_owned());
    std::fs::create_dir_all(&out_dir)
        .map_err(|e| HoloError::Serialization(format!("failed to create {out_dir}: {e}")))?;

    let mut engine = Engine::headless(1280, 720)?;
    engine.world.environment.sky = SkyMode::PhysicalAtmosphere {
        sun_elevation_deg: 28.0,
        sun_azimuth_deg: 38.0,
        turbidity: 2.2,
        rayleigh_scale: 1.0,
        mie_scale: 1.0,
    };
    engine.world.environment.ambient_intensity = 0.55;
    engine.world.post_process.tone_mapping = ToneMapping::AgX;
    engine.world.post_process.bloom.enabled = true;
    engine.world.post_process.bloom.intensity = 0.22;
    engine.world.post_process.bloom.threshold = 1.05;

    // Studio grid floor
    let grid_tex = engine.add_texture_image(
        "procedural://studio_grid",
        &DecodedImage::procedural_studio_grid(512, 8),
        true,
    )?;
    let mut floor_mat = Material::pbr("StudioFloor", [0.88, 0.90, 0.94, 1.0], 0.08, 0.42);
    floor_mat.surface.base_color_map = Some(grid_tex);
    let floor_mat_h = engine.world.add_material(floor_mat)?;
    engine.add_plane("Floor", 28.0, 28.0, floor_mat_h, Transform::IDENTITY)?;

    // Single shared sphere mesh + Master PBR material -> 10 MaterialInstances draw in 1 instanced call!
    let sphere_mesh = engine.add_mesh_data(uv_sphere_mesh(0.55, 48, 32))?;
    let master_pbr = engine.add_pbr_material("MasterPBR", [1.0, 1.0, 1.0, 1.0], 0.5, 0.3)?;

    let metal_colors: [[f32; 4]; 5] = [
        [0.96, 0.96, 0.98, 1.0], // Chrome
        [1.00, 0.78, 0.32, 1.0], // Gold
        [0.95, 0.54, 0.36, 1.0], // Copper
        [0.24, 0.58, 0.98, 1.0], // Anodized Cobalt
        [0.22, 0.85, 0.58, 1.0], // Emerald Alloy
    ];
    let dielectric_colors: [[f32; 4]; 5] = [
        [0.92, 0.14, 0.16, 1.0], // Ruby Clearcoat
        [0.96, 0.52, 0.10, 1.0], // Tangerine Ceramic
        [0.14, 0.74, 0.88, 1.0], // Cyan Glaze
        [0.58, 0.26, 0.92, 1.0], // Violet Matte
        [0.92, 0.92, 0.90, 1.0], // Chalk Plaster
    ];

    for (i, &col) in metal_colors.iter().enumerate() {
        let mut inst = MaterialInstance::new(format!("Metal_{i}"), master_pbr);
        inst.overrides.base_color = Some(col);
        inst.overrides.metallic = Some(0.96);
        inst.overrides.roughness = Some(0.08 + i as f32 * 0.18);
        let ih = engine.add_material_instance(inst)?;
        engine.world.spawn_mesh(
            format!("MetalSphere_{i}"),
            sphere_mesh,
            MaterialRef::Instance(ih),
            Transform::from_xyz((i as f32 - 2.0) * 1.45, 1.85, -1.2),
        )?;
    }

    for (i, &col) in dielectric_colors.iter().enumerate() {
        let mut inst = MaterialInstance::new(format!("Dielectric_{i}"), master_pbr);
        inst.overrides.base_color = Some(col);
        inst.overrides.metallic = Some(0.02);
        inst.overrides.roughness = Some(0.10 + i as f32 * 0.20);
        inst.overrides.clearcoat = Some(if i < 2 { 1.0 } else { 0.0 });
        let ih = engine.add_material_instance(inst)?;
        engine.world.spawn_mesh(
            format!("DielectricSphere_{i}"),
            sphere_mesh,
            MaterialRef::Instance(ih),
            Transform::from_xyz((i as f32 - 2.0) * 1.45, 0.58, 0.5),
        )?;
    }

    // Centerpiece glowing torus & dark pedestal framed cleanly to the side
    let pedestal_mat = engine.add_pbr_material("Pedestal", [0.10, 0.12, 0.16, 1.0], 0.85, 0.22)?;
    engine.add_cylinder(
        "Pedestal",
        0.75,
        0.92,
        0.30,
        pedestal_mat,
        Transform::from_xyz(-3.4, 0.15, 2.1),
    )?;
    let mut neon_mat = Material::pbr("HoloRing", [0.10, 0.90, 1.0, 1.0], 0.3, 0.18);
    neon_mat.surface.emissive = [0.15, 1.4, 2.8];
    neon_mat.surface.emissive_strength = 1.3;
    let neon_h = engine.world.add_material(neon_mat)?;
    engine.add_torus(
        "HeroTorus",
        0.58,
        0.16,
        neon_h,
        Transform::from_trs(
            Vec3::new(-3.4, 0.95, 2.1),
            Quat::from_rotation_x(0.85) * Quat::from_rotation_y(0.55),
            Vec3::ONE,
        ),
    )?;

    // Mirror-polished gold cube on right foreground for sharp planar shadow contrast
    let gold_cube_mat = engine.add_pbr_material("GoldCube", [1.0, 0.76, 0.28, 1.0], 0.96, 0.14)?;
    engine.add_box(
        "GoldCube",
        Vec3::splat(0.95),
        gold_cube_mat,
        Transform::from_trs(
            Vec3::new(3.4, 0.48, 2.0),
            Quat::from_rotation_y(0.55),
            Vec3::ONE,
        ),
    )?;

    // Physical lighting rig: Studio Key Sun + Warm/Cool Rim Point Lights
    engine.add_sun(
        "KeySun",
        Lux::STUDIO_KEY,
        Vec3::new(8.0, 11.0, 7.0),
        Vec3::ZERO,
    )?;
    engine.add_point_light(
        "CoolFill",
        Lumens(35_000.0),
        18.0,
        Vec3::new(0.45, 0.75, 1.0),
        Vec3::new(-5.5, 4.0, 4.0),
    )?;
    engine.add_point_light(
        "WarmAccent",
        Lumens(28_000.0),
        16.0,
        Vec3::new(1.0, 0.72, 0.42),
        Vec3::new(5.5, 3.0, 3.5),
    )?;

    engine.set_perspective_camera(Vec3::new(0.0, 3.1, 7.8), Vec3::new(0.0, 1.0, 0.2), 48.0)?;

    // Render Final Lit PBR Showcase
    let lit_png = engine.render_png(0.016)?;
    let lit_path = format!("{out_dir}/pbr_showcase.png");
    std::fs::write(&lit_path, lit_png)
        .map_err(|e| HoloError::Serialization(format!("failed writing {lit_path}: {e}")))?;

    let stats = engine.stats().clone();
    println!(
        "[3Holo PBR Showcase] Saved {lit_path} | Tier={} | Adapter={} | Visible={} | InstancedBatches={} | DrawCalls={} | Tris={}",
        stats.tier.label(),
        stats.adapter_name,
        stats.visible_instances,
        stats.instanced_batches,
        stats.draw_calls,
        stats.triangles,
    );

    // Render UE5-style World Normals Debug View
    engine.set_debug_view(DebugView::Normals);
    let normals_png = engine.render_png(0.016)?;
    let normals_path = format!("{out_dir}/pbr_normals.png");
    std::fs::write(&normals_path, normals_png)
        .map_err(|e| HoloError::Serialization(format!("failed writing {normals_path}: {e}")))?;
    println!("[3Holo PBR Showcase] Saved {normals_path}");

    Ok(())
}
