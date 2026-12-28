//! 3Holo glTF 2.0 / GLB Skinned Character Example — loads a binary .glb character with a
//! 2-bone skeleton and animation clip, evaluates skeletal skinning at t = 1.0s, and renders PNG.

use holo3::prelude::*;

fn main() -> Result<()> {
    let out_dir = std::env::args().nth(1).unwrap_or_else(|| "out".to_owned());
    std::fs::create_dir_all(&out_dir)
        .map_err(|e| HoloError::Serialization(format!("failed to create {out_dir}: {e}")))?;

    let mut engine = Engine::headless(1280, 720)?;
    engine.world.environment.ambient_intensity = 0.5;

    let grid_tex = engine.add_texture_image(
        "procedural://grid",
        &DecodedImage::procedural_studio_grid(256, 8),
        true,
    )?;
    let mut floor_mat = Material::pbr("Floor", [0.82, 0.85, 0.90, 1.0], 0.05, 0.5);
    floor_mat.surface.base_color_map = Some(grid_tex);
    let floor_mat_h = engine.world.add_material(floor_mat)?;
    engine.add_plane("Floor", 16.0, 16.0, floor_mat_h, Transform::IDENTITY)?;

    // Parse binary .glb and import hierarchy into World
    let glb_bytes = build_sample_skinned_glb();
    let asset = load_gltf_bytes(&glb_bytes)?;
    let imported = import_gltf_into_world(&mut engine.world, "SkinnedCharacter", &asset)?;

    // Bind Skeleton & AnimationMixer and advance to peak bend pose (t = 1.0s)
    let skin = &asset.skins[0];
    let skeleton = Skeleton {
        name: skin.name.clone(),
        joints: skin.joints.iter().map(|&idx| imported.nodes[idx]).collect(),
        inverse_bind_matrices: skin.inverse_bind_matrices.clone(),
    };
    let mut mixer = AnimationMixer::new(asset.animations.clone(), imported.nodes.clone());
    mixer.update(&mut engine.world, 1.0);
    engine.world.propagate_transforms();

    let palette = skeleton.compute_joint_palette(&engine.world);
    if let (Some(mesh_h), Some(influences)) = (
        imported.meshes.first().copied(),
        asset.meshes[0].skin_influences.as_deref(),
    ) && let Some(live_mesh) = engine.world.meshes.get_mut(mesh_h)
    {
        apply_skinning_to_mesh(&asset.meshes[0].mesh, influences, &palette, live_mesh);
    }

    // Add a static reference pose copy side-by-side at x = -1.8 to clearly compare skeletal bend!
    let _static_ref = import_gltf_into_world(&mut engine.world, "RestPoseRef", &asset)?;
    engine
        .world
        .set_transform(_static_ref.root, Transform::from_xyz(-1.5, 0.0, 0.0))?;
    engine
        .world
        .set_transform(imported.root, Transform::from_xyz(1.2, 0.0, 0.0))?;

    engine.add_sun(
        "KeySun",
        Lux::STUDIO_KEY,
        Vec3::new(6.0, 9.0, 6.0),
        Vec3::new(0.0, 1.0, 0.0),
    )?;
    engine.set_perspective_camera(Vec3::new(0.0, 2.1, 5.8), Vec3::new(0.0, 1.0, 0.0), 45.0)?;

    let png = engine.render_png(0.016)?;
    let path = format!("{out_dir}/gltf_character.png");
    std::fs::write(&path, png)
        .map_err(|e| HoloError::Serialization(format!("failed writing {path}: {e}")))?;

    println!(
        "[3Holo glTF Character] Saved {path} | Bones={} | Clip={} | DrawCalls={}",
        skeleton.joints.len(),
        asset.animations[0].name,
        engine.stats().draw_calls,
    );
    Ok(())
}
