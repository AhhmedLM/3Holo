//! CPU-only data-oriented world, SoA scene graph, physical lights & cameras,
//! PBR material IR + instances, mesh CPU data, and `.3holo` scene serialization.

pub mod camera;
pub mod environment;
pub mod instanced_batch;
pub mod layers;
pub mod light;
pub mod material;
pub mod mesh;
pub mod scene;
pub mod serialize;

pub use camera::{Camera, ExposureMode, Projection};
pub use environment::{
    AntiAliasing, AoSettings, BloomSettings, EnvironmentSettings, FogSettings, PostProcessSettings,
    SkyMode, SsrSettings, ToneMapping,
};
pub use instanced_batch::{DynamicInstancedBatch, InstancedBatchHandle};
pub use layers::Layers;
pub use light::{Light, LightKind, ShadowSettings};
pub use material::{
    AlphaMode, Material, MaterialGraph, MaterialHandle, MaterialInstance, MaterialInstanceHandle,
    MaterialOverrides, MaterialRef, PbrSurface, ShaderNode, ShadingModel, TextureAddressMode,
    TextureAsset, TextureColorSpace, TextureHandle,
};
pub use mesh::{LodLevel, MeshData, MeshHandle, SubMesh, Vertex};
pub use scene::{MeshAttachment, NodeHandle, NodeMarker, World, WorldRayHit};
pub use serialize::{SCENE_FORMAT_VERSION, SceneDocument};

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use core::f32::consts::FRAC_PI_2;

    use holo3_core::{HoloError, Kelvin, Lumens, Lux, Quat, Ray, Transform, Vec3};

    use super::*;

    fn unit_quad_mesh(name: &str) -> MeshData {
        let vertices = vec![
            Vertex::new([-0.5, -0.5, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0]),
            Vertex::new([0.5, -0.5, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0]),
            Vertex::new([0.5, 0.5, 0.0], [0.0, 0.0, 1.0], [1.0, 1.0]),
            Vertex::new([-0.5, 0.5, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0]),
        ];
        MeshData::from_vertices_indices(name, vertices, vec![0, 1, 2, 0, 2, 3])
    }

    #[test]
    fn hierarchy_propagation_visibility_and_cycle_rejection() {
        let mut world = World::new();
        let root = world.spawn_node("Root").unwrap();
        let child = world.spawn_node("Child").unwrap();
        let grand = world.spawn_node("Grandchild").unwrap();

        world.set_parent(child, Some(root)).unwrap();
        world.set_parent(grand, Some(child)).unwrap();

        // Reject cycles: parenting root under grandchild or self-parenting must fail cleanly.
        assert!(matches!(
            world.set_parent(root, Some(grand)),
            Err(HoloError::CycleDetected { .. })
        ));
        assert!(matches!(
            world.set_parent(child, Some(child)),
            Err(HoloError::CycleDetected { .. })
        ));

        // Root translates +10 X and rotates 90 deg around Y; child sits at +2 X local -> world (10, 0, -2).
        world
            .set_transform(
                root,
                Transform::from_trs(
                    Vec3::new(10.0, 0.0, 0.0),
                    Quat::from_rotation_y(FRAC_PI_2),
                    Vec3::ONE,
                ),
            )
            .unwrap();
        world
            .set_transform(child, Transform::from_xyz(2.0, 0.0, 0.0))
            .unwrap();
        world
            .set_transform(grand, Transform::from_xyz(0.0, 5.0, 0.0))
            .unwrap();

        let updated = world.propagate_transforms();
        assert_eq!(updated, 3);
        // Second call without edits is O(1) no-op!
        assert_eq!(world.propagate_transforms(), 0);

        let grand_world = world.world_matrix(grand).unwrap().w_axis.truncate();
        assert!((grand_world - Vec3::new(10.0, 5.0, -2.0)).length() < 1e-4);

        // Hiding root hides entire subtree on propagation.
        world.set_visible(root, false).unwrap();
        world.propagate_transforms();
        assert!(!world.is_world_visible(root).unwrap());
        assert!(!world.is_world_visible(child).unwrap());
        assert!(!world.is_world_visible(grand).unwrap());

        // Despawning child removes both child and grandchild, leaving root intact.
        let removed = world.despawn_node(child).unwrap();
        assert_eq!(removed, 2);
        assert_eq!(world.node_count(), 1);
        assert!(world.contains_node(root));
        assert!(!world.contains_node(child));
        assert!(!world.contains_node(grand));
        assert!(world.children(root).unwrap().is_empty());
    }

    #[test]
    fn material_instance_overrides_and_shader_graph() {
        let mut world = World::new();
        let albedo = world
            .add_texture(TextureAsset::srgb("textures/metal.ktx2"))
            .unwrap();

        let mut master = Material::pbr("MasterMetal", [0.8, 0.8, 0.8, 1.0], 1.0, 0.25);
        master.surface.base_color_map = Some(albedo);
        let mut graph = MaterialGraph::default();
        let fresnel = graph.push(ShaderNode::Fresnel { power: 5.0 });
        let glow = graph.push(ShaderNode::Vec3([0.1, 0.6, 1.0]));
        let rim = graph.push(ShaderNode::Multiply(fresnel, glow));
        graph.emissive_output = Some(rim);
        master.graph = Some(graph);

        let master_handle = world.add_material(master).unwrap();

        let mut gold_inst = MaterialInstance::new("GoldVariant", master_handle);
        gold_inst.overrides.base_color = Some([1.0, 0.76, 0.33, 1.0]);
        gold_inst.overrides.roughness = Some(0.15);
        let inst_handle = world.add_material_instance(gold_inst).unwrap();

        let (resolved_parent, resolved_surface) = world
            .resolve_material(MaterialRef::Instance(inst_handle))
            .unwrap();
        assert_eq!(resolved_parent.name, "MasterMetal");
        assert_eq!(resolved_surface.base_color, [1.0, 0.76, 0.33, 1.0]);
        assert!((resolved_surface.roughness - 0.15).abs() < 1e-6);
        assert!((resolved_surface.metallic - 1.0).abs() < 1e-6);
        assert_eq!(resolved_surface.base_color_map, Some(albedo));
    }

    #[test]
    fn large_scale_soa_propagation_frustum_culling_and_bvh_raycast() {
        let mut world = World::new();
        let mesh = world.add_mesh(unit_quad_mesh("Tile")).unwrap();
        let mat = world.add_material(Material::standard("TileMat")).unwrap();

        // Spawn 10,000 nodes arranged in a 100x100 grid along X and -Z.
        let mut target_node = NodeHandle::INVALID;
        for gx in 0..100 {
            for gz in 0..100 {
                let x = (gx as f32 - 50.0) * 2.0;
                let z = -(gz as f32 + 1.0) * 2.0;
                let node = world
                    .spawn_mesh(
                        format!("Tile_{gx}_{gz}"),
                        mesh,
                        MaterialRef::Master(mat),
                        Transform::from_xyz(x, 0.0, z),
                    )
                    .unwrap();
                if gx == 50 && gz == 2 {
                    target_node = node; // located at (0.0, 0.0, -6.0)
                }
            }
        }
        assert_eq!(world.node_count(), 10_000);

        // Camera at (0, 2, 5) looking straight along -Z (infinite reverse-Z like UE5!).
        let cam = Camera::perspective_reverse_z(FRAC_PI_2, 16.0 / 9.0, 0.1);
        let cam_node = world
            .spawn_camera(
                "MainCamera",
                cam,
                Transform::from_xyz(0.0, 2.0, 5.0).looking_at(Vec3::new(0.0, 0.0, -10.0), Vec3::Y),
            )
            .unwrap();
        assert_eq!(world.active_camera, Some(cam_node));

        // Cull active camera: a sizable subset is visible, not zero and strictly fewer than 10,000.
        let mut visible = Vec::new();
        world.cull_active_camera(&mut visible).unwrap();
        assert!(!visible.is_empty());
        assert!(visible.len() < 10_000);

        // Raycast straight along -Z from (0, 0, -4.5) should hit (0, 0, -6.0) = target_node!
        let hit = world
            .raycast(
                &Ray::new(Vec3::new(0.0, 0.0, -4.5), Vec3::NEG_Z),
                100.0,
                Layers::DEFAULT,
            )
            .unwrap();
        assert_eq!(hit.node, target_node);
        assert!((hit.distance - 1.5).abs() < 1e-4);

        // Screen-center ray unprojection from camera must be finite and point forward.
        let cam_mat = world.world_matrix(cam_node).unwrap();
        let center_ray = cam.screen_ray(cam_mat, 0.0, 0.0);
        assert!(center_ray.origin.is_finite());
        assert!(center_ray.direction.z < -0.5);
    }

    #[test]
    fn dot_3holo_scene_serialization_roundtrip() {
        let mut world = World::new();
        let tex = world
            .add_texture(TextureAsset::srgb("env/sunset.hdr"))
            .unwrap();
        world.environment.sky = SkyMode::EnvironmentMap {
            texture: tex,
            intensity: 1.5,
            rotation_radians: 0.4,
        };
        world.post_process.tone_mapping = ToneMapping::AcesFilmic;

        let mesh = world.add_mesh(unit_quad_mesh("HeroQuad")).unwrap();
        let mat = world
            .add_material(Material::clearcoat(
                "CarPaint",
                [0.9, 0.05, 0.05, 1.0],
                0.8,
                0.2,
                1.0,
            ))
            .unwrap();
        let mut inst = MaterialInstance::new("BlueCarPaint", mat);
        inst.overrides.base_color = Some([0.05, 0.25, 0.95, 1.0]);
        let inst_h = world.add_material_instance(inst).unwrap();

        let parent = world.spawn_node("VehicleRoot").unwrap();
        world
            .set_transform(parent, Transform::from_xyz(1.0, 2.0, 3.0))
            .unwrap();
        let body = world
            .spawn_mesh(
                "Chassis",
                mesh,
                MaterialRef::Instance(inst_h),
                Transform::from_xyz(0.0, 1.0, 0.0),
            )
            .unwrap();
        world.set_parent(body, Some(parent)).unwrap();
        world.add_tag(body, "player").unwrap();

        let _sun = world
            .spawn_light(
                "Sun",
                Light::directional(Lux::SUNLIGHT, Vec3::ONE).with_temperature(Kelvin::DAYLIGHT_D65),
                Transform::from_xyz(0.0, 20.0, 0.0).looking_at(Vec3::ZERO, Vec3::Z),
            )
            .unwrap();
        let _lamp = world
            .spawn_light(
                "Headlight",
                Light::point(Lumens(1_600.0), 15.0, Vec3::ONE),
                Transform::from_xyz(0.0, 1.0, 2.0),
            )
            .unwrap();
        let _cam = world
            .spawn_camera(
                "ChaseCam",
                Camera::perspective(1.0, 16.0 / 9.0, 0.1, 500.0),
                Transform::from_xyz(0.0, 3.0, 8.0),
            )
            .unwrap();

        let doc = SceneDocument::from_world("GarageLevel", &world).unwrap();
        let json = doc.to_json_pretty().unwrap();
        let parsed = SceneDocument::from_json(&json).unwrap();
        let restored = parsed.into_world().unwrap();

        assert_eq!(restored.node_count(), world.node_count());
        assert_eq!(restored.post_process.tone_mapping, ToneMapping::AcesFilmic);
        assert!(restored.active_camera.is_some());

        let restored_body = restored.find_by_name("Chassis").unwrap();
        let restored_parent = restored.parent(restored_body).unwrap().unwrap();
        assert_eq!(restored.name(restored_parent).unwrap(), "VehicleRoot");
        assert_eq!(restored.tags(restored_body).unwrap(), &["player"]);
        let world_pos = restored
            .world_matrix(restored_body)
            .unwrap()
            .w_axis
            .truncate();
        assert!((world_pos - Vec3::new(1.0, 3.0, 3.0)).length() < 1e-5);

        // Unsupported version must fail cleanly.
        let mut bad_doc = SceneDocument::from_world("Bad", &world).unwrap();
        bad_doc.format_version = 999;
        assert!(matches!(
            bad_doc.into_world(),
            Err(HoloError::UnsupportedFormatVersion { found: 999, .. })
        ));
    }

    #[test]
    fn clone_subtree_shares_mesh_and_preserves_hierarchy() {
        let mut world = World::new();
        let mesh = world.add_mesh(unit_quad_mesh("Leaf")).unwrap();
        let mat = world.add_material(Material::standard("LeafMat")).unwrap();

        let root = world.spawn_node("TreeRoot").unwrap();
        let trunk = world
            .spawn_mesh(
                "Trunk",
                mesh,
                MaterialRef::Master(mat),
                Transform::from_xyz(0.0, 1.0, 0.0),
            )
            .unwrap();
        world.set_parent(trunk, Some(root)).unwrap();

        let clone = world.clone_subtree(root, "TreeClone").unwrap();
        world
            .set_transform(clone, Transform::from_xyz(5.0, 0.0, -3.0))
            .unwrap();
        world.propagate_transforms();

        let clone_children = world.children(clone).unwrap();
        assert_eq!(clone_children.len(), 1);
        let cloned_trunk = clone_children[0];
        let orig_att = world.mesh_attachment(trunk).unwrap().unwrap();
        let clone_att = world.mesh_attachment(cloned_trunk).unwrap().unwrap();
        // Exact same MeshHandle & MaterialRef guarantees Automatic GPU Instancing!
        assert_eq!(orig_att.mesh, clone_att.mesh);
        assert_eq!(orig_att.material, clone_att.material);

        let pos = world.world_matrix(cloned_trunk).unwrap().w_axis.truncate();
        assert!((pos - Vec3::new(5.0, 1.0, -3.0)).length() < 1e-5);
    }

    #[test]
    fn dynamic_cull_frustum_avoids_bvh_rebuild_and_raycast_builds_lazily() {
        let mut world = World::new();
        let mesh = world.add_mesh(unit_quad_mesh("Box")).unwrap();
        let mat = world.add_material(Material::standard("Mat")).unwrap();

        let mut nodes = Vec::new();
        for i in 0..600 {
            let n = world
                .spawn_mesh(
                    format!("N_{i}"),
                    mesh,
                    MaterialRef::Master(mat),
                    Transform::from_xyz((i % 24) as f32 - 11.5, 0.0, -4.0 - (i / 24) as f32),
                )
                .unwrap();
            nodes.push(n);
        }

        let cam = Camera::perspective(FRAC_PI_2, 16.0 / 9.0, 0.1, 100.0);
        world
            .spawn_camera(
                "Cam",
                cam,
                Transform::from_xyz(0.0, 2.0, 4.0).looking_at(Vec3::new(0.0, 0.0, -10.0), Vec3::Y),
            )
            .unwrap();

        // Moving nodes every frame (even when propagate_transforms is called before cull_active_camera)
        // must cull via fast linear SoA without rebuilding the SAH-BVH!
        let mut visible = Vec::new();
        for frame in 0..5_u32 {
            world
                .set_transform(
                    nodes[0],
                    Transform::from_xyz(-11.5, 0.5 + frame as f32 * 0.01, -4.0),
                )
                .unwrap();
            world.propagate_transforms();
            world.cull_active_camera(&mut visible).unwrap();
            assert!(!visible.is_empty());
            assert!(
                world.is_bvh_dirty(),
                "BVH must not rebuild during active dynamic frame {frame}"
            );
        }

        // Raycast lazily builds the SAH-BVH and finds the hit cleanly.
        let hit = world.raycast(
            &Ray::new(Vec3::new(-11.5, 0.54, 0.0), Vec3::NEG_Z),
            50.0,
            Layers::DEFAULT,
        );
        assert!(hit.is_some());
        assert!(!world.is_bvh_dirty());
    }

    #[test]
    fn dynamic_instanced_batch_bulk_updates_work() {
        let mut world = World::new();
        let mesh = world.add_mesh(unit_quad_mesh("InstQuad")).unwrap();
        let mat = world.add_material(Material::standard("InstMat")).unwrap();

        let batch = DynamicInstancedBatch::new("Wave", mesh, MaterialRef::Master(mat), 4);
        let bh = world.add_instanced_batch(batch).unwrap();

        let b = world.instanced_batch_mut(bh).unwrap();
        let updated = b.set_positions_scales_slice(&[
            1.0, 2.0, 3.0, 2.0, 2.0, 2.0, -4.0, 0.0, 5.0, 1.0, 1.0, 1.0,
        ]);
        assert_eq!(updated, 2);
        assert_eq!(b.count(), 2);
        assert!((b.matrices()[0].w_axis.truncate() - Vec3::new(1.0, 2.0, 3.0)).length() < 1e-5);
        assert!(b.bounds().is_valid());

        let cols = b.set_colors_slice(&[1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0]);
        assert_eq!(cols, 2);
        assert_eq!(b.colors().unwrap()[1], [0.0, 1.0, 0.0, 1.0]);
    }
}
