//! Feature-gated gameplay subsystems for **3Holo**:
//! - `animation`: Skeletal skinning palettes, morph targets, Step/Linear/CubicSpline keyframes, and cross-fade blending.
//! - `input`: Unified Keyboard, Mouse, Pointer Lock, Touch, Gamepad, plus `OrbitController` & `FirstPersonController`.
//! - `physics`: BVH-accelerated collision world, `CharacterController`, and optional `rapier3d` rigid-body dynamics.
//! - `audio`: 3D spatial positional audio with Web Audio API HRTF synthesis on `wasm32`.

#[cfg(feature = "animation")]
pub mod animation;
#[cfg(feature = "audio")]
pub mod audio;
#[cfg(feature = "input")]
pub mod input;
#[cfg(feature = "physics")]
pub mod physics;

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use holo3_assets::{build_sample_skinned_glb, import_gltf_into_world, load_gltf_bytes};
    use holo3_core::{Ray, Vec2, Vec3};
    use holo3_world::World;

    #[cfg(feature = "animation")]
    #[test]
    fn skeletal_animation_deforms_skinned_glb_mesh() {
        use crate::animation::{AnimationMixer, Skeleton, apply_skinning_to_mesh};

        let glb = build_sample_skinned_glb();
        let asset = load_gltf_bytes(&glb).unwrap();
        let mut world = World::new();
        let imported = import_gltf_into_world(&mut world, "Character", &asset).unwrap();

        let skin = &asset.skins[0];
        let skeleton = Skeleton {
            name: skin.name.clone(),
            joints: skin.joints.iter().map(|&idx| imported.nodes[idx]).collect(),
            inverse_bind_matrices: skin.inverse_bind_matrices.clone(),
        };

        let mut mixer = AnimationMixer::new(asset.animations.clone(), imported.nodes.clone());
        mixer.update(&mut world, 1.0); // peak sway rotation (+0.55 rad around Z)
        world.propagate_transforms();

        let palette = skeleton.compute_joint_palette(&world);
        let bind_mesh = &asset.meshes[0].mesh;
        let influences = asset.meshes[0].skin_influences.as_ref().unwrap();
        let mut deformed = bind_mesh.clone();
        apply_skinning_to_mesh(bind_mesh, influences, &palette, &mut deformed);

        // Top vertex (y=2.0) must have swayed sideways along X due to UpperBone rotation!
        let orig_top = bind_mesh.lod0().unwrap().vertices[8].position;
        let new_top = deformed.lod0().unwrap().vertices[8].position;
        assert!((new_top[0] - orig_top[0]).abs() > 0.25);
        assert!(deformed.revision > bind_mesh.revision);
    }

    #[cfg(feature = "input")]
    #[test]
    fn input_and_orbit_controller_respond_cleanly() {
        use crate::input::{InputState, KeyCode, MouseButton, OrbitController};

        let mut input = InputState::new();
        input.on_key_down(KeyCode::KeyW);
        input.on_key_down(KeyCode::KeyD);
        assert!(input.is_key_just_pressed(KeyCode::KeyW));
        let axis = input.movement_axis();
        assert!((axis.length() - 1.0).abs() < 1e-4);

        let mut orbit = OrbitController::default();
        let yaw_before = orbit.yaw;
        input.on_mouse_button(MouseButton::Left, true);
        input.on_mouse_move(Vec2::new(100.0, 100.0), Vec2::new(50.0, 0.0));
        let cam_t = orbit.update(&input);
        assert!(orbit.yaw < yaw_before);
        assert!(cam_t.position.is_finite());

        input.end_frame();
        assert!(!input.is_key_just_pressed(KeyCode::KeyW));
        assert!(input.is_key_down(KeyCode::KeyW));
    }

    #[cfg(feature = "physics")]
    #[test]
    fn character_controller_falls_lands_jumps_and_hits_walls() {
        use crate::physics::{CharacterController, PhysicsWorld};

        let mut phys = PhysicsWorld::new();
        // Ground slab top at y = 0.0
        phys.add_box(1, Vec3::new(0.0, -0.5, 0.0), Vec3::new(20.0, 0.5, 20.0));
        // Wall at x = 2.0 (min_x = 1.5)
        phys.add_box(2, Vec3::new(2.0, 1.5, 0.0), Vec3::new(0.5, 1.5, 5.0));
        // Collectible trigger at (0.0, 0.5, 0.0)
        phys.add_trigger_sphere(99, Vec3::new(0.0, 0.5, 0.0), 0.7);

        // Raycast hits wall at x = 1.5
        let hit = phys
            .raycast(&Ray::new(Vec3::new(0.0, 1.0, 0.0), Vec3::X), 10.0)
            .unwrap();
        assert_eq!(hit.tag, 2);
        assert!((hit.distance - 1.5).abs() < 1e-4);

        let mut cc = CharacterController {
            position: Vec3::new(0.0, 1.0, 0.0),
            ..CharacterController::default()
        };
        // Fall onto floor
        for _ in 0..40 {
            cc.step(&mut phys, Vec3::ZERO, false, 1.0 / 60.0);
        }
        assert!(cc.grounded);
        assert!(cc.position.y.abs() < 1e-3);
        assert_eq!(
            phys.query_triggers(cc.position + Vec3::new(0.0, 0.5, 0.0), 0.5),
            vec![99]
        );

        // Jump upward
        cc.step(&mut phys, Vec3::ZERO, true, 1.0 / 60.0);
        assert!(!cc.grounded);
        assert!(cc.velocity.y > 5.0);

        // Run toward wall at x=1.5 -> must be blocked at x <= 1.5 - radius
        cc.position = Vec3::new(0.0, 0.0, 0.0);
        cc.velocity = Vec3::ZERO;
        cc.grounded = true;
        for _ in 0..60 {
            cc.step(&mut phys, Vec3::new(8.0, 0.0, 0.0), false, 1.0 / 60.0);
        }
        assert!(cc.position.x <= 1.5 - cc.radius + 1e-2);
    }

    #[cfg(feature = "rapier")]
    #[test]
    fn rapier_bridge_simulates_falling_box_onto_ground() {
        use crate::physics::rapier_bridge::RapierPhysicsWorld;

        let mut world = World::new();
        let box_node = world.spawn_node("FallingBox").unwrap();
        let mut rapier = RapierPhysicsWorld::default();
        rapier.add_static_box(Vec3::new(0.0, -0.5, 0.0), Vec3::new(10.0, 0.5, 10.0));
        rapier.add_dynamic_box(box_node, Vec3::new(0.0, 5.0, 0.0), Vec3::splat(0.5), 0.2);

        for _ in 0..120 {
            rapier.step(&mut world, 1.0 / 60.0);
        }
        let final_y = world.transform(box_node).unwrap().position.y;
        assert!(
            final_y > 0.3 && final_y < 1.2,
            "unexpected final_y={final_y}"
        );
    }

    #[cfg(feature = "audio")]
    #[test]
    fn spatial_audio_computes_attenuation_and_stereo_panning() {
        use crate::audio::{AudioSource, SpatialAudioEngine};

        let mut audio = SpatialAudioEngine::new();
        let right_src = audio
            .add_source(AudioSource::new("chime", Vec3::new(5.0, 0.0, 0.0)))
            .unwrap();
        let mix = audio.evaluate_mix(right_src).unwrap();
        assert!(mix.pan > 0.99);
        assert!(mix.right_gain > mix.left_gain);
        assert!(mix.attenuation > 0.0 && mix.attenuation < 1.0);
    }
}
