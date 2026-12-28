//! `wgpu`-based Render Graph (RDG) PBR renderer for **3Holo**.
//!
//! Supports:
//! - Capability Tiers (`Tier0WebGl2`, `Tier1WebGpu`, `Tier2Native`)
//! - Physical PBR Metallic-Roughness + Clearcoat + Analytical IBL
//! - Directional / Point / Spot / Area lights with 3x3 PCF Shadow Mapping
//! - Procedural Physical Atmosphere Sky & Exponential Height Fog
//! - Automatic GPU Instancing across `MaterialInstance`s
//! - HDR Bloom + FXAA + AgX / ACES Filmic / Reinhard Tone Mapping
//! - UE5-style live Debug Buffer Views
//! - 100k+ GPU Compute Shader Particles (with Tier 0 fallback)
//! - Native Desktop, Browser WebGPU/WebGL2, and Headless PNG Offscreen Rendering

pub mod gpu_types;
pub mod particles;
pub mod render_graph;
pub mod renderer;
pub mod shader_composer;

pub use particles::{GpuParticleSystem, ParticleEmitterConfig};
pub use render_graph::{
    CapabilityTier, DebugView, ExecutedPass, FrameStats, RenderGraph, RenderPassKind,
};
pub use renderer::{Renderer, bin_lights_to_tile_grid};
pub use shader_composer::{ComposedShader, compose_material_surface_wgsl};
pub use wgpu;

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use core::f32::consts::FRAC_PI_3;

    use holo3_assets::{DecodedImage, box_mesh, plane_mesh, uv_sphere_mesh};
    use holo3_core::{Ev100, Kelvin, Lux, Transform, Vec3};
    use holo3_world::{
        Camera, ExposureMode, Light, Material, MaterialGraph, MaterialInstance, MaterialRef,
        ShaderNode, SkyMode, TextureAsset, World,
    };

    use super::*;

    #[test]
    fn shader_composer_lowers_material_graph_to_valid_wgsl() {
        let mut mat = Material::standard("HoloRim");
        let mut g = MaterialGraph::default();
        let f = g.push(ShaderNode::Fresnel { power: 4.0 });
        let col = g.push(ShaderNode::Vec3([0.1, 0.8, 1.0]));
        let rim = g.push(ShaderNode::Multiply(f, col));
        g.emissive_output = Some(rim);
        mat.graph = Some(g);

        let composed = compose_material_surface_wgsl(&mat).unwrap();
        assert!(composed.wgsl_snippet.contains("eval_graph_surface"));
        assert!(composed.wgsl_snippet.contains("pow("));
        assert_ne!(composed.cache_key, 0);
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn headless_pbr_shadows_instancing_particles_and_debug_views_render_valid_pngs() {
        let mut world = World::new();
        world.environment.sky = SkyMode::PhysicalAtmosphere {
            sun_elevation_deg: 32.0,
            sun_azimuth_deg: 45.0,
            turbidity: 2.0,
            rayleigh_scale: 1.0,
            mie_scale: 1.0,
        };

        let floor_tex = world
            .add_texture(TextureAsset::srgb("procedural://studio_grid"))
            .unwrap();
        let floor_mesh = world.add_mesh(plane_mesh(20.0, 20.0, 2, 2)).unwrap();
        let sphere_mesh = world.add_mesh(uv_sphere_mesh(0.65, 32, 20)).unwrap();
        let cube_mesh = world.add_mesh(box_mesh(1.0, 1.0, 1.0)).unwrap();

        let mut floor_mat = Material::pbr("StudioFloor", [0.85, 0.85, 0.88, 1.0], 0.05, 0.55);
        floor_mat.surface.base_color_map = Some(floor_tex);
        let floor_mat_h = world.add_material(floor_mat).unwrap();

        let master_pbr = world
            .add_material(Material::pbr("MasterPbr", [1.0, 0.8, 0.3, 1.0], 0.9, 0.2))
            .unwrap();

        world
            .spawn_mesh(
                "Floor",
                floor_mesh,
                MaterialRef::Master(floor_mat_h),
                Transform::IDENTITY,
            )
            .unwrap();

        // Spawn 5 spheres sharing 1 mesh + 5 MaterialInstances -> must collapse to 1 GPU instanced draw call!
        for i in 0..5 {
            let mut inst = MaterialInstance::new(format!("SphereInst_{i}"), master_pbr);
            inst.overrides.roughness = Some(0.1 + i as f32 * 0.2);
            inst.overrides.metallic = Some(if i % 2 == 0 { 0.95 } else { 0.1 });
            inst.overrides.base_color =
                Some([0.2 + i as f32 * 0.18, 0.55, 0.95 - i as f32 * 0.15, 1.0]);
            let ih = world.add_material_instance(inst).unwrap();
            world
                .spawn_mesh(
                    format!("Sphere_{i}"),
                    sphere_mesh,
                    MaterialRef::Instance(ih),
                    Transform::from_xyz((i as f32 - 2.0) * 1.7, 0.7, 0.0),
                )
                .unwrap();
        }

        let emissive_mat = {
            let mut m = Material::pbr("NeonCube", [0.1, 0.9, 1.0, 1.0], 0.2, 0.3);
            m.surface.emissive = [0.2, 1.5, 3.0];
            m.surface.emissive_strength = 2.0;
            world.add_material(m).unwrap()
        };
        world
            .spawn_mesh(
                "NeonCube",
                cube_mesh,
                MaterialRef::Master(emissive_mat),
                Transform::from_xyz(0.0, 0.55, -2.5),
            )
            .unwrap();

        // Physical studio sunlight + camera calibrated to EV100::STUDIO
        world
            .spawn_light(
                "Sun",
                Light::directional(Lux::STUDIO_KEY, Vec3::ONE)
                    .with_temperature(Kelvin::DAYLIGHT_D65)
                    .with_shadows(true),
                Transform::from_xyz(6.0, 10.0, 6.0).looking_at(Vec3::ZERO, Vec3::Y),
            )
            .unwrap();

        let mut cam = Camera::perspective(FRAC_PI_3, 16.0 / 9.0, 0.1, 100.0);
        cam.exposure = ExposureMode::Manual(Ev100::STUDIO);
        world
            .spawn_camera(
                "MainCamera",
                cam,
                Transform::from_xyz(0.0, 3.2, 7.5).looking_at(Vec3::new(0.0, 0.6, 0.0), Vec3::Y),
            )
            .unwrap();

        let mut renderer = Renderer::new_headless(320, 180).unwrap();
        renderer.upload_texture(
            floor_tex,
            &DecodedImage::procedural_studio_grid(256, 8),
            true,
        );
        renderer.enable_particles(ParticleEmitterConfig {
            origin: Vec3::new(0.0, 0.3, -2.5),
            gravity: Vec3::new(0.0, -2.5, 0.0),
            count: 2_048,
        });

        let rgba = renderer.render_to_rgba8(&mut world, 0.016).unwrap();
        assert_eq!(rgba.len(), 320 * 180 * 4);

        // Smoke assertion: image must have real color variance (not solid black or single flat color).
        let mut luma_sum = 0_u64;
        let mut min_l = 255_u8;
        let mut max_l = 0_u8;
        for px in rgba.chunks_exact(4) {
            let l = ((u16::from(px[0]) + u16::from(px[1]) + u16::from(px[2])) / 3) as u8;
            luma_sum += u64::from(l);
            min_l = min_l.min(l);
            max_l = max_l.max(l);
        }
        let avg_luma = luma_sum as f32 / (320.0 * 180.0);
        assert!(
            avg_luma > 15.0 && avg_luma < 245.0,
            "unexpected avg_luma={avg_luma}"
        );
        assert!(
            max_l - min_l > 60,
            "insufficient dynamic range: {min_l}..{max_l}"
        );

        // Verify Automatic GPU Instancing merged all 5 spheres into ONE instanced batch!
        // Total visible instances = 7 (1 floor + 5 spheres + 1 cube), batches = 3!
        let stats = renderer.last_frame_stats();
        assert_eq!(stats.visible_instances, 7);
        assert_eq!(stats.instanced_batches, 3);
        assert_eq!(stats.particle_count, 2_048);

        // Verify PNG encoding and DebugView::Normals render cleanly too.
        renderer.set_debug_view(DebugView::Normals);
        let png_bytes = renderer.render_to_png(&mut world, 0.016).unwrap();
        assert!(png_bytes.starts_with(b"\x89PNG\r\n\x1a\n"));
    }

    #[test]
    fn tiled_forward_plus_bins_directional_local_and_offscreen_lights() {
        use crate::gpu_types::{LIGHT_TILE_COUNT, LIGHT_TILE_X, LightGpu, LightTileGridUniform};

        let cam_world = Transform::from_xyz(0.0, 0.0, 10.0)
            .looking_at(Vec3::ZERO, Vec3::Y)
            .to_matrix();
        let cam = Camera::perspective(FRAC_PI_3, 16.0 / 9.0, 0.1, 100.0);
        let view_mat = Camera::view_matrix(cam_world);
        let proj_mat = cam.projection_matrix();

        let lights = [
            // 0: Directional -> must mark ALL tiles
            LightGpu {
                position_type: [0.0, 10.0, 0.0, 0.0],
                direction_range: [0.0, -1.0, 0.0, 1000.0],
                color_intensity: [1.0, 1.0, 1.0, 1.0],
                spot_params: [0.0; 4],
            },
            // 1: Small point light centered at origin -> must mark a compact subset of tiles
            LightGpu {
                position_type: [0.0, 0.0, 0.0, 1.0],
                direction_range: [0.0, -1.0, 0.0, 1.0],
                color_intensity: [1.0, 0.2, 0.2, 10.0],
                spot_params: [0.0; 4],
            },
            // 2: Point light strictly behind camera -> must mark 0 tiles
            LightGpu {
                position_type: [0.0, 0.0, 20.0, 1.0],
                direction_range: [0.0, -1.0, 0.0, 2.0],
                color_intensity: [0.2, 1.0, 0.2, 10.0],
                spot_params: [0.0; 4],
            },
            // 3: Point light far off-screen to the right -> must mark 0 tiles
            LightGpu {
                position_type: [80.0, 0.0, 0.0, 1.0],
                direction_range: [0.0, -1.0, 0.0, 2.0],
                color_intensity: [0.2, 0.2, 1.0, 10.0],
                spot_params: [0.0; 4],
            },
            // 4: Point light overlapping camera near plane -> conservatively marks all tiles
            LightGpu {
                position_type: [0.0, 0.0, 9.8, 1.0],
                direction_range: [0.0, -1.0, 0.0, 2.0],
                color_intensity: [1.0, 1.0, 0.0, 10.0],
                spot_params: [0.0; 4],
            },
        ];

        let mut grid = LightTileGridUniform::default();
        bin_lights_to_tile_grid(&lights, view_mat, proj_mat, 0.1, 640, 360, &mut grid);

        let count_tiles_for_bit = |bit_idx: usize| -> usize {
            let mut n = 0;
            for t in 0..LIGHT_TILE_COUNT {
                if (grid.masks[t * 2][bit_idx / 32] & (1_u32 << (bit_idx % 32))) != 0 {
                    n += 1;
                }
            }
            n
        };

        assert_eq!(count_tiles_for_bit(0), LIGHT_TILE_COUNT);
        let centered_tiles = count_tiles_for_bit(1);
        assert!(centered_tiles > 0 && centered_tiles < LIGHT_TILE_COUNT / 2);
        // Center tile (8, 8) must definitely include light 1
        let center_tile = 8 * LIGHT_TILE_X + 8;
        assert_ne!(grid.masks[center_tile * 2][0] & (1_u32 << 1), 0);
        assert_eq!(count_tiles_for_bit(2), 0);
        assert_eq!(count_tiles_for_bit(3), 0);
        assert_eq!(count_tiles_for_bit(4), LIGHT_TILE_COUNT);
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn headless_64_point_lights_and_dynamic_instanced_batch_render_cleanly() {
        use holo3_core::Lumens;
        use holo3_world::DynamicInstancedBatch;

        let mut world = World::new();
        world.environment.sky = SkyMode::SolidColor([0.01, 0.01, 0.02]);
        world.environment.ambient_intensity = 0.0;

        let floor_mesh = world.add_mesh(plane_mesh(40.0, 40.0, 4, 4)).unwrap();
        let floor_mat = world
            .add_material(Material::pbr("DarkFloor", [0.45, 0.45, 0.5, 1.0], 0.1, 0.5))
            .unwrap();
        world
            .spawn_mesh(
                "Floor",
                floor_mesh,
                MaterialRef::Master(floor_mat),
                Transform::IDENTITY,
            )
            .unwrap();

        // Add a DynamicInstancedBatch of 500 cubes (cast_shadows = false) -> must merge into 1 batch!
        let cube_mesh = world.add_mesh(box_mesh(0.35, 0.35, 0.35)).unwrap();
        let cube_mat = world
            .add_material(Material::pbr(
                "BatchCube",
                [0.85, 0.85, 0.9, 1.0],
                0.4,
                0.35,
            ))
            .unwrap();
        let mut batch =
            DynamicInstancedBatch::new("CubeWave", cube_mesh, MaterialRef::Master(cube_mat), 500);
        batch.cast_shadows = false;
        let mut ps = Vec::with_capacity(500 * 6);
        for i in 0..500 {
            let x = ((i % 25) as f32 - 12.0) * 0.9;
            let z = ((i / 25) as f32 - 10.0) * 0.9;
            ps.extend_from_slice(&[x, 0.4, z, 1.0, 1.0, 1.0]);
        }
        batch.set_positions_scales_slice(&ps);
        world.add_instanced_batch(batch).unwrap();

        // Spawn 64 simultaneous colored point lights (previously clipped at 16!)
        for gx in 0..8 {
            for gz in 0..8 {
                let x = (gx as f32 - 3.5) * 2.8;
                let z = (gz as f32 - 3.5) * 2.8;
                let col = Vec3::new(
                    0.2 + (gx as f32) / 8.0,
                    0.3 + ((gx + gz) % 4) as f32 * 0.2,
                    1.0 - (gz as f32) / 8.0,
                );
                world
                    .spawn_light(
                        format!("Pt_{gx}_{gz}"),
                        Light::point(Lumens(18_000.0), 8.0, col),
                        Transform::from_xyz(x, 1.8, z),
                    )
                    .unwrap();
            }
        }

        let mut cam = Camera::perspective(FRAC_PI_3, 16.0 / 9.0, 0.1, 150.0);
        cam.exposure = ExposureMode::Manual(Ev100::STUDIO);
        world
            .spawn_camera(
                "MainCamera",
                cam,
                Transform::from_xyz(0.0, 12.0, 22.0).looking_at(Vec3::ZERO, Vec3::Y),
            )
            .unwrap();

        let mut renderer = Renderer::new_headless(320, 180).unwrap();
        let rgba = renderer.render_to_rgba8(&mut world, 0.016).unwrap();
        assert_eq!(rgba.len(), 320 * 180 * 4);

        let stats = renderer.last_frame_stats();
        // All 64 point lights are active (zero silent clipping at 16!)
        assert_eq!(stats.active_lights, 64);
        // 1 floor + 500 batched cubes = 501 visible instances in just 2 batches!
        assert_eq!(stats.visible_instances, 501);
        assert_eq!(stats.instanced_batches, 2);
        // Image must be illuminated by the 64 point lights (not black!)
        let max_channel = rgba
            .chunks_exact(4)
            .flat_map(|p| &p[..3])
            .copied()
            .max()
            .unwrap();
        assert!(
            max_channel > 40,
            "expected lit pixels from 64 lights, got max={max_channel}"
        );
    }
}
